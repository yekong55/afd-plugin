# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in vLLM 0.34 plugin for an isolated single-request GLM four-layer test."""

import os
from pathlib import Path

_installed = False


def register():
    global _installed
    destination = os.getenv("GLM_TRACE_DIR")
    if not destination or _installed:
        return
    import torch

    def attach(module, args):
        if type(module).__name__ in {
            "DeepseekV32ForCausalLM",
            "AFDGlmMoeDsaForCausalLM",
        }:
            handle.remove()
            _instrument(module, Path(destination))

    handle = torch.nn.modules.module.register_module_forward_pre_hook(attach)
    _installed = True


def _instrument(model, directory):
    import torch
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
        FusedMoERouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    prompt = list(map(int, os.environ["GLM_TRACE_PROMPT"].split(",")))
    limit = int(os.environ.get("GLM_TRACE_STEPS", "4"))
    if len(model.model.layers) != 4 or not prompt or limit < 1:
        raise ValueError("Expected a four-layer model and a nonempty trace")
    directory.mkdir(parents=True, exist_ok=True)
    step = 0
    frame = {}

    def capture(name, value):
        if frame and value is not None:
            frame[name] = value.detach().to("cpu", copy=True)

    def begin(module, args, kwargs):
        if step >= limit:
            return
        ids = args[0] if args else kwargs.get("input_ids")
        positions = args[1] if len(args) > 1 else kwargs.get("positions")
        if ids is None or positions is None:
            return
        if step == 0:
            if ids.tolist() != prompt or positions.tolist() != list(range(len(prompt))):
                return
        elif positions.tolist() != [len(prompt) + step - 1]:
            return
        if frame:
            raise RuntimeError("Missing logits for previous GLM step")
        frame["ids"] = ids.detach().cpu()
        capture("positions", positions)

    model.model.register_forward_pre_hook(begin, with_kwargs=True)

    def install_layer(layer, prefix):
        def attention(module, args, kwargs, result):
            if frame:
                capture(prefix + "attn_in", kwargs["hidden_states"])
                capture(prefix + "attn", result)

        def mlp(module, args):
            if frame:
                capture(prefix + "mlp_in", args[0])

        def end(module, args, result):
            if frame:
                capture(prefix + "mlp", result[0])
                capture(prefix + "residual", result[1])

        layer.self_attn.register_forward_hook(attention, with_kwargs=True)
        layer.mlp.register_forward_pre_hook(mlp)
        layer.register_forward_hook(end)

    for index, layer in enumerate(model.model.layers):
        install_layer(layer, f"L{index}.")
    model.model.register_forward_hook(lambda m, a, y: capture("final_norm", y))

    select = FusedMoERouter.select_experts
    apply = MoERunner._apply_quant_method
    logits = model.compute_logits

    def route(self, *args, **kwargs):
        capture("gate", kwargs.get("router_logits"))
        weights, experts = select(self, *args, **kwargs)
        capture("experts", experts)
        capture("weights", weights)
        return weights, experts

    def experts(self, *args, **kwargs):
        shared, routed = apply(self, *args, **kwargs)
        capture("shared", shared)
        capture("routed", routed)
        return shared, routed

    def finish(*args, **kwargs):
        nonlocal step
        output = logits(*args, **kwargs)
        if frame:
            capture("logits", output)
            path = directory / f"{os.getpid()}-{step}.pt"
            torch.save(frame, path)
            frame.clear()
            step += 1
        return output

    FusedMoERouter.select_experts = route
    MoERunner._apply_quant_method = experts
    model.compute_logits = finish

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Isolated teacher-forced trace for vLLM 0.34. Never load in production."""

import os
import threading
from pathlib import Path

BATCH = 12
PREFIX = (98558, 100324, 41254)
PROMPTS = [[3973, 279, 1156, 71664, 6203, 6193, 13 + i] for i in range(BATCH)]
_installed = False


DYNAMIC_BATCHES = (12, 4, 8, 16, 1, 7, 12)


def _layout(root):
    current = root / "batch"
    if current.exists():
        index = int(current.read_text())
        return root / f"batch-{index}", DYNAMIC_BATCHES[index]
    schedule = root / "chunk"
    if schedule.exists():
        stages, stage = map(int, schedule.read_text().split())
        if stages not in (2, 3, 4) or not 0 <= stage < stages:
            raise ValueError("Invalid native control layout")
        return root / f"s{stages}-{stage}", BATCH // stages
    return root, BATCH


def _gate():
    """Hold the first engine step until the entire local batch has arrived."""
    import time

    from vllm.v1.engine.core import EngineCoreProc

    poll = EngineCoreProc._process_input_queue

    def drain(core):
        poll(core)
        path, size = _layout(Path(os.environ["GLM_FIXED_TRACE"]))
        if getattr(core, "_fixed_started", None) == path or not core.is_running():
            return
        count = core.scheduler.get_num_unfinished_requests
        if not count() and not getattr(core, "engines_running", False):
            return
        deadline = time.monotonic() + 45
        while count() < size and core.is_running():
            if time.monotonic() > deadline:
                raise RuntimeError(f"Incomplete fixed batch: {count()}/{size}")
            time.sleep(0.005)
            poll(core)
        if count() != size:
            raise RuntimeError("Expected exactly one batch per DP rank")
        core._fixed_started = path

    EngineCoreProc._process_input_queue = drain


def register():
    global _installed
    if os.getenv("AFD_LIVE_TRACE"):
        from tests.gpu.stepmesh_live_trace import register as register_live

        register_live()
        return
    root = os.getenv("GLM_FIXED_TRACE")
    if not root or _installed:
        return
    import torch

    _installed = True
    _gate()
    from tests.gpu.stepmesh_native_ubatch import prepare_native

    prepare = prepare_native()

    def attach(module, args):
        if type(module).__name__ in {
            "DeepseekV32ForCausalLM",
            "AFDGlmMoeDsaForCausalLM",
        }:
            handle.remove()
            if prepare is not None:
                prepare(module.model)
            if os.getenv("GLM_GRAPH_TRACE") == "1":
                _graph_logits(module, Path(root))
            else:
                _instrument(module, Path(root))

    handle = torch.nn.modules.module.register_module_forward_pre_hook(attach)


def _graph_logits(model, root):
    """Collect outside model capture. Per-layer CPU hooks invalidate CUDA graphs."""
    import torch
    from vllm.distributed.parallel_state import get_dp_group

    rank = get_dp_group().rank_in_group
    step = 0
    target = root
    logits = model.compute_logits
    replayed = []
    if os.environ.get("GLM_GRAPH_TRACE") == "1":
        from afd_plugin.connectors.gpu.stepmesh.graphs import SegmentedGraph

        original = SegmentedGraph.replay

        def replay(graph):
            original(graph)
            replayed.append((id(graph), graph.num_boundaries, graph.calls))

        SegmentedGraph.replay = replay

    def finish(*args, **kwargs):
        nonlocal step, target
        output = logits(*args, **kwargs)
        path, size = _layout(root)
        if path != target:
            target, step = path, 0
        if (root / "start").exists() and step <= len(PREFIX):
            if output.shape != (size, 154880):
                raise ValueError(f"Unexpected logits {output.shape}")
            torch.save(
                {"logits": output.detach().cpu(), "replays": list(replayed)},
                target / f"a{rank}-{step}.pt",
            )
            if step < len(PREFIX):
                output = torch.full_like(output, -torch.inf)
                output[:, PREFIX[step]] = 0
            step += 1
        replayed.clear()
        return output

    model.compute_logits = finish


def _instrument(model, root):
    import torch
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
        FusedMoERouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

    rank = get_dp_group().rank_in_group
    native = type(model).__name__ == "DeepseekV32ForCausalLM"
    state = threading.local()
    frames = {}
    step = 0
    target, size = root, BATCH

    def capture(key, value):
        frame = getattr(state, "frame", None)
        if frame is not None and value is not None:
            frame[key] = value.detach().to("cpu", copy=True)

    def begin(module, args, kwargs):
        nonlocal step, target, size
        state.frame = None
        if native:
            path, size = _layout(root)
            if path != target:
                target, step = path, 0
        if step > len(PREFIX) or not (root / "start").exists():
            return
        ids = args[0] if args else kwargs.get("input_ids")
        pos = args[1] if len(args) > 1 else kwargs.get("positions")
        if ids is None or pos is None:
            return
        if step == 0 and ids.numel() != size * len(PROMPTS[0]):
            return
        stage = dbo_current_ubatch_id()
        if stage in frames:
            raise RuntimeError("Duplicate microbatch")
        state.frame = frames[stage] = {}
        capture("ids", ids)
        capture("positions", pos)

    model.model.register_forward_pre_hook(begin, with_kwargs=True)

    def install(layer, prefix):
        def attention(module, args, kwargs, result):
            capture(prefix + "attn_in", kwargs.get("hidden_states"))
            capture(prefix + "attn", result)

        def mlp(module, args):
            capture(prefix + "mlp_in", args[0])

        def end(module, args, result):
            capture(prefix + "mlp", result[0])
            capture(prefix + "residual", result[1])

        layer.self_attn.register_forward_hook(attention, with_kwargs=True)
        layer.mlp.register_forward_pre_hook(mlp)
        layer.register_forward_hook(end)

    for i, layer in enumerate(model.model.layers):
        install(layer, f"L{i}.")
    model.model.register_forward_hook(lambda m, a, y: capture("final_norm", y))

    select = FusedMoERouter.select_experts
    apply = MoERunner._apply_quant_method
    logits = model.compute_logits

    def route(self, *args, **kwargs):
        capture("gate", kwargs.get("router_logits"))
        weights, ids = select(self, *args, **kwargs)
        capture("experts", ids)
        capture("weights", weights)
        return weights, ids

    def experts(self, *args, **kwargs):
        shared, routed = apply(self, *args, **kwargs)
        capture("shared", shared)
        capture("routed", routed)
        return shared, routed

    def finish(*args, **kwargs):
        nonlocal step
        output = logits(*args, **kwargs)
        if not frames:
            return output
        if output.shape != (size, 154880):
            raise ValueError(f"Unexpected logits {output.shape}")
        data = {"stages": dict(frames), "logits": output.detach().cpu()}
        torch.save(data, target / f"a{rank}-{step}.pt")
        frames.clear()
        state.frame = None
        if step < len(PREFIX):
            output = torch.full_like(output, -torch.inf)
            output[:, PREFIX[step]] = 0
        step += 1
        return output

    FusedMoERouter.select_experts = route
    MoERunner._apply_quant_method = experts
    model.compute_logits = finish
    # Optional intervention on native only. Reuse A's actual layer 3 inputs
    # and residual, leaving dense layers, KV and native experts untouched.
    source = os.getenv("GLM_REPLAY_FROM")
    if native and source:
        replay_dir = Path(source)

        def from_stage(key):
            if not getattr(state, "frame", None):
                return None
            sample = state.frame
            if "_inputs" not in sample:
                data = torch.load(
                    replay_dir / f"a0-{step}.pt", weights_only=True, map_location="cpu"
                )
                parts = [data["stages"][i] for i in range(len(data["stages"]))]
                for name in ("ids", "positions"):
                    if not torch.equal(
                        torch.cat([v[name] for v in parts]), sample[name]
                    ):
                        raise RuntimeError("Mismatched intervention layout")
                sample["_inputs"] = {
                    k: torch.cat([v[k] for v in parts])
                    for k in ("L3.mlp_in", "L3.residual")
                }
            return sample["_inputs"][key]

        def replace_moe(module, args):
            value = from_stage("L3.mlp_in")
            if value is not None:
                return (value.to(args[0].device), *args[1:])

        def replace_residual(module, args, result):
            value = from_stage("L3.residual")
            if value is not None:
                state.frame.pop("_inputs")
                return (result[0], value.to(result[1].device))

        last = model.model.layers[3]
        last.mlp.register_forward_pre_hook(replace_moe, prepend=True)
        last.register_forward_hook(replace_residual, prepend=True)

    if native and (source or os.getenv("GLM_PROBE_PROJ") == "1"):

        def check_projection(name):
            def probe(module, args, output):
                if not getattr(state, "frame", None) or not step:
                    return
                capture(name, output[0])
                for chunks in (2, 3, 4):
                    smaller = torch.cat(
                        [module.forward(x)[0] for x in args[0].chunk(chunks)]
                    )
                    capture(f"{name}_{chunks}", smaller)

            return probe

        first = model.model.layers[0].self_attn
        for name in ("fused_qkv_a_proj", "q_b_proj", "o_proj"):
            proj = getattr(first, name, None)
            if proj is not None:
                proj.register_forward_hook(check_projection(name))
    if native:
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )

        finalize = TritonExperts._finalize_expert_output

        def weighted(self, rows, *args, **kwargs):
            capture("weighted", rows)
            return finalize(self, rows, *args, **kwargs)

        TritonExperts._finalize_expert_output = weighted
        from vllm.model_executor.layers.fused_moe.experts import triton_moe

        kernel = triton_moe.invoke_fused_moe_triton_kernel

        def replay(*args, **kwargs):
            if getattr(state, "frame", None) is not None and len(args) > 9 and args[9]:
                # Repeat the weighted down projection with unit weights into
                # independent storage, leaving native reduction untouched.
                shadow = list(args)
                shadow[2] = torch.empty_like(args[2])
                shadow[5] = torch.ones_like(args[5])
                kernel(*shadow, **kwargs)
                capture("unweighted", shadow[2])
            return kernel(*args, **kwargs)

        if os.getenv("GLM_NO_SHADOW") != "1":
            triton_moe.invoke_fused_moe_triton_kernel = replay
    else:
        _transport(capture, state)


def _transport(capture, state):
    import deep_ep
    import torch

    from afd_plugin.connectors.gpu.stepmesh.deepep_comm import Dispatch
    from afd_plugin.connectors.gpu.stepmesh.transport import Lane

    dispatch = deep_ep.Buffer.dispatch

    def trace_dispatch(self, *args, **kwargs):
        result = dispatch(self, *args, **kwargs)
        frame = getattr(state, "frame", None)
        if frame is not None:
            _, ids, weights, _, handle, _ = result
            capture("local_ids", ids)
            capture("local_weights", weights)
            frame["handle"] = tuple(
                v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v
                for v in handle
            )
        return result

    deep_ep.Buffer.dispatch = trace_dispatch
    collect = Lane.collect
    combine = Dispatch.combine
    reduce = deep_ep.Buffer.combine

    def returned(self):
        frame = getattr(state, "frame", None)
        if frame is not None:
            frame["seq"] = self.sequence
        return collect(self)

    def inspect(self, ep, results):
        if getattr(state, "frame", None) is not None:
            capture("received", self.received)
            capture("returned", torch.cat(results))
            capture("rows", torch.cat([x for x, w in self.routes]))
            capture("coeff", torch.cat([w for x, w in self.routes]))
            state.frame["aggregation"] = self.aggregation
            state.frame["planes"] = []
            state.frame["counts"] = [x.numel() for x, w in self.routes]
        result = combine(self, ep, results)
        capture("combined", result)
        return result

    def before(self, x, *args, **kwargs):
        frame = getattr(state, "frame", None)
        if frame is not None and "planes" in frame:
            frame["planes"].append(x.detach().to("cpu", copy=True))
            if frame["aggregation"] != "ffn_precise":
                frame["partial"] = frame["planes"][0]
        return reduce(self, x, *args, **kwargs)

    Lane.collect = returned
    Dispatch.combine = inspect
    deep_ep.Buffer.combine = before


def ffn():
    import runpy

    if os.getenv("GLM_GRAPH_TRACE") == "1":
        runpy.run_module("afd_plugin.ffn_faas", run_name="__main__")
        return

    import torch

    from afd_plugin.connectors.gpu.stepmesh.connector import StepMeshAFDConnector

    root = Path(os.environ["GLM_FIXED_TRACE"])
    from afd_plugin.model_executor.ffn.gpu.routed_experts import FFNRoutedExperts
    from afd_plugin.model_executor.ffn.gpu.wires.deep_v2 import (
        DeepEPV2WorkerPrepareAndFinalize,
    )

    debug = threading.local()
    run = FFNRoutedExperts._run
    global_ids = DeepEPV2WorkerPrepareAndFinalize._global_ids

    def trace_run(self, layer, rows, out):
        if getattr(debug, "active", False):
            mapping = layer.expert_map
            debug.data["expert_map"] = None if mapping is None else mapping.cpu()
        return run(self, layer, rows, out)

    def trace_ids(self, rows):
        ids = global_ids(self, rows)
        if getattr(debug, "active", False):
            debug.data["global_ids"] = ids.detach().to("cpu", copy=True)
        return ids

    FFNRoutedExperts._run = trace_run
    DeepEPV2WorkerPrepareAndFinalize._global_ids = trace_ids
    original = StepMeshAFDConnector.run_experts

    def traced(self, payload, experts):
        debug.active = (root / "start").exists() and not (root / "done").exists()
        debug.data = {}
        try:
            y = original(self, payload, experts)
        finally:
            debug.active = False
        if (root / "start").exists() and not (root / "done").exists():
            request = self._request(payload.context)
            tag = request.tag
            path = root / f"f{self.role_rank}-{tag.lane}-{tag.sequence}.pt"
            torch.save(
                {
                    **debug.data,
                    "x": payload.hidden_states.cpu(),
                    "y": y.cpu(),
                    "counts": list(tag.sizes),
                    "weights": None
                    if request.weights is None
                    else request.weights.cpu(),
                },
                path,
            )
        return y

    StepMeshAFDConnector.run_experts = traced
    runpy.run_module("afd_plugin.ffn_faas", run_name="__main__")


if __name__ == "__main__":
    ffn()

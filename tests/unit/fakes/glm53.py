# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Tiny sharded GLM with scales in a different file and an unused fifth layer."""

import json

import torch
from safetensors.torch import save_file


def make_glm(root, *, experts=4, top_k=2):
    config = dict(
        model_type="glm_moe_dsa",
        first_k_dense_replace=3,
        num_hidden_layers=5,
        num_nextn_predict_layers=1,
        indexer_types=["full"] * 3 + ["shared"] * 2,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 2,
        n_shared_experts=1,
        n_routed_experts=experts,
        hidden_size=8,
        moe_intermediate_size=4,
        num_experts_per_tok=top_k,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        quantization_config=dict(
            quant_method="fp8",
            fmt="e4m3",
            weight_block_size=[2, 2],
            modules_to_not_convert=[
                "model.layers.3.mlp.gate",
                "model.layers.4.mlp.gate",
            ],
        ),
    )
    one = torch.ones
    data = {
        "model.norm.weight": one(8).bfloat16(),
        "model.embed_tokens.weight": one(16, 8).bfloat16(),
        "lm_head.weight": one(16, 8).bfloat16(),
        "model.layers.3.mlp.gate.weight": torch.eye(4, 8).bfloat16(),
        "model.layers.3.mlp.gate.e_score_correction_bias": torch.tensor(
            [0.0, 0.1, 0.3, -0.2]
        ),
    }
    if experts == 256:
        # Each input channel prefers two experts on each physical rank.
        idx = torch.arange(experts)
        data["model.layers.3.mlp.gate.weight"] = torch.eye(8)[idx % 8].bfloat16()
        data["model.layers.3.mlp.gate.e_score_correction_bias"] = (
            idx % 64
        ).float() / 1024 + idx.float() / 65536
    scales = {}
    for i in range(4):
        prefix = f"model.layers.{i}."
        for suffix in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.o_proj",
        ):
            data[prefix + suffix + ".weight"] = one(8).bfloat16()
        if i < 3:
            data[prefix + "self_attn.indexer.wk.weight"] = one(8, 8).bfloat16()
            for p in ("gate_proj", "up_proj", "down_proj"):
                data[prefix + f"mlp.{p}.weight"] = one(8, 8).bfloat16()
    for e in range(experts + 1):
        name = f"experts.{e}" if e < experts else "shared_experts"
        for j, p in enumerate(("gate_proj", "up_proj", "down_proj")):
            key = f"model.layers.3.mlp.{name}.{p}.weight"
            shape = (4, 8) if j < 2 else (8, 4)
            data[key] = (one(*shape) * (1 + j)).to(torch.float8_e4m3fn)
            scales[key + "_scale_inv"] = (
                one(shape[0] // 2, shape[1] // 2) * (e + 1) / 64
            )
    weights = {"model.layers.4.mlp.gate.weight": "absent.safetensors"}
    for filename, tensors in [("a.safetensors", data), ("b.safetensors", scales)]:
        save_file(tensors, root / filename)
        weights.update(dict.fromkeys(tensors, filename))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights})
    )
    (root / "config.json").write_text(json.dumps(config))

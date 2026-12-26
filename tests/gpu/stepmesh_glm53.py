# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Replay the saved four-layer GLM MoE boundary through the actual connector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from safetensors.torch import load_file

from afd_plugin.connectors.metadata import (
    AFDTransferContext,
    AFDTransferMetadata,
    RoutedRows,
)
from afd_plugin.model_executor.models.glm53_moe import expert_forward, route
from afd_plugin.model_executor.models.glm53_weights import Checkpoint

if TYPE_CHECKING:
    from pathlib import Path

    from afd_plugin.connectors.gpu.stepmesh.connector import StepMeshAFDConnector

LAYER = 3
TOKEN_L2_LIMIT = 0.02


def replay(
    peer: StepMeshAFDConnector,
    root: Path,
    device: torch.device,
    repeats: int,
) -> None:
    checkpoint = Checkpoint(root / "bf16")
    cfg = checkpoint.config
    if (
        cfg.get("quantization_config")
        or cfg["hidden_size"] != peer.width
        or cfg["n_routed_experts"] != peer.layout.experts
        or cfg["num_experts_per_tok"] != peer.top_k
    ):
        raise ValueError("GLM replay requires matching decoded BF16 weights")

    if peer.is_ffn:
        local = [
            tuple(w.to(device) for w in checkpoint.expert(e))
            for e in peer.layout.expert_ids(peer.role_rank)
        ]

        def compute(rows: RoutedRows, out: torch.Tensor) -> None:
            # Reference projections for transport verification, outside vLLM.
            ids = rows.route_ids().flatten()
            for slot in ids.unique().tolist():
                if not 0 <= slot < len(local):
                    raise ValueError(f"invalid local slot {slot}")
                mask = ids == slot
                out[mask] = expert_forward(rows.x[mask], local[slot])

        assert peer.mesh is not None
        peer.mesh.barrier(True, True)
        for _ in range(repeats):
            payload = peer.recv_attn_output(0)
            output = peer.run_experts(payload, compute)
            peer.send_ffn_output(output, payload.context)
        return

    capture = load_file(root / "prefix-moe.safetensors", device="cpu")
    part = slice(peer.role_rank, None, peer.attn_size)
    x = capture["x"][part].contiguous()
    if not 0 < len(x) <= peer.limit:
        raise ValueError("GLM replay needs a nonempty slice within capacity on each A")
    ids, scores = route(x, checkpoint)
    # Ordering within TopK can differ. Compare the paired weights by global ID.
    expected_ids, order = capture["ids"][part].sort(1)
    actual_ids, actual_order = ids.sort(1)
    torch.testing.assert_close(actual_ids, expected_ids)
    torch.testing.assert_close(
        scores.gather(1, actual_order),
        capture["weights"][part].gather(1, order),
        atol=1e-6,
        rtol=1e-5,
    )
    x, ids, scores = x.to(device), ids.to(device), scores.to(device)
    target = capture["y"][part].float().to(device)
    shared = expert_forward(x, tuple(w.to(device) for w in checkpoint.expert(None)))
    ctx = AFDTransferContext(AFDTransferMetadata(LAYER, 0, [len(x)]))
    assert peer.mesh is not None
    peer.mesh.barrier(True, True)
    for _ in range(repeats):
        peer.send_attn_output(x, ctx, topk_ids=ids, topk_weights=scores)
        y = peer.recv_ffn_output(torch.empty_like(x), 0)
        error = (y + shared).float() - target
        relative = error.norm(dim=1) / target.norm(dim=1).clamp_min(1e-12)
        if not torch.isfinite(relative).all() or relative.max() > TOKEN_L2_LIMIT:
            raise AssertionError(f"GLM replay token relative L2: {relative.tolist()}")
        print(
            f"A{peer.role_rank}: tokens={len(x)} routes={ids.numel()} "
            f"max_token_l2={relative.max().item():.6g}",
            flush=True,
        )

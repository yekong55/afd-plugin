# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Deterministic EP2 top-2 inputs and an independent dense SwiGLU reference."""

from __future__ import annotations

from collections import Counter
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import silu

from afd_plugin.connectors.gpu.stepmesh.token_check import Source, TokenCheck, stamp
from afd_plugin.connectors.metadata import (
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    RoutedRows,
)
from afd_plugin.v1.worker.routed_schedule import run_immediate_replies

if TYPE_CHECKING:
    from afd_plugin.connectors.gpu.stepmesh.connector import StepMeshAFDConnector

LAYERS = (3, 7)
EXPERTS = 4
CAPACITY = 16
INTERMEDIATE = 64
# Mixed owners, two idle experts, then maximum load on both slots of A1.
CASES = (
    ((13, 7), ((0, 1), (3, 2), (2, 0), (1, 3))),
    ((1, 5), ((0, 2), (2, 0))),
    ((CAPACITY, CAPACITY), ((2, 3), (3, 2))),
)


class Expert:
    """Small synthetic weights. Use exact binary fractions for both GEMMs."""

    def __init__(self, layer: int, expert: int, width: int, device: torch.device):
        generator = torch.Generator().manual_seed(layer * EXPERTS + expert)

        def weight(m: int, n: int) -> torch.Tensor:
            w = torch.randint(-4, 5, (m, n), generator=generator)
            return w.to(device=device, dtype=torch.float32) / 64

        self.counts: list[int] = []
        self.up = weight(width, 2 * INTERMEDIATE)
        self.down = weight(INTERMEDIATE, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = (x.float() @ self.up).chunk(2, dim=-1)
        h = (silu(gate) * up).bfloat16()
        return (h.float() @ self.down).bfloat16()

    def __call__(self, rows: RoutedRows, out: torch.Tensor) -> None:
        if (
            rows.top_k != 1
            or rows.route_ids().any()
            or not (rows.topk_weights == 1).all()
        ):
            raise AssertionError("F must receive only unweighted local expert zero")
        self.counts.append(rows.x.size(0))
        out.copy_(self.forward(rows.x))


def routes(case: int, rank: int) -> torch.Tensor:
    sizes, pairs = CASES[case]
    return torch.tensor([pairs[(i + rank) % len(pairs)] for i in range(sizes[rank])])


def expected_rows(case: int, expert: int) -> int:
    return sum(int((routes(case, rank) == expert).sum()) for rank in range(2))


def dense_reference(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    experts: list[Expert],
    case: int,
) -> torch.Tensor:
    # Evaluate every expert on all original source rows, without using any
    # dispatch or reply metadata. Match the GEMM M dimension on F: changing
    # it can change the FP32 reduction order and the rounded BF16 value.
    outputs = []
    for index, expert in enumerate(experts):
        rows = expected_rows(case, index) or x.size(0)
        chunks = []
        for part in x.split(rows):
            padded = torch.nn.functional.pad(part, (0, 0, 0, rows - part.size(0)))
            chunks.append(expert.forward(padded)[: part.size(0)])
        outputs.append(torch.cat(chunks))
    dense = torch.stack(outputs, dim=1)
    chosen = dense[torch.arange(x.size(0), device=x.device)[:, None], ids]
    weighted = chosen.float() * weights.unsqueeze(-1)
    # Each proxy rounds its local sum before the two-way BF16 combine.
    mask = (ids < EXPERTS // 2).unsqueeze(-1)
    left = (weighted * mask).sum(1).bfloat16()
    right = (weighted * ~mask).sum(1).bfloat16()
    return left + right


def _source(
    step: int, layer: int, stage: int, cases: list[int], rank: int, width: int
) -> Source:
    # Rebuild inputs from the fixed case specification on every participant.
    # Do not consume the connector's top-k, split, or receive buffers.
    sizes, pairs = CASES[cases[stage]]
    n = sizes[rank]
    ids = torch.tensor([pairs[(rank + i) % len(pairs)] for i in range(n)])
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]]).repeat(n, 1)[:n]
    seed = ((step * len(cases) + stage) * 2 + rank) * 10 + layer
    rng = torch.Generator().manual_seed(seed)
    x = torch.randint(-8, 9, (n, width), generator=rng).bfloat16() / 16
    stamp(x, step, layer, stage, rank)
    return Source(x, ids, weights)


def _reference(
    models: list[Expert], ffn: bool, expert: int, x: torch.Tensor
) -> torch.Tensor:
    # Use the same parameters and rounding boundaries, independently of
    # Expert.forward and of any token ordering observed on the network.
    model = models[0 if ffn else expert]
    x = x.to(device=model.up.device, dtype=torch.float32)
    both = torch.nn.functional.linear(x, model.up.T)
    gate, up = both.split(INTERMEDIATE, dim=1)
    activated = (torch.nn.functional.silu(gate) * up).bfloat16()
    return torch.nn.functional.linear(activated.float(), model.down.T).bfloat16()


def make_checks(
    peer: StepMeshAFDConnector,
    step: int,
    cases: list[int],
    models: dict[int, list[Expert]],
) -> dict[tuple[int, int], TokenCheck]:
    store = peer.control_plane.store
    assert store is not None
    return {
        (layer, stage): TokenCheck(
            step=step,
            layer=layer,
            stage=stage,
            layout=peer.layout,
            rank=peer.role_rank,
            ffn=peer.is_ffn,
            store=store,
            sources=[
                _source(step, layer, stage, cases, r, peer.width)
                for r in range(peer.layout.attention)
            ],
            reference=partial(_reference, models[layer], peer.is_ffn),
        )
        for layer in LAYERS
        for stage in range(len(cases))
    }


def post(
    peer: StepMeshAFDConnector,
    layer: int,
    step: int,
    cases: list[int],
    stage: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = routes(cases[stage], peer.role_rank).to(device)
    n = ids.size(0)
    seed = ((step * len(cases) + stage) * 2 + peer.role_rank) * 10 + layer
    rng = torch.Generator().manual_seed(seed)
    x = torch.randint(-8, 9, (n, peer.width), generator=rng).to(device).bfloat16() / 16
    w = (torch.arange(n, device=device) % 3 + 1).float() / 4
    weights = torch.stack((w, 1 - w), dim=1)
    if peer.token_checks is not None:
        stamp(x, step, layer, stage, peer.role_rank)
    ctx = AFDTransferContext(AFDTransferMetadata(layer, stage, [n]))
    peer.send_attn_output(x, ctx, topk_ids=ids, topk_weights=weights)
    return x, ids, weights


def attention_layer(
    peer: StepMeshAFDConnector,
    layer: int,
    step: int,
    cases: list[int],
    experts: list[Expert],
    device: torch.device,
) -> float:
    pending = []
    for stage in range(len(cases)):
        pending.append(post(peer, layer, step, cases, stage, device))
    worst = 0.0
    for stage, (x, ids, weights) in enumerate(pending):
        out = peer.recv_ffn_output(torch.empty_like(x), stage)
        ref = dense_reference(x, ids, weights, experts, cases[stage])
        error = (out.float() - ref.float()).abs().max().item()
        torch.testing.assert_close(
            out,
            ref,
            atol=0,
            rtol=0,
            msg=lambda detail, stage=stage: (
                f"A{peer.role_rank} step={step} layer={layer} stage={stage} {detail}"
            ),
        )
        worst = max(worst, error)
    return worst


def ffn_step(
    peer: StepMeshAFDConnector, cases: list[int], models: dict[int, list[Expert]]
) -> None:
    run_immediate_replies(peer, LAYERS, lambda i: models[i][0], range(len(cases)))
    counts = [expected_rows(case, peer.role_rank) for case in cases]
    for layer in LAYERS:
        received = models[layer][0].counts
        # Zero-row frames still receive a reply but bypass the expert kernel.
        if received != [n for n in counts if n]:
            raise AssertionError(
                f"F{peer.role_rank} layer={layer}: {received} vs {counts}"
            )
        received.clear()


def run_workload(
    peer: StepMeshAFDConnector,
    device: torch.device,
    stages: int,
    repeats: int,
    *,
    native: bool = False,
    check_tokens: bool = False,
) -> float:
    owned = [peer.role_rank] if peer.is_ffn else range(EXPERTS)
    models = {
        layer: [Expert(layer, e, peer.width, device) for e in owned] for layer in LAYERS
    }
    worst = 0.0
    totals: Counter[str] = Counter()
    plan = [stages] * len(CASES)
    if native:
        # Exercise threshold fallback and return to the full stage count.
        plan.insert(1, 1)
    for step, count in enumerate(plan * repeats):
        cases = [(step + i) % len(CASES) for i in range(count)]
        if check_tokens:
            peer.token_checks = make_checks(peer, step, cases, models)
        sizes = {i: list(CASES[case][0]) for i, case in enumerate(cases)}
        if peer.is_ffn:
            payload = peer.control_plane.recv_dp_metadata_list()
            actual = {
                i: d.num_tokens_across_dp_cpu.tolist()
                for i, d in payload.dp_metadata_list.items()
            }
            if actual != sizes:
                raise AssertionError(f"wrong DP counts {actual}, expected {sizes}")
        else:
            meta = {
                i: AFDDPMetadata(torch.tensor(counts)) for i, counts in sizes.items()
            }
            peer.control_plane.send_dp_metadata_list(
                AFDControlPayload(meta, False, False)
            )
        if peer.is_ffn:
            ffn_step(peer, cases, models)
        elif native and count > 1:
            from tests.gpu.stepmesh_ubatching import attention_step

            error = attention_step(peer, step, cases, models, device)
            worst = max(worst, error)
        else:
            for layer in LAYERS:
                error = attention_layer(peer, layer, step, cases, models[layer], device)
                worst = max(worst, error)
        peer.synchronize_lanes()
        if check_tokens:
            assert peer.token_checks is not None
            for check in peer.token_checks.values():
                totals.update(check.finish())
            peer.token_checks = None
    if check_tokens:
        role = "F" if peer.is_ffn else "A"
        summary = " ".join(f"{key}={totals[key]}" for key in sorted(totals))
        print(f"{role}{peer.role_rank} checked rows {summary}", flush=True)
    return worst

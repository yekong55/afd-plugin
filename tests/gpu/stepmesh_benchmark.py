# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Fixed-work 2A4F connector benchmark. Invoked by stepmesh_ep2 after admission."""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from statistics import mean, median
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from afd_plugin.connectors.metadata import (
    AFDControlPayload,
    AFDDPMetadata,
    AFDTransferContext,
    AFDTransferMetadata,
    RoutedRows,
)
from afd_plugin.v1.worker.routed_schedule import run_immediate_replies
from tests.gpu.stepmesh_workload import EXPERTS, LAYERS, Expert

if TYPE_CHECKING:
    from argparse import Namespace

    from afd_plugin.connectors.gpu.stepmesh.connector import StepMeshAFDConnector


def summarize(samples: list[list[float]], tokens: int) -> dict[str, float]:
    """Take the slower source of each synchronized step before aggregating."""
    if len(samples) != 2 or not samples[0] or tokens <= 0:
        raise ValueError("expected two nonempty rank series and positive batch size")
    if any(not math.isfinite(t) or t <= 0 for series in samples for t in series):
        raise ValueError("invalid step duration")
    elapsed = [max(pair) for pair in zip(*samples, strict=True)]
    return {
        "mean_ms": mean(elapsed),
        "p50_ms": median(elapsed),
        "p95_ms": sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1],
        "tokens_per_second": tokens * len(samples) * 1000 / mean(elapsed),
    }


@dataclass
class Batch:
    x: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    output: torch.Tensor
    expected: torch.Tensor
    context: AFDTransferContext


def prepare_batches(
    rank: int, width: int, tokens: int, stages: int, device: torch.device
) -> dict[tuple[int, int], Batch]:
    """Generate the full batch before slicing. Four rows cover all owner pairs."""
    if tokens <= 0 or stages < 1 or tokens % (EXPERTS * stages):
        raise ValueError("each stage must contain a multiple of four source rows")
    size = tokens // stages
    positions = torch.arange(tokens, device=device)
    pairs = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], device=device)
    ids = pairs[(positions + rank) % EXPERTS]
    w = (positions % 3 + 1).float() / 4
    weights = torch.stack((w, 1 - w), dim=1)
    batches = {}
    for layer in LAYERS:
        rng = torch.Generator().manual_seed(layer * EXPERTS + rank)
        full = (
            torch.randint(-8, 9, (tokens, width), generator=rng).to(device).bfloat16()
            / 16
        )
        models = [Expert(layer, i, width, device) for i in range(EXPERTS)]
        for stage in range(stages):
            part = slice(stage * size, (stage + 1) * size)
            x, routes, scores = full[part], ids[part], weights[part]
            # Each F sees exactly 'size' rows from the two sources combined.
            # Match that GEMM shape in the untimed reference.
            dense = torch.stack([model.forward(x) for model in models], dim=1)
            chosen = dense[positions[:size, None], routes].float() * scores.unsqueeze(
                -1
            )
            left = (routes < EXPERTS // 2).unsqueeze(-1)
            ref = (chosen * left).sum(1).bfloat16() + (chosen * ~left).sum(1).bfloat16()
            ctx = AFDTransferContext(AFDTransferMetadata(layer, stage, [size]))
            batches[layer, stage] = Batch(
                x, routes, scores, torch.empty_like(x), ref, ctx
            )
    return batches


class TimedExpert(Expert):
    """Keep per-row assertions and device-to-host reads out of the measured path."""

    def __call__(self, rows: RoutedRows, out: torch.Tensor) -> None:
        out.copy_(self.forward(rows.x))


def run_ffn(
    peer: StepMeshAFDConnector, device: torch.device, stages: int, steps: int
) -> None:
    models = {i: TimedExpert(i, peer.role_rank, peer.width, device) for i in LAYERS}
    for _ in range(steps):
        control = peer.control_plane.recv_dp_metadata_list()
        if sorted(control.dp_metadata_list) != list(range(stages)):
            raise AssertionError("benchmark stage count changed")
        run_immediate_replies(peer, LAYERS, models.__getitem__, range(stages))
        peer.synchronize_lanes()


def run_attention(
    peer: StepMeshAFDConnector,
    device: torch.device,
    args: Namespace,
) -> list[float]:
    """Measure a two-layer step including control and microbatch handoffs."""
    stages = args.stages
    tokens = args.tokens_per_rank
    size = tokens // stages
    batches = prepare_batches(peer.role_rank, peer.width, tokens, stages, device)
    meta = {s: AFDDPMetadata(torch.tensor([size, size])) for s in range(stages)}
    payload = AFDControlPayload(meta, False, False)
    if stages > 1:
        from vllm.forward_context import override_forward_context

        from afd_plugin.v1.worker.dbo import maybe_apply_dbo_yield
        from tests.gpu.stepmesh_ubatching import prepare_ring

        comm = torch.cuda.Stream(device=device)

    def execute_stage(stage: int) -> None:
        for layer in LAYERS:
            batch = batches[layer, stage]
            peer.send_attn_output(
                batch.x, batch.context, topk_ids=batch.ids, topk_weights=batch.weights
            )
            if stages > 1:
                maybe_apply_dbo_yield(batch.x, role="attention")
            peer.recv_ffn_output(batch.output, stage)

    def execute_thread(stage: int) -> None:
        with torch.cuda.device(device), contexts[stage]:
            execute_stage(stage)

    times = []
    with ThreadPoolExecutor(max_workers=stages) as pool:
        for step in range(args.warmup + args.iterations):
            measured = step >= args.warmup
            if stages > 1:
                _, ready, contexts = prepare_ring(peer, [size] * stages, device, comm)
            verify = step in (args.warmup - 1, args.warmup + args.iterations - 1)
            if verify:
                for batch in batches.values():
                    batch.output.fill_(float("nan"))
            torch.cuda.synchronize(device)
            dist.barrier()
            label = f"AFD/{'measure' if measured else 'warmup'}/step{step}"
            with torch.cuda.nvtx.range(label) if args.nvtx else nullcontext():
                start = time.perf_counter_ns()
                peer.control_plane.send_dp_metadata_list(payload)
                if stages == 1:
                    execute_stage(0)
                else:
                    with override_forward_context(None):
                        jobs = [pool.submit(execute_thread, i) for i in range(stages)]
                        ready.wait()
                        contexts[0].cpu_wait_event.set()
                        for job in jobs:
                            job.result()
                peer.synchronize_lanes()
                torch.cuda.synchronize(device)
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            if measured:
                times.append(elapsed_ms)
            if verify:
                for batch in batches.values():
                    torch.testing.assert_close(
                        batch.output, batch.expected, atol=0, rtol=0
                    )
    return times


def benchmark(
    peer: StepMeshAFDConnector, device: torch.device, args: Namespace
) -> None:
    peer.enable_nvtx = args.nvtx
    if peer.is_ffn:
        run_ffn(peer, device, args.stages, args.warmup + args.iterations)
        return
    local = run_attention(peer, device, args)
    samples = [[] for _ in range(peer.attn_size)]
    dist.all_gather_object(samples, local)
    if peer.role_rank == 0:
        report = {
            "workload": "2A4F-routed-moe",
            "gpu": torch.cuda.get_device_name(device),
            "stages": args.stages,
            "layers": list(LAYERS),
            "tokens_per_rank": args.tokens_per_rank,
            "width": peer.width,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "nvtx": args.nvtx,
            "rank_ms": samples,
            **summarize(samples, args.tokens_per_rank),
        }
        print(json.dumps(report, allow_nan=False), flush=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Size BF16 StepMesh slots before starting any distributed workers."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from .layout import Layout

HEADER = 64
BF16_BYTES = 2
FRAME_LIMIT = 1 << 31


def header_bytes(per_ffn: int) -> int:
    # Grouped frames append one int64 count per expert, aligned to 64 bytes.
    if per_ffn == 1:
        return HEADER
    return HEADER + (per_ffn * 8 + HEADER - 1) // HEADER * HEADER


def slot_bytes(rows: int, width: int, per_ffn: int = 1) -> int:
    size = header_bytes(per_ffn) + rows * width * BF16_BYTES
    if rows < 1 or width < 1 or size >= FRAME_LIMIT:
        raise ValueError("StepMesh frame must be nonempty and below 2 GiB")
    return size


@dataclass(frozen=True)
class BufferPlan:
    rows_per_expert: int
    rows_per_ffn: int
    frame_bytes: int
    attention_rank_bytes: int
    ffn_rank_bytes: int
    max_tokens_per_rank: int


def plan_buffers(
    layout: Layout,
    width: int,
    tokens_per_rank: int,
    lanes: int,
    *,
    top_k: int | None = None,
    attention_budget_bytes: int | None = None,
) -> BufferPlan:
    """Budget both directions and allow every source to hit the same expert."""
    if min(width, tokens_per_rank, lanes) < 1:
        raise ValueError("width, tokens per rank and lanes must be positive")
    if top_k is None:
        if layout.per_ffn > 1:
            raise ValueError("multi-expert StepMesh requires top_k")
        top_k = 1
    if not 1 <= top_k <= layout.experts:
        raise ValueError("invalid StepMesh top_k")
    # Each source token may hit up to K distinct experts on the same F.
    copies = min(top_k, layout.per_ffn)
    frames_per_a = 2 * lanes * layout.peers
    limit = FRAME_LIMIT - 1
    if attention_budget_bytes is not None:
        if attention_budget_bytes < 1:
            raise ValueError("Attention buffer budget must be positive")
        limit = min(limit, attention_budget_bytes // frames_per_a)
    header = header_bytes(layout.per_ffn)
    maximum = max(
        0, (limit - header) // (layout.attention * copies * width * BF16_BYTES)
    )
    rows = tokens_per_rank * layout.attention
    if tokens_per_rank > maximum:
        raise ValueError(
            f"StepMesh capacity_tokens_per_rank={tokens_per_rank} exceeds "
            f"maximum {maximum} for the 2 GiB frame limit and any supplied "
            "Attention buffer budget"
        )
    frame = slot_bytes(rows * copies, width, layout.per_ffn)
    return BufferPlan(
        rows, rows * copies, frame, frames_per_a * frame, 2 * lanes * frame, maximum
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attention", "experts", "width", "tokens-per-rank", "lanes"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--ffn-ranks", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument(
        "--budget-mib", type=int, help="MiB available for StepMesh slots on each A"
    )
    args = parser.parse_args()
    budget = None if args.budget_mib is None else args.budget_mib * 2**20
    try:
        plan = plan_buffers(
            Layout(args.attention, args.experts, args.ffn_ranks),
            args.width,
            args.tokens_per_rank,
            args.lanes,
            top_k=args.top_k,
            attention_budget_bytes=budget,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(asdict(plan), indent=2))


if __name__ == "__main__":
    main()

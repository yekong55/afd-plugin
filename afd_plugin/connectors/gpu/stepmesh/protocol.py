# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One stable RDMA slot per physical FFN peer and lane, including empty peers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .capacity import BF16_BYTES, HEADER, header_bytes, slot_bytes

MAGIC = 0x41464453
VERSION = 1
GROUPED_VERSION = 2
KEY_BASE = 1024
WARMUP = -1


@dataclass(frozen=True)
class Tag:
    sequence: int
    layer: int
    lane: int
    expert: int
    rows: int
    width: int
    counts: tuple[int, ...] = ()

    @property
    def sizes(self) -> tuple[int, ...]:
        return self.counts or (self.rows,)

    def fields(self) -> list[int]:
        return [
            MAGIC,
            GROUPED_VERSION if self.counts else VERSION,
            self.sequence,
            self.layer,
            self.lane,
            self.expert,
            self.rows,
            self.width,
            *self.counts,
        ]


class Slot:
    """Own both stable addresses until the matching response has been consumed."""

    def __init__(
        self,
        capacity: int,
        width: int,
        device: torch.device,
        lane: int,
        expert: int,
        num_experts: int,
        per_ffn: int = 1,
        per_expert_limit: int | None = None,
    ):
        size = slot_bytes(capacity, width, per_ffn)
        self.per_ffn = per_ffn
        self.per_expert_limit = (
            capacity if per_expert_limit is None else per_expert_limit
        )
        self.header = header_bytes(per_ffn)
        self.fields_bytes = HEADER + (8 * per_ffn if per_ffn > 1 else 0)
        self.capacity = capacity
        self.width = width
        self.expert = expert
        self.lane = lane
        self.push_key = KEY_BASE + 2 * (lane * num_experts + expert)
        self.pull_key = self.push_key + 1
        self.tx = torch.zeros(size, dtype=torch.uint8, device=device)
        self.rx = torch.empty_like(self.tx)

    def tag(
        self, sequence: int, layer: int, rows: int, counts: tuple[int, ...] = ()
    ) -> Tag:
        if not 0 <= rows <= self.capacity:
            raise ValueError(
                f"expert {self.expert} rows {rows} exceed capacity {self.capacity}"
            )
        if self.per_ffn > 1:
            if (
                len(counts) != self.per_ffn
                or sum(counts) != rows
                or any(n < 0 or n > self.per_expert_limit for n in counts)
            ):
                raise ValueError("invalid StepMesh expert counts")
        elif counts:
            raise ValueError("unexpected counts in single-expert frame")
        return Tag(sequence, layer, self.lane, self.expert, rows, self.width, counts)

    def size(self, rows: int) -> int:
        return self.header + rows * self.width * BF16_BYTES

    def pack(
        self, tag: Tag, x: torch.Tensor | list[torch.Tensor] | None
    ) -> torch.Tensor:
        if tag != self.tag(tag.sequence, tag.layer, tag.rows, tag.counts):
            raise ValueError("wrong StepMesh slot")
        frame = self.tx[: self.size(tag.rows)]
        frame[: self.fields_bytes].view(torch.int64).copy_(
            torch.tensor(tag.fields(), dtype=torch.int64, device="cpu")
        )
        data = frame[self.header :].view(torch.bfloat16).view(tag.rows, self.width)
        if x is None:
            if tag.sequence != WARMUP:
                raise ValueError("missing expert payload")
            data.zero_()
        elif isinstance(x, list):
            for dst, src in zip(data.split(tag.sizes), x, strict=True):
                if (
                    src.shape != dst.shape
                    or src.dtype != dst.dtype
                    or src.device != dst.device
                ):
                    raise ValueError("invalid grouped expert payload")
                dst.copy_(src)
        else:
            if (
                x.shape != data.shape
                or x.dtype != data.dtype
                or x.device != data.device
            ):
                raise ValueError("invalid expert payload shape, dtype or device")
            data.copy_(x)
        return frame

    def unpack(
        self, frame: torch.Tensor, sequence: int, layer: int, rows: int | None = None
    ) -> tuple[Tag, torch.Tensor]:
        if (
            frame.dtype != torch.uint8
            or frame.ndim != 1
            or frame.numel() < self.header
            or frame.data_ptr() != self.rx.data_ptr()
        ):
            raise ValueError("unexpected StepMesh receive buffer")
        fields = frame[: self.fields_bytes].view(torch.int64).tolist()
        tag = self.tag(
            sequence, layer, fields[6] if rows is None else rows, tuple(fields[8:])
        )
        if fields != tag.fields() or frame.numel() != self.size(tag.rows):
            raise ValueError(f"StepMesh frame mismatch: expected {tag}, got {fields}")
        return tag, frame[self.header :].view(torch.bfloat16).view(tag.rows, self.width)

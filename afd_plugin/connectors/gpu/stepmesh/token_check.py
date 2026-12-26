# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in row-level checks for deterministic BF16 StepMesh debug workloads.

The workload stamps synthetic inputs only. No token identifiers are appended
to production frames. The debug store conveys just the sender's row order.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.distributed import Store

    from .layout import Layout

STAMP_WIDTH = 8
STAMP_SCALE = 512
STEP_BYTES = 4
ORDER_TIMEOUT = timedelta(seconds=10)


@dataclass(frozen=True)
class Source:
    x: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


def stamp(x: torch.Tensor, step: int, layer: int, stage: int, rank: int) -> None:
    """Store eight exact BF16 byte values in the synthetic activation prefix."""
    prefix = list(step.to_bytes(STEP_BYTES, "big")) + [layer, stage, rank]
    if (
        x.size(1) < STAMP_WIDTH
        or x.size(0) > 256
        or not all(0 <= i <= 255 for i in prefix)
    ):
        raise ValueError("token debug stamp requires width >= 8 and byte-sized fields")
    tags = torch.tensor(
        [prefix + [i] for i in range(x.size(0))], dtype=torch.float32, device=x.device
    ).reshape(-1, STAMP_WIDTH)
    x[:, :STAMP_WIDTH] = (tags + 1) / STAMP_SCALE


def read_stamps(x: torch.Tensor) -> list[tuple[int, ...]]:
    tags = x[:, :STAMP_WIDTH].float().cpu() * STAMP_SCALE - 1
    return [tuple(row) for row in tags.long().tolist()]


class TokenCheck:
    """Independent CPU manifest for one (step, layer, stage) on one worker."""

    def __init__(
        self,
        *,
        step: int,
        layer: int,
        stage: int,
        layout: Layout,
        rank: int,
        ffn: bool,
        sources: list[Source],
        store: Store,
        reference: Callable[[int, torch.Tensor], torch.Tensor],
    ):
        self.step, self.layer, self.stage = step, layer, stage
        self.layout, self.rank, self.ffn = layout, rank, ffn
        self.store, self.reference = store, reference
        self.x = torch.cat([s.x.cpu() for s in sources])
        self.ids = torch.cat([s.ids.cpu() for s in sources]).long()
        self.weights = torch.cat([s.weights.cpu() for s in sources])
        self.tokens = [(r, i) for r, s in enumerate(sources) for i in range(len(s.x))]
        self.lookup = {tag: i for i, tag in enumerate(read_stamps(self.x))}
        if len(self.lookup) != len(self.tokens):
            raise ValueError("duplicate token stamp in reference")
        self.local = [i for i, (r, _) in enumerate(self.tokens) if r == rank]
        self.order: dict[int, list[int]] = {}
        self.dispatched: list[int] = []
        self.checked: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()

    def _key(self, expert: int) -> str:
        return f"debug/order/{self.step}/{self.layer}/{self.stage}/{expert}"

    def _fail(self, point: str, detail: str, expert: int | None = None) -> None:
        role = "F" if self.ffn else "A"
        raise AssertionError(
            f"{point} {role}{self.rank} step={self.step} layer={self.layer} "
            f"stage={self.stage} expert={expert} {detail}"
        )

    def _record(self, point: str, size: int) -> None:
        self.checked[point] += 1
        self.counts[point] += size

    def _compare(
        self,
        point: str,
        actual: torch.Tensor,
        expected: torch.Tensor,
        rows: list[int],
        expert: int | None = None,
        *,
        field: str = "activation",
    ) -> None:
        actual = actual.detach().cpu()
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            self._fail(
                point,
                f"{field} expected={expected.shape}/{expected.dtype} "
                f"actual={actual.shape}/{actual.dtype}",
                expert,
            )
        if torch.equal(actual, expected):
            return
        row, col = (actual != expected).nonzero()[0].tolist()
        source, token = self.tokens[rows[row]]
        detail = (
            f"source=A{source} token={token} row={row} {field}[{col}] "
            f"expected={expected[row, col].item()} actual={actual[row, col].item()}"
        )
        if field == "activation":
            tag = read_stamps(actual[row : row + 1])[0]
            detail += f" actual_stamp={tag}"
            if tag in self.lookup:
                r, i = self.tokens[self.lookup[tag]]
                detail += f" actual_source=A{r} actual_token={i}"
        self._fail(point, detail, expert)

    def source(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> None:
        point = "CP1.input"
        self._compare(point, x, self.x[self.local], self.local)
        self._compare(point, ids.long(), self.ids[self.local], self.local, field="ids")
        self._compare(
            point,
            weights.float(),
            self.weights[self.local],
            self.local,
            field="weights",
        )
        self._record(point, len(self.local))

    def after_dispatch(
        self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
    ) -> None:
        point = "CP2.dispatch"
        owners = self.ids // self.layout.fanout
        expected = (owners == self.rank).any(dim=1).nonzero().flatten().tolist()
        # DeepEP can reorder source rows, but must deliver one copy per owner.
        rows = []
        for position, tag in enumerate(read_stamps(x)):
            if tag not in self.lookup:
                self._fail(point, f"row={position} unexpected stamp={tag}")
            rows.append(self.lookup[tag])
        if sorted(rows) != expected:
            self._fail(
                point,
                f"expected={[self.tokens[i] for i in expected]} "
                f"actual={[self.tokens[i] for i in rows]}",
            )
        self._compare(point, x, self.x[rows], rows)
        active = owners[rows] == self.rank
        local = torch.where(active, self.ids[rows] % self.layout.fanout, -1)
        self._compare(point, ids.long(), local, rows, field="local_ids")
        # Inactive DeepEP weights have no defined value.
        self._compare(
            point,
            weights.cpu().masked_fill(~active, 0),
            self.weights[rows].masked_fill(~active, 0),
            rows,
            field="weights",
        )
        self.dispatched = rows
        self._record(point, len(rows))

    def split(self, parts: list[torch.Tensor]) -> None:
        point = "CP3.split"
        for slot, part in enumerate(parts):
            expert = self.layout.expert(self.rank, slot)
            rows = [i for i in self.dispatched if expert in self.ids[i].tolist()]
            self._compare(point, part, self.x[rows], rows, expert)
            self.order[expert] = rows
            self.store.set(self._key(expert), json.dumps(rows))
            self._record(point, len(rows))

    def receive(self, x: torch.Tensor, sizes: tuple[int, ...] | None = None) -> None:
        parts = x.split(sizes if sizes is not None else (len(x),))
        for expert, part in zip(self.layout.expert_ids(self.rank), parts, strict=True):
            self._receive_expert(expert, part)

    def _receive_expert(self, expert: int, x: torch.Tensor) -> None:
        point = "CP4.receive"
        key = self._key(expert)
        # The debug store and the data plane can progress at different rates.
        try:
            self.store.wait([key], ORDER_TIMEOUT)
        except RuntimeError:
            self._fail(point, "missing debug order", expert)
        rows = json.loads(self.store.get(key))
        self.store.delete_key(key)
        expected = (self.ids == expert).any(dim=1).nonzero().flatten().tolist()
        if sorted(rows) != expected:
            self._fail(point, f"expected rows={expected} sender rows={rows}", expert)
        self._compare(point, x, self.x[rows], rows, expert)
        self.order[expert] = rows
        self._record(point, len(rows))

    def _result(self, point: str, expert: int, y: torch.Tensor) -> None:
        rows = self.order[expert]
        x = self.x[rows]
        expected = self.reference(expert, x).cpu() if rows else x
        self._compare(point, y, expected, rows, expert, field="output")
        self._record(point, len(rows))

    def computed(self, y: torch.Tensor) -> None:
        ids = self.layout.expert_ids(self.rank)
        sizes = [len(self.order[e]) for e in ids]
        for expert, part in zip(ids, y.split(sizes), strict=True):
            self._result("CP5.expert", expert, part)

    def returned(self, results: list[torch.Tensor]) -> None:
        for slot, y in enumerate(results):
            self._result("CP6.return", self.layout.expert(self.rank, slot), y)

    def combined(self, y: torch.Tensor) -> None:
        # Reconstruct in source order without the DeepEP handle, returned
        # buffers or expert split. Each owner rounds once before reduction.
        expected = torch.zeros_like(self.x)
        for owner in range(self.layout.attention):
            subtotal = torch.zeros_like(self.x, dtype=torch.float32)
            for slot in range(self.layout.fanout):
                expert = self.layout.expert(owner, slot)
                row, col = torch.where(self.ids == expert)
                if row.numel():
                    values = self.reference(expert, self.x[row]).cpu().float()
                    subtotal[row] += values * self.weights[row, col, None]
            expected += subtotal.bfloat16()
        self._compare(
            "CP7.combine", y, expected[self.local], self.local, field="output"
        )
        self._record("CP7.combine", len(self.local))

    def finish(self) -> Counter[str]:
        expected = (
            {"CP4.receive": self.layout.per_ffn, "CP5.expert": self.layout.per_ffn}
            if self.ffn
            else {
                "CP1.input": 1,
                "CP2.dispatch": 1,
                "CP3.split": self.layout.fanout,
                "CP6.return": self.layout.fanout,
                "CP7.combine": 1,
            }
        )
        if dict(self.checked) != expected:
            self._fail("coverage", f"expected={expected} observed={dict(self.checked)}")
        return self.counts

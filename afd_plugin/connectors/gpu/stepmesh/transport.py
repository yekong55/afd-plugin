# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One StepMesh group per Attention rank and one server per physical FFN."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

import torch

from .layout import Layout
from .protocol import WARMUP, Slot, Tag


@dataclass(frozen=True)
class Request:
    tag: Tag
    handler: int
    weights: torch.Tensor | None = None


class Lane:
    def __init__(
        self,
        mesh: ModuleType,
        layout: Layout,
        rank: int,
        is_ffn: bool,
        stage: int,
        capacity: int,
        width: int,
        device: torch.device,
        timeout_ms: int,
        per_expert_limit: int,
        weighted: bool = False,
    ):
        self.mesh = mesh
        self.timeout_ms = timeout_ms
        self.sequence = WARMUP
        self.is_ffn = is_ffn
        self.pending: list[Request] = []
        # The first global expert identifies the contiguous group on this peer.
        self.per_ffn = layout.per_ffn
        servers = (
            [rank] if is_ffn else range(rank * layout.peers, (rank + 1) * layout.peers)
        )
        self.slots = [
            Slot(
                capacity,
                width,
                device,
                stage,
                layout.expert_ids(server).start,
                layout.experts,
                self.per_ffn,
                per_expert_limit,
                weighted,
            )
            for server in servers
        ]
        if is_ffn:
            slot = self.slots[0]
            mesh.register_recv_buffer(slot.rx, [0], [slot.push_key])

    def warmup(self) -> None:
        # StepMesh caches the first RDMA length per peer/key.
        if self.is_ffn:
            req, x = self.receive(WARMUP)
            self.respond(req, x)
        else:
            self.submit(WARMUP, [])
            self.collect()

    def submit(
        self,
        layer: int,
        parts: list[torch.Tensor],
        weights: list[torch.Tensor] | None = None,
    ) -> None:
        if self.is_ffn or self.pending:
            raise RuntimeError("cannot submit to a busy or FFN lane")
        warmup = self.sequence == WARMUP
        if not warmup and len(parts) != len(self.slots) * self.per_ffn:
            raise ValueError("missing StepMesh expert parts")
        frames = []
        for peer, slot in enumerate(self.slots):
            start = peer * self.per_ffn
            group = parts[start : start + self.per_ffn]
            if warmup:
                n = slot.capacity // slot.per_expert_limit
                sizes = (slot.per_expert_limit,) * n + (0,) * (self.per_ffn - n)
            else:
                sizes = tuple(x.size(0) for x in group)
            tag = slot.tag(
                self.sequence, layer, sum(sizes), sizes if self.per_ffn > 1 else ()
            )
            payload = None if warmup else (group if tag.counts else group[0])
            coeff = None if weights is None else weights[start : start + self.per_ffn]
            frames.append(
                (
                    tag,
                    slot.pack_request(tag, payload, coeff),
                    slot.rx[: slot.size(tag.rows)],
                )
            )
        for peer, (tag, tx, rx) in enumerate(frames):
            slot = self.slots[peer]
            handler = self.mesh.push_pull(
                [tx],
                [slot.push_key],
                [rx],
                [slot.pull_key],
                need_event=True,
                server_rank=peer,
            )
            self.pending.append(Request(tag, handler))

    def collect(self) -> list[torch.Tensor]:
        if self.is_ffn or not self.pending:
            raise RuntimeError("no outstanding Attention request")
        outputs = []
        for req, slot in zip(self.pending, self.slots, strict=True):
            self.mesh.wait(req.handler, self.timeout_ms)
            tag = req.tag
            reply, y = slot.unpack(
                slot.rx[: slot.size(tag.rows)], tag.sequence, tag.layer, tag.rows
            )
            if reply != tag:
                raise ValueError("StepMesh reply changed expert counts")
            if tag.counts:
                outputs.extend(y.split(tag.counts))
            else:
                outputs.append(y)
        self.pending.clear()
        self.sequence += 1
        return outputs

    def receive(self, layer: int) -> tuple[Request, torch.Tensor]:
        if not self.is_ffn or self.pending:
            raise RuntimeError("cannot receive on a busy or Attention lane")
        slot = self.slots[0]
        [(handler, [frame], [key])] = self.mesh.get_batch()
        if key != slot.push_key:
            raise ValueError(f"unexpected StepMesh push key {key}")
        tag, x, weights = slot.unpack_request(frame, self.sequence, layer)
        req = Request(tag, handler, weights)
        self.pending.append(req)
        return req, x

    def respond(self, req: Request, y: torch.Tensor) -> None:
        if not self.is_ffn or not self.pending or self.pending[0] is not req:
            raise RuntimeError("stale or mismatched StepMesh response")
        frame = self.slots[0].pack(req.tag, y)
        self.mesh.respond([frame], req.handler, need_event=True)
        self.pending.clear()
        self.sequence += 1

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""DeepEP 1.2.1 normal dispatch on the Attention-only process group."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from deep_ep import Buffer

    from .layout import Layout
    from .token_check import TokenCheck


def create_buffer(
    layout: Layout,
    rank: int,
    width: int,
    *,
    group: torch.distributed.ProcessGroup | None = None,
) -> tuple[Buffer, torch.dtype]:
    import deep_ep

    if group is None:
        from vllm.distributed.parallel_state import get_dp_group

        group = get_dp_group().cpu_group
    if (group.size(), group.rank()) != (layout.attention, rank):
        raise ValueError("DeepEP group must contain only the A ranks in DP order")
    configs = [
        deep_ep.Buffer.get_dispatch_config(group.size()),
        deep_ep.Buffer.get_combine_config(group.size()),
    ]
    args = (width * torch.bfloat16.itemsize, group.size())
    nvl = max(c.get_nvl_buffer_size_hint(*args) for c in configs)
    rdma = max(c.get_rdma_buffer_size_hint(*args) for c in configs)
    return deep_ep.Buffer(
        group, num_nvl_bytes=nvl, num_rdma_bytes=rdma, explicitly_destroy=True
    ), deep_ep.topk_idx_t


@dataclass
class Dispatch:
    handle: tuple
    received: torch.Tensor
    routes: list[tuple[torch.Tensor, torch.Tensor]]
    aggregation: str = "attention"
    owner: int = 0

    def parts(self) -> list[torch.Tensor]:
        return [self.received.index_select(0, rows) for rows, _ in self.routes]

    def combine(self, ep: Buffer, results: list[torch.Tensor]) -> torch.Tensor:
        # Several experts at this A can contribute to one dispatched token.
        summed = torch.zeros_like(self.received, dtype=torch.float32)
        for (indices, weights), y in zip(self.routes, results, strict=True):
            if y.shape != (indices.numel(), self.received.shape[1]):
                raise ValueError("wrong expert result shape")
            contribution = y.float()
            if self.aggregation == "attention":
                contribution = contribution * weights[:, None]
            summed.index_add_(0, indices, contribution)
        if self.aggregation == "ffn_precise":
            return self._precise(ep, summed)
        output, _, _ = ep.combine(
            summed.bfloat16(), handle=self.handle, async_finish=False
        )
        return output

    def _precise(self, ep: Buffer, summed: torch.Tensor) -> torch.Tensor:
        """EP2 reference path: avoid BF16 reduction between owners.

        Reuse the inverse routing handle. Each collective contains only one
        nonzero owner, so reduction transports each BF16 plane unchanged.
        All ranks participate even for an empty destination.
        """
        high = summed.bfloat16()
        low = (summed - high.float()).bfloat16()
        zeros = torch.zeros_like(high)
        recovered = []
        for owner in range(2):
            planes = []
            for plane in (high, low):
                result, _, _ = ep.combine(
                    plane if owner == self.owner else zeros,
                    handle=self.handle,
                    async_finish=False,
                )
                planes.append(result.float())
            recovered.append(planes[0] + planes[1])
        return (recovered[0] + recovered[1]).bfloat16()


def dispatch(
    ep: Buffer,
    layout: Layout,
    index_dtype: torch.dtype,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    check: TokenCheck | None = None,
) -> Dispatch:
    if (
        ids.ndim != 2
        or ids.shape[0] != x.shape[0]
        or weights.shape != ids.shape
        or ids.dtype not in (torch.int32, torch.int64)
        or ids.device != x.device
        or weights.device != x.device
    ):
        raise ValueError("bad top-k tensors")
    if ((ids < -1) | (ids >= layout.experts)).any().item():
        raise ValueError("global top-k expert id out of range")
    ids = ids.to(index_dtype).contiguous()
    per_rank, per_rdma, per_expert, mask, _ = ep.get_dispatch_layout(
        ids, layout.experts
    )
    received, local_ids, local_weights, counts, handle, _ = ep.dispatch(
        x.contiguous(),
        num_tokens_per_rank=per_rank,
        num_tokens_per_rdma_rank=per_rdma,
        is_token_in_rank=mask,
        num_tokens_per_expert=per_expert,
        topk_idx=ids,
        topk_weights=weights.float().contiguous(),
        expert_alignment=1,
        async_finish=False,
    )
    if check is not None:
        check.after_dispatch(received, local_ids, local_weights)
    if (
        len(counts) != layout.fanout
        or local_ids.shape != local_weights.shape
        or local_ids.shape != (received.shape[0], ids.shape[1])
        or ((local_ids < -1) | (local_ids >= layout.fanout)).any().item()
    ):
        raise ValueError("unexpected DeepEP local route layout")
    routes = []
    for slot, count in enumerate(counts):
        row, column = torch.where(local_ids == slot)
        if row.numel() != count:
            raise ValueError(f"DeepEP count mismatch for slot {slot}")
        routes.append((row, local_weights[row, column]))
    return Dispatch(handle, received, routes)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Small DBO helpers used by AFD runtime/model wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.ubatching import dbo_enabled, dbo_yield

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

_AFD_DBO_YIELD_OP_REGISTERED = False


def reserve_shared_expert_slots(shared: SharedExperts | None, stages: int) -> None:
    """Grow this layer's output and auxiliary event slots before the first yield.

    vLLM allocates two entries even when UBatchRunner creates more contexts.
    Older releases synchronize the auxiliary stream without per-stage events.
    """
    if shared is None:
        return
    shared._output.extend([None] * (stages - len(shared._output)))
    for name in ("_input_ready_event", "_output_ready_event"):
        events = getattr(shared, name, None)
        if events is not None:
            events.extend(torch.cuda.Event() for _ in range(stages - len(events)))


def maybe_apply_dbo_yield(
    tensor: torch.Tensor,
    *,
    role: str,
) -> torch.Tensor:
    """Yield to the peer ubatch thread when vLLM DBO is active."""
    try:
        register_dbo_yield_custom_op()
    except ImportError:
        return tensor

    torch.ops.vllm.manual_dbo_yield(tensor)
    return tensor


def register_dbo_yield_custom_op() -> None:
    global _AFD_DBO_YIELD_OP_REGISTERED

    if _AFD_DBO_YIELD_OP_REGISTERED:
        return

    def afd_manual_dbo_yield_op(x: torch.Tensor) -> None:
        _yield_if_dbo_enabled()

    def afd_manual_dbo_yield_fake(x: torch.Tensor) -> None:
        return None

    try:
        direct_register_custom_op(
            op_name="manual_dbo_yield",
            op_func=afd_manual_dbo_yield_op,
            fake_impl=afd_manual_dbo_yield_fake,
            mutates_args=["x"],
        )
    except RuntimeError as exc:
        if "already" not in str(exc).lower():
            raise
    _AFD_DBO_YIELD_OP_REGISTERED = True


def _yield_if_dbo_enabled() -> None:
    if dbo_enabled():
        dbo_yield()


__all__ = [
    "maybe_apply_dbo_yield",
    "register_dbo_yield_custom_op",
    "reserve_shared_expert_slots",
]

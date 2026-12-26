# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Layer-major FFN scheduling for independently posted expert replies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from afd_plugin.connectors.base import AFDRoutedExpertsConnector
    from afd_plugin.connectors.metadata import LayerExperts


def run_immediate_replies(
    connector: AFDRoutedExpertsConnector,
    layer_indices: Sequence[int],
    layer: Callable[[int], LayerExperts],
    stage_ids: Sequence[int],
) -> torch.Tensor | None:
    """Return each result before receiving the next stage.

    StepMesh can reply while Attention runs another microbatch. A captured
    combine using the SM handoff also needs dispatch/experts/combine in
    this order. Host-blocking collective combines use the deferred order.
    """
    result = None
    for index in layer_indices:
        experts = layer(index)
        for stage in stage_ids:
            payload = connector.recv_attn_output(ubatch_idx=stage)
            result = connector.run_experts(payload, experts)
            connector.send_ffn_output(result, payload.context)
    return result

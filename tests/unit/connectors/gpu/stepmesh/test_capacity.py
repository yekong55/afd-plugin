# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Slot allocation and preflight limits without CUDA or distributed workers."""

import pytest

from afd_plugin.connectors.gpu.stepmesh.capacity import plan_buffers, slot_bytes
from afd_plugin.connectors.gpu.stepmesh.layout import Layout


@pytest.mark.parametrize("lanes", [1, 2, 3, 4])
def test_ep16_hot_expert_capacity(lanes):
    plan = plan_buffers(Layout(16, 256), 6144, 8192, lanes)
    assert plan.rows_per_expert == 131072
    assert plan.frame_bytes == 1536 * 2**20 + 64
    assert plan.ffn_rank_bytes == 2 * lanes * plan.frame_bytes
    assert plan.attention_rank_bytes == 16 * plan.ffn_rank_bytes
    assert plan.max_tokens_per_rank == 10922


@pytest.mark.parametrize("top_k,copies", [(1, 1), (8, 8), (128, 64)])
def test_grouped_slots_bound_hot_ffn_including_counts(top_k, copies):
    layout = Layout(2, 256, 4)
    plan = plan_buffers(layout, 6144, 128, 3, top_k=top_k)
    assert plan.rows_per_expert == 256
    assert plan.rows_per_ffn == 256 * copies
    assert plan.frame_bytes == 576 + 256 * copies * 6144 * 2
    assert plan.ffn_rank_bytes == 6 * plan.frame_bytes
    assert plan.attention_rank_bytes == 12 * plan.frame_bytes
    with pytest.raises(ValueError, match="maximum"):
        plan_buffers(
            layout,
            6144,
            128,
            3,
            top_k=top_k,
            attention_budget_bytes=plan.attention_rank_bytes - 1,
        )


def test_budget_includes_all_headers_and_never_truncates():
    layout = Layout(16, 256)
    budget = 24 * 2**30
    plan = plan_buffers(layout, 6144, 1023, 4, attention_budget_bytes=budget)
    assert plan.max_tokens_per_rank == 1023
    assert plan.attention_rank_bytes < budget
    with pytest.raises(ValueError, match="maximum 1023"):
        plan_buffers(layout, 6144, 1024, 4, attention_budget_bytes=budget)
    exact = plan_buffers(layout, 6144, 1024, 4, attention_budget_bytes=budget + 8192)
    assert exact.attention_rank_bytes == budget + 8192


def test_exclude_exactly_two_gib_even_with_unlimited_budget():
    width = (2**31 - 64) // 4
    assert slot_bytes(2, width - 1) == 2**31 - 4
    with pytest.raises(ValueError, match="2 GiB"):
        slot_bytes(2, width)
    with pytest.raises(ValueError, match="maximum 0"):
        plan_buffers(Layout(2, 4), width, 1, 1, attention_budget_bytes=2**40)


@pytest.mark.parametrize(
    "width,tokens,lanes,budget",
    [(0, 10, 2, None), (1, 0, 1, None), (1, 1, -1, None), (1, 1, 1, 0)],
)
def test_invalid_inputs(width, tokens, lanes, budget):
    with pytest.raises(ValueError, match="positive"):
        plan_buffers(Layout(2, 4), width, tokens, lanes, attention_budget_bytes=budget)

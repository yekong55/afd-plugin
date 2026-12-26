# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Top-8 routing at the target EP16 placement, using in-memory collectives."""

import pytest

from afd_plugin.connectors.gpu.stepmesh.layout import Layout

torch = pytest.importorskip("torch")

from afd_plugin.connectors.gpu.stepmesh.deepep_comm import dispatch  # noqa: E402
from tests.unit.fakes.stepmesh import Buffer, EPGroup, parallel  # noqa: E402

ATTENTION = 16
EXPERTS = 256
TOP_K = 8


def _routes(rank):
    first = rank * (EXPERTS // ATTENTION)
    k = torch.arange(TOP_K)
    # Cover every expert, then eight owners, two owners, and a shared hot spot.
    return torch.stack(
        [
            first + k,
            first + TOP_K + k,
            (first + 17 * k) % EXPERTS,
            (first + torch.tensor([0, 16, 1, 17, 2, 18, 3, 19])) % EXPERTS,
            EXPERTS - 1 - k,
        ]
    )


def test_ep16_top8_restores_each_source_token_and_expert_weight():
    """EP2 cannot expose a hard-coded fanout or a missing high expert ID."""
    layout = Layout(ATTENTION, EXPERTS)
    group = EPGroup(size=ATTENTION)
    weights = torch.tensor([1, 2, 3, 4, 5, 6, 7, 4], dtype=torch.float32) / 32

    def execute(rank):
        ids = _routes(rank)
        ep = Buffer(group, rank)
        values = torch.arange(1, len(ids) + 1) + rank * len(ids)
        x = values[:, None].expand(-1, EXPERTS).contiguous().bfloat16()
        scores = weights.expand(len(ids), -1)
        route = dispatch(ep, layout, torch.int64, x, ids, scores)
        replies = []
        for slot, part in enumerate(route.parts()):
            # Each expert writes a distinct channel so two routing mistakes
            # cannot cancel in a scalar sum. Preserve the source row identity.
            y = torch.zeros_like(part)
            y[:, layout.expert(rank, slot)] = part[:, 0]
            replies.append(y)
        out = route.combine(ep, replies)
        expected = torch.zeros_like(x)
        expected.scatter_(1, ids, (scores * values[:, None]).bfloat16())
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        return len(route.received), [len(y) for y in replies]

    results = parallel(execute, range(ATTENTION))
    assert sum(n for n, _ in results) == ATTENTION * (1 + 1 + 8 + 2 + 1)
    rows = [count for _, counts in results for count in counts]
    assert len(rows) == EXPERTS and min(rows) > 0
    assert sum(rows) == ATTENTION * len(_routes(0)) * TOP_K
    assert rows[-1] >= ATTENTION

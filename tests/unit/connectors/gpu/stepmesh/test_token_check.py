# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Corrupt one boundary at a time, including swaps that preserve row counts."""

import pytest

from afd_plugin.connectors.gpu.stepmesh.layout import Layout

torch = pytest.importorskip("torch")

from afd_plugin.connectors.gpu.stepmesh.token_check import (  # noqa: E402
    Source,
    TokenCheck,
    stamp,
)


@pytest.fixture
def scenario(tmp_path):
    store = torch.distributed.FileStore(str(tmp_path / "order"), 1)
    sources = []
    for rank in range(2):
        x = torch.full((2, 12), rank + 1, dtype=torch.bfloat16)
        stamp(x, 257, 7, 2, rank)
        sources.append(
            Source(
                x,
                torch.tensor([[0, 2], [1, 3]]),
                torch.tensor([[0.25, 0.75], [0.25, 0.75]]),
            )
        )

    def checker(ffn):
        return TokenCheck(
            step=257,
            layer=7,
            stage=2,
            layout=Layout(2, 4),
            rank=0,
            ffn=ffn,
            sources=sources,
            store=store,
            reference=lambda expert, x: x * (expert + 1),
        )

    # DeepEP is allowed to deliver the two sources in reverse order.
    rows = torch.cat([sources[1].x, sources[0].x])
    ids = torch.tensor([[0, -1], [1, -1]] * 2)
    weights = torch.tensor([[0.25, 0.0]] * 4)
    return checker(False), checker(True), sources[0], rows, ids, weights


def test_input_detects_stale_stage(scenario):
    a, _, source, *_ = scenario
    x = source.x.clone()
    stamp(x, 257, 7, 1, 0)
    with pytest.raises(AssertionError, match="CP1.input.*stage=2.*source=A0 token=0"):
        a.source(x, source.ids, source.weights)


@pytest.mark.parametrize("fault", ["duplicate", "route", "weight", "tail"])
def test_dispatch_checks_identity_payload_and_routing(scenario, fault):
    a, _, _, x, ids, weights = scenario
    if fault == "duplicate":
        x[1].copy_(x[0])
    elif fault == "route":
        ids[0, 0] = 1
    elif fault == "weight":
        weights[0, 0] = 0.75
    else:
        x[2, -1] += 1
    with pytest.raises(AssertionError, match="CP2.dispatch.*step=257 layer=7 stage=2"):
        a.after_dispatch(x, ids, weights)


def test_wrong_expert_with_identical_row_count(scenario):
    a, _, _, x, ids, weights = scenario
    a.after_dispatch(x, ids, weights)
    with pytest.raises(AssertionError, match="CP3.split.*expert=0.*actual_token=1"):
        a.split([x[1::2], x[::2]])


@pytest.mark.parametrize("point", [4, 5, 6])
def test_transposed_or_corrupted_rows_fail_at_first_bad_boundary(scenario, point):
    a, f, _, x, ids, weights = scenario
    a.after_dispatch(x, ids, weights)
    first, second = x[::2], x[1::2]
    a.split([first, second])
    if point == 4:
        with pytest.raises(
            AssertionError, match="CP4.receive.*source=A1.*actual_source=A0"
        ):
            f.receive(first.flip(0))
    elif point == 5:
        f.receive(first)
        bad = first.clone()
        bad[0, -1] += 1
        with pytest.raises(AssertionError, match=r"CP5.expert.*output\[11\]"):
            f.computed(bad)
    else:
        f.receive(first)
        f.computed(first)
        with pytest.raises(AssertionError, match="CP6.return.*expert=0.*source=A1"):
            a.returned([first.flip(0), second * 2])


def test_combine_must_restore_original_order(scenario):
    a, _, source, *_ = scenario
    with pytest.raises(AssertionError, match="CP7.combine.*source=A0 token=0"):
        a.combined(source.x.flip(0) * 2.5)


def test_skipped_boundary_cannot_pass(scenario):
    a, _, source, *_ = scenario
    a.source(source.x, source.ids, source.weights)
    with pytest.raises(AssertionError, match="coverage.*CP7.combine"):
        a.finish()

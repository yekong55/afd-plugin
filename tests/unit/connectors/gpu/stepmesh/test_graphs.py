# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from types import SimpleNamespace

import pytest
import torch

from afd_plugin.config import STEPMESH_CONNECTOR
from afd_plugin.connectors.gpu.stepmesh.graphs import (
    ExpertGraph,
    SegmentedGraph,
    active_graph,
    capture_factory,
)
from afd_plugin.connectors.gpu.stepmesh.layout import StepMeshConfig


def fake_rows(x, scale, ids, weights, expert_ends):
    return SimpleNamespace(
        x=x, topk_ids=ids, topk_weights=weights, expert_ends=expert_ends
    )


def test_factory_restored_after_error():
    module = SimpleNamespace(torch=torch)
    native = torch.cuda.CUDAGraph
    config = SimpleNamespace(connector=STEPMESH_CONNECTOR)
    with pytest.raises(ValueError), capture_factory(module, config):
        assert module.torch.cuda.CUDAGraph is SegmentedGraph
        assert torch.cuda.CUDAGraph is native
        raise ValueError
    assert module.torch is torch


def test_replay_reissues_rpc(monkeypatch):
    events = []
    numbers = iter(range(3))

    class Part:
        def capture_begin(self, pool, capture_error_mode, check_input_liveness):
            assert pool == 42 and not check_input_liveness
            self.idx = next(numbers)

        def capture_end(self):
            pass

        def replay(self):
            events.append(self.idx)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", Part)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=7)
    )
    graph = SegmentedGraph()
    graph.capture_begin(pool=42, check_input_liveness=False)
    assert active_graph() is graph
    graph.boundary(lambda: events.append("send"))
    graph.boundary(lambda: events.append("recv"))
    graph.capture_end()
    assert active_graph() is None
    assert not events
    graph.replay()
    graph.replay()
    assert events == [0, "send", 1, "recv", 2] * 2


def test_expert_inputs_are_refreshed():
    def make(n, ends):
        return fake_rows(
            torch.full((n, 3), n),
            None,
            None,
            torch.full((n, 1), float(n)),
            expert_ends=torch.tensor(ends),
        )

    rows = make(4, [1, 1, 4])
    graph = ExpertGraph(rows, 4)
    graph.load(rows)
    pointer = graph.rows.x.data_ptr()
    graph.load(make(2, [0, 2, 2]))
    assert pointer == graph.rows.x.data_ptr()
    assert graph.rows.expert_ends.tolist() == [0, 2, 4]
    assert graph.rows.x[:, 0].tolist() == [2, 2, 0, 0]
    assert graph.rows.topk_weights.flatten().tolist() == [2, 2, 0, 0]


def test_graph_opt_in():
    assert "graph_max_rows" not in StepMeshConfig().to_mapping()
    with pytest.raises(ValueError):
        StepMeshConfig.from_mapping({"graph_max_rows": 0})

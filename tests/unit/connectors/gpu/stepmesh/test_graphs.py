# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
from types import SimpleNamespace

import pytest
import torch

from afd_plugin.config import STEPMESH_CONNECTOR
from afd_plugin.connectors.gpu.stepmesh import graphs
from afd_plugin.connectors.gpu.stepmesh.control import ControlPlane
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

    class NativeCapture:
        def __init__(self, pool, options):
            assert pool == 42 and options == {"check_input_liveness": False}
            self.segments = []
            self.num_eager_breaks = 0

        def _begin_segment(self):
            pass

        def _end_segment(self):
            index = self.num_eager_breaks
            self.segments.append(lambda: events.append(index))

        def add_eager(self, callback):
            self._end_segment()
            callback()
            self.segments.append(callback)
            self.num_eager_breaks += 1
            self._begin_segment()

        def replay(self):
            for segment in self.segments:
                segment()

    monkeypatch.setattr(graphs, "_new_capture", NativeCapture)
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
    assert graph.num_boundaries == 2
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


@pytest.mark.parametrize(
    ("roles", "a_replay", "expected"),
    [
        (None, False, False),
        (None, True, True),
        ("attention", True, False),
        ("ffn", False, True),
        ("both", False, False),
        ("both", True, True),
    ],
)
def test_independent_expert_graph(roles, a_replay, expected):
    raw = {"graph_max_rows": 128}
    if roles:
        raw["graph_roles"] = roles
    config = StepMeshConfig.from_mapping(raw)
    plane = ControlPlane(
        SimpleNamespace(connector_extra_config=config.to_mapping()), 0, 1
    )
    payload = SimpleNamespace(
        is_graph_capturing=False,
        is_graph_replaying=a_replay,
        is_warmup=False,
        dp_metadata_list={0: None},
    )
    plane.update_state_from_dp_metadata(payload)
    assert plane.use_expert_graph is expected
    if roles == "ffn":
        payload.is_warmup = True
        plane.update_state_from_dp_metadata(payload)
        assert not plane.use_expert_graph


def test_invalid_role_pair():
    with pytest.raises(ValueError, match="graph_roles"):
        StepMeshConfig.from_mapping({"graph_roles": "invalid", "graph_max_rows": 128})
    with pytest.raises(ValueError, match="graph_max_rows"):
        StepMeshConfig.from_mapping({"graph_roles": "both"})


def test_graph_opt_in():
    assert "graph_max_rows" not in StepMeshConfig().to_mapping()
    with pytest.raises(ValueError):
        StepMeshConfig.from_mapping({"graph_max_rows": 0})

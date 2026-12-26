# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Factory registration, per-group addressing and invalid launch options."""

import pytest

from afd_plugin.config import AFDConfig
from afd_plugin.connectors.factory import AFDConnectorFactory
from afd_plugin.connectors.gpu.stepmesh.layout import Layout, StepMeshConfig


def test_glm_contiguous_experts_share_two_servers_per_attention():
    layout = Layout(2, 256, 4)
    afd = AFDConfig(
        connector="StepMeshAFDConnector",
        role="ffn",
        compute_gate_on_attention=True,
        num_attention_ranks=2,
        num_ffn_ranks=4,
    )
    assert layout.fanout == 128
    ids = []
    for rank in range(4):
        env = layout.environment(afd, rank, gpu=rank)
        assert int(env["STEPMESH_GPU"]) == rank
        assert int(env["DMLC_INSTANCE_ID"]) == 0
        assert int(env["DMLC_RANK_OFFSET"]) == -rank
        assert env["DMLC_NUM_SERVER"] == "2"
        assert int(env["DMLC_NODE_RANK"]) == rank % 2
        assert int(env["DMLC_PS_ROOT_PORT"]) == afd.port + 1 + rank // 2
        local = layout.expert_ids(rank)
        assert local == range(rank * 64, (rank + 1) * 64)
        ids.extend(local)
    assert ids == list(range(256))
    with pytest.raises(ValueError, match="FFN rank"):
        layout.expert_ids(4)


@pytest.mark.parametrize("servers", [0, 3, 6, 512])
def test_invalid_physical_placement(servers):
    with pytest.raises(ValueError, match="equal FFN"):
        Layout(2, 256, servers)


def test_registered_runner_and_schema():
    name = "StepMeshAFDConnector"
    cls = AFDConnectorFactory.get_connector_class(name)
    assert cls.parse_extra_config({"num_lanes": "2"}).num_lanes == 2
    assert AFDConnectorFactory.get_attention_moe_runner(name) == (
        "afd_plugin.model_executor.ffn.remote",
        "AFDRoutedExpertsMoERunner",
    )
    assert AFDConnectorFactory.get_attention_moe_runner(name, "npu") is None


@pytest.mark.parametrize(("attention", "experts"), [(2, 4), (16, 256)])
def test_unique_slot_and_scheduler_for_every_expert(attention, experts):
    layout = Layout(attention, experts)
    common = dict(
        connector="StepMeshAFDConnector",
        compute_gate_on_attention=True,
        num_attention_ranks=attention,
        num_ffn_ranks=experts,
    )
    a, f = AFDConfig(**common), AFDConfig(**common, role="ffn")
    a.validate()
    f.validate()
    groups = set()
    for e in range(experts):
        owner, slot = layout.owner_slot(e)
        assert layout.expert(owner, slot) == e
        worker, server = layout.environment(a, owner), layout.environment(f, e)
        assert worker["DMLC_PS_ROOT_PORT"] == server["DMLC_PS_ROOT_PORT"]
        assert worker["DMLC_NODE_RANK"] == "0"
        assert server["DMLC_NODE_RANK"] == str(slot)
        assert server["DMLC_NUM_SERVER"] == str(experts // attention)
        groups.add((server["DMLC_PS_ROOT_PORT"], slot))
    assert len(groups) == experts


@pytest.mark.parametrize(
    "extra",
    [
        {"timeout_ms": 0},
        {"num_lanes": -1},
        {"capacity_tokens_per_rank": False},
        {"typo": 1},
    ],
)
def test_invalid_options(extra):
    with pytest.raises((TypeError, ValueError)):
        StepMeshConfig.from_mapping(extra)


@pytest.mark.parametrize(
    "overrides",
    [{"num_ffn_ranks": 5}, {"port": 65534}, {"compute_gate_on_attention": False}],
)
def test_invalid_deployment(overrides):
    fields = dict(
        num_attention_ranks=2, num_ffn_ranks=4, compute_gate_on_attention=True
    )
    with pytest.raises(ValueError):
        AFDConfig(connector="StepMeshAFDConnector", **(fields | overrides)).validate()

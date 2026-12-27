# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU protocol tests. Only the native transport and collective are simulated."""

import sys
from functools import partial
from importlib.util import find_spec
from types import ModuleType

import pytest

from afd_plugin.connectors.base import AFDControlPlaneClosedError
from afd_plugin.connectors.factory import AFDConnectorFactory

torch = pytest.importorskip("torch")


@pytest.fixture
def metadata(monkeypatch):
    if find_spec("vllm") is None:
        stub = ModuleType("vllm.forward_context")
        stub.DPMetadata = type("DPMetadata", (), {})
        monkeypatch.setitem(sys.modules, "vllm.forward_context", stub)
    from afd_plugin.connectors import metadata

    return metadata


@pytest.fixture
def peers(metadata, monkeypatch, tmp_path, request):
    from afd_plugin.connectors.gpu.stepmesh import connector, deepep_comm
    from tests.unit.fakes.stepmesh import Buffer, EPGroup, MeshGroup, config, parallel

    lanes, layers, *options = getattr(request, "param", (2, (3,)))
    capacity = options[0] if options else 4
    experts, top_k = options[1:3] or (4, 2)
    aggregation = options[3] if len(options) > 3 else "attention"
    meshes = [MeshGroup(), MeshGroup()]
    ep = EPGroup()

    def start(env):
        mesh = meshes[int(env["DMLC_PS_ROOT_PORT"]) - 1240]
        if env["DMLC_ROLE"] == "worker":
            return mesh
        return mesh.servers[int(env["DMLC_NODE_RANK"])]

    def store(*args, **kwargs):
        return torch.distributed.FileStore(str(tmp_path / "control"), 6)

    monkeypatch.setattr(torch.distributed, "TCPStore", store)
    monkeypatch.setattr(connector, "start_mesh", start)
    monkeypatch.setattr(
        deepep_comm,
        "create_buffer",
        lambda layout, rank, width, *, group: (Buffer(ep, rank), torch.int64),
    )

    def create(index):
        ffn = index >= 2
        rank = index - 2 if ffn else index
        cfg = config(ffn, rank, lanes)
        cfg.additional_config["afd"]["connector_extra_config"]["aggregation"] = (
            aggregation
        )
        cfg.scheduler_config.max_num_batched_tokens = capacity
        cfg.model_config.get_num_experts = lambda: experts
        cfg.model_config.get_num_experts_per_tok = lambda: top_k
        peer = AFDConnectorFactory.create_connector(rank, 0, cfg)
        ids = tuple(range(rank * experts // 4, (rank + 1) * experts // 4))
        spec = metadata.ExpertsSpec(dict.fromkeys(layers, ids)) if ffn else None
        peer.init_afd_connector(moe_layer_indices=layers, experts_spec=spec)
        return peer

    workers = parallel(create, range(6))
    yield workers
    for peer in workers:
        peer.close()


def test_oversize_frame_fails_at_construction():
    from tests.unit.fakes.stepmesh import config

    cfg = config(False, 0)
    cfg.scheduler_config.max_num_batched_tokens = 2**26
    with pytest.raises(ValueError, match="2 GiB"):
        AFDConnectorFactory.create_connector(0, 0, cfg)


def _execute(peer, metadata, routes, stage):
    if peer.is_ffn:
        payload = peer.recv_attn_output(stage)

        def expert(rows, out):
            assert rows.top_k == 1 and torch.all(rows.route_ids() == 0)
            if not peer.weighted:
                assert torch.all(rows.topk_weights == 1)
            out.copy_(rows.x.float() * (peer.role_rank + 1) * rows.topk_weights)

        result = peer.run_experts(payload, expert)
        peer.send_ffn_output(result, payload.context)
        with pytest.raises(RuntimeError, match="stale"):
            peer.send_ffn_output(result, payload.context)
        return result.shape[0]

    ids = torch.tensor(routes[peer.role_rank])
    n = ids.shape[0]
    x = (torch.arange(n * 8).view(n, 8) + 1 + 32 * peer.role_rank).bfloat16()
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]])[:n]
    context = metadata.AFDTransferContext(metadata.AFDTransferMetadata(3, stage, [n]))
    peer.send_attn_output(x, context, topk_ids=ids, topk_weights=weights)
    with pytest.raises(RuntimeError, match="collect previous"):
        peer.send_attn_output(x, context, topk_ids=ids, topk_weights=weights)
    out = peer.recv_ffn_output(torch.empty_like(x), stage)
    # Independent dense top-k oracle in original source order.
    expected = x.float() * ((ids + 1) * weights).sum(1, keepdim=True)
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)
    return n


@pytest.mark.parametrize(
    "peers",
    [(2, (3,), 4, 4, 2, mode) for mode in ("attention", "ffn", "ffn_precise")],
    indirect=True,
)
def test_routed_round_trip_with_same_owner_cross_owner_and_empty_experts(
    peers, metadata
):
    from tests.unit.fakes.stepmesh import parallel

    mixed = ([[0, 1], [2, 1], [3, 2]], [[3, 0], [1, 3]])
    sparse = ([[0, 2]], [[2, 0]])
    for stage, routes, counts in [
        (0, mixed, [3, 2, 2, 3, 2, 3]),
        (1, sparse, [1, 1, 2, 0, 2, 0]),
        (0, sparse, [1, 1, 2, 0, 2, 0]),
        (0, ([[2, 3]], [[3, 2]]), [1, 1, 0, 0, 2, 2]),
        (0, ([[0, -1]], [[-1, -1]]), [1, 1, 1, 0, 0, 0]),
    ]:
        execute = partial(_execute, metadata=metadata, routes=routes, stage=stage)
        actual = parallel(execute, peers)
        assert actual == counts


@pytest.mark.parametrize(
    "peers,expert_count,top_k",
    [
        ((1, (3,), 4, 4, 2), 4, 2),
        *(
            ((1, (3,), 4, 256, 8, mode), 256, 8)
            for mode in ("attention", "ffn", "ffn_precise")
        ),
    ],
    indirect=["peers"],
)
def test_glm_checkpoint_round_trip_with_shared_expert(
    peers, metadata, tmp_path, expert_count, top_k
):
    pytest.importorskip("safetensors")
    from afd_plugin.model_executor.models.glm53_moe import expert_forward, route
    from afd_plugin.model_executor.models.glm53_weights import Checkpoint
    from tests.unit.fakes.glm53 import make_glm
    from tests.unit.fakes.stepmesh import parallel

    make_glm(tmp_path, experts=expert_count, top_k=top_k)
    Checkpoint(tmp_path).export(tmp_path / "bf16", bf16=True)
    checkpoint = Checkpoint(tmp_path / "bf16")
    experts = [checkpoint.expert(i) for i in range(expert_count)]
    shared = checkpoint.expert(None)
    local_count = expert_count // 4

    def execute(peer):
        if peer.is_ffn:
            payload = peer.recv_attn_output(0)

            start = peer.role_rank * local_count
            local = experts[start : start + local_count]

            def expert(rows, out):
                ids = rows.route_ids().flatten()
                for slot in ids.unique().tolist():
                    selected = ids == slot
                    out[selected] = (
                        expert_forward(rows.x[selected], local[slot]).float()
                        * rows.topk_weights[selected]
                    ).bfloat16()

            result = peer.run_experts(payload, expert)
            peer.send_ffn_output(result, payload.context)
            return
        x = torch.eye(4, 8).bfloat16() * (4 + peer.role_rank)
        ids, weights = route(x, checkpoint)
        context = metadata.AFDTransferContext(metadata.AFDTransferMetadata(3, 0, [4]))
        peer.send_attn_output(x, context, topk_ids=ids, topk_weights=weights)
        local = expert_forward(x, shared)
        actual = peer.recv_ffn_output(torch.empty_like(x), 0) + local
        all_y = torch.stack([expert_forward(x, w) for w in experts], 1)
        scores = torch.zeros(4, expert_count).scatter_(1, ids, weights)
        parts = (all_y.float() * scores.unsqueeze(-1)).view(4, 2, expert_count // 2, 8)
        if peer.weighted:
            parts = parts.bfloat16().float()
        sums = parts.sum(2)
        if peer.config.aggregation == "ffn_precise":
            hi = sums.bfloat16().float()
            expected = (hi + (sums - hi).bfloat16().float()).sum(1).bfloat16() + local
        else:
            expected = sums.bfloat16().sum(1) + local
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    parallel(execute, peers)


def _grouped_round(peer, metadata, stage, sources, check):
    peer.token_checks = {(3, stage): check}
    if peer.is_ffn:
        payload = peer.recv_attn_output(stage)

        def expert(rows, out):
            ids = rows.route_ids().flatten()
            global_ids = ids + 64 * peer.role_rank
            assert rows.top_k == 1 and torch.all(rows.topk_weights == 1)
            assert torch.all((ids >= 0) & (ids < 64))
            out.copy_(rows.x * (global_ids[:, None] + 1).bfloat16())

        y = peer.run_experts(payload, expert)
        peer.send_ffn_output(y, payload.context)
    else:
        src = sources[peer.role_rank]
        ctx = metadata.AFDTransferContext(metadata.AFDTransferMetadata(3, stage, [16]))
        peer.send_attn_output(src.x, ctx, topk_ids=src.ids, topk_weights=src.weights)
        peer.recv_ffn_output(torch.empty_like(src.x), stage)
    return check.finish()


@pytest.mark.parametrize("peers", [(3, (3,), 16, 256, 8)], indirect=True)
def test_ep2_four_ffn_top8_all_experts_and_hot_peer(peers, metadata, tmp_path):
    from afd_plugin.connectors.gpu.stepmesh.layout import Layout
    from afd_plugin.connectors.gpu.stepmesh.token_check import Source, TokenCheck, stamp
    from tests.unit.fakes.stepmesh import parallel

    store = torch.distributed.FileStore(str(tmp_path / "check"), 1)
    weights = torch.arange(1, 9).float().expand(16, -1) / 32
    for step, stage in enumerate((0, 1, 2, 0)):
        sources = []
        for rank in range(2):
            x = torch.empty(16, 8, dtype=torch.bfloat16)
            stamp(x, step, 3, stage, rank)
            # Transpose to spread each token across both owners and all four F.
            ids = torch.arange(256).view(8, 32).T[rank * 16 : (rank + 1) * 16]
            if step in (1, 3):
                ids = torch.arange(248, 256).expand(16, -1)
            sources.append(Source(x, ids, weights))

        def run(peer, step=step, stage=stage, sources=sources):
            check = TokenCheck(
                step=step,
                layer=3,
                stage=stage,
                rank=peer.role_rank,
                layout=Layout(2, 256, 4),
                ffn=peer.is_ffn,
                store=store,
                sources=sources,
                reference=lambda e, data: data * (e + 1),
            )
            return _grouped_round(peer, metadata, stage, sources, check)

        counts = parallel(run, peers)
        expected = [0, 0, 0, 256] if step in (1, 3) else [64] * 4
        assert [c["CP4.receive"] for c in counts[2:]] == expected
        assert [c["CP5.expert"] for c in counts[2:]] == expected
        assert sum(c["CP7.combine"] for c in counts[:2]) == 32
    assert peers[5].max_received_rows == (256, 1)


def test_service_drains_last_step_before_store_owner_exits(peers, metadata):
    from afd_plugin.connectors.gpu.stepmesh.control import StepMeshEndOfStreamError
    from tests.unit.fakes.stepmesh import parallel

    owner = peers[0].control_plane
    receivers = [peer.control_plane for peer in peers[2:]]
    for receiver in receivers:
        receiver.register_service()
    payload = metadata.AFDControlPayload(
        {0: metadata.AFDDPMetadata(torch.tensor([3, 2]))}, False, False
    )
    owner.send_dp_metadata_list(payload)

    def drain(control):
        if control is owner:
            control.close()
            return
        control.recv_dp_metadata_list()
        assert control.step == 1
        with pytest.raises(StepMeshEndOfStreamError):
            control.recv_dp_metadata_list()
        assert control.closed.is_set()
        control.close()

    parallel(drain, [owner, *receivers])
    assert all(control.store is None for control in [owner, *receivers])


def test_store_failure_is_not_a_graceful_stop(peers, monkeypatch):
    receiver = peers[2].control_plane
    receiver.register_service()

    class BrokenStore:
        def check(self, keys):
            raise ConnectionResetError("peer lost")

    with monkeypatch.context() as patch:
        patch.setattr(receiver, "store", BrokenStore())
        with pytest.raises(ConnectionResetError, match="peer lost"):
            receiver.recv_dp_metadata_list()
    receiver.close()


def test_service_local_cancel_before_attention_close(peers):
    receiver = peers[2].control_plane
    receiver.register_service()
    receiver.close()
    peers[0].control_plane.close()
    with pytest.raises(AFDControlPlaneClosedError):
        receiver.recv_dp_metadata_list()


def test_worker_control_delivery_and_cancellation(peers, metadata):
    payload = metadata.AFDControlPayload(
        {0: metadata.AFDDPMetadata(torch.tensor([3, 2]))}, False, False
    )
    for peer in peers[:2]:
        peer.control_plane.send_dp_metadata_list(payload)
    for f in peers[2:]:
        assert f.max_received_rows == (8, 1)
        control = f.control_plane
        data = control.recv_dp_metadata_list()
        assert data.dp_metadata_list[0].num_tokens_across_dp_cpu.tolist() == [3, 2]
        control.close()
        with pytest.raises(AFDControlPlaneClosedError):
            control.recv_dp_metadata_list()
        f.close()
        assert not f.is_initialized


@pytest.mark.parametrize("stages", [(), (1,), (0, 2), (0, 1, 2)])
def test_invalid_step_never_enters_the_receive_loop(peers, metadata, stages):
    counts = metadata.AFDDPMetadata(torch.tensor([3, 2]))
    payload = metadata.AFDControlPayload(dict.fromkeys(stages, counts), False, False)
    with pytest.raises(ValueError, match="contiguous stages"):
        peers[0].control_plane.send_dp_metadata_list(payload)


def test_single_stage_fallback_and_resume(peers, metadata):
    from tests.unit.fakes.stepmesh import parallel

    counts = metadata.AFDDPMetadata(torch.tensor([1, 1]))
    routes = ([[0, 2]], [[3, 1]])
    for count in [2, 1, 2]:
        payload = metadata.AFDControlPayload(
            dict.fromkeys(range(count), counts), False, False
        )
        for peer in peers[:2]:
            peer.control_plane.send_dp_metadata_list(payload)
        for peer in peers[2:]:
            peer.control_plane.recv_dp_metadata_list()
        if count == 1:
            with pytest.raises(ValueError, match="invalid StepMesh stage"):
                _post(peers[0], metadata, 3, 1, 0)
        for stage in range(count):
            run = partial(_execute, metadata=metadata, routes=routes, stage=stage)
            assert parallel(run, peers) == [1] * 6


def test_misplaced_expert_rejected_before_joining(metadata):
    from tests.unit.fakes.stepmesh import config

    peer = AFDConnectorFactory.create_connector(0, 0, config(True, 0))
    with pytest.raises(ValueError, match="matching contiguous BF16 experts"):
        peer.init_afd_connector(
            moe_layer_indices=[3], experts_spec=metadata.ExpertsSpec({3: (1,)})
        )


def _post(peer, metadata, layer, stage, step):
    n = 1 + (peer.role_rank + stage + step) % 4
    if peer.top_k == 8:
        # Cross the 63/64, 127/128 and 191/192 boundaries with different
        # group sizes in concurrent requests.
        choices = (
            [0, 63, 64, 127, 128, 191, 192, 255],
            [56, 57, 58, 59, 60, 61, 62, 63],
            [190, 191, 192, 193, 194, 195, 254, 255],
        )
        ids = torch.tensor([choices[stage]] * n)
    else:
        ids = torch.tensor([[[0, 1], [1, 3], [2, 0]][stage]] * n)
    x = (torch.arange(n * 8).view(n, 8) % 5 + layer + stage + step).bfloat16()
    ctx = metadata.AFDTransferContext(metadata.AFDTransferMetadata(layer, stage, [n]))
    weights = torch.tensor([[0.25, 0.75]]).repeat(n, 1)
    if peer.top_k == 8:
        weights = torch.full((n, 8), 0.125)
    peer.send_attn_output(x, ctx, topk_ids=ids, topk_weights=weights)
    if peer.top_k == 8:
        return x * ((ids % 8 + 1) * weights).sum(1, keepdim=True)
    return x * ((ids + 1) * weights).sum(1, keepdim=True)


def _pipeline(peer, metadata, stages):
    def expert(rows, out):
        if peer.top_k == 8:
            out.copy_(rows.x * (rows.route_ids() % 8 + 1))
        else:
            out.copy_(rows.x * (peer.role_rank + 1))

    for step in range(2):
        for layer in (3, 7):
            if peer.is_ffn:
                payloads = [peer.recv_attn_output(i) for i in stages]
                with pytest.raises(RuntimeError, match="respond to previous"):
                    peer.recv_attn_output(0)
                for payload in reversed(payloads):
                    assert payload.context.metadata.layer_idx == layer
                    y = peer.run_experts(payload, expert)
                    peer.send_ffn_output(y, payload.context)
            else:
                expected = [_post(peer, metadata, layer, i, step) for i in stages]
                with pytest.raises(ValueError, match="wrong StepMesh output"):
                    peer.recv_ffn_output(torch.empty(0), 0)
                for i in reversed(stages):
                    ref = expected[i].bfloat16()
                    out = peer.recv_ffn_output(torch.empty_like(ref), i)
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                    with pytest.raises(RuntimeError, match="no pending"):
                        peer.recv_ffn_output(torch.empty_like(ref), i)
            peer.synchronize_lanes()


@pytest.mark.parametrize(
    ("peers", "count"),
    [((n, (3, 7)), n) for n in (2, 3)] + [((n, (3, 7), 4, 256, 8), n) for n in (2, 3)],
    indirect=["peers"],
)
def test_multiple_outstanding_stages_return_in_reverse_order(peers, metadata, count):
    from tests.unit.fakes.stepmesh import parallel

    parallel(partial(_pipeline, metadata=metadata, stages=range(count)), peers)


def test_stage_rejects_wrong_layer_and_graph_before_dispatch(peers, metadata):
    with pytest.raises(ValueError, match="invalid layer"):
        _post(peers[0], metadata, 7, 0, 0)
    for capture, replay in [(True, False), (False, True)]:
        payload = metadata.AFDControlPayload(
            {}, capture, False, is_graph_replaying=replay
        )
        with pytest.raises(ValueError, match="eager"):
            peers[0].control_plane.send_dp_metadata_list(payload)


@pytest.mark.parametrize(
    ("peers", "stages"),
    [((n, (3, 7), 16), n) for n in (1, 2, 3)],
    indirect=["peers"],
)
@pytest.mark.parametrize("check_tokens", [False, True])
def test_ep2_swiglu_matches_dense_reference(peers, stages, check_tokens):
    from tests.gpu.stepmesh_workload import run_workload
    from tests.unit.fakes.stepmesh import parallel

    run = partial(
        run_workload,
        device=torch.device("cpu"),
        stages=stages,
        repeats=1,
        check_tokens=check_tokens,
    )
    assert parallel(run, peers) == [0.0] * 6


@pytest.mark.parametrize(
    "peers", [(2, (3,), 4, 4, 2), (2, (3,), 4, 256, 8)], indirect=True
)
def test_service_reports_actual_paired_experts_and_cancels_control_receive(peers):
    from argparse import Namespace
    from types import SimpleNamespace

    from afd_plugin.config import STEPMESH_CONNECTOR
    from afd_plugin.ffn_faas.platforms.gpu.backend import StepMeshFFNBackend
    from afd_plugin.ffn_faas.platforms.gpu.settings import GPUFFNConfig

    for rank, peer in enumerate(peers[2:]):
        settings = GPUFFNConfig(
            model="glm", ffn_ranks=4, rank=rank, connector=STEPMESH_CONNECTOR, dbo=True
        )
        backend = StepMeshFFNBackend(settings, Namespace())
        backend.validate_connector(peer)
        status = backend.connection_status(peer)
        assert status["stepmesh_paired"] and status["payload_format"] == "bf16"
        assert status["attention_rank"] == rank // 2
        assert status["experts_per_ffn"] == peer.layout.experts // 4
        backend.runner = SimpleNamespace(connector=peer)
        backend.cancel_receive()
        with pytest.raises(AFDControlPlaneClosedError):
            peer.control_plane.recv_dp_metadata_list()

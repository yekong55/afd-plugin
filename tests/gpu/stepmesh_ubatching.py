# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Drive the native vLLM microbatch ring on a synthetic routed MoE stack."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, make_ubatch_contexts

from afd_plugin.connectors.metadata import AFDForwardContextMetadata
from afd_plugin.v1.worker.dbo import (
    maybe_apply_dbo_yield,
    register_dbo_yield_custom_op,
    reserve_shared_expert_slots,
)
from tests.gpu.stepmesh_workload import CASES, LAYERS, Expert, dense_reference, post

if TYPE_CHECKING:
    from vllm.v1.worker.ubatching import UBatchContext

    from afd_plugin.connectors.gpu.stepmesh.connector import StepMeshAFDConnector


def prepare_ring(
    peer: StepMeshAFDConnector,
    sizes: list[int],
    device: torch.device,
    comm: torch.cuda.Stream,
) -> tuple[list[ForwardContext], Barrier, list[UBatchContext]]:
    """Prepare fresh handoff events and per-stage vLLM forward contexts."""
    register_dbo_yield_custom_op()
    stages = len(sizes)
    ready = Barrier(stages + 1, timeout=30)
    forwards = []
    offset = 0
    for index, n in enumerate(sizes):
        metadata = AFDForwardContextMetadata(
            tokens_start_loc=[offset],
            requests_start_loc=[index],
            stage_idx=index,
            connector=peer,
            tokens_lens=[n],
            num_stages=stages,
        )
        forwards.append(
            ForwardContext(
                no_compile_layers={},
                attn_metadata={},
                slot_mapping={},
                additional_kwargs={"afd_metadata": metadata},
            )
        )
        offset += n
    compute = torch.cuda.current_stream(device)
    contexts = make_ubatch_contexts(
        num_micro_batches=stages,
        compute_stream=compute,
        comm_stream=comm,
        forward_contexts=forwards,
        ready_barrier=ready,
    )
    return forwards, ready, contexts


def attention_step(
    peer: StepMeshAFDConnector,
    step: int,
    cases: list[int],
    models: dict[int, list[Expert]],
    device: torch.device,
) -> float:
    """Each thread runs every layer, yielding after its own dispatch."""
    stages = len(cases)
    sizes = [CASES[case][0][peer.role_rank] for case in cases]
    comm = torch.cuda.Stream(device=device)
    parallel = SimpleNamespace(enable_eplb=False, use_fi_nvl_two_sided_kernels=False)
    shared = SharedExperts(
        layer=torch.nn.ReLU(),
        moe_config=SimpleNamespace(moe_parallel_config=parallel),
        enable_dbo=True,
        mk_can_overlap_shared_experts=lambda: True,
    )
    reserve_shared_expert_slots(shared, stages)
    forwards, ready, contexts = prepare_ring(peer, sizes, device, comm)
    trace = []

    def run(index: int) -> float:
        worst = 0.0
        with torch.cuda.device(device), contexts[index]:
            for layer in LAYERS:
                stage = (
                    get_forward_context().additional_kwargs["afd_metadata"].stage_idx
                )
                if stage != index or dbo_current_ubatch_id() != index:
                    raise AssertionError("wrong native microbatch context")
                x, ids, weights = post(peer, layer, step, cases, stage, device)
                trace.append(("D", layer, stage))
                shared(x, SharedExpertsOrder.MK_INTERNAL_OVERLAPPED)
                maybe_apply_dbo_yield(x, role="attention")
                if get_forward_context() is not forwards[index]:
                    raise AssertionError("microbatch forward context was not restored")
                out = peer.recv_ffn_output(torch.empty_like(x), stage)
                trace.append(("C", layer, stage))
                torch.testing.assert_close(shared.output, x.relu(), atol=0, rtol=0)
                ref = dense_reference(x, ids, weights, models[layer], cases[stage])
                torch.testing.assert_close(out, ref, atol=0, rtol=0)
                worst = max(worst, (out.float() - ref.float()).abs().max().item())
        return worst

    with override_forward_context(None), ThreadPoolExecutor(max_workers=stages) as pool:
        futures = [pool.submit(run, i) for i in range(stages)]
        ready.wait()
        contexts[0].cpu_wait_event.set()
        errors = [future.result() for future in futures]
    expected = []
    for turn in range(len(LAYERS) + 1):
        for stage in range(stages):
            if turn:
                expected.append(("C", LAYERS[turn - 1], stage))
            if turn < len(LAYERS):
                expected.append(("D", LAYERS[turn], stage))
    if trace != expected:
        raise AssertionError(f"unexpected microbatch order {trace}")
    if step == 0:
        print(f"A{peer.role_rank} shared slots OK, schedule {trace}", flush=True)
    return max(errors)

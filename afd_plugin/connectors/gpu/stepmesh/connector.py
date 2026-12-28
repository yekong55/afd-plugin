# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Eager BF16 routed-experts connector for DeepEP 1.2.1 and StepMesh."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from types import ModuleType
from typing import TYPE_CHECKING, Any

from afd_plugin.connectors.base import AFDRoutedExpertsConnector

from .capacity import plan_buffers
from .control import ControlPlane
from .layout import Layout, StepMeshConfig

if TYPE_CHECKING:
    import torch
    from deep_ep import Buffer
    from vllm.config import VllmConfig

    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors.metadata import (
        AFDA2FTransferPayload,
        AFDTransferContext,
        ExpertsSpec,
        LayerExperts,
    )

    from .execution import EagerStage
    from .token_check import TokenCheck
    from .transport import Request


def start_mesh(environment: dict[str, str]) -> ModuleType:
    import fserver_lib as mesh

    for key, value in environment.items():
        if key in os.environ and os.environ[key] != value:
            raise ValueError(f"StepMesh requires {key}={value}")
    os.environ.update(environment)
    os.environ.setdefault("DMLC_INTERFACE", "auto")
    os.environ.setdefault("STEPMESH_SPLIT_QP_LAG", "0")
    mesh.init()
    return mesh


class StepMeshAFDConnector(AFDRoutedExpertsConnector):
    """A-only dispatch and combine, with one StepMesh server per FFN rank."""

    # StepMesh push_pull already posted the matching receive on Attention.
    immediate_expert_replies = True

    @classmethod
    def parse_extra_config(cls, raw: Mapping[str, Any] | None) -> StepMeshConfig:
        return StepMeshConfig.from_mapping(raw)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.config = StepMeshConfig.for_parallel(
            afd_config.connector_extra_config, vllm_config.parallel_config
        )
        self.attn_size = afd_config.num_attention_ranks
        self.ffn_size = afd_config.num_ffn_ranks
        model = vllm_config.model_config
        self.layout = Layout(self.attn_size, model.get_num_experts(), self.ffn_size)
        self.environment = self.layout.environment(afd_config, role_rank)
        self.is_ffn = afd_config.is_ffn_server
        self.width = model.hf_text_config.hidden_size
        self.top_k = model.get_num_experts_per_tok()
        self.limit = (
            self.config.capacity_tokens_per_rank
            or vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.weighted = self.config.aggregation != "attention"
        if self.config.aggregation == "ffn_precise" and self.attn_size != 2:
            raise ValueError("ffn_precise is an EP2 diagnostic")
        # Both stable slots reserve space for a request trailer. Replies
        # always use the original BF16 width.
        self.buffer_plan = plan_buffers(
            self.layout,
            self.width + (2 if self.weighted else 0),
            self.limit,
            self.config.num_lanes,
            top_k=self.top_k,
        )
        self.capacity = self.buffer_plan.rows_per_ffn
        self.control_plane = ControlPlane(afd_config, role_rank, self.config.num_lanes)
        self.mesh: ModuleType | None = None
        self.ep: Buffer | None = None
        self.index_dtype: torch.dtype | None = None
        self.stages: list[EagerStage] = []
        # Populated only for deterministic token validation, after warmup.
        self.token_checks: dict[tuple[int, int], TokenCheck] | None = None
        self.layers: tuple[int, ...] = ()
        self.expert_graphs = {}
        self.enable_nvtx = False
        self.ready = False

    @property
    def is_initialized(self) -> bool:
        return self.ready

    def init_afd_connector(
        self,
        *,
        moe_layer_indices: Sequence[int] | None = None,
        experts_spec: ExpertsSpec | None = None,
        attention_group: torch.distributed.ProcessGroup | None = None,
    ) -> None:
        import torch

        from .deepep_comm import create_buffer
        from .execution import EagerStage
        from .transport import Lane

        if self.ready:
            return
        if self.mesh is not None or self.control_plane.closed.is_set():
            raise RuntimeError("StepMesh connector cannot be restarted")
        if self.vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("StepMesh needs TP1")
        # vLLM selects a local CUDA device before constructing each DP worker.
        # A process may see every device in its role or only its assigned GPU.
        device = self.vllm_config.device_config.device
        if device.type == "cuda":
            gpu = torch.cuda.current_device()
            device = torch.device("cuda", gpu)
            self.environment = self.layout.environment(
                self.afd_config, self.role_rank, gpu
            )
        if self.vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("StepMesh needs a BF16 model")
        self.layers = tuple(moe_layer_indices or ())
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError("StepMesh requires distinct loaded MoE layers")
        if self.is_ffn and (
            experts_spec is None
            or experts_spec.payload_format != "bf16"
            or experts_spec.expert_alignment != 1
            or dict(experts_spec.expert_ids)
            != dict.fromkeys(self.layers, tuple(self.layout.expert_ids(self.role_rank)))
        ):
            raise ValueError(
                "StepMesh expects matching contiguous BF16 experts on each FFN"
            )
        self.control_plane.connect(
            self.layers,
            self.width,
            self.top_k,
            self.capacity,
            self.layout.experts,
            self.config.aggregation,
        )
        if not self.is_ffn:
            self.ep, self.index_dtype = create_buffer(
                self.layout, self.role_rank, self.width, group=attention_group
            )
        self.mesh = start_mesh(self.environment)
        lanes = [
            Lane(
                self.mesh,
                self.layout,
                self.role_rank,
                self.is_ffn,
                i,
                self.capacity,
                self.width,
                device,
                self.config.timeout_ms,
                self.buffer_plan.rows_per_expert,
                weighted=self.weighted,
            )
            for i in range(self.config.num_lanes)
        ]
        self.mesh.barrier(True, True)
        self.stages = [EagerStage(lane, device) for lane in lanes]
        for stage in self.stages:
            with stage.execute():
                stage.lane.warmup()
        self.ready = True

    def _stage(self, stage: int, *, ffn: bool) -> EagerStage:
        if not self.ready or self.is_ffn != ffn:
            raise RuntimeError("StepMesh connector not initialized or wrong role")
        if not 0 <= stage < self.control_plane.active_stages:
            raise ValueError(f"invalid StepMesh stage {stage}")
        return self.stages[stage]

    @property
    def max_received_rows(self) -> tuple[int, int]:
        self._stage(0, ffn=True)
        return self.capacity, 1

    def _range(self, phase: str, layer: int, stage: int) -> AbstractContextManager:
        if not self.enable_nvtx:
            return nullcontext()

        import torch

        role = "F" if self.is_ffn else "A"
        return torch.cuda.nvtx.range(
            f"AFD/{role}{self.role_rank}/{phase}/L{layer}/S{stage}"
        )

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        *,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        import torch

        from .deepep_comm import dispatch
        from .graphs import active_graph

        if (graph := active_graph()) is not None:
            graph.boundary(
                lambda: self.send_attn_output(
                    hidden_states, context, topk_ids=topk_ids, topk_weights=topk_weights
                )
            )
            return

        meta = context.metadata
        stage = self._stage(meta.stage_idx, ffn=False)
        if stage.dispatch is not None:
            raise RuntimeError("collect previous StepMesh request before reuse")
        if (
            meta.layer_idx != self.layers[stage.lane.sequence % len(self.layers)]
            or meta.total_tokens > self.limit
            or hidden_states.shape != (meta.total_tokens, self.width)
            or hidden_states.dtype != torch.bfloat16
        ):
            raise ValueError("invalid layer, shape, dtype or token capacity")
        if (
            topk_ids is None
            or topk_weights is None
            or topk_ids.shape != (meta.total_tokens, self.top_k)
        ):
            raise ValueError("StepMesh needs topk_ids and topk_weights")
        assert self.ep is not None and self.index_dtype is not None
        with stage.execute(hidden_states, topk_ids, topk_weights):
            check = self._token_check(meta.layer_idx, meta.stage_idx)
            if check is not None:
                check.source(hidden_states, topk_ids, topk_weights)
            with self._range("deepep.dispatch", meta.layer_idx, meta.stage_idx):
                route = dispatch(
                    self.ep,
                    self.layout,
                    self.index_dtype,
                    hidden_states,
                    topk_ids,
                    topk_weights,
                    check=check,
                )
            with self._range("expert.split", meta.layer_idx, meta.stage_idx):
                parts = route.parts()
            if check is not None:
                check.split(parts)
            with self._range("stepmesh.submit", meta.layer_idx, meta.stage_idx):
                route.aggregation = self.config.aggregation
                route.owner = self.role_rank
                weights = [w for _, w in route.routes] if self.weighted else None
                stage.lane.submit(meta.layer_idx, parts, weights)
            stage.dispatch = (route, meta.total_tokens)

    def recv_ffn_output(
        self, ref_tensor: torch.Tensor, ubatch_idx: int = 0, **kwargs: Any
    ) -> torch.Tensor:
        from .graphs import active_graph

        if (graph := active_graph()) is not None:
            graph.boundary(lambda: self.recv_ffn_output(ref_tensor, ubatch_idx))
            return ref_tensor
        stage = self._stage(ubatch_idx, ffn=False)
        if stage.dispatch is None:
            raise RuntimeError("no pending StepMesh dispatch")
        route, count = stage.dispatch
        if (
            ref_tensor.shape != (count, self.width)
            or ref_tensor.dtype != route.received.dtype
            or ref_tensor.device != route.received.device
        ):
            raise ValueError("wrong StepMesh output buffer")
        assert self.ep is not None
        with stage.execute(ref_tensor):
            layer = self.layers[stage.lane.sequence % len(self.layers)]
            check = self._token_check(layer, ubatch_idx)
            with self._range("stepmesh.collect", layer, ubatch_idx):
                results = stage.lane.collect()
            if check is not None:
                check.returned(results)
            with self._range("deepep.combine", layer, ubatch_idx):
                ref_tensor.copy_(route.combine(self.ep, results))
            if check is not None:
                check.combined(ref_tensor)
            stage.dispatch = None
        return ref_tensor

    def recv_attn_output(
        self, ubatch_idx: int = 0, **kwargs: Any
    ) -> AFDA2FTransferPayload:
        from afd_plugin.connectors.metadata import (
            AFDA2FTransferPayload,
            AFDTransferContext,
            AFDTransferMetadata,
        )

        stage = self._stage(ubatch_idx, ffn=True)
        layer = self.layers[stage.lane.sequence % len(self.layers)]
        if stage.request is not None:
            raise RuntimeError("respond to previous StepMesh request before reuse")
        with stage.execute():
            with self._range("stepmesh.receive", layer, ubatch_idx):
                request, x = stage.lane.receive(layer)
            check = self._token_check(layer, ubatch_idx)
            if check is not None:
                check.receive(x, request.tag.sizes)
        context = AFDTransferContext(
            AFDTransferMetadata(layer, ubatch_idx, [x.size(0)])
        )
        stage.request = (context, request)
        return AFDA2FTransferPayload(x, context)

    def run_experts(
        self, payload: AFDA2FTransferPayload, experts: LayerExperts
    ) -> torch.Tensor:
        import torch

        from afd_plugin.connectors.metadata import RoutedRows

        request = self._request(payload.context)
        stage = self._stage(payload.context.metadata.stage_idx, ffn=True)
        x = payload.hidden_states
        out = torch.empty_like(x)
        with stage.execute(x, out):
            if x.size(0):
                shape = (x.size(0), 1)
                # Each row is one route. vLLM converts local slots
                # to global IDs with the layer's EP offset. Empty groups have
                # repeated ends, so slots never shift when an expert is idle.
                ends = None
                ids = None
                if request.tag.counts:
                    ends = torch.tensor(
                        request.tag.counts, dtype=torch.int32, device=x.device
                    ).cumsum(0, dtype=torch.int32)
                else:
                    ids = torch.zeros(shape, dtype=torch.int32, device=x.device)
                rows = RoutedRows(
                    x,
                    None,
                    ids,
                    request.weights
                    if request.weights is not None
                    else torch.ones(shape, dtype=torch.float32, device=x.device),
                    expert_ends=ends,
                )
                with self._range(
                    "expert.forward",
                    payload.context.metadata.layer_idx,
                    payload.context.metadata.stage_idx,
                ):
                    limit = self.config.graph_max_rows
                    if (
                        limit
                        and self.control_plane.use_expert_graph
                        and x.size(0) <= limit
                    ):
                        from .graphs import ExpertGraph

                        meta = payload.context.metadata
                        key = (meta.layer_idx, meta.stage_idx)
                        if key not in self.expert_graphs:
                            self.expert_graphs[key] = ExpertGraph(
                                rows, min(limit, self.capacity)
                            )
                        self.expert_graphs[key].run(experts, rows, out)
                    else:
                        experts(rows, out)
            meta = payload.context.metadata
            check = self._token_check(meta.layer_idx, meta.stage_idx)
            if check is not None:
                check.computed(out)
        return out

    def _token_check(self, layer: int, stage: int) -> TokenCheck | None:
        if self.token_checks is None:
            return None
        if self.weighted:
            raise ValueError("legacy token checks assume unweighted FFN outputs")
        return self.token_checks[layer, stage]

    def _request(self, context: AFDTransferContext) -> Request:
        entry = self._stage(context.metadata.stage_idx, ffn=True).request
        if entry is None or entry[0] is not context:
            raise RuntimeError("unknown or stale StepMesh transfer context")
        return entry[1]

    def send_ffn_output(
        self, ffn_output: torch.Tensor, context: AFDTransferContext, **kwargs: Any
    ) -> None:
        stage = self._stage(context.metadata.stage_idx, ffn=True)
        request = self._request(context)
        with stage.execute(ffn_output):
            with self._range(
                "stepmesh.respond",
                context.metadata.layer_idx,
                context.metadata.stage_idx,
            ):
                stage.lane.respond(request, ffn_output)
            stage.request = None

    def synchronize_lanes(self) -> None:
        for stage in self.stages:
            stage.join()

    def close(self) -> None:
        self.ready = False
        self.synchronize_lanes()
        self.control_plane.close()
        if self.mesh is not None:
            self.mesh.stop()
            self.mesh = None
        if self.ep is not None:
            self.ep.destroy()
            self.ep = None
        self.stages.clear()
        self.expert_graphs.clear()
        self.token_checks = None

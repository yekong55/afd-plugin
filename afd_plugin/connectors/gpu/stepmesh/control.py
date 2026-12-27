# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Step boundaries and startup agreement. No expert rows travel through TCPStore."""

from __future__ import annotations

import json
from datetime import timedelta
from threading import Event
from typing import TYPE_CHECKING

from afd_plugin.connectors.base import AFDControlPlane, AFDControlPlaneClosedError

if TYPE_CHECKING:
    from torch.distributed import Store

    from afd_plugin.config import AFDConfig
    from afd_plugin.connectors.metadata import AFDControlPayload

POLL_SECONDS = 0.01
_END = b"stepmesh/end/v1"


class StepMeshEndOfStreamError(AFDControlPlaneClosedError):
    """Attention finished sending steps to the standalone FFN service."""


class ControlPlane(AFDControlPlane):
    def __init__(self, afd: AFDConfig, rank: int, num_lanes: int):
        self.afd = afd
        self.rank = rank
        self.num_lanes = num_lanes
        self.active_stages = num_lanes
        self.store: Store | None = None
        self.closed = Event()
        self.step = 0
        self._service = False
        self.graph_rows = (getattr(afd, "connector_extra_config", None) or {}).get(
            "graph_max_rows"
        )
        self.graph_roles = (getattr(afd, "connector_extra_config", None) or {}).get(
            "graph_roles"
        )
        self.replaying = False
        self.use_expert_graph = False

    def connect(
        self,
        layers: tuple[int, ...],
        width: int,
        top_k: int,
        capacity: int,
        experts: int,
        aggregation: str = "attention",
    ) -> None:
        from torch.distributed import TCPStore

        n = self.afd.num_attention_ranks
        size = n + self.afd.num_ffn_ranks
        index = self.rank if self.afd.is_attention_server else n + self.rank
        store = TCPStore(
            self.afd.host,
            self.afd.port,
            size,
            index == 0,
            timeout=timedelta(seconds=self.afd.afd_process_group_timeout_s),
        )
        self.store = store
        schema = json.dumps(
            [n, size, layers, width, top_k, capacity, self.num_lanes, experts]
            + ([] if aggregation == "attention" else [aggregation])
            + ([self.graph_rows] if self.graph_rows else [])
            + ([self.graph_roles] if self.graph_roles else [])
        ).encode()
        keys = [f"schema/{i}" for i in range(size)]
        store.set(keys[index], schema)
        store.wait(keys)
        if any(store.get(key) != schema for key in keys):
            raise ValueError(
                "StepMesh ranks disagree on layers, topology or buffer sizes"
            )

    def update_state_from_dp_metadata(self, payload: AFDControlPayload) -> None:
        self.replaying = payload.is_graph_replaying
        # An eager A never sets the replay flag. In F-only mode the row
        # capacity, not the graph selected on A, controls expert eligibility.
        self.use_expert_graph = (
            not payload.is_warmup and not payload.is_graph_capturing
            if self.graph_roles == "ffn"
            else self.graph_roles != "attention" and self.replaying
        )
        if not self.graph_rows and (payload.is_graph_capturing or self.replaying):
            raise ValueError("StepMesh requires eager execution")
        stages = sorted(payload.dp_metadata_list)
        if (
            not stages
            or stages != list(range(len(stages)))
            or len(stages) > self.num_lanes
        ):
            raise ValueError(
                "StepMesh requires contiguous stages from zero within configured lanes"
            )
        # vLLM falls back to a single stage below the microbatch thresholds.
        self.active_stages = len(stages)

    def _require_store(self) -> Store:
        if self.closed.is_set():
            raise AFDControlPlaneClosedError("StepMesh control plane closed")
        if self.store is None:
            raise RuntimeError("StepMesh control plane is not initialized")
        return self.store

    def send_dp_metadata_list(self, payload: AFDControlPayload) -> None:
        from afd_plugin.connectors.metadata import encode_control_payload

        self.update_state_from_dp_metadata(payload)
        if payload.is_graph_capturing or self.afd.is_ffn_server or self.rank != 0:
            return
        store = self._require_store()
        data = encode_control_payload(payload)
        for f in range(self.afd.num_ffn_ranks):
            store.set(f"step/{f}/{self.step}", data)
        self.step += 1

    def register_service(self) -> None:
        """Only standalone receivers need a remote end-of-stream notification."""
        if not self.afd.is_ffn_server:
            raise RuntimeError("only FFN can register a receiver")
        self._require_store().set(f"service/{self.rank}", b"ready")
        self._service = True

    def recv_dp_metadata_list(self) -> AFDControlPayload:
        from afd_plugin.connectors.metadata import decode_control_payload

        if not self.afd.is_ffn_server:
            raise RuntimeError("only FFN can receive step metadata")
        store = self._require_store()
        key = f"step/{self.rank}/{self.step}"
        while not store.check([key]):
            if self.closed.wait(POLL_SECONDS):
                raise AFDControlPlaneClosedError("StepMesh control plane closed")
        data = store.get(key)
        if data == _END:
            self.closed.set()
            self.store = None
            store.set(f"drained/{self.rank}", b"done")
            raise StepMeshEndOfStreamError("Attention drained the StepMesh stream")
        payload = decode_control_payload(data)
        store.delete_key(key)
        self.step += 1
        self.update_state_from_dp_metadata(payload)
        return payload

    def close(self) -> None:
        self.closed.set()
        store = self.store
        if store is None:
            return
        if self.afd.is_attention_server and self.rank == 0:
            # A0 owns TCPStore for *both* mesh groups. A local mesh barrier
            # alone cannot ensure the other group's F ranks saw the last step.
            keys = []
            for f in range(self.afd.num_ffn_ranks):
                if store.check([f"service/{f}"]):
                    store.set(f"step/{f}/{self.step}", _END)
                    keys.append(f"drained/{f}")
            if keys:
                store.wait(keys, timedelta(seconds=5))
        elif self._service:
            # Local cancellation can race the final step. It also ends polling.
            store.set(f"drained/{self.rank}", b"done")
        self.store = None

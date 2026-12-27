# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Contiguous expert placement and per-worker StepMesh launch settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from afd_plugin.config import AFDConfig
from afd_plugin.config_utils import coerce_extra_positive_int
from afd_plugin.connectors.base import ConnectorExtraInfo


@dataclass(frozen=True)
class StepMeshConfig(ConnectorExtraInfo):
    capacity_tokens_per_rank: int | None = None
    graph_max_rows: int | None = None
    graph_roles: str | None = None
    num_lanes: int = 1
    timeout_ms: int = 60000
    aggregation: str = "attention"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> StepMeshConfig:
        options = dict(raw or {})
        unknown = options.keys() - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f"unknown StepMesh options: {sorted(unknown)}")
        aggregation = options.pop("aggregation", "attention")
        if aggregation not in ("attention", "ffn", "ffn_precise"):
            raise ValueError("aggregation must be attention, ffn or ffn_precise")
        roles = options.pop("graph_roles", None)
        if roles is not None:
            if roles not in ("attention", "ffn", "both"):
                raise ValueError("graph_roles must be attention, ffn or both")
            if "graph_max_rows" not in options:
                raise ValueError("graph_roles requires graph_max_rows")
        return cls(
            graph_roles=roles,
            aggregation=aggregation,
            **{
                k: coerce_extra_positive_int(v, field_name=k)
                for k, v in options.items()
            },
        )

    @classmethod
    def for_parallel(
        cls, raw: Mapping[str, Any] | None, parallel: Any
    ) -> StepMeshConfig:
        """Size both roles for the maximum number of native microbatches."""
        options = dict(raw or {})
        dbo = getattr(parallel, "enable_dbo", False)
        if dbo or getattr(parallel, "use_ubatching", False):
            count = parallel.num_ubatches
            if count < 2 or (
                dbo and (count != 2 or getattr(parallel, "ubatch_size", 0) > 2)
            ):
                raise RuntimeError(
                    "StepMesh DBO/ubatching needs two stages for --enable-dbo; "
                    "for XBO set --ubatch-size alone"
                )
            options.setdefault("num_lanes", count)
            config = cls.from_mapping(options)
            if config.num_lanes < count:
                raise RuntimeError(
                    f"StepMesh DBO/ubatching requires num_lanes >= {count}"
                )
            return config
        return cls.from_mapping(options)

    def to_mapping(self) -> dict[str, Any]:
        data = {k: v for k, v in asdict(self).items() if v is not None}
        if self.aggregation == "attention":
            del data["aggregation"]
        return data


@dataclass(frozen=True)
class Layout:
    attention: int
    experts: int
    ffn_ranks: int | None = None

    def __post_init__(self) -> None:
        if self.attention < 2 or self.experts <= 0 or self.experts % self.attention:
            raise ValueError(
                "StepMesh needs EP >= 2 and equal experts per Attention rank"
            )

        if (
            self.servers <= 0
            or self.servers % self.attention
            or self.experts % self.servers
        ):
            raise ValueError(
                "StepMesh requires equal FFN ranks per Attention rank "
                "and equal experts per FFN rank"
            )

    @property
    def servers(self) -> int:
        return self.experts if self.ffn_ranks is None else self.ffn_ranks

    @property
    def peers(self) -> int:
        return self.servers // self.attention

    @property
    def per_ffn(self) -> int:
        return self.experts // self.servers

    def expert_ids(self, rank: int) -> range:
        if not 0 <= rank < self.servers:
            raise ValueError(f"invalid FFN rank {rank}")
        return range(rank * self.per_ffn, (rank + 1) * self.per_ffn)

    @property
    def fanout(self) -> int:
        """Number of logical experts in the local DeepEP partition."""
        return self.experts // self.attention

    def owner_slot(self, expert: int) -> tuple[int, int]:
        if not 0 <= expert < self.experts:
            raise ValueError(f"invalid global expert {expert}")
        return divmod(expert, self.fanout)

    def expert(self, owner: int, slot: int) -> int:
        if not 0 <= owner < self.attention or not 0 <= slot < self.fanout:
            raise ValueError("invalid Attention rank or server slot")
        return owner * self.fanout + slot

    def environment(self, afd: AFDConfig, rank: int, gpu: int = 0) -> dict[str, str]:
        if afd.is_attention_server:
            self.expert(rank, 0)
            owner, slot = rank, 0
        else:
            self.expert_ids(rank)
            owner, slot = divmod(rank, self.peers)
        if afd.port + self.attention > 65535:
            raise ValueError("StepMesh scheduler port range exceeds 65535")
        return {
            "DMLC_ROLE": "worker" if afd.is_attention_server else "server",
            "DMLC_NUM_WORKER": "1",
            "DMLC_NUM_SERVER": str(self.peers),
            "DMLC_NODE_RANK": str(slot),
            "DMLC_GROUP_SIZE": "1",
            "DMLC_INSTANCE_ID": "0",
            # StartPS adds the visible CUDA ordinal to the logical server slot.
            "DMLC_RANK_OFFSET": str(-gpu),
            "DMLC_PS_ROOT_URI": afd.host,
            "DMLC_PS_ROOT_PORT": str(afd.port + 1 + owner),
            "DMLC_ENABLE_RDMA": "ibverbs",
            "STEPMESH_GPU": str(gpu),
        }

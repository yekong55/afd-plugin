# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU-only launch settings for the standalone GPU routed FFN process.

vLLM's native engine CLI and ``additional_config["afd"]`` own the engine, AFD
topology and connector options; ``GPUFFNConfig`` keeps only the launcher and
shutdown facts plus the options the FFN service itself fixes (execution mode
and lane count). The selected connector parses transport options.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from afd_plugin.config import DEEPEP_M2N_CONNECTOR, STEPMESH_CONNECTOR
from afd_plugin.ffn_faas.platforms.launch import validate_ffn_rank_settings

SINGLE_LANE = 1
# DBO runs two micro-batches, one DeepEP lane each.
DBO_LANES = 2
FFN_GRAPH_MODE = "FULL_DECODE_ONLY"
EAGER_MODE = "eager"


@dataclass(frozen=True)
class GPUFFNConfig:
    """Frozen settings of one F rank in a standalone GPU deployment."""

    model: str  # a resolved local path or a Hugging Face model ID
    ffn_ranks: int
    rank: int = 0
    local_rank: int = 0
    graph: bool = False
    dbo: bool = False
    connector_extra_config: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )
    shutdown_timeout: float = 5.0
    connector: str = DEEPEP_M2N_CONNECTOR
    ubatch_size: int = 0

    def __post_init__(self) -> None:
        """Reject launches no Attention peer could pair with, on the CPU.

        DeepEP M2N requires exactly one lane per stage. StepMesh allows
        additional slots but must be able to cover the largest stage count.
        """
        validate_ffn_rank_settings(
            ffn_ranks=self.ffn_ranks,
            rank=self.rank,
            local_rank=self.local_rank,
            shutdown_timeout=self.shutdown_timeout,
        )
        if self.connector == STEPMESH_CONNECTOR:
            from afd_plugin.connectors.gpu.stepmesh.layout import StepMeshConfig

            if self.graph and not self.connector_extra_config.get("graph_max_rows"):
                raise ValueError("gpu-stepmesh requires --enforce-eager")
            if self.dbo and self.ubatch_size > DBO_LANES:
                raise ValueError("StepMesh XBO requires --ubatch-size without DBO")
            options = StepMeshConfig.from_mapping(self.connector_extra_config)
            if (
                "num_lanes" in self.connector_extra_config
                and options.num_lanes < self.stages
            ):
                raise ValueError("StepMesh num_lanes must cover all microbatches")
            return
        num_lanes = self.connector_extra_config.get("num_lanes")
        if num_lanes is not None and num_lanes != self.num_lanes:
            raise ValueError(
                f"connector num_lanes={num_lanes!r} disagrees with "
                f"{'--enable-dbo' if self.dbo else 'no --enable-dbo'} "
                f"({self.num_lanes} lane(s))"
            )

    @property
    def stages(self) -> int:
        if self.connector == STEPMESH_CONNECTOR and not self.dbo:
            return max(self.ubatch_size, SINGLE_LANE)
        return DBO_LANES if self.dbo else SINGLE_LANE

    @property
    def num_lanes(self) -> int:
        """Transport slots can exceed the number of active microbatches."""
        if self.connector == STEPMESH_CONNECTOR:
            return int(self.connector_extra_config.get("num_lanes", self.stages))
        return self.stages

    @property
    def graph_mode(self) -> str:
        """Status name of the FFN execution mode."""
        return FFN_GRAPH_MODE if self.graph else EAGER_MODE

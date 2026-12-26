# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Stage lifetime and stream hand-off for the eager StepMesh path."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from afd_plugin.connectors.metadata import AFDTransferContext

    from .deepep_comm import Dispatch
    from .transport import Lane, Request


class EagerStage:
    """Keep the route and native handles alive until this stage completes.

    A single host scheduler drives all stages in the same EP collective order.
    Each stage runs its tensor operations on one stream, including the last
    read of a returned RDMA slot before that slot is reused.
    """

    def __init__(self, lane: Lane, device: torch.device):
        self.lane = lane
        self.dispatch: tuple[Dispatch, int] | None = None
        self.request: tuple[AFDTransferContext, Request] | None = None
        self.failed = False
        self.stream = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self.done = torch.cuda.Event() if self.stream is not None else None

    def join(self) -> None:
        if self.done is not None:
            self.done.wait()

    @contextmanager
    def execute(self, *inputs: torch.Tensor) -> Iterator[None]:
        if self.failed:
            raise RuntimeError("StepMesh stage failed, restart the connector")
        if self.stream is not None and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("StepMesh requires eager execution")
        try:
            if self.stream is None:
                yield
                return
            caller = torch.cuda.current_stream(self.stream.device)
            self.stream.wait_stream(caller)
            for tensor in inputs:
                tensor.record_stream(self.stream)
            with torch.cuda.stream(self.stream):
                yield
                assert self.done is not None
                self.done.record()
            self.done.wait(caller)
        except BaseException:
            # A partially posted push/pull must never be retried into the same slot.
            self.failed = True
            raise

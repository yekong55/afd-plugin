# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Decode graphs with live DeepEP/StepMesh boundaries."""

from contextlib import contextmanager
from logging import getLogger

import torch

logger = getLogger(__name__)
_active = {}


def active_graph():
    # Ubatch workers hand the compute stream across Python threads.
    if _active:
        return _active.get(torch.cuda.current_stream().cuda_stream)
    return None


def _new_capture(pool, options):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    class StreamCapture(BreakableCUDAGraphCapture):
        def _begin_segment(self):
            # vLLM 0.34's default capture is thread-bound. UBatchRunner
            # can finish a segment on a different thread of the same stream.
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool, capture_error_mode="relaxed", **options)
            self._current_graph = graph
            self._capturing = True

    return StreamCapture(pool=pool)


class SegmentedGraph:
    """Bridge the FULL manager's torch.cuda.graph protocol to vLLM segments."""

    def __init__(self):
        self.capture = None
        self.calls = 0
        self.complete = False

    @property
    def num_boundaries(self):
        return self.capture.num_eager_breaks

    def capture_begin(self, pool=None, capture_error_mode="global", **options):
        self.stream = torch.cuda.current_stream().cuda_stream
        if self.stream in _active or self.capture is not None:
            raise RuntimeError("nested or repeated StepMesh capture")
        self.capture = _new_capture(pool, options)
        # FULL already owns the forward context. Do not activate PIECEWISE
        # eager decorators via the native thread-local context manager.
        self.capture._begin_segment()
        _active[self.stream] = self

    def boundary(self, operation):
        # Native add_eager invokes the callback once during capture. The
        # captured router hasn't run yet, so post RPCs only on replay.
        armed = False

        def on_replay():
            if armed:
                operation()

        self.capture.add_eager(on_replay)
        armed = True

    def capture_end(self):
        try:
            self.capture._end_segment()
            self.complete = True
        finally:
            del _active[self.stream]

    def replay(self):
        if not self.complete:
            raise RuntimeError("incomplete StepMesh capture")
        self.capture.replay()
        self.calls += 1
        if self.calls == 1:
            logger.info("StepMesh A graph replay boundaries=%d", self.num_boundaries)


class _View:
    def __init__(self, original, **overrides):
        self.original = original
        self.__dict__.update(overrides)

    def __getattr__(self, key):
        return getattr(self.original, key)


@contextmanager
def capture_factory(module, config):
    """Scope the v0.34 graph factory override to the V2 manager module."""
    from afd_plugin.config import STEPMESH_CONNECTOR

    if getattr(config, "connector", None) != STEPMESH_CONNECTOR:
        yield
        return
    original = module.torch
    module.torch = _View(original, cuda=_View(original.cuda, CUDAGraph=SegmentedGraph))
    try:
        yield
    finally:
        module.torch = original


class ExpertGraph:
    """One fixed bucket per layer and lane. Only live rows leave the bucket."""

    def __init__(self, rows, size):
        x = rows.x.new_empty((size, rows.x.size(1)))
        weights = rows.topk_weights.new_empty((size, 1))
        ids = None if rows.topk_ids is None else rows.topk_ids.new_zeros((size, 1))
        ends = None if rows.expert_ends is None else torch.empty_like(rows.expert_ends)
        self.rows = type(rows)(
            x=x, x_scale=None, topk_ids=ids, topk_weights=weights, expert_ends=ends
        )
        self.output = torch.empty_like(x)
        self.graph = None

    def load(self, rows):
        n = rows.x.size(0)
        target = self.rows
        target.x[:n].copy_(rows.x)
        target.x[n:].zero_()
        target.topk_weights[:n].copy_(rows.topk_weights)
        target.topk_weights[n:].zero_()
        if target.expert_ends is not None:
            target.expert_ends.copy_(rows.expert_ends)
            # Extend only the final group. Its additional outputs are discarded.
            target.expert_ends[-1].fill_(target.x.size(0))

    def run(self, experts, rows, out):
        self.load(rows)
        first = self.graph is None
        if first:
            experts(self.rows, self.output)
            self.load(rows)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                stream=torch.cuda.current_stream(),
                capture_error_mode="thread_local",
            ):
                experts(self.rows, self.output)
            self.graph = graph
        self.graph.replay()
        out.copy_(self.output[: out.size(0)])
        if first:
            logger.info(
                "StepMesh F graph replay rows=%d capacity=%d",
                out.size(0),
                self.output.size(0),
            )

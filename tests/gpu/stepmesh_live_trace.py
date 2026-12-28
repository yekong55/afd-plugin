# SPDX-License-Identifier: Apache-2.0
"""Opt-in vLLM test entry point. Observe live requests without a scheduler gate."""

import json
import os
from pathlib import Path

_installed = False


def register():
    global _installed
    root = os.environ.get("AFD_LIVE_TRACE")
    if _installed or not root:
        return
    _installed = True
    from afd_plugin.connectors.gpu.stepmesh.graphs import SegmentedGraph
    from afd_plugin.v1.worker.attention_model_runner_v2 import AFDAttentionModelRunnerV2

    execute = AFDAttentionModelRunnerV2.execute_model
    replay = SegmentedGraph.replay
    events = []

    def traced_graph(self):
        replay(self)
        events.append([id(self), self.num_boundaries])

    def traced_step(self, scheduler_output, *args, **kwargs):
        dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
        scheduled = dict(scheduler_output.num_scheduled_tokens)
        events.clear()
        result = execute(self, scheduler_output, *args, **kwargs)
        rank = self.connector.role_rank
        record = dict(
            dummy=dummy,
            requests={} if dummy else scheduled,
            tokens=0 if dummy else sum(scheduled.values()),
            stages=self.connector.control_plane.active_stages,
            graphs=events,
        )
        with (Path(root) / f"dp{rank}.jsonl").open("a") as out:
            print(json.dumps(record), file=out)
        return result

    AFDAttentionModelRunnerV2.execute_model = traced_step
    SegmentedGraph.replay = traced_graph

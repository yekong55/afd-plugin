# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Compare two teacher-forced GLM-5.3 2A4F traces on CPU."""

import argparse
from pathlib import Path

import torch

from tests.gpu.stepmesh_serve_fixed import BATCH, DYNAMIC_BATCHES, PREFIX


def read(path, size):
    data = torch.load(path, map_location="cpu", weights_only=True)
    logits = data["logits"] if isinstance(data, dict) else data
    if logits.shape != (size, 154880) or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid logits in {path}")
    return logits.float()


def compare(reference, candidate, size=BATCH):
    for step in range(len(PREFIX) + 1):
        for rank in range(2):
            name = f"a{rank}-{step}.pt"
            x, y = read(reference / name, size), read(candidate / name, size)
            diff = (x - y).abs()
            matches = (x.argmax(1) == y.argmax(1)).sum().item()
            print(
                f"{name} max={diff.max().item()} mean={diff.mean().item()} "
                f"top1={matches}/{size}"
            )
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def verify_replays(candidate):
    """Require real decode replay, overflow fallback and same-graph recovery."""
    for rank in range(2):
        first = None
        for index, size in enumerate(DYNAMIC_BATCHES):
            history = []
            for step in range(1, len(PREFIX) + 1):
                path = candidate / f"batch-{index}/a{rank}-{step}.pt"
                events = torch.load(path, map_location="cpu", weights_only=True)[
                    "replays"
                ]
                if bool(events) != (size <= 12):
                    raise AssertionError(f"Unexpected replay at {path}: {events}")
                if events:
                    history.append(events[-1])
            if not history:
                continue
            graph, boundaries, calls = history[0]
            if any(
                gid != graph or count != boundaries or seq != calls + i
                for i, (gid, count, seq) in enumerate(history)
            ):
                raise AssertionError(f"Unexpected replay sequence: {history}")
            if index == 0:
                first = graph
            if index == len(DYNAMIC_BATCHES) - 1 and graph != first:
                raise AssertionError("The initial graph was not reused after fallback")
            print(f"A{rank} batch={size} graph={graph} boundaries={boundaries}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    if args.dynamic:
        verify_replays(args.candidate)
        for index, size in enumerate(DYNAMIC_BATCHES):
            batch = f"batch-{index}"
            print(batch, size)
            compare(args.reference / batch, args.candidate / batch, size)
    else:
        compare(args.reference, args.candidate)

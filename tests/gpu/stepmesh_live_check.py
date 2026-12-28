# SPDX-License-Identifier: Apache-2.0
"""Check per-step live scheduling evidence on two DP ranks."""

import json
import re
from collections import Counter
from pathlib import Path


def analyze(root):
    records = [
        [json.loads(line) for line in (root / f"dp{r}.jsonl").read_text().splitlines()]
        for r in range(2)
    ]
    # A zero-token scheduler cleanup has no forward pass. An idle rank's
    # dummy call participates in collectives and must remain in the trace.
    records = [[r for r in rows if r["dummy"] or r["tokens"]] for rows in records]
    # V2 graph warmup emits real scheduler entries named _warmup_N_.
    # Keep their position paired across ranks, but exclude synthetic traffic.
    for rows in records:
        for row in rows:
            keys = [k for k in row["requests"] if re.fullmatch(r"_warmup_[0-9]+_", k)]
            for k in keys:
                del row["requests"][k]
            if keys:
                row["tokens"] = sum(row["requests"].values())
    result = Counter()
    lifetimes = []
    for rows in records:
        seen = Counter()
        previous = set()
        for row in rows:
            req = row["requests"]
            if previous.intersection(req):
                if set(req) - previous:
                    result["join"] += 1
                if previous - set(req):
                    result["leave"] += 1
            if min(req.values(), default=0) == 1 and max(req.values()) > 1:
                result["mixed"] += 1
            seen.update(req.keys())
            previous = set(req)
        lifetimes.append(sorted(seen.values()))
    for a, b in zip(*records, strict=True):
        x, y = a["tokens"], b["tokens"]
        if not (x or y):
            continue
        result["steps"] += 1
        if x != y:
            result["skew"] += 1
        if x * y == 0:
            result["left_only" if x else "right_only"] += 1
        if x * y and x != y:
            result["both_skew"] += 1
        if a["stages"] != b["stages"]:
            result["mismatch"] += 1
        result[f"stage{a['stages']}"] += 1
        if a["graphs"] and b["graphs"]:
            for row in (a, b):
                events = row["graphs"]
                if len(events) != 1 or events[0][1] != 2 * row["stages"]:
                    raise ValueError(
                        f"unexpected four-layer graph boundaries: {events}"
                    )
            if x and y and x != y:
                result[f"graph_skew_stage{a['stages']}"] += 1
            result["graph"] += 1
            result[f"graph_stage{a['stages']}"] += 1
        elif a["graphs"] or b["graphs"]:
            result["asymmetric_graph"] += 1
        else:
            result["eager"] += 1
    return dict(result), lifetimes


def check_ffn(root, stages):
    """Read final JSON summaries from the isolated four-worker log."""
    text = (root / "ffn.log").read_text(errors="replace")
    reports = {}
    decoder = json.JSONDecoder()
    for chunk in text.split("\n{\n")[1:]:
        try:
            report, _ = decoder.raw_decode("{\n" + chunk)
        except json.JSONDecodeError:
            continue
        if report.get("phase") == "stopped":
            reports[report["rank"]] = report
    if set(reports) != set(range(4)):
        raise ValueError("missing stopped FFN rank")
    counts = set()
    for rank, report in reports.items():
        if not report["resources_released"] or report["num_lanes"] != stages:
            raise ValueError(f"FFN {rank} lifecycle")
        if report["local_expert_first"] != 64 * rank or report["loaded_experts"] != 64:
            raise ValueError(f"FFN {rank} placement")
        single = report["completed_steps_1_stages"]
        multi = 0 if stages == 1 else report[f"completed_steps_{stages}_stages"]
        if single + multi != report["completed_batches"]:
            raise ValueError(f"FFN {rank} count")
        counts.add((single, multi))
    if len(counts) != 1:
        raise ValueError(f"FFN disagreement: {counts}")
    return counts.pop()


def verify(root, stages, graph):
    stats, lengths = analyze(root)
    if not (root / "done").is_file():
        raise ValueError("client did not finish")
    for key in (
        "join",
        "leave",
        "mixed",
        "left_only",
        "right_only",
        "both_skew",
        "stage1",
        f"stage{stages}",
        "eager",
    ):
        if not stats.get(key):
            raise ValueError(f"missing {key}: {stats}")
    if stats.get("mismatch") or stats.get("asymmetric_graph"):
        raise ValueError(f"ranks disagree: {stats}")
    if bool(stats.get("graph")) != graph:
        raise ValueError(f"unexpected graph coverage: {stats}")
    pairs = "pair12_left" in json.loads((root / "done").read_text())
    extra = [14] * 24 if pairs else []
    if lengths[0] != sorted([6, 6] + [9] * 3 + [50] * 8 + extra):
        raise ValueError(f"DP0 request lengths: {lengths[0]}")
    right = lengths[1].copy()
    if pairs:
        for _ in range(23):
            right.remove(14)
    if graph:
        if not stats.get(f"graph_stage{stages}"):
            raise ValueError(f"no split graph: {stats}")
        for _ in range(6):
            right.remove(8)
    for expected in [5, 12, 12] + [8] * 13:
        right.remove(expected)
    if len(right) != 1 or not 1 <= right[0] < 180:
        raise ValueError(f"disconnect not observed: {right}")
    if (root / "ffn.log").is_file():
        single, multi = check_ffn(root, stages)
        stats.update(ffn_single=single, ffn_multi=multi)
    return {**stats, "cancel_steps": right[0]}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--stages", type=int, required=True, choices=(1, 2, 3, 4))
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.stages, args.graph)))

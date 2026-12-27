# SPDX-License-Identifier: Apache-2.0
"""Align native whole batches, native ubatches and StepMesh on CPU."""

import argparse
import json
from pathlib import Path

import torch

from tests.gpu.stepmesh_serve_audit import aligned, load_step, metric, require, unpack
from tests.gpu.stepmesh_serve_fixed import BATCH, PREFIX

LAYERS = tuple(
    f"L{i}.{suffix}"
    for i in range(4)
    for suffix in ("attn_in", "attn", "residual", "mlp_in", "mlp")
)
FIELDS = LAYERS + ("gate", "shared", "routed", "final_norm")


def compare_frames(left, right):
    stats = {key: metric(left[key], right[key]) for key in FIELDS}
    for key in ("experts", "weights"):
        stats[key] = metric(aligned(left, left[key]), aligned(right, right[key]))
    return stats


def top_changes(left, right, offset):
    changed = torch.where(left.argmax(1) != right.argmax(1))[0]
    records = []
    for row in changed.tolist():
        ids = [int(x[row].argmax()) for x in (left, right)]
        records.append(
            dict(
                row=row + offset,
                ids=ids,
                scores=[x[row, ids].tolist() for x in (left, right)],
            )
        )
    return records


def single_gpu_control(root, full, n, step):
    """12 prompts at prefill. Only the first 12/n continue to decode."""
    frames = {}
    logits = []
    for i in range(n):
        path = root / "keep1" / f"s{n}-{i}" / f"a0-{step}.pt"
        data = torch.load(path, map_location="cpu", weights_only=True)
        frame = data["stages"][0]
        for key in ("ids", "positions") if step else ("ids", "positions", *FIELDS):
            expected = full["stages"][0][key].chunk(n)[i]
            require(torch.equal(frame[key][: len(expected)], expected), f"{path}/{key}")
        if step == 0:
            require(
                torch.equal(data["logits"][: BATCH // n], full["logits"].chunk(n)[i]),
                "prefill logits",
            )
        else:
            require(len(frame["ids"]) == BATCH // n, "unexpected live rows")
            frames[i] = frame
            logits.append(data["logits"])
    return {"stages": frames, "logits": torch.cat(logits)} if step else full


def audit(root, n):
    for step in range(len(PREFIX) + 1):
        count = n if step else 1
        groups = []
        for name, stages in (
            ("b1", 1),
            ("b2" if n == 2 else f"d{n}", count),
            (f"a{n}", count),
        ):
            groups.append([load_step(root / name, r, step, stages) for r in range(2)])
        # The two A ranks repeat the same prompts. Use one single-GPU control.
        single = load_step(root / "n1", 0, step, 1)
        sliced = single_gpu_control(root, single, n, step)
        groups.extend(([single] * 2, [sliced] * 2))
        probe = load_step(root / "proj1", 0, step, 1)
        require(
            torch.equal(probe["logits"], single["logits"]),
            "projection probe changed logits",
        )
        if step:
            p = probe["stages"][0]
            for key in ("fused_qkv_a_proj", "q_b_proj"):
                require(torch.equal(p[key], p[f"{key}_{n}"]), key)
            for run in groups[1:3]:
                for data in run:
                    merged = torch.cat(
                        [data["stages"][s]["L0.attn"] for s in range(count)]
                    )
                    require(torch.equal(p[f"o_proj_{n}"], merged), "L0 o_proj replay")
        for stage in range(count):
            frames = [data["stages"][stage] for data in groups[2]]
            require(all(f["aggregation"] == "ffn" for f in frames), "need FFN weights")
            _, outputs = unpack(root / f"a{n}", frames, stage)
            for rank, output in enumerate(outputs):
                parts = []
                for k, data in enumerate(groups):
                    if k in (0, 3):
                        ref = data[rank]["stages"][0]
                        parts.append(
                            {
                                key: ref[key].chunk(count)[stage]
                                for key in (*FIELDS, "experts", "weights")
                            }
                        )
                    else:
                        parts.append(data[rank]["stages"][stage])
                comparisons = [
                    ("split", 0, 1),
                    ("afd", 1, 2),
                    ("total", 0, 2),
                    ("single_split", 3, 4),
                    ("partition", 4, 2),
                    ("full_partition", 3, 0),
                    ("single_total", 3, 2),
                ]
                for mode, i, j in comparisons:
                    stats = compare_frames(parts[i], parts[j])
                    if mode == "partition":
                        stats["weighted"] = metric(
                            aligned(parts[i], parts[i]["weighted"]),
                            aligned(parts[j], output.bfloat16()),
                        )
                        stats["single_sum"] = metric(
                            parts[i]["routed"], output.float().sum(1).bfloat16()
                        )
                    a, b = [
                        groups[k][rank]["logits"].chunk(count)[stage] for k in (i, j)
                    ]
                    stats["logits"] = metric(a, b)
                    yield dict(
                        n=n,
                        step=step,
                        stage=stage,
                        rank=rank,
                        mode=mode,
                        stats=stats,
                        flips=top_changes(a, b, stage * (BATCH // count)),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stages", type=int, nargs="+", default=[2, 3, 4])
    args = parser.parse_args()
    for stages in args.stages:
        for record in audit(args.root, stages):
            print(json.dumps(record))

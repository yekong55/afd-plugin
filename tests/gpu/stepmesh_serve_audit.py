# SPDX-License-Identifier: Apache-2.0
"""Offline CPU checks for fixed-layout GLM-5.3 traces."""

import argparse
import json
from pathlib import Path

import torch

from tests.gpu.stepmesh_serve_compare import fields
from tests.gpu.stepmesh_serve_fixed import BATCH, PREFIX, PROMPTS


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def require(condition, name):
    if not condition:
        raise ValueError(name)


def metric(x, y):
    require(x.shape == y.shape, f"{x.shape} vs {y.shape}")
    x, y = x.float(), y.float()
    require(torch.isfinite(x).all() and torch.isfinite(y).all(), "nonfinite")
    delta = (x - y).reshape(-1, x.shape[-1])
    denom = x.reshape_as(delta).norm(dim=1).clamp_min(1e-12)
    return [
        float((delta.norm(dim=1) / denom).max()),
        float(delta.abs().max()),
        int(torch.count_nonzero(delta)),
    ]


def load_step(directory, rank, step, count):
    data = read(directory / f"a{rank}-{step}.pt")
    frames = data["stages"]
    require(
        sorted(frames) == list(range(count)),
        f"{directory} {step} stages {frames.keys()}",
    )
    expected = (
        torch.tensor(PROMPTS).flatten()
        if not step
        else torch.full((BATCH,), PREFIX[step - 1])
    )
    positions = (
        torch.arange(len(PROMPTS[0])).repeat(BATCH)
        if not step
        else torch.full((BATCH,), len(PROMPTS[0]) + step - 1)
    )
    for s in range(count):
        frame = frames[s]
        require(
            torch.equal(frame["ids"], expected.chunk(count)[s]),
            f"{directory} ids {step}/{s}",
        )
        require(
            torch.equal(frame["positions"], positions.chunk(count)[s]),
            "position mismatch",
        )
        require(frame["experts"].shape == (len(frame["ids"]), 8), "top8 shape")
    require(data["logits"].shape == (BATCH, 154880), "logit shape")
    return data


def unpack(directory, frames, stage):
    """Reconstruct returned rows in [DP,token,top-k,hidden] order."""
    mode = frames[0].get("aggregation", "attention")
    require(mode in ("attention", "ffn", "ffn_precise"), "bad aggregation")
    require(
        all(f.get("aggregation", "attention") == mode for f in frames), "mixed modes"
    )
    weighted_ffn = mode != "attention"
    x = torch.cat([f["L3.mlp_in"] for f in frames])
    ids = torch.cat([f["experts"] for f in frames])
    w = torch.cat([f["weights"] for f in frames])
    width = x.shape[-1]
    require((ids >= 0).all() and (ids < 256).all(), "invalid expert ID")
    require((ids.sort().values.diff(dim=-1) > 0).all(), "duplicate expert")
    y = x.new_empty((*ids.shape, width))
    consumed = torch.zeros_like(ids, dtype=torch.bool)
    for owner, f in enumerate(frames):
        pieces = [
            read(directory / f"f{owner * 2 + i}-{stage}-{f['seq']}.pt")
            for i in range(2)
        ]
        require(
            pieces[0]["counts"] + pieces[1]["counts"] == f["counts"],
            "F offsets changed",
        )
        send = torch.cat([piece["x"] for piece in pieces])
        ret = torch.cat([piece["y"] for piece in pieces])
        if weighted_ffn:
            coeff = torch.cat([piece["weights"] for piece in pieces])
            require(torch.equal(coeff, f["coeff"][:, None]), "StepMesh weight trailer")
        require(torch.equal(f["returned"], ret), "StepMesh return")
        require(torch.equal(f["received"][f["rows"]], send), "StepMesh send")
        cursor = 0
        for slot, count in enumerate(f["counts"]):
            rows, cols = torch.where(ids == owner * 128 + slot)
            require(rows.numel() == count, "dispatch count")
            if not count:
                continue
            section = slice(cursor, cursor + count)
            # Match by exact activation and weight; equal duplicate routes
            # are interchangeable only when the returned vectors agree.
            expected = x[rows]
            actual = send[section]
            weights = f["coeff"][section]
            if not (
                torch.equal(expected, actual) and torch.equal(w[rows, cols], weights)
            ):
                used = set()
                order = []
                for i, r in enumerate(expected):
                    matches = (actual == r).all(1) & (weights == w[rows[i], cols[i]])
                    j = next(
                        (
                            j
                            for j in matches.nonzero().flatten().tolist()
                            if j not in used
                        ),
                        None,
                    )
                    require(j is not None, "dispatch payload")
                    used.add(j)
                    order.append(j)
                y[rows, cols] = ret[section][order]
            else:
                y[rows, cols] = ret[section]
            consumed[rows, cols] = True
            cursor += count
        require(cursor == len(ret), "unused F rows")
        # Reproduce the actual local accumulation order and BF16 cast.
        partial = torch.zeros_like(f["received"], dtype=torch.float32)
        term = ret.float() if weighted_ffn else ret.float() * f["coeff"][:, None]
        partial.index_add_(0, f["rows"], term)
        hi = partial.bfloat16()
        if mode == "ffn_precise":
            lo = (partial - hi.float()).bfloat16()
            layers = [torch.zeros_like(hi)] * 4
            layers[owner * 2 : owner * 2 + 2] = [hi, lo]
            require(
                len(f["planes"]) == 4
                and all(
                    torch.equal(x, y) for x, y in zip(layers, f["planes"], strict=True)
                ),
                "combine planes",
            )
        else:
            require(torch.equal(hi, f["partial"]), "pre-combine accumulation")
        require(torch.equal(f["combined"], f["routed"]), "combine to runner")
    require(consumed.all(), "missing route")
    weighted = y.float() if weighted_ffn else y.float() * w.unsqueeze(-1)
    partials = []
    for owner in range(2):
        local = torch.zeros_like(x, dtype=torch.float32)
        for expert in ids[ids // 128 == owner].unique(sorted=True):
            r, c = torch.where(ids == expert)
            local[r] += weighted[r, c]
        hi = local.bfloat16()
        if mode == "ffn_precise":
            partials.append(hi.float() + (local - hi.float()).bfloat16().float())
        else:
            partials.append(hi)
    replay = (partials[0] + partials[1]).bfloat16()
    require(
        torch.equal(replay, torch.cat([f["combined"] for f in frames])),
        "combine replay",
    )
    return y.chunk(2), weighted.chunk(2)


def aligned(frame, values):
    order = frame["experts"].argsort(1)
    if values.ndim == 3:
        order = order.unsqueeze(2).expand_as(values)
    return values.gather(1, order)


def compare(root, candidate, stages):
    records = []
    for step in range(len(PREFIX) + 1):
        count = 1 if step == 0 else stages
        native = load_step(root / "nr", 0, step, 1)
        plain = load_step(root / "n", 0, step, 1)
        require(
            torch.equal(native["logits"], plain["logits"]),
            "shadow changed native logits",
        )
        eager = [load_step(root / "e", r, step, 1) for r in range(2)]
        eager_y, eager_w = unpack(root / "e", [a["stages"][0] for a in eager], 0)
        data = [load_step(root / candidate, r, step, count) for r in range(2)]
        if count > 1 and (root / "same").is_dir():
            intervention = load_step(root / "same", 0, step, 1)
        for stage in range(count):
            frames = [a["stages"][stage] for a in data]
            ys, weighted = unpack(root / candidate, frames, stage)
            for rank, f in enumerate(frames):

                def part(t, count=count, stage=stage):
                    return t.chunk(count)[stage]

                ref = {k: part(v) for k, v in native["stages"][0].items()}
                kind = (
                    "unweighted"
                    if f.get("aggregation", "attention") == "attention"
                    else "weighted"
                )
                base = {
                    k: part(v) for k, v in eager[rank]["stages"][0].items() if k in ref
                }
                rec = {
                    "step": step,
                    "stage": stage,
                    "rank": rank,
                    "rows": f["ids"].numel(),
                }
                for label, other, logits in [
                    ("native", ref, native["logits"]),
                    ("eager", base, eager[rank]["logits"]),
                ]:
                    m = {}
                    for key in fields():
                        if key in ("experts", "weights", "logits"):
                            continue
                        m[key] = metric(other[key], f[key])
                    m["logits"] = metric(part(logits), part(data[rank]["logits"]))
                    m["argmax"] = int(
                        (
                            part(logits).argmax(-1)
                            != part(data[rank]["logits"]).argmax(-1)
                        ).sum()
                    )
                    m["routes"] = int(
                        (
                            other["experts"].sort().values != f["experts"].sort().values
                        ).sum()
                    )
                    m["weights"] = metric(
                        aligned(other, other["weights"]), aligned(f, f["weights"])
                    )
                    source = (
                        other[kind]
                        if label == "native"
                        else part(
                            eager_y[rank]
                            if kind == "unweighted"
                            else eager_w[rank].bfloat16()
                        )
                    )
                    m["expert"] = metric(aligned(other, source), aligned(f, ys[rank]))
                    rec[label] = m
                w = weighted[rank]
                rec["weighted"] = metric(
                    aligned(ref, ref["weighted"]), aligned(f, w.bfloat16())
                )
                single = w.sum(1).bfloat16()
                rounded = w.bfloat16().float().sum(1).bfloat16()
                rec["native_sum"] = metric(
                    ref["routed"], ref["weighted"].float().sum(1).bfloat16()
                )
                rec["native_vs_single"] = metric(ref["routed"], single)
                rec["native_vs_rounded"] = metric(ref["routed"], rounded)
                rec["partition"] = metric(single, f["combined"])
                rec["top2"] = {}
                if stage == 0 and rank == 0:
                    for tag, out in [
                        ("native", native),
                        ("eager", eager[rank]),
                        ("candidate", data[rank]),
                    ]:
                        rec["top2"][tag] = (
                            out["logits"][0, [41254, 78995]].float().tolist()
                        )
                if count > 1:
                    directory = root / "chunks" / f"s{count}-{stage}"
                    small = read(directory / f"a0-{step}.pt")
                    small_f = small["stages"][0]
                    prefill = read(directory / "a0-0.pt")["stages"][0]
                    prompt = torch.tensor(PROMPTS).chunk(count)[stage].flatten()
                    require(torch.equal(prefill["ids"], prompt), "chunk prompt order")
                    for k in ("ids", "positions"):
                        require(torch.equal(small_f[k], f[k]), f"chunk {k}")
                    same = {}
                    for key in fields():
                        if key not in ("experts", "weights", "logits"):
                            same[key] = metric(small_f[key], f[key])
                    same["routes"] = int(
                        (
                            small_f["experts"].sort().values
                            != f["experts"].sort().values
                        ).sum()
                    )
                    same["weights"] = metric(
                        aligned(small_f, small_f["weights"]), aligned(f, f["weights"])
                    )
                    same["expert"] = metric(
                        aligned(small_f, small_f[kind]), aligned(f, ys[rank])
                    )
                    same["weighted"] = metric(
                        aligned(small_f, small_f["weighted"]), aligned(f, w.bfloat16())
                    )
                    same["logits"] = metric(small["logits"], part(data[rank]["logits"]))
                    same["argmax"] = int(
                        (
                            small["logits"].argmax(1)
                            != part(data[rank]["logits"]).argmax(1)
                        ).sum()
                    )
                    same["native_sum"] = metric(
                        small_f["routed"], small_f["weighted"].float().sum(1).bfloat16()
                    )
                    same["native_vs_single"] = metric(small_f["routed"], single)
                    same["native_vs_rounded"] = metric(small_f["routed"], rounded)
                    rec["matched"] = same
                    if not stage and not rank:
                        rec["top2"]["matched"] = (
                            small["logits"][0, [41254, 78995]].float().tolist()
                        )
                    if (root / "same").is_dir():
                        z = intervention["stages"][0]
                        for key in ("L3.mlp_in", "L3.residual", "ids", "positions"):
                            require(
                                torch.equal(part(z[key]), f[key]), f"intervention {key}"
                            )
                        require(
                            torch.equal(
                                part(z["experts"]).sort().values,
                                f["experts"].sort().values,
                            ),
                            "intervention routes",
                        )
                        control = {}
                        for key in ("weights", kind):
                            actual = f["weights"] if key == "weights" else ys[rank]
                            control[key] = metric(
                                part(aligned(z, z[key])), aligned(f, actual)
                            )
                        for key in ("shared", "routed"):
                            control[key] = metric(part(z[key]), f[key])
                        for key in ("fused_qkv_a_proj", "q_b_proj", "o_proj"):
                            control[key] = metric(
                                part(z[key]), part(z[f"{key}_{count}"])
                            )
                        control["projection_replay"] = metric(
                            part(z[f"o_proj_{count}"]), f["L0.attn"]
                        )
                        control["logits"] = metric(
                            part(intervention["logits"]), part(data[rank]["logits"])
                        )
                        control["argmax"] = int(
                            (
                                part(intervention["logits"]).argmax(1)
                                != part(data[rank]["logits"]).argmax(1)
                            ).sum()
                        )
                        rec["intervention"] = control
                records.append(rec)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("stages", type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.candidate, args.stages)))

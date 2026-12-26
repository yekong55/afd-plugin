# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Compare isolated four-layer BF16 GLM traces."""

import argparse
import json
from pathlib import Path

import torch


def fields():
    for i in range(4):
        for key in ("attn_in", "attn", "mlp_in"):
            yield f"L{i}.{key}"
        if i == 3:
            yield from ("gate", "experts", "weights", "shared", "routed")
        yield f"L{i}.mlp"
        yield f"L{i}.residual"
    yield from ("final_norm", "logits")


def load(directory, steps):
    paths = list(directory.glob("*.pt"))
    if len(paths) != steps or len({p.stem.split("-")[0] for p in paths}) != 1:
        raise ValueError(f"{directory}: expected one worker with {steps} steps")
    worker = paths[0].stem.split("-")[0]
    for step in range(steps):
        yield torch.load(
            directory / f"{worker}-{step}.pt", map_location="cpu", weights_only=True
        )


def compare(ref, actual, limit=0.02):
    for key in ("ids", "positions"):
        if not torch.equal(ref[key], actual[key]):
            raise ValueError(f"Input mismatch: {key}")
    rows = ref["ids"].numel()
    result = {}
    for key in fields():
        a, b = ref[key], actual[key]
        if (
            a.shape != b.shape
            or a.ndim != 2
            or a.shape[0] != (1 if key == "logits" else rows)
        ):
            raise ValueError(f"{key}: unexpected shapes {a.shape}, {b.shape}")
        width = {"experts": 8, "weights": 8, "gate": 256, "logits": 154880}.get(
            key, 6144
        )
        if a.shape[1] != width:
            raise ValueError(f"{key}: expected width {width}")
        if key == "experts":
            if (
                a.is_floating_point()
                or b.is_floating_point()
                or (a < 0).any()
                or (a >= 256).any()
                or (b < 0).any()
                or (b >= 256).any()
            ):
                raise ValueError("Expected Top-8 routing")
            x, y = a.sort().values, b.sort().values
            if (x[:, 1:] == x[:, :-1]).any() or (y[:, 1:] == y[:, :-1]).any():
                raise ValueError("Duplicate expert ID")
            bad = (x != y).any(1).nonzero().flatten().tolist()
            result[key] = {"ok": not bad, "mismatch_rows": bad}
            continue
        if key == "weights":
            a = a.gather(1, ref["experts"].argsort())
            b = b.gather(1, actual["experts"].argsort())
        a, b = a.float(), b.float()
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"{key}: nonfinite data")
        delta = b - a
        errors = delta.norm(dim=1) / a.norm(dim=1).clamp_min(1e-12)
        ok = bool((errors <= limit).all())
        if key == "weights":
            ok = result["experts"]["ok"] and torch.allclose(a, b, rtol=1e-5, atol=1e-6)
        if key == "logits":
            ok = ok and torch.equal(a.argmax(1), b.argmax(1))
        result[key] = {
            "ok": ok,
            "max_abs": delta.abs().max().item(),
            "max_rel_l2": errors.max().item(),
            "row": int(errors.argmax()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    reports = [
        compare(x, y)
        for x, y in zip(
            load(args.reference, args.steps),
            load(args.candidate, args.steps),
            strict=True,
        )
    ]
    print(json.dumps(reports, indent=2))
    if any(not item["ok"] for r in reports for item in r.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Replay GLM traces on CPU. This is not an RDMA or GPU latency benchmark."""

import argparse
import json
from pathlib import Path

import torch

from tests.gpu.stepmesh_serve_audit import aligned, load_step, metric, unpack
from tests.gpu.stepmesh_serve_fixed import PREFIX


def logit_metrics(reference, f, outputs, step, norm, head, original):
    # The four-layer trace records the post-scale shared and routed branches.
    hidden = []
    for v in outputs:
        x = ((v + f["shared"]) + f["L3.residual"]).float()
        z = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        hidden.append((z * norm).bfloat16())
    rows = slice(6, None, 7) if step == 0 else slice(None)
    batch = [reference["final_norm"][rows], f["final_norm"][rows]]
    batch.extend(h[rows] for h in hidden)
    logits = torch.nn.functional.linear(torch.cat(batch), head).float().chunk(5)
    return dict(
        cpu_vs_gpu=metric(original, logits[0]),
        norm_check=metric(f["final_norm"], hidden[0]),
        baseline_check=metric(logits[1], logits[2]),
        logits=[metric(logits[0], v) for v in logits[2:]],
        flips=[int((logits[0].argmax(1) != v.argmax(1)).sum()) for v in logits[2:]],
    )


def frame_sizes(f, rank, stage):
    """Round-trip both layouts through the connector's real CPU Slot codec.

    Use recorded unweighted replies for checking lengths only. Both
    algorithms return the same shape and dtype.
    """
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    totals = []
    width = f["received"].size(1)
    for weighted in (False, True):
        offset = 0
        total = 0
        for peer in range(2):
            counts = tuple(f["counts"][64 * peer : 64 * (peer + 1)])
            rows = sum(counts)
            slot = Slot(
                max(rows, 1),
                width,
                torch.device("cpu"),
                stage,
                128 * rank + 64 * peer,
                256,
                64,
                weighted=weighted,
            )
            tag = slot.tag(f["seq"], 3, rows, counts)
            sl = slice(offset, offset + rows)
            x = f["received"][f["rows"][sl]]
            w = f["coeff"][sl]
            frame = slot.pack_request(
                tag, list(x.split(counts)), list(w.split(counts)) if weighted else None
            )
            rx = slot.rx[: frame.numel()]
            rx.copy_(frame)
            parsed, hidden, coeff = slot.unpack_request(rx, tag.sequence, 3)
            if parsed != tag or not torch.equal(hidden, x):
                raise ValueError("hidden frame mismatch")
            if weighted and not torch.equal(coeff, w[:, None]):
                raise ValueError("weight trailer mismatch")
            reply = slot.pack(tag, f["returned"][sl])
            total += frame.numel() + reply.numel()
            offset += rows
        totals.append(total)
    if totals[1] - totals[0] != 4 * sum(f["counts"]):
        raise ValueError("weight traffic mismatch")
    return [*totals, totals[1]]


def replay(root, mode, stages, weights):
    records = []
    for step in range(len(PREFIX) + 1):
        snapshots = []
        count = stages if step else 1
        reference = load_step(root / "nr", 0, step, 1)["stages"][0]
        same = load_step(root / ("same" if count > 1 else "nr"), 0, step, 1)["stages"][
            0
        ]
        data = [load_step(root / mode, r, step, count) for r in range(2)]
        for stage in range(count):
            frames = [d["stages"][stage] for d in data]
            y, _ = unpack(root / mode, frames, stage)
            for rank, f in enumerate(frames):
                sl = slice(stage * len(f["ids"]), (stage + 1) * len(f["ids"]))
                ids = f["experts"].sort().values
                assert torch.equal(ids, same["experts"][sl].sort().values)
                assert torch.equal(f["L3.mlp_in"], same["L3.mlp_in"][sl])
                assert torch.equal(
                    aligned(f, y[rank]), aligned(same, same["unweighted"])[sl]
                )
                w = aligned(f, f["weights"])
                w_ref = aligned(same, same["weights"])[sl]
                fused = aligned(same, same["weighted"])[sl]
                parts = []
                for owner in range(2):
                    partial = torch.zeros_like(f["routed"], dtype=torch.float32)
                    for column in range(ids.size(1)):
                        mask = ids[:, column] // 128 == owner
                        partial[mask] += fused[mask, column].float()
                    parts.append(partial)
                # Simulate owner-isolated high and low BF16 planes.
                hi = [x.bfloat16() for x in parts]
                precise = sum(
                    h.float() + (x - h.float()).bfloat16().float()
                    for x, h in zip(parts, hi, strict=True)
                ).bfloat16()
                outputs = [f["routed"], hi[0] + hi[1], precise]
                if rank == 0:
                    snapshots.append((f, outputs))
                rows = sum(f["counts"])
                sizes = frame_sizes(f, rank, stage)
                records.append(
                    dict(
                        step=step,
                        stage=stage,
                        rank=rank,
                        routes=rows,
                        weight_delta=metric(w_ref, w),
                        stepmesh_bytes=sizes,
                        owner_bytes=f["partial"].numel() * 2,
                        same_input=[metric(same["routed"][sl], v) for v in outputs],
                        native=[metric(reference["routed"][sl], v) for v in outputs],
                    )
                )
        if weights is not None:
            merged = {
                k: torch.cat([x[k] for x, _ in snapshots])
                for k in ("shared", "L3.residual", "final_norm")
            }
            outputs = [
                torch.cat(parts)
                for parts in zip(*(o for _, o in snapshots), strict=True)
            ]
            original = load_step(root / "nr", 0, step, 1)["logits"]
            records[-1]["dp0_head"] = logit_metrics(
                reference, merged, outputs, step, *weights, original
            )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--bf16", type=Path)
    args = parser.parse_args()
    weights = None
    if args.bf16:
        from safetensors.torch import load_file

        weights = (
            load_file(args.bf16 / "model-norm.safetensors")["model.norm.weight"],
            load_file(args.bf16 / "model-lm_head.safetensors")["lm_head.weight"],
        )
    torch.set_num_threads(2)
    for stages, mode in enumerate(("e", "b2", "b3", "b4"), 1):
        data = replay(args.root, mode, stages, weights)
        print(json.dumps(data), flush=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Inspect a saved GLM 2A4F step without CUDA, RDMA, or live workers.

Run python -m tests.gpu.stepmesh_debug_token DIRECTORY --step 2 --pdb.
Row is local to the specified microbatch. The six-tensor handle layout is
specific to DeepEP 1.2.1 intranode dispatch.
"""

import argparse
from pathlib import Path

import torch

from tests.gpu.stepmesh_serve_audit import read, require, unpack


def inspect_stage(directory, step, stage):
    frames = [
        read(directory / f"a{rank}-{step}.pt")["stages"][stage] for rank in range(2)
    ]
    packets = {}
    origins = {}
    offsets = {}
    for owner, frame in enumerate(frames):
        require("handle" in frame, "trace lacks handle; rerun with extended capture")
        prefix, _, _, src, _, _ = frame["handle"]
        require(prefix.shape == (2, 2), "expected EP2 intranode handle")
        start = 0
        for rank, source in enumerate(frames):
            end = int(prefix[rank, owner])
            rows = src[start:end].long()
            require(start <= end <= len(src), "bad source segment")
            mask = source["handle"][4][:, owner]
            require(
                torch.equal(rows.sort().values, torch.where(mask)[0]), "source mask"
            )
            local = source["experts"][rows].long() - 128 * owner
            active = (local >= 0) & (local < 128)
            expected = torch.where(active, local, -1)
            require(
                torch.equal(frame["local_ids"][start:end], expected), "dispatch IDs"
            )
            require(
                torch.equal(
                    frame["local_weights"][start:end][active],
                    source["weights"][rows][active],
                ),
                "dispatch weights",
            )
            require(
                torch.equal(frame["received"][start:end], source["L3.mlp_in"][rows]),
                "dispatch source row",
            )
            for j, row in enumerate(rows.tolist(), start):
                origins[owner, rank, row] = j
            start = end
        require(start == len(src) == len(frame["received"]), "dispatch row count")
        for peer in range(2):
            f = owner * 2 + peer
            packet = read(directory / f"f{f}-{stage}-{frame['seq']}.pt")
            packets[f] = packet
            if not len(packet["x"]):
                continue
            ids = packet["global_ids"].flatten().long()
            mapping = packet["expert_map"]
            counts = torch.tensor(packet["counts"])
            slots = torch.arange(64).repeat_interleave(counts)
            require(torch.equal(ids, slots + f * 64), "global kernel IDs")
            require(torch.equal(mapping[ids], slots), "kernel expert_map")
            cursor = 0
            for slot, count in enumerate(counts.tolist()):
                expert = 64 * f + slot
                dispatched = torch.where(frame["local_ids"] == expert % 128)[0]
                require(len(dispatched) == count, "slot rows")
                for index, recv_row in enumerate(dispatched.tolist(), cursor):
                    offsets[expert, recv_row] = index
                cursor += count
    # Also audit actual StepMesh frames, A partials and inverse reduction.
    unpack(directory, frames, stage)
    return frames, packets, origins, offsets


def show(directory, step, stage, rank, row, interactive=False):
    frames, packets, origins, offsets = inspect_stage(directory, step, stage)
    source = frames[rank]
    require(source["aggregation"] in ("attention", "ffn"), "expected one Combine plane")
    require(0 <= row < len(source["ids"]), "row outside this microbatch")
    print(
        f"A{rank} step={step} stage={stage} row={row} id={source['ids'][row].item()} "
        f"position={source['positions'][row].item()}"
    )
    print(
        "k     exp      weight    owner  recv_row  A_slot  F  expert_map  F_row   norm"
    )
    for k, expert in enumerate(source["experts"][row].tolist()):
        owner, slot = divmod(expert, 128)
        f = expert // 64
        recv_row = origins[owner, rank, row]
        f_row = offsets[expert, recv_row]
        packet = packets[f]
        expert_map = packet["expert_map"]
        local = int(expert_map[expert])
        weight = float(source["weights"][row, k])
        output = packet["y"][f_row]
        print(
            f"{k:4} {expert:7} {weight:9.6f} {owner:7} {recv_row:9} {slot:7} "
            f"{f:2} {local:11} {f_row:6} {output.float().norm():8.4f}"
        )
        if interactive:
            breakpoint()
    partials = [
        frames[o]["partial"][origins[o, rank, row]]
        for o in range(2)
        if (o, rank, row) in origins
    ]
    combined = source["combined"][row]
    require(torch.equal(sum(partials), combined), "selected token combine")
    print("Combine OK; first eight BF16 values", combined[:8].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--step", type=int, choices=range(4), default=2)
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--rank", type=int, choices=(0, 1), default=0)
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--pdb", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    show(args.directory, args.step, args.stage, args.rank, args.row, args.pdb)

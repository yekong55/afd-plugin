"""Experimental GPU seam, not a registered vLLM plugin. See README before use.

One fserver_lib process group per A: worker 0, servers 0..15, group size 1.
Initialize fserver_lib and CUDA in the caller. This prototype uses a single
eager stream and host fences. Never continue an exchange after a failure.
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import fserver_lib as mesh

WIDTH = 6144
FANOUT = 16
NUM_EXPERTS = 256
HEADER = 64
MAGIC = 0x474C4D35
WARMUP = -1


def topology(role, rank):
    expect = dict(DMLC_ROLE=role, DMLC_NUM_WORKER="1", DMLC_GROUP_SIZE="1",
                  DMLC_NUM_SERVER="16", STEPMESH_GPU="0", DMLC_NODE_RANK=str(rank))
    for key, value in expect.items():
        if os.environ.get(key) != value:
            raise ValueError(f"require {key}={value} for this experiment")
    if torch.cuda.current_device() != 0:
        raise ValueError("use a single visible GPU at logical device 0")


def frame(cap):
    if not 0 < cap < (2**31 - HEADER) // (2*WIDTH):
        raise ValueError("invalid row capacity")
    return torch.zeros(HEADER + 2*WIDTH*cap, dtype=torch.uint8, device="cuda")


def payload(buf, n):
    return buf[HEADER:HEADER+n*WIDTH*2].view(torch.bfloat16).view(n, WIDTH)


def tag(seq, layer, stage, expert, n):
    return [MAGIC, 1, seq, layer, stage, expert, n, WIDTH]


def header(buf):
    return buf[:HEADER].view(torch.int64).tolist()


def keys(stage):
    base = 1024 + stage*32
    return list(range(base, base+16)), list(range(base+16, base+32))


@dataclass
class Ticket:
    request: int
    tags: list
    src: list
    dst: list


class DirectedLane:
    """StepMesh transport only. Warm one full-capacity frame per peer first."""
    def __init__(self, a_rank, stage, capacity):
        topology("worker", 0)
        if not 0 <= a_rank < FANOUT or stage < 0:
            raise ValueError("invalid A rank or lane")
        self.a, self.stage, self.cap = a_rank, stage, capacity
        self.tx = [frame(capacity) for _ in range(FANOUT)]
        self.rx = [frame(capacity) for _ in range(FANOUT)]
        self.active = None
        self.seq = -2

    def warmup(self):
        self.send(-1, WARMUP, [payload(b, self.cap).zero_() for b in self.tx])
        self.recv()

    def send(self, seq, layer, parts):
        if self.active is not None or seq <= self.seq or len(parts) != FANOUT:
            raise RuntimeError("invalid lane reuse, sequence or fanout")
        warm = self.seq == -2
        if not ((warm and seq == -1 and layer == WARMUP) or
                (not warm and seq >= 0 and 3 <= layer < 78)):
            raise ValueError("warm each lane first, then serve MoE layers 3..77")
        tags, src, dst = [], [], []
        for j, (x, tx, rx) in enumerate(zip(parts, self.tx, self.rx)):
            n = x.size(0)
            if (x.shape != (n, WIDTH) or x.device != tx.device or
                x.dtype != torch.bfloat16 or n > self.cap or (warm and n != self.cap)):
                raise ValueError(f"bad BF16 shard or overflow at slot {j}: {x.shape}")
            meta = tag(seq, layer, self.stage, self.a*FANOUT+j, n)
            tags.append(meta)
            tx[:HEADER].view(torch.int64).copy_(torch.tensor(meta, dtype=torch.int64))
            if n and not warm:
                payload(tx, n).copy_(x)
            length = HEADER + 2*n*WIDTH
            src.append(tx[:length])
            dst.append(rx[:length])
        # Conservative GPU/host handoff. No CUDA Graph or overlap claim.
        torch.cuda.synchronize()
        p, q = keys(self.stage)
        ticket = mesh.push_pull(src, p, dst, q, need_event=True, sharded=True)
        self.active = Ticket(ticket, tags, src, dst)
        self.seq = seq

    def recv(self, timeout_ms=60000):
        t = self.active
        if t is None:
            raise RuntimeError("no outstanding request")
        mesh.wait(t.request, timeout_ms)
        torch.cuda.synchronize()
        rows = []
        for buf, expected in zip(t.dst, t.tags):
            if header(buf) != expected:
                raise RuntimeError(f"reply mismatch: expected {expected}")
            rows.append(payload(buf, expected[6]))
        # Copy out before the next RDMA write can reuse these addresses.
        out = torch.cat(rows, dim=0)
        torch.cuda.synchronize()
        self.active = None
        return out


class RemoteMoE:
    """One instance per XBO stage. ep is a DeepEP EPBuffer on the A-only EP16 group."""
    def __init__(self, ep, lane):
        self.ep = ep
        self.lane = lane
        self.pending = None

    def send(self, seq, layer, x, ids, weights):
        import deep_ep
        if self.pending is not None:
            raise RuntimeError("combine the previous exchange first")
        if (x.ndim != 2 or x.size(1) != WIDTH or x.dtype != torch.bfloat16 or
            ids.shape != (x.size(0), 8) or weights.shape != ids.shape):
            raise ValueError("expected BF16 [tokens,6144] and top-8 routes")
        # Input weights are normalized and do NOT contain the GLM gain.
        idx = ids.to(deep_ep.topk_idx_t).contiguous()
        w = weights.float().contiguous()
        rows, _, recv_w, handle, event = self.ep.dispatch(
            x.contiguous(), topk_idx=idx, topk_weights=w, num_experts=NUM_EXPERTS,
            do_expand=True, expert_alignment=1, do_cpu_sync=True,
            async_with_compute_stream=False, defer_epilogue=False)
        counts = list(handle.num_recv_tokens_per_expert_list)
        if (len(counts) != FANOUT or sum(counts) != rows.size(0)
                or recv_w.numel() != rows.size(0)):
            raise RuntimeError("unexpected expanded layout")
        self.pending = (handle, recv_w, idx, w, event, rows)
        self.lane.send(seq, layer, rows.split(counts, dim=0))

    def recv(self, shared_output):
        if self.pending is None:
            raise RuntimeError("missing dispatch")
        handle, recv_w, *_ = self.pending
        y = self.lane.recv()
        weighted = (y.float() * recv_w.reshape(-1, 1)).bfloat16()
        out, _, _ = self.ep.combine(weighted, handle=handle,
                                    async_with_compute_stream=False)
        result = (out.float() * 2.5 + shared_output.float()).bfloat16()
        torch.cuda.synchronize()
        self.pending = None
        return result


class ExpertService:
    """Owns one fixed global expert number across all sparse layers.

    run(layer_id, global_expert_id, bf16_rows) returns unweighted BF16 rows.
    Buffer references must live through mesh.stop().
    """
    def __init__(self, global_expert, lanes, capacity, run):
        if not 0 <= global_expert < NUM_EXPERTS or lanes < 1:
            raise ValueError("bad expert or lane count")
        slot = global_expert % FANOUT
        topology("server", slot)
        self.e, self.run, self.cap = global_expert, run, capacity
        self.src = [frame(capacity) for _ in range(lanes)]
        self.dst = [frame(capacity) for _ in range(lanes)]
        self.seq = [-2] * lanes
        for i, buf in enumerate(self.src):
            mesh.register_recv_buffer(buf, [0], [keys(i)[0][slot]])

    def serve_one(self):
        batch = mesh.get_batch()
        if len(batch) != 1:
            raise RuntimeError("one A per fabric expected")
        handler, tensors, push_keys = batch[0]
        if len(tensors) != 1 or tensors[0].dtype != torch.uint8:
            raise RuntimeError("expected one byte frame")
        buf = tensors[0]
        if buf.ndim != 1 or buf.numel() < HEADER:
            raise RuntimeError("invalid buffer")
        meta = header(buf)
        _, _, seq, layer, stage, e, n, _ = meta
        if not (0 <= stage < len(self.seq) and e == self.e and 0 <= n <= self.cap
                and push_keys == [keys(stage)[0][e % FANOUT]]
                and seq > self.seq[stage] and meta == tag(seq, layer, stage, e, n)
                and buf.numel() == HEADER + 2*n*WIDTH):
            raise RuntimeError(f"invalid or stale request {meta}")
        reply = self.dst[stage][:buf.numel()]
        reply[:HEADER].copy_(buf[:HEADER])
        if self.seq[stage] == -2:
            if (seq, layer, n) != (-1, WARMUP, self.cap):
                raise RuntimeError("full-capacity warmup required")
            reply[HEADER:].zero_()
        elif not 3 <= layer < 78:
            raise RuntimeError("invalid remote layer")
        elif n:
            out = self.run(layer, e, payload(buf, n))
            if out.shape != (n, WIDTH) or out.dtype != torch.bfloat16:
                raise RuntimeError("expert output must preserve BF16 row shape")
            payload(reply, n).copy_(out)
        torch.cuda.synchronize()
        mesh.respond([reply], handler, need_event=True)
        self.seq[stage] = seq

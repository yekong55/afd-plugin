"""Finite Linux GPU test. Launch roles externally, see README. No model weights."""
import os
import torch
import torch.distributed as dist
import fserver_lib as mesh
from bridge import DirectedLane, ExpertService, RemoteMoE, WIDTH

# Each A fabric uses one scheduler and 16 servers. 'fabric' tests one star.
# 'ep' also connects the 16 A workers via an independent torch process group.
MODE = os.environ.get("TEST_MODE", "fabric")
STEPS = 3
CAP = 32


def toy(layer, e, x):
    return x + ((e % 13) - 6) + (layer - 3)


def fabric_test(lane):
    for s in range(STEPS):
        parts = [torch.full(((s*11 + j) % (CAP+1), WIDTH), j + s,
                            device="cuda", dtype=torch.bfloat16) for j in range(16)]
        lane.send(s, s+3, parts)
        out = lane.recv()
        ref = torch.cat([toy(s+3, lane.a*16+j, x) for j, x in enumerate(parts)])
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


def ep_test(lane):
    from deep_ep import EPBuffer
    dist.init_process_group(backend="nccl", rank=lane.a, world_size=16)
    ep = EPBuffer(dist.group.WORLD, num_max_tokens_per_rank=128, hidden=WIDTH,
                  num_topk=8, num_experts=256, use_fp8_dispatch=False)
    bridge = RemoteMoE(ep, lane)
    # Two tokens per source, 32 global. All experts see one row in step
    # zero, eight hot experts see 32 in step one, then a nonlocal permutation.
    tokens = torch.arange(lane.a*2, lane.a*2+2, device="cuda")
    x = tokens[:, None].expand(2, WIDTH).contiguous().bfloat16()
    shared = torch.full_like(x, 1)
    for s in range(STEPS):
        ids = tokens[:, None] * 8 + torch.arange(8, device="cuda")[None, :]
        if s == 1:
            ids = ids % 8
        if s == 2:
            ids = (ids * 17 + 23) % 256
        w = torch.full_like(ids, 0.125, dtype=torch.float32)
        bridge.send(s, 3+s, x, ids, w)
        y = bridge.recv(shared)
        ref = ((x.float() + ((ids % 13).float()-6).mean(1, keepdim=True) + s)
               * 2.5 + shared.float()).bfloat16()
        torch.testing.assert_close(y, ref, rtol=0, atol=0)
    dist.barrier()
    del bridge, ep
    dist.destroy_process_group()


@torch.no_grad()
def start():
    if MODE not in ("fabric", "ep"):
        raise ValueError("TEST_MODE must be fabric or ep")
    role = os.environ["DMLC_ROLE"]
    a = int(os.environ["A_OWNER"])
    if role not in ("worker", "server", "scheduler") or not 0 <= a < 16:
        raise ValueError("bad role or A_OWNER")
    if role != "scheduler":
        torch.cuda.set_device(0)
    mesh.init()
    if role == "server":
        slot = int(os.environ["DMLC_NODE_RANK"])
        if not 0 <= slot < 16:
            raise ValueError("bad F slot")
        server = ExpertService(16*a + slot, 1, CAP, toy)
        mesh.barrier(True, True)
        for _ in range(1 + STEPS):
            server.serve_one()
    elif role == "worker":
        lane = DirectedLane(a, 0, CAP)
        mesh.barrier(True, True)
        lane.warmup()
        (ep_test if MODE == "ep" else fabric_test)(lane)
        print("verified", MODE, "owner", a, flush=True)
    mesh.stop()


if __name__ == "__main__":
    start()

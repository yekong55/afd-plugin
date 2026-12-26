# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""In-memory network peers for StepMesh protocol and DeepEP layout tests."""

from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Barrier, Event
from types import SimpleNamespace

import torch

TIMEOUT = 10


class MeshGroup:
    """One A and two independent FFN endpoints. Buffers alias registered slots."""

    def __init__(self):
        self.servers = [Server(), Server()]
        self.sync = Barrier(3, timeout=TIMEOUT)
        for server in self.servers:
            server.barrier = self.barrier

    def barrier(self, servers, workers):
        self.sync.wait()

    def push_pull(self, src, p, dst, q, *, need_event, server_rank):
        server = self.servers[server_rank]
        [key] = p
        [data] = src
        [output] = dst
        [pull_key] = q
        assert key != pull_key and need_event
        frame = server.buffers[key][: data.numel()]
        frame.copy_(data)
        done = Event()
        server.incoming.put(((output, done), [frame], [key]))
        return done

    def wait(self, done, timeout_ms):
        if not done.wait(min(TIMEOUT, timeout_ms / 1000)):
            raise TimeoutError("missing expert reply")

    def stop(self):
        pass


class Server:
    def __init__(self):
        self.buffers = {}
        self.incoming = Queue()

    def register_recv_buffer(self, buf, workers, keys):
        [key] = keys
        assert workers == [0] and key not in self.buffers
        self.buffers[key] = buf

    def get_batch(self):
        return [self.incoming.get(timeout=TIMEOUT)]

    def respond(self, tensors, handler, *, need_event):
        output, done = handler
        [reply] = tensors
        assert reply.shape == output.shape and need_event
        output.copy_(reply)
        done.set()

    def stop(self):
        pass


class EPGroup:
    def __init__(self, size=2):
        self.size = size
        self.sync = Barrier(size, timeout=TIMEOUT)
        self.inputs = {}
        self.outputs = {}


class Buffer:
    """Model the 1.2.1 normal API. Keep only one row per token/destination."""

    def __init__(self, group, rank):
        self.group = group
        self.rank = rank

    def get_dispatch_layout(self, ids, num_experts):
        counts = torch.bincount(ids[ids >= 0], minlength=num_experts)
        fanout = num_experts // self.group.size
        mask = torch.stack(
            [(ids // fanout == i).any(1) for i in range(self.group.size)], dim=1
        )
        return mask.sum(0), None, counts, mask, None

    def dispatch(
        self,
        x,
        *,
        num_tokens_per_rank,
        num_tokens_per_rdma_rank,
        is_token_in_rank,
        num_tokens_per_expert,
        topk_idx,
        topk_weights,
        expert_alignment,
        async_finish,
    ):
        self.group.inputs[self.rank] = (x, topk_idx, topk_weights, is_token_in_rank)
        self.group.sync.wait()
        parts, routes, weights, origins = [], [], [], []
        fanout = num_tokens_per_expert.numel() // self.group.size
        for source in reversed(range(self.group.size)):
            data, ids, w, mask = self.group.inputs[source]
            rows = torch.where(mask[:, self.rank])[0].flip(0)
            local = ids[rows] - fanout * self.rank
            active = (local >= 0) & (local < fanout)
            parts.append(data[rows])
            routes.append(torch.where(active, local, -1))
            weights.append(torch.where(active, w[rows], 0))
            origins.append((source, rows))
        ids = torch.cat(routes)
        counts = [(ids == i).sum().item() for i in range(fanout)]
        handle = (x.shape, tuple(origins))
        self.group.sync.wait()
        return torch.cat(parts), ids, torch.cat(weights), counts, handle, None

    def combine(self, x, *, handle, async_finish):
        shape, origins = handle
        self.group.outputs[self.rank] = (x, origins)
        self.group.sync.wait()
        out = x.new_zeros(shape)
        for dest in range(self.group.size):
            data, origins = self.group.outputs[dest]
            offset = 0
            for source, rows in origins:
                if source == self.rank:
                    out[rows] += data[offset : offset + len(rows)]
                offset += len(rows)
        self.group.sync.wait()
        return out, None, None

    def destroy(self):
        pass


def config(ffn, rank, lanes=2):
    role = "ffn" if ffn else "attention"
    afd = dict(
        connector="StepMeshAFDConnector",
        role=role,
        num_attention_ranks=2,
        num_ffn_ranks=4,
        compute_gate_on_attention=True,
        connector_extra_config={"num_lanes": lanes},
    )
    return SimpleNamespace(
        additional_config={"afd": afd},
        parallel_config=SimpleNamespace(
            data_parallel_rank=rank,
            data_parallel_size=4 if ffn else 2,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        device_config=SimpleNamespace(device=torch.device("cpu")),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=8),
            dtype=torch.bfloat16,
            get_num_experts=lambda: 4,
            get_num_experts_per_tok=lambda: 2,
        ),
    )


def parallel(function, peers):
    with ThreadPoolExecutor(max_workers=len(peers)) as pool:
        return list(pool.map(function, peers))

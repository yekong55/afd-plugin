"""Run with Python 3.10+ (stdlib). In-process protocol oracle, no device libraries."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import fsum, isclose
from random import Random
from unittest import TestCase, main

A, F, K, SLOTS = 16, 256, 8, 16
GAIN = 2.5


@dataclass(frozen=True)
class Tag:
    step: int
    layer: int
    lane: int
    expert: int


def expert(fid, layer, x):
    # Deterministic nonlinear toy function: a different parameter per (layer, F).
    return (1.0 + fid / 128) * x * x + (layer + 1) * x / 64 + fid / 512


def shared(layer, x):
    return (layer + 1) * x / 128


def generate(seed, sizes, hot=False):
    rng = Random(seed)
    batch = []
    for n in sizes:
        tokens = []
        for _ in range(n):
            ids = list(range(K)) if hot else rng.sample(range(F), K)
            scores = [rng.uniform(.01, .99) for _ in ids]
            routes = [(e, w / sum(scores)) for e, w in zip(ids, scores)]
            tokens.append((rng.uniform(-2, 2), routes))
        batch.append(tokens)
    return batch


def oracle(layer, batch):
    return [[shared(layer, x) + GAIN * fsum(
        w * expert(e, layer, x) for e, w in routes
    ) for x, routes in tokens] for tokens in batch]


class Channel:
    """One pair of stable buffers per (lane, expert). One scalar models one row."""
    def __init__(self, capacity):
        self.tx = [None] * capacity
        self.rx = [None] * capacity


class Cluster:
    def __init__(self, lanes, capacity):
        self.channels = [[[Channel(capacity) for _ in range(SLOTS)]
                          for _ in range(A)] for _ in range(lanes)]
        self.live = {}
        self.capacity = capacity
        self.last = [-1] * lanes

    def send(self, step, layer, lane, batch):
        if not 0 <= lane < len(self.channels) or lane in self.live:
            raise RuntimeError("busy or invalid XBO lane")
        if step <= self.last[lane] or not 3 <= layer <= 77 or len(batch) != A:
            raise ValueError("bad sequence, layer or DP group")
        # EP16 all-to-all. The handle and weights stay within A.
        buckets = [[[] for _ in range(SLOTS)] for _ in range(A)]
        for src, tokens in enumerate(batch):
            for pos, (x, routes) in enumerate(tokens):
                if len(routes) != K or len({e for e, _ in routes}) != K:
                    raise ValueError("need eight distinct experts")
                for e, w in routes:
                    if not 0 <= e < F:
                        raise ValueError("bad expert")
                    owner, slot = divmod(e, SLOTS)
                    buckets[owner][slot].append((src, pos, w, x))
        # Preflight before publishing anything; never truncate a hot expert.
        if any(len(rows) > self.capacity for group in buckets for rows in group):
            raise OverflowError("expert capacity exceeded")
        requests, handle = [], {}
        for a, group in enumerate(buckets):
            for slot, rows in enumerate(group):
                e = SLOTS * a + slot
                t = Tag(step, layer, lane, e)
                b = self.channels[lane][a][slot]
                n = len(rows)
                b.tx[:n] = [x for _, _, _, x in rows]
                handle[t] = (b, [(src, pos, w) for src, pos, w, _ in rows])
                requests.append((a, slot, t, tuple(b.tx[:n])))  # n=0 is control only
        self.live[lane] = (batch, handle, set(handle))
        self.last[lane] = step
        return requests

    @staticmethod
    def compute(req):
        a, slot, t, inputs = req
        fid = a * SLOTS + slot
        if t.expert != fid:
            raise ValueError("misrouted request")
        return fid, t, [expert(fid, t.layer, x) for x in inputs]

    def recv(self, response):
        fid, t, outputs = response
        if t.lane not in self.live:
            raise ValueError("stale response")
        _, handle, pending = self.live[t.lane]
        if fid != t.expert or t not in pending:
            raise ValueError("stale, duplicate or wrong peer")
        b, refs = handle[t]
        if len(outputs) != len(refs):
            raise ValueError("bad response length")
        b.rx[:len(refs)] = outputs
        pending.remove(t)

    def combine(self, lane):
        batch, handle, pending = self.live[lane]
        if pending:
            raise RuntimeError(f"missing replies: {len(pending)}")
        routed = [[0.0] * len(tokens) for tokens in batch]
        for b, refs in handle.values():
            for i, (src, pos, w) in enumerate(refs):
                routed[src][pos] += b.rx[i] * w
        layer = next(iter(handle)).layer
        y = [[shared(layer, x) + GAIN * routed[src][pos]
              for pos, (x, _) in enumerate(tokens)] for src, tokens in enumerate(batch)]
        del self.live[lane]
        return y


class ProtocolTests(TestCase):
    def check_result(self, actual, expected):
        self.assertEqual(list(map(len, actual)), list(map(len, expected)))
        for row, ref in zip(actual, expected):
            for x, y in zip(row, ref):
                self.assertTrue(isclose(x, y, rel_tol=1e-12, abs_tol=1e-12))

    def test_all_75_moe_layers(self):
        cluster = Cluster(1, 64)
        for layer in range(3, 78):
            data = generate(layer, [i % 5 for i in range(16)])
            tasks = cluster.send(layer, layer, 0, data)
            self.assertEqual(Counter(a for a, *_ in tasks), {a: 16 for a in range(A)})
            self.assertEqual({t.expert for _, _, t, _ in tasks}, set(range(F)))
            self.assertEqual(sum(len(req[3]) for req in tasks), 8 * sum(map(len, data)))
            for task in reversed(tasks):
                cluster.recv(cluster.compute(task))
            self.check_result(cluster.combine(0), oracle(layer, data))

    def test_three_lanes_out_of_order(self):
        cluster = Cluster(3, 64)
        tasks, refs = [], []
        for j in range(3):
            data = generate(3 + j, [4] * A, hot=(j == 1))
            tasks.extend(cluster.send(j, 4 + j, j, data))
            refs.append(oracle(4 + j, data))
        self.assertRaises(RuntimeError, cluster.send, 9, 6, 1, data)
        Random(42).shuffle(tasks)
        for req in tasks:
            cluster.recv(cluster.compute(req))
        # The real A ranks must submit collectives in the same agreed order.
        for j in range(3):
            self.check_result(cluster.combine(j), refs[j])

    def test_zero_hot_and_reuse(self):
        cluster = Cluster(1, 16)
        for step, n in enumerate([1, 0, 1]):
            batch = generate(step, [n] * A, hot=True)
            tasks = cluster.send(step, 3, 0, batch)
            self.assertEqual([len(t[3]) for t in tasks], [16*n]*8 + [0]*248)
            for req in tasks:
                cluster.recv(cluster.compute(req))
            self.check_result(cluster.combine(0), oracle(3, batch))

    def test_capacity_fails_before_publish(self):
        cluster = Cluster(1, 15)
        self.assertRaises(OverflowError, cluster.send, 0, 3, 0,
                          generate(0, [1]*A, hot=True))
        self.assertFalse(cluster.live)

    def test_stale_duplicate_peer_count_and_missing(self):
        cluster = Cluster(1, 64)
        data = generate(1, [2]*A, hot=True)
        tasks = cluster.send(0, 4, 0, data)
        fid, t, y = cluster.compute(tasks[0])
        self.assertRaises(ValueError, cluster.recv, (1, t, y))
        self.assertRaises(ValueError, cluster.recv, (fid, t, y[:-1]))
        cluster.recv((fid, t, y))
        self.assertRaises(ValueError, cluster.recv, (fid, t, y))
        self.assertRaises(RuntimeError, cluster.combine, 0)
        for req in tasks[1:]:
            cluster.recv(cluster.compute(req))
        cluster.combine(0)
        cluster.send(1, 4, 0, data)
        self.assertRaises(ValueError, cluster.recv, (fid, t, y))


if __name__ == "__main__":
    main(verbosity=2)

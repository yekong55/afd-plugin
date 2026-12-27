# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise the asymmetric weight trailer and owner-isolated collective."""

import pytest

from afd_plugin.connectors.gpu.stepmesh.layout import StepMeshConfig

torch = pytest.importorskip("torch")


def test_config():
    with pytest.raises(ValueError, match="aggregation"):
        StepMeshConfig.from_mapping({"aggregation": "fp16"})
    for mode in ("attention", "ffn", "ffn_precise"):
        cfg = StepMeshConfig.from_mapping({"aggregation": mode})
        assert StepMeshConfig.from_mapping(cfg.to_mapping()) == cfg


@pytest.mark.parametrize("sizes", [(3,), (1, 0, 2), (0, 0, 0)])
def test_trailer(sizes):
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    slot = Slot(3, 8, torch.device("cpu"), 1, 0, 8, len(sizes), weighted=True)
    tag = slot.tag(0, 3, sum(sizes), sizes if len(sizes) > 1 else ())
    x = torch.arange(tag.rows * 8).reshape(-1, 8).bfloat16()
    weights = torch.tensor([0.123456, 0.33333, 0.789123])[: tag.rows]
    parts = list(weights.split(sizes))
    tx = slot.pack_request(tag, x, parts)
    assert tx.numel() == slot.size(tag.rows) + 4 * tag.rows
    rx = slot.rx[: tx.numel()]
    rx.copy_(tx)
    parsed, actual, coeff = slot.unpack_request(rx, 0, 3)
    assert tag == parsed and torch.equal(actual, x)
    assert torch.equal(coeff, weights[:, None])
    assert slot.pack(tag, actual).numel() == slot.size(tag.rows)
    with pytest.raises(ValueError, match="weights"):
        slot.pack_request(tag, x, None)
    with pytest.raises(ValueError, match="weights"):
        slot.pack_request(tag, x, [t.bfloat16() for t in parts])
    with pytest.raises(ValueError, match="request"):
        slot.unpack_request(rx[:-1], 0, 3)


def test_batch_trailer_order_and_slot_reuse(monkeypatch):
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    slot = Slot(64, 8, torch.device("cpu"), 0, 0, 256, 64, weighted=True)
    original = torch.cat
    calls = []

    def cat(parts, *, out):
        calls.append(out.data_ptr())
        return original(parts, out=out)

    monkeypatch.setattr(torch, "cat", cat)
    for seq, sizes in enumerate(((1,) * 64, (0, 2) * 32, (0,) * 63 + (3,), (0,) * 64)):
        n = sum(sizes)
        src = torch.arange(n * 2, dtype=torch.float32)[::2] + seq
        tag = slot.tag(seq, 3, n, sizes)
        frame = slot.pack_request(
            tag, torch.zeros(n, 8, dtype=torch.bfloat16), list(src.split(sizes))
        )
        assert frame.data_ptr() == slot.tx.data_ptr()
        assert torch.equal(frame[slot.size(n) :].view(torch.float32), src)
        if n:
            assert calls == [slot.tx.data_ptr() + slot.size(n)]
            calls.clear()
        else:
            assert not calls


def test_trailer_rejects_repartitioned_weights():
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    slot = Slot(3, 8, torch.device("cpu"), 0, 0, 2, 2, weighted=True)
    tag = slot.tag(0, 3, 3, (1, 2))
    with pytest.raises(ValueError, match="weights"):
        slot.pack_request(
            tag, torch.zeros(3, 8, dtype=torch.bfloat16), [torch.ones(2), torch.ones(1)]
        )


def test_preserve_low_bits_across_owners():
    from afd_plugin.connectors.gpu.stepmesh.deepep_comm import Dispatch
    from tests.unit.fakes.stepmesh import Buffer, EPGroup, parallel

    def run(mode):
        ep = EPGroup()

        def reduce(owner):
            # Owner 0 loses 1 when reducing 512+1 to BF16. Owner 1
            # cancels the high term. Both sources must retain the 1.
            handle = ((1, 8), [(0, torch.tensor([0])), (1, torch.tensor([0]))])
            x = torch.ones(2, 8, dtype=torch.bfloat16)
            routes = [(torch.arange(2), torch.full((2,), 0.25))] * 2
            d = Dispatch(handle, x, routes, mode, owner)
            values = [-512, 0] if owner else [512, 1]
            return d.combine(Buffer(ep, owner), [x * v for v in values])

        return parallel(reduce, [0, 1])

    assert all((out == 0).all() for out in run("ffn"))
    assert all((out == 1).all() for out in run("ffn_precise"))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Checks for RDMA frame reuse, bounds and stale replies."""

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def slot():
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    return Slot(8, 16, torch.device("cpu"), 1, 3, 4)


def test_short_frames_reuse_storage_without_overwriting_tail(slot):
    slot.rx.fill_(77)
    for n in [3, 0]:
        tag = slot.tag(2, 4, n)
        x = torch.arange(n * 16, dtype=torch.bfloat16).view(n, 16)
        wire = slot.pack(tag, x)
        assert wire.data_ptr() == slot.tx.data_ptr() != slot.rx.data_ptr()
        assert wire.numel() == 64 + n * 16 * 2
        reply = slot.rx[: wire.numel()]
        reply.copy_(wire)
        _, rows = slot.unpack(reply, 2, 4, n)
        assert torch.equal(rows, x)
        assert torch.all(slot.rx[64 + 3 * 16 * 2 :] == 77)


@pytest.mark.parametrize("field", range(8))
def test_reject_misrouted_or_stale_reply(slot, field):
    frame = slot.pack(slot.tag(2, 4, 1), torch.ones(1, 16, dtype=torch.bfloat16))
    wire = slot.rx[: frame.numel()]
    wire.copy_(frame)
    wire[:64].view(torch.int64)[field] += 1
    with pytest.raises(ValueError, match="mismatch"):
        slot.unpack(wire, 2, 4, 1)


def test_grouped_payload_and_zero_peer_use_only_live_rows():
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    slot = Slot(32, 8, torch.device("cpu"), 2, 192, 256, 64, 4)
    for n in (4, 0):
        sizes = (n,) + (0,) * 62 + (n,)
        x = torch.arange(2 * n * 8).reshape(-1, 8).bfloat16()
        tag = slot.tag(2, 3, 2 * n, sizes)
        wire = slot.pack(tag, list(x.split(sizes)))
        assert wire.numel() == 576 + x.nbytes
        frame = slot.rx[: wire.numel()]
        frame.copy_(wire)
        reply, y = slot.unpack(frame, 2, 3)
        assert reply.sizes == sizes
        assert torch.equal(x, y)


@pytest.mark.parametrize("bad", [(-1, 5), (2, 1), (5, 0)])
def test_grouped_frame_rejects_bad_counts(bad):
    from afd_plugin.connectors.gpu.stepmesh.protocol import Slot

    slot = Slot(8, 8, torch.device("cpu"), 0, 0, 4, 2, 4)
    n = 5 if bad == (5, 0) else 4
    wire = slot.pack(slot.tag(0, 3, n, (2, n - 2)), torch.ones(n, 8).bfloat16())
    frame = slot.rx[: wire.numel()]
    frame.copy_(wire)
    frame[64:80].view(torch.int64).copy_(torch.tensor(bad))
    with pytest.raises(ValueError, match="expert counts"):
        slot.unpack(frame, 0, 3)


def test_reject_over_capacity_before_sending(slot):
    with pytest.raises(ValueError, match="capacity"):
        slot.tag(2, 4, 9)

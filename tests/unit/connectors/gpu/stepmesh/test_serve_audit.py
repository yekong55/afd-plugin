# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CPU tests for GLM service trace auditing."""

import pytest
import torch

from tests.gpu.stepmesh_serve_audit import load_step, metric, unpack
from tests.gpu.stepmesh_serve_fixed import BATCH, PREFIX, PROMPTS


def test_layout(tmp_path):
    frames = {
        s: dict(
            ids=torch.full((4,), PREFIX[0]),
            positions=torch.full((4,), len(PROMPTS[0])),
            experts=torch.arange(8).expand(4, 8),
        )
        for s in range(3)
    }
    data = {"stages": frames, "logits": torch.zeros(1).expand(BATCH, 154880)}
    path = tmp_path / "a0-1.pt"
    torch.save(data, path)
    load_step(tmp_path, 0, 1, 3)
    with pytest.raises(ValueError, match="stages"):
        load_step(tmp_path, 0, 1, 2)
    frames[2]["ids"][1] += 1
    torch.save(data, path)
    with pytest.raises(ValueError, match="ids"):
        load_step(tmp_path, 0, 1, 3)


def test_metric():
    x = torch.tensor([[3.0, 4.0], [1.0, 0.0]])
    assert metric(x, x * 2) == [1.0, 4.0, 3]
    with pytest.raises(ValueError, match="nonfinite"):
        metric(x, x * float("inf"))


@pytest.mark.parametrize("mode", ["attention", "ffn", "ffn_precise"])
def test_transport_and_combine(tmp_path, mode):
    # Both owners see the same two tokens, in reverse DP order.
    x = torch.tensor([[1.0], [2.0]], dtype=torch.bfloat16)
    frames = []
    for owner in range(2):
        pieces = []
        for i in range(2):
            index = 2 * owner + i
            piece = dict(x=x.flip(0), y=x.flip(0) + index, counts=[2] + [0] * 63)
            if mode != "attention":
                piece["weights"] = torch.full((2, 1), 0.25)
                piece["y"] *= 0.25
            torch.save(piece, tmp_path / f"f{index}-1-9.pt")
            pieces.append(piece["y"])
        frames.append(
            dict(
                seq=9,
                counts=([2] + [0] * 63) * 2,
                received=x.flip(0),
                returned=torch.cat(pieces),
                rows=torch.tensor([0, 1, 0, 1]),
                coeff=torch.full((4,), 0.25),
                aggregation=mode,
                partial=sum(pieces) * (0.25 if mode == "attention" else 1),
                combined=x[owner : owner + 1] + 1.5,
                routed=x[owner : owner + 1] + 1.5,
                experts=torch.tensor([[0, 64, 128, 192]]),
                weights=torch.full((1, 4), 0.25),
                **{"L3.mlp_in": x[owner : owner + 1]},
            )
        )
        if mode == "ffn_precise":
            planes = [torch.zeros_like(x)] * 4
            planes[2 * owner] = frames[-1]["partial"]
            frames[-1]["planes"] = planes
    y, _ = unpack(tmp_path, frames, 1)
    if mode != "attention":
        assert y[0].flatten().tolist() == [0.25, 0.5, 0.75, 1]
        if mode == "ffn_precise":
            frames[0]["planes"][1] = x
            with pytest.raises(ValueError, match="combine planes"):
                unpack(tmp_path, frames, 1)
            frames[0]["planes"][1] = torch.zeros_like(x)
        frames[0]["coeff"] += 1
        with pytest.raises(ValueError, match="weight trailer"):
            unpack(tmp_path, frames, 1)
        return
    assert y[0].flatten().tolist() == [1, 2, 3, 4]
    for key, reason in (
        ("returned", "return"),
        ("received", "send"),
        ("partial", "accumulation"),
        ("combined", "runner"),
        ("coeff", "payload"),
    ):
        original = frames[0][key]
        frames[0][key] = original + 1
        with pytest.raises(ValueError, match=reason):
            unpack(tmp_path, frames, 1)
        frames[0][key] = original
    frames[0]["combined"] += 1
    frames[0]["routed"] += 1
    with pytest.raises(ValueError, match="combine replay"):
        unpack(tmp_path, frames, 1)

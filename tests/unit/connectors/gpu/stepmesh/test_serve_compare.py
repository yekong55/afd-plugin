# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

import pytest

torch = pytest.importorskip("torch")

from tests.gpu.stepmesh_serve_compare import compare, fields, load  # noqa: E402


def frame():
    data = {k: torch.ones(2, 6144) for k in fields()}
    data.update(
        ids=torch.tensor([3, 5]),
        positions=torch.arange(2),
        experts=torch.arange(16).view(2, 8),
        weights=torch.arange(16).float().view(2, 8) / 16,
        gate=torch.ones(2, 256),
        logits=torch.ones(1, 154880),
    )
    return data


def test_align_weights_by_expert():
    a, b = frame(), frame()
    for key in ("experts", "weights"):
        b[key] = b[key].flip(1)
    assert all(item["ok"] for item in compare(a, b).values())
    b["weights"][0, 3] += 0.001
    assert not compare(a, b)["weights"]["ok"]
    b["experts"][1, 0] = 88
    assert compare(a, b)["experts"]["mismatch_rows"] == [1]


def test_token_outlier_and_changed_argmax():
    a, b = frame(), frame()
    b["routed"][1] += 0.025
    b["logits"][0, 7] += 0.001
    result = compare(a, b)
    assert not result["routed"]["ok"] and result["routed"]["row"] == 1
    assert not result["logits"]["ok"]
    assert result["logits"]["max_rel_l2"] < 0.02


@pytest.mark.parametrize("key", ["ids", "positions", "experts", "logits", "gate"])
def test_invalid_capture(key):
    a, b = frame(), frame()
    if key in ("ids", "positions"):
        b[key][0] += 1
    elif key == "experts":
        b[key][0, 1] = b[key][0, 0]
    elif key == "logits":
        b[key] = b[key][:, :10]
    else:
        b[key][0, 0] = float("nan")
    with pytest.raises(ValueError):
        compare(a, b)


def test_incomplete_or_mixed_capture(tmp_path):
    torch.save(frame(), tmp_path / "1-0.pt")
    with pytest.raises(ValueError):
        list(load(tmp_path, 2))
    torch.save(frame(), tmp_path / "2-1.pt")
    with pytest.raises(ValueError):
        list(load(tmp_path, 2))

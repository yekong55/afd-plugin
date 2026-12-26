# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""GLM routing and shared expert correctness checks."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from afd_plugin.model_executor.models.glm53_moe import (  # noqa: E402
    expert_forward,
    route,
    verify_export,
    verify_moe,
)
from afd_plugin.model_executor.models.glm53_weights import Checkpoint  # noqa: E402
from tests.unit.fakes.glm53 import make_glm  # noqa: E402


def test_bias_affects_selection_only_and_scale_applies_once(tmp_path):
    make_glm(tmp_path)
    x = torch.tensor([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    ids, weights = route(x, Checkpoint(tmp_path))
    assert ids.tolist() == [[2, 0]]
    scores = torch.tensor([[0.5, 0.73105858]])
    torch.testing.assert_close(weights, 2.5 * scores / scores.sum())


def test_compare_exported_moe_with_independent_single_token_math(tmp_path):
    make_glm(tmp_path)
    src = Checkpoint(tmp_path)
    src.export(tmp_path / "raw", bf16=False)
    src.export(tmp_path / "decoded", bf16=True)
    decoded = Checkpoint(tmp_path / "decoded")
    verify_export(src, Checkpoint(tmp_path / "raw"), decoded)
    x = torch.arange(24).view(3, 8).float() / 16
    result = verify_moe(decoded, x, attention=2)
    assert result["routes"] == 6
    assert result["relative_l2"] < 0.02


def test_native_order_can_differ_but_mispaired_scores_fail(tmp_path):
    make_glm(tmp_path)
    checkpoint = Checkpoint(tmp_path)
    x = torch.eye(4, 8).bfloat16()
    ids, weights = route(x, checkpoint)
    full = torch.stack([expert_forward(x, checkpoint.expert(i)) for i in range(4)], 1)
    scores = torch.zeros(4, 4).scatter_(1, ids, weights)
    expected = (full.float() * scores.unsqueeze(-1)).sum(1)
    expected += expert_forward(x, checkpoint.expert(None))
    native = {"ids": ids.flip(1), "weights": weights.flip(1), "y": expected}
    result = verify_moe(checkpoint, x, 2, native=native)
    assert result["native_weight_max_abs"] == 0
    native["weights"] = weights
    with pytest.raises(AssertionError):
        verify_moe(checkpoint, x, 2, native=native)
    native["weights"] = weights.flip(1)
    native["y"][0].zero_()
    with pytest.raises(AssertionError, match="native MoE token"):
        verify_moe(checkpoint, x, 2, native=native)

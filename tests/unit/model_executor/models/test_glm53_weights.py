# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Four-layer GLM extraction and rank-local projections."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from afd_plugin.model_executor.models.glm53_weights import (  # noqa: E402
    Checkpoint,
    dequantize,
)
from tests.unit.fakes.glm53 import make_glm  # noqa: E402


@pytest.mark.parametrize("bf16", [True, False])
def test_export_prefix_with_complete_local_expert_shards(tmp_path, bf16):
    make_glm(tmp_path)
    output = tmp_path / "prefix"
    original = Checkpoint(tmp_path)
    original.export(output, bf16=bf16)
    prefix = Checkpoint(output)
    assert original.config["num_hidden_layers"] == 5
    assert prefix.config["num_hidden_layers"] == 4
    assert prefix.config["num_nextn_predict_layers"] == 0
    assert prefix.config["indexer_types"] == ["full"] * 3 + ["shared"]
    assert prefix.config["mlp_layer_types"] == ["dense"] * 3 + ["sparse"]
    assert ("quantization_config" in prefix.config) == (not bf16)
    assert not any(k.startswith("model.layers.4.") for k in prefix.weights)
    assert "model.layers.2.self_attn.indexer.wk.weight" in prefix.weights
    assert "model.layers.3.mlp.gate.e_score_correction_bias" in prefix.weights
    assert any(k.endswith("_scale_inv") for k in prefix.weights) == (not bf16)
    for e in range(4):
        gate, up, down = prefix.expert(e)
        for j, matrix in enumerate((gate, up, down)):
            assert matrix.dtype == torch.bfloat16
            assert (matrix == (e + 1) * (j + 1) / 64).all()
    with pytest.raises(FileExistsError):
        original.export(output, bf16=bf16)


def test_dequantize_uses_the_correct_partial_edge_blocks():
    data = torch.ones(3, 5).to(torch.float8_e4m3fn)
    scales = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    expected = torch.tensor(
        [[1, 1, 1, 2, 2], [1, 1, 1, 2, 2], [3, 3, 3, 4, 4]]
    ).bfloat16()
    torch.testing.assert_close(dequantize(data, scales, (2, 3)), expected)


def test_single_expert_load_ignores_unrelated_missing_files(tmp_path):
    make_glm(tmp_path)
    checkpoint = Checkpoint(tmp_path)
    assert checkpoint.expert(3)[2].shape == (8, 4)
    with pytest.raises(ValueError, match="invalid expert"):
        checkpoint.expert(4)
    del checkpoint.weights["model.layers.3.mlp.experts.3.gate_proj.weight_scale_inv"]
    with pytest.raises(ValueError, match="missing scale"):
        checkpoint.expert(3)

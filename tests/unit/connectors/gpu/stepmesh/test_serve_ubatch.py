# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The 2A4F smoke test must observe real splits and preserve strict failures."""

import pytest

from afd_plugin.ffn_faas.service import FFNService
from tests.gpu.stepmesh_serve_ubatch import BATCHES, compare, stage_deltas


@pytest.mark.parametrize("stages", [2, 3, 4])
def test_stage_count_and_recovery(stages):
    service = FFNService(rank=0, model_path="glm")
    with pytest.raises(ValueError):
        service.record_stage_count(0)
    before = [[0, 0]] * 4
    for split in (True, False, True):
        service.record_stage_count(1)
        if split:
            service.record_stage_count(stages)
        status = service.snapshot()
        after = [[status[f"completed_steps_{n}_stages"] for n in (1, stages)]] * 4
        assert stage_deltas(before, after, split) == [1, int(split)]
        before = after


def test_no_silent_fallback_or_partial_rank():
    before = [[3, 2]] * 4
    for after in ([[4, 2]] * 4, [[4, 3]] * 3, [[4, 3]] * 3 + [[4, 4]]):
        with pytest.raises(ValueError):
            stage_deltas(before, after, True)
    with pytest.raises(ValueError):
        stage_deltas(before, [[4, 3]] * 4, False)


def test_tie_is_reported_and_divergent_suffix_is_excluded():
    a = {
        "token_ids": [1, 2, 3, 4],
        "logprobs": {
            "token_logprobs": [-1.0] * 4,
            "top_logprobs": [{"token_id:2": -1.0, "token_id:8": -1.0}] * 4,
        },
    }
    b = {
        "token_ids": [1, 8, 9, 10],
        "logprobs": {"token_logprobs": [-1.0, -1.0, -8.0, -9.0]},
    }
    ref = [a] * sum(map(len, BATCHES))
    result = compare(ref, [b, *ref[1:]])
    assert result["exact_sequences"] == len(ref) - 1
    assert result["first_differences"][0]["reference_tie"]
    assert result["max_common_logprob_delta"] == 0.0
    with pytest.raises(ValueError):
        compare(ref, ref[:-1])


@pytest.mark.parametrize("stages", [1, 2, 3, 4])
def test_attention_workspace_slots(monkeypatch, stages):
    from types import SimpleNamespace

    pytest.importorskip("vllm")
    from vllm.v1.worker import gpu_worker, workspace

    from afd_plugin import config
    from afd_plugin.v1.worker import attention_worker

    events = []
    parallel = SimpleNamespace(
        use_ubatching=stages > 1, enable_dbo=stages == 2, num_ubatches=stages
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(parallel_config=parallel),
        device="cuda:1",
        _maybe_get_memory_pool_context=lambda tag: tag,
    )
    afd = SimpleNamespace(connector=config.STEPMESH_CONNECTOR)
    monkeypatch.setattr(config, "parse_afd_config", lambda cfg: afd)
    monkeypatch.setattr(gpu_worker, "_num_workspace_lanes", lambda cfg: 1)
    monkeypatch.setattr(workspace, "reset_workspace_manager", lambda: events.append(0))

    def init(device, count, lanes, alloc_context):
        assert device == "cuda:1" and lanes == 1
        assert alloc_context() == "workspace"
        events.append(count)

    monkeypatch.setattr(workspace, "init_workspace_manager", init)
    monkeypatch.setattr(
        attention_worker,
        "AFDAttentionModelRunnerV2",
        lambda *_: events.append("runner"),
    )
    attention_worker.AFDAttentionWorker._make_model_runner(worker)
    assert events == ([0, stages, "runner"] if stages > 2 else ["runner"])

# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tests.gpu.stepmesh_live_check import analyze, check_ffn


def row(count, stages=1, dummy=False, graph=False):
    return dict(
        dummy=dummy,
        tokens=count,
        requests={"r": count} if count else {},
        stages=stages,
        graphs=[[1, 2 * stages]] if graph else [],
    )


def save(root, rank, rows):
    (root / f"dp{rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cleanup_vs_dummy(tmp_path):
    save(tmp_path, 0, [row(7), row(0), row(2, 2, graph=True)])
    save(tmp_path, 1, [row(0, dummy=True), row(4, 2, graph=True), row(0)])
    stats, lengths = analyze(tmp_path)
    assert stats["steps"] == 2
    assert stats["graph_stage2"] == stats["graph_skew_stage2"] == 1
    assert stats["left_only"] == stats["both_skew"] == 1
    assert "mismatch" not in stats
    assert lengths == [[2], [1]]


def test_synthetic_requests_do_not_count_as_traffic(tmp_path):
    warm = row(1, graph=True)
    warm["requests"] = {"_warmup_15_": 1}
    for rank in range(2):
        save(tmp_path, rank, [warm, row(1)])
    stats, lengths = analyze(tmp_path)
    assert lengths == [[1], [1]]
    assert stats["steps"] == 1
    assert "graph" not in stats


def test_unpaired_or_inconsistent(tmp_path):
    save(tmp_path, 0, [row(3, 3, graph=True)])
    save(tmp_path, 1, [row(0, dummy=True)])
    stats, _ = analyze(tmp_path)
    assert stats["asymmetric_graph"] == stats["mismatch"] == 1
    save(tmp_path, 1, [])
    with pytest.raises(ValueError):
        analyze(tmp_path)


def test_wrong_graph_boundaries(tmp_path):
    for rank in range(2):
        record = row(6, 3, graph=True)
        record["graphs"] = [[1, 2]]
        save(tmp_path, rank, [record])
    with pytest.raises(ValueError, match="boundaries"):
        analyze(tmp_path)


def test_ffn_drift(tmp_path):
    reports = [
        dict(
            rank=i,
            phase="stopped",
            num_lanes=4,
            local_expert_first=64 * i,
            loaded_experts=64,
            resources_released=True,
            completed_steps_1_stages=4,
            completed_steps_4_stages=7,
            completed_batches=11,
        )
        for i in range(4)
    ]
    log = tmp_path / "ffn.log"
    for drift in (0, 1):
        reports[-1]["completed_batches"] += drift
        reports[-1]["completed_steps_4_stages"] += drift
        log.write_text(
            "service\n" + "\n".join(json.dumps(x, indent=2) for x in reports)
        )
        if drift:
            with pytest.raises(ValueError, match="disagreement"):
                check_ffn(tmp_path, 4)
        else:
            assert check_ffn(tmp_path, 4) == (4, 7)

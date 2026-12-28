# SPDX-License-Identifier: Apache-2.0
"""Check emitted A/F CLI arguments without starting vLLM or using CUDA."""

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

RECIPE = (
    Path(__file__).resolve().parents[5]
    / "recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh"
)
pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason="Linux Bash launcher"
)


def invoke(role, a, f, rows):
    env = {"PATH": os.environ["PATH"], "RDMA_IP": "127.0.0.1", "MODEL_PATH": "test"}
    for key, value in (
        ("ATTENTION_CUDA_GRAPH", a),
        ("FFN_CUDA_GRAPH", f),
        ("GRAPH_MAX_ROWS", rows),
    ):
        if value is not None:
            env["AFD_" + key] = str(value)
    return subprocess.run(
        ["bash", str(RECIPE), role, "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("a", "f", "rows", "roles"),
    [
        (0, 0, 128, None),
        (1, 0, None, "attention"),
        (0, 1, None, "ffn"),
        (1, 1, 64, "both"),
        (None, None, 128, "both"),
        (None, None, None, None),
        (None, 0, 128, "attention"),
        (None, 1, None, "ffn"),
    ],
)
def test_recipe(a, f, rows, roles):
    configs = []
    for role in ("attention", "ffn"):
        proc = invoke(role, a, f, rows)
        assert proc.returncode == 0, proc.stderr
        args = shlex.split(proc.stdout.splitlines()[-1])
        enabled = roles in (role, "both")
        assert ("--enforce-eager" in args) == (not enabled)
        if enabled:
            cc = json.loads(args[args.index("--compilation-config") + 1])
            assert cc["cudagraph_mode"] == "FULL_DECODE_ONLY"
        cfg = json.loads(args[args.index("--additional-config") + 1])
        configs.append(cfg["afd"]["connector_extra_config"])
    assert configs[0] == configs[1]
    assert configs[0].get("graph_roles") == roles
    if roles:
        assert configs[0]["graph_max_rows"] == (rows or 128)


@pytest.mark.parametrize(
    ("a", "f", "rows"), [(1, 0, 0), (0, 2, None), ("bad", 1, 128), (1, 0, -1)]
)
def test_bad_flags(a, f, rows):
    assert invoke("attention", a, f, rows).returncode != 0

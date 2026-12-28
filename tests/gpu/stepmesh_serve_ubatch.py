# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Exercise split, fallback and recovery on isolated GLM 2A4F services."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

P = [3973, 279, 1156, 71664, 6203, 6193, 13]
Q = [42, 47, 110, 300, 504]
BATCHES = [[P, Q, P * 4] * 8, [P], [P] * 24]
# Separate regression workload. P alone has a known BF16 tie at decode step 2.
CONTROL_BATCHES = [[Q, P * 4] * 12, [Q], [Q] * 24]


def request(port, path, payload=None):
    req = Request(
        f"http://127.0.0.1:{port}/{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def snapshot(stages):
    # /status is read sequentially. Wait for the trailing DP dummy step
    # and require two identical, rank-consistent observations.
    previous = None
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        counts = read_counts(stages)
        if counts == previous and len({tuple(x) for x in counts}) == 1:
            return counts
        previous = counts
        time.sleep(0.2)
    raise RuntimeError(f"FFN counters did not settle: {previous}")


def read_counts(stages):
    counts = []
    for rank in range(4):
        data = request(29700 + rank, "status")
        if (
            data["phase"] != "ready"
            or not data["stepmesh_paired"]
            or data["num_lanes"] != stages
            or data["rank"] != rank
        ):
            raise RuntimeError(f"Unexpected FFN status: {data}")
        counts.append([data.get(f"completed_steps_{n}_stages", 0) for n in (1, stages)])
    return counts


def stage_deltas(before, after, split):
    result = []
    for old, new in zip(before, after, strict=True):
        single, multi = (b - a for a, b in zip(old, new, strict=True))
        if single < 1 or (multi > 0) != split or multi < 0:
            raise ValueError(f"Expected split={split}, observed {single=}, {multi=}")
        result.append([single, multi])
    if len(result) != 4 or len({tuple(x) for x in result}) != 1:
        raise ValueError(f"FFN ranks disagree: {result}")
    return result[0]


def compare(reference, outputs):
    """Count exact matches. Never compare probabilities after contexts diverge."""
    if len(reference) != sum(map(len, BATCHES)):
        raise ValueError("Incomplete baseline")
    differences = []
    max_delta = 0.0
    for row, (a, b) in enumerate(zip(reference, outputs, strict=True)):
        if len(a["token_ids"]) != 4 or len(b["token_ids"]) != 4:
            raise ValueError("Expected four generated tokens")
        for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"], strict=True)):
            if x != y:
                top = a["logprobs"]["top_logprobs"][i]
                tie = top.get(f"token_id:{y}") == max(top.values())
                differences.append(
                    dict(row=row, step=i, expected=x, actual=y, reference_tie=tie)
                )
                break
            max_delta = max(
                max_delta,
                abs(
                    a["logprobs"]["token_logprobs"][i]
                    - b["logprobs"]["token_logprobs"][i]
                ),
            )
    return {
        "exact_sequences": len(outputs) - len(differences),
        "first_differences": differences,
        "max_common_logprob_delta": max_delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--control", action="store_true", help="Use Q and 4xP only")
    parser.add_argument("--stages", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if args.stages > 1 and not args.reference:
        parser.error("Multi-stage runs require a native reference")
    if args.output.exists():
        parser.error("Choose a fresh output file")
    outputs = []
    batches = CONTROL_BATCHES if args.control else BATCHES
    for i, prompts in enumerate(batches):
        if args.stages > 1:
            before = snapshot(args.stages)
        data = request(
            29401 if args.reference else 29400,
            "v1/completions",
            dict(
                model="glm4l",
                prompt=prompts,
                max_tokens=4,
                ignore_eos=True,
                temperature=0,
                logprobs=5,
                return_token_ids=True,
                return_tokens_as_token_ids=True,
            ),
        )
        choices = sorted(data["choices"], key=lambda c: c["index"])
        if [c["index"] for c in choices] != list(range(len(prompts))):
            raise ValueError("Missing or duplicate completions")
        outputs.extend(choices)
        if args.stages > 1:
            print(
                "single, split per F",
                stage_deltas(before, snapshot(args.stages), i != 1),
            )
    args.output.write_text(json.dumps(outputs), encoding="utf-8")
    if args.reference:
        result = compare(
            json.loads(args.reference.read_text(encoding="utf-8")), outputs
        )
        print(json.dumps(result, indent=2))
        if result["first_differences"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

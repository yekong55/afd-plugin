# SPDX-License-Identifier: Apache-2.0
"""Live 2A4F traffic. Use only with an isolated local glm4l deployment."""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:29401"


def submit(rank, size, steps, seed, cancel=False):
    prompts = [
        [3973, 279, 1156, 71664, 6203, 6193, seed + i] + [42] * (i % 4)
        for i in range(size)
    ]
    body = dict(
        model="glm4l",
        prompt=prompts,
        temperature=0,
        ignore_eos=True,
        max_tokens=steps,
        return_token_ids=True,
        stream=cancel,
    )
    headers = {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)}
    req = Request(BASE + "/v1/completions", json.dumps(body).encode(), headers)
    with urlopen(req, timeout=90) as response:
        if cancel:
            for line in response:
                if line.startswith(b"data: ") and b"choices" in line:
                    return "disconnected"
            raise RuntimeError("missing stream")
        data = json.load(response)
    choices = sorted(data["choices"], key=lambda c: c["index"])
    if [c["index"] for c in choices] != list(range(size)):
        raise ValueError(data)
    for c in choices:
        if len(c["token_ids"]) != steps or c["finish_reason"] != "length":
            raise ValueError(c)
    if data["usage"]["prompt_tokens"] != sum(map(len, prompts)):
        raise ValueError(data["usage"])
    return [c["token_ids"] for c in choices]


def run(root, graph):
    for _ in range(210):
        try:
            with urlopen(BASE + "/health", timeout=2):
                break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("startup")
    replies = {}

    def save(label, value):
        replies[label] = value
        print(label, time.time(), flush=True)
        (root / "progress.json").write_text(json.dumps(replies))

    save("left", submit(0, 1, 6, 13))
    save("right", submit(1, 1, 5, 14))
    with ThreadPoolExecutor(6) as pool:
        anchor = pool.submit(submit, 0, 8, 50, 100)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            lines = (root / "dp0.jsonl").read_text().splitlines()
            if any(
                json.loads(line)["tokens"] == 8
                and len(json.loads(line)["requests"]) == 8
                for line in lines[-5:]
                if line.endswith("}")
            ):
                break
            time.sleep(0.005)
        if anchor.done():
            raise RuntimeError("no active decode window")
        small = pool.submit(submit, 1, 2, 12, 200)
        join = pool.submit(submit, 0, 3, 9, 300)
        save("abort", submit(1, 1, 180, 400, True))
        save("join", join.result())
        save("small", small.result())
        if graph:
            save("ragged", submit(1, 6, 8, 450))
        save("reverse", submit(1, 13, 8, 500))
        save("anchor", anchor.result())
        if graph:
            for size in (11, 12):
                left = pool.submit(submit, 0, 12, 14, 550)
                right = pool.submit(submit, 1, size, 14, 600)
                save(f"pair{size}_left", left.result())
                save(f"pair{size}_right", right.result())
    save("recover", submit(0, 1, 6, 13))
    if replies["recover"] != replies["left"]:
        raise ValueError("repeated request changed")
    (root / "done").write_text(json.dumps(replies))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--graph" in sys.argv[2:])

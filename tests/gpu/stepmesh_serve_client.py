# SPDX-License-Identifier: Apache-2.0
"""Submit exactly one fixed validation batch per DP rank on localhost."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from tests.gpu.stepmesh_serve_fixed import BATCH, PREFIX, PROMPTS


def run(directory, native, chunks=False, dynamic=False):
    base = "http://127.0.0.1:" + ("29400" if native else "29401")
    for _ in range(210):
        try:
            with urlopen(base + "/health", timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError("Server did not become ready")

    def send(rank):
        body = dict(
            model="glm4l",
            prompt=prompts,
            temperature=0,
            ignore_eos=True,
            max_tokens=len(PREFIX) + 1,
            return_token_ids=True,
        )
        headers = {"Content-Type": "application/json"}
        if not native:
            headers["X-data-parallel-rank"] = str(rank)
        with urlopen(
            Request(base + "/v1/completions", json.dumps(body).encode(), headers),
            timeout=100,
        ) as response:
            choices = json.load(response)["choices"]
        tokens = [c["token_ids"] for c in sorted(choices, key=lambda c: c["index"])]
        if len(tokens) != len(prompts) or not all(
            tuple(t[:-1]) == PREFIX for t in tokens
        ):
            raise ValueError(f"Invalid teacher-forced output {tokens}")
        return tokens

    directory.mkdir(exist_ok=True)
    (directory / "start").touch(exist_ok=False)
    if dynamic:
        from tests.gpu.stepmesh_serve_fixed import DYNAMIC_BATCHES

        if native or chunks:
            raise ValueError("Dynamic batches require two A ranks")
        replies = []
        with ThreadPoolExecutor(2) as pool:
            for index, size in enumerate(DYNAMIC_BATCHES):
                prompts = [
                    PROMPTS[i % BATCH][:-1] + [13 + i + index] for i in range(size)
                ]
                (directory / f"batch-{index}").mkdir()
                tmp = directory / "batch.tmp"
                tmp.write_text(str(index))
                tmp.replace(directory / "batch")
                replies.append(list(pool.map(send, range(2))))
    elif chunks:
        if not native:
            raise ValueError("Chunk controls require --native")
        replies = []
        for count in (2, 3, 4):
            size = BATCH // count
            for i in range(count):
                prompts = PROMPTS[i * size : (i + 1) * size]
                (directory / f"s{count}-{i}").mkdir()
                tmp = directory / "plan.tmp"
                tmp.write_text(f"{count} {i}")
                tmp.replace(directory / "chunk")
                replies.append(send(0))
    else:
        prompts = PROMPTS
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(send, range(1 if native else 2)))
    (directory / "done").write_text(json.dumps(replies))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--chunks", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.native, args.chunks, args.dynamic)

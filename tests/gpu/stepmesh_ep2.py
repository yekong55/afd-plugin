# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""StepMesh + DeepEP 1.2.1 correctness and timing on six idle CUDA GPUs."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import subprocess
import time
from ipaddress import IPv4Address
from pathlib import Path
from types import SimpleNamespace

ATTENTION = 2
FFN = 4
HIDDEN = 6144
MAX_IDLE_MIB = 8
GLM_EXPERTS = 256
GLM_TOP_K = 8


def _query(option: str) -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", option, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return result.stdout.strip().splitlines()


def idle_devices(indices: list[int]) -> list[str]:
    """Resolve physical indices to UUIDs and fail closed on unknown occupancy."""
    rows = _query("--query-gpu=index,uuid,memory.used,utilization.gpu")
    cards = {}
    for row in rows:
        index, uuid, used, util = map(str.strip, row.split(","))
        cards[int(index)] = (uuid, used, util)
    active = {line.strip() for line in _query("--query-compute-apps=gpu_uuid")}
    if any(not line.startswith("GPU-") for line in active):
        raise RuntimeError("cannot determine active compute processes")
    devices = []
    for index in indices:
        uuid, used, util = cards[index]
        if (
            not uuid.startswith("GPU-")
            or uuid in active
            or int(used) > MAX_IDLE_MIB
            or int(util)
        ):
            raise RuntimeError(
                f"GPU {index} unavailable: {used} MiB, utilization {util}%, "
                f"compute={uuid in active}"
            )
        devices.append(uuid)
    if len(set(devices)) != ATTENTION + FFN:
        raise RuntimeError("six distinct idle GPUs required")
    return devices


def config(args: argparse.Namespace, ffn: bool, rank: int) -> SimpleNamespace:
    import torch

    from tests.gpu.stepmesh_workload import CAPACITY

    capacity = args.tokens_per_rank if args.benchmark else CAPACITY
    afd = dict(
        connector="StepMeshAFDConnector",
        role="ffn" if ffn else "attention",
        host=args.host,
        port=args.port,
        compute_gate_on_attention=True,
        num_attention_ranks=ATTENTION,
        num_ffn_ranks=FFN,
        connector_extra_config={
            "capacity_tokens_per_rank": capacity,
            **({} if args.native_ubatching else {"num_lanes": args.stages}),
        },
    )
    return SimpleNamespace(
        additional_config={"afd": afd},
        parallel_config=SimpleNamespace(
            data_parallel_rank=rank,
            data_parallel_size=FFN if ffn else ATTENTION,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
            enable_dbo=args.native_ubatching and args.stages == 2,
            use_ubatching=args.native_ubatching,
            num_ubatches=args.stages if args.native_ubatching else 1,
            ubatch_size=args.stages if args.native_ubatching and args.stages > 2 else 0,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=capacity),
        device_config=SimpleNamespace(device=torch.device("cuda", 0)),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=HIDDEN),
            dtype=torch.bfloat16,
            get_num_experts=lambda: GLM_EXPERTS if args.glm53_dir else FFN,
            get_num_experts_per_tok=lambda: GLM_TOP_K if args.glm53_dir else 2,
        ),
    )


def child(args: argparse.Namespace, role: str, rank: int, device: str) -> None:
    # Set visibility before importing torch or any CUDA extension.
    os.environ.update(
        CUDA_VISIBLE_DEVICES=device,
        DMLC_NODE_HOST=args.host,
        DMLC_INTERFACE="auto",
        STEPMESH_SPLIT_QP_LAG="0",
        STEPMESH_BIND_CPU_CORE="0",
        OMP_NUM_THREADS="1",
    )
    import torch
    import torch.distributed as dist

    if role == "scheduler":
        os.environ.update(
            DMLC_ROLE="scheduler",
            DMLC_NUM_WORKER="1",
            DMLC_NUM_SERVER=str(FFN // ATTENTION),
            DMLC_GROUP_SIZE="1",
            DMLC_PS_ROOT_PORT=str(args.port + 1 + rank),
            DMLC_PS_ROOT_URI=args.host,
            DMLC_ENABLE_RDMA="ibverbs",
            DMLC_NODE_RANK="0",
            DMLC_INSTANCE_ID="0",
            DMLC_RANK_OFFSET="0",
            STEPMESH_GPU="0",
        )
        import fserver_lib as mesh

        mesh.init()
        mesh.stop()
        return

    from afd_plugin.connectors.factory import AFDConnectorFactory
    from afd_plugin.connectors.metadata import ExpertsSpec
    from tests.gpu.stepmesh_workload import LAYERS, run_workload

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    ffn = role == "F"
    if not ffn:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{args.port + 1 + ATTENTION}",
            rank=rank,
            world_size=ATTENTION,
        )
    cfg = config(args, ffn, rank)
    peer = AFDConnectorFactory.create_connector(rank, 0, cfg)
    layers = LAYERS
    if args.glm53_dir:
        from tests.gpu.stepmesh_glm53 import LAYER, replay

        layers = (LAYER,)
    spec = None
    if ffn:
        local = tuple(peer.layout.expert_ids(rank))
        spec = ExpertsSpec(dict.fromkeys(layers, local))
    peer.init_afd_connector(
        moe_layer_indices=layers,
        experts_spec=spec,
        attention_group=None if ffn else dist.group.WORLD,
    )
    if args.glm53_dir:
        replay(peer, args.glm53_dir, cfg.device_config.device, args.repeats)
        torch.cuda.synchronize()
    elif args.benchmark:
        from tests.gpu.stepmesh_benchmark import benchmark

        benchmark(peer, cfg.device_config.device, args)
        torch.cuda.synchronize()
    else:
        error = run_workload(
            peer,
            cfg.device_config.device,
            args.stages,
            args.repeats,
            native=args.native_ubatching,
            check_tokens=args.check_tokens,
        )
        torch.cuda.synchronize()
        result = "row counts OK" if ffn else f"max_abs_error={error}"
        print(f"{role}{rank} {result}", flush=True)
    # stop() is collective. On failure the parent terminates all local children.
    peer.close()
    if not ffn:
        dist.destroy_process_group()


def launch(args: argparse.Namespace, roles: list[tuple[str, int, int]]) -> None:
    ctx = mp.get_context("spawn")
    children = []
    deadline = time.monotonic() + args.timeout
    devices = idle_devices(args.gpus)
    try:
        for role, rank, slot in roles:
            proc = ctx.Process(
                name=f"{role}{rank}",
                target=child,
                args=(args, role, rank, devices[slot]),
            )
            proc.start()
            children.append(proc)
        while any(p.is_alive() for p in children):
            if any(p.exitcode not in (0, None) for p in children):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out: {[p.name for p in children if p.is_alive()]}"
                )
            time.sleep(0.1)
        failures = {p.name: p.exitcode for p in children if p.exitcode}
        if failures:
            raise RuntimeError(f"worker failures: {failures}")
    finally:
        for proc in children:
            if proc.is_alive():
                proc.terminate()
        for proc in children:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
    mode = "eager"
    if args.native_ubatching:
        mode = "DBO" if args.stages == 2 else "XBO"
    if args.benchmark:
        print(
            f"PASS benchmark {mode}, stages={args.stages}, iterations={args.iterations}"
        )
        return
    print(
        f"PASS 2A4F {mode}, stages={args.stages}, repeats={args.repeats}, "
        f"token_checks={args.check_tokens}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", required=True, type=IPv4Address, help="local RDMA IPv4 address"
    )
    parser.add_argument(
        "--gpus", required=True, help="physical indices A0,A1,F0,F1,F2,F3"
    )
    parser.add_argument("--port", type=int, default=29180)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument(
        "--stages", type=int, default=1, help="eager outstanding batches per layer"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--glm53-dir",
        type=Path,
        help="replay layer 3 using bf16/ and prefix-moe.safetensors",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="fixed-size routed MoE workload, native ring for stages > 1",
    )
    parser.add_argument(
        "--tokens-per-rank", type=int, help="benchmark batch per A (default 48)"
    )
    parser.add_argument("--iterations", type=int, help="measured steps (default 30)")
    parser.add_argument("--warmup", type=int, help="untimed steps (default 5)")
    parser.add_argument(
        "--nvtx", action="store_true", help="mark benchmark phases for Nsight Systems"
    )
    parser.add_argument(
        "--check-tokens",
        action="store_true",
        help="verify token identity and full rows at all seven boundaries",
    )
    parser.add_argument(
        "--native-ubatching",
        action="store_true",
        help="exercise vLLM microbatch contexts, AFD yields and fallback",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print topology without accessing GPUs"
    )
    args = parser.parse_args()
    args.host = str(args.host)
    if args.glm53_dir and (
        args.stages != 1 or args.native_ubatching or args.check_tokens or args.benchmark
    ):
        parser.error("GLM replay uses one eager stage and its own numerical comparison")
    if args.benchmark:
        if args.check_tokens or args.repeats != 1:
            parser.error(
                "use --iterations for timing and run --check-tokens separately"
            )
        args.tokens_per_rank = (
            48 if args.tokens_per_rank is None else args.tokens_per_rank
        )
        args.iterations = 30 if args.iterations is None else args.iterations
        args.warmup = 5 if args.warmup is None else args.warmup
        if min(args.stages, args.tokens_per_rank, args.iterations, args.warmup) < 1:
            parser.error("benchmark sizes, iterations, and warmup must be positive")
        if args.tokens_per_rank % (FFN * args.stages):
            parser.error("--tokens-per-rank must be a multiple of 4 times --stages")
        if args.stages > 1:
            args.native_ubatching = True
    elif args.nvtx or any(
        v is not None for v in (args.tokens_per_rank, args.iterations, args.warmup)
    ):
        parser.error("timing options require --benchmark")
    if args.check_tokens and args.stages > 256:
        parser.error("token stamps require at most 256 stages")
    if args.native_ubatching and args.stages < 2:
        parser.error("--native-ubatching needs at least two stages")
    try:
        args.gpus = [int(i) for i in args.gpus.split(",")]
    except ValueError:
        parser.error("expected numeric GPU indices")
    if (
        len(args.gpus) != ATTENTION + FFN
        or len(set(args.gpus)) != len(args.gpus)
        or min(args.gpus) < 0
    ):
        parser.error("provide six distinct GPU indices")
    if (
        not 1 <= args.port <= 65535 - ATTENTION - 1
        or min(args.timeout, args.stages, args.repeats) < 1
    ):
        parser.error("invalid port range, timeout, stages or repeats")
    roles = [("scheduler", i, i) for i in range(ATTENTION)]
    roles.extend(("F", e, ATTENTION + e) for e in range(FFN))
    roles.extend(("A", i, i) for i in range(ATTENTION))
    print(
        f"TCPStore {args.host}:{args.port}, A-only Gloo "
        f"127.0.0.1:{args.port + 1 + ATTENTION}, stages={args.stages}"
    )
    for i in range(ATTENTION):
        print(
            f"A{i} GPU {args.gpus[i]} -> F{2 * i},F{2 * i + 1} "
            f"GPUs {args.gpus[2 + 2 * i : 4 + 2 * i]}, scheduler {args.port + 1 + i}"
        )
    if args.benchmark:
        print(
            f"Benchmark: {ATTENTION * args.tokens_per_rank} source tokens/step, "
            f"{args.tokens_per_rank // args.stages} rows per F per stage per layer, "
            f"warmup={args.warmup}, measurements={args.iterations}, nvtx={args.nvtx}"
        )
    if args.glm53_dir:
        print(f"GLM-5.3 layer 3 Top-{GLM_TOP_K} replay from {args.glm53_dir}")
        per_ffn = GLM_EXPERTS // FFN
        for rank in range(FFN):
            print(f"F{rank}: experts {rank * per_ffn}..{(rank + 1) * per_ffn - 1}")
    if not args.dry_run:
        launch(args, roles)


if __name__ == "__main__":
    main()

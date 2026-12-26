# StepMeshAFDConnector

This experimental eager connector uses the normal DeepEP 1.2.1 buffer API on
Attention workers and the directed `fserver_lib.push_pull(server_rank=...)`
extension on both roles. Build the modified StepMesh repository separately.
The plugin loads both native dependencies lazily. For CUDA GLM-5.x use
`vllm serve` for Attention and the standalone `gpu-stepmesh` backend for FFN.
Start one StepMesh scheduler per A before pairing the services.
See the [2A4F launch example](../../recipe/gpu/StepMeshAFDConnector/glm_5_3/serve.sh)
and [validation limits](../support.md#validation-limits). Pass a role followed by
`--dry-run` to inspect the launch without allocating GPUs.

See the [Chinese development record and six-GPU validation checklist](STEPMESH_GLM53_DEVELOPMENT.md).

## Configuration

Example for two Attention ranks and four physical FFN ranks. The FFN processes
use the same settings with `role` set to `ffn`. Replace the example host
with the RDMA address of Attention rank zero.

```json
{
  "afd": {
    "connector": "StepMeshAFDConnector",
    "role": "attention",
    "compute_gate_on_attention": true,
    "num_attention_ranks": 2,
    "num_ffn_ranks": 4,
    "host": "192.0.2.10",
    "port": 29180,
    "connector_extra_config": {
      "capacity_tokens_per_rank": 128,
      "num_lanes": 1,
      "timeout_ms": 60000
    }
  }
}
```

- Use static expert parallelism, TP1, BF16 activations and token-major BF16
  experts. Use `--enforce-eager` on both roles. Disable async DP and CUDA
  Graphs. Each process uses the current CUDA device selected by its launcher.
  The F-only torchrun world must match the FFN DP size. Use
  `torchrun --nproc-per-node=4 -m afd_plugin.ffn_faas serve "$MODEL_PATH" --backend gpu-stepmesh`
  with the remaining options in the example. The service binds one management
  endpoint per local rank. A ready F rank reports `stepmesh_paired` in `/status`.
- With A Attention ranks, F physical FFN ranks and E routed experts, F
  must be divisible by A and E by F. Each A proxies E/A consecutive experts
  through F/A servers. Each F holds E/F consecutive experts. The model
  supplies E and top-k. No additional mapping flag is needed. Use contiguous
  placement on every layer. The Attention DP group must support the selected
  DeepEP configuration and interconnect.
- Set `capacity_tokens_per_rank` to cover the largest local Attention batch
  including profiling and padding. The default is the local scheduler's
  `max_num_batched_tokens`. All participants agree on this value. One slot
  holds up to A × capacity × min(top-k, E/F) BF16 rows. For hidden width H
  each frame takes header bytes plus 2 × H × rows and must be below 2 GiB.
  Each A owns two frames per peer per lane. Each F owns two frames per lane.
  Budget the separate DeepEP communication workspace as well.
- Omit `num_lanes` to allocate one lane per configured microbatch, or one
  lane for ordinary eager execution. An explicit value must be at least
  the configured microbatch count and match on every worker. Each stage
  owns independent slots, keys, request state, a CUDA stream and a completion
  event. `timeout_ms` defaults
  to 60000 and applies to StepMesh worker waits. An idle FFN control receive
  can be cancelled. A native `get_batch` already in progress is blocking.

### Estimate slot memory before launch

Run the estimator from the repository root. It uses the connector's BF16
allocation rules and does not start workers or access GPUs.

```bash
python -m afd_plugin.connectors.gpu.stepmesh.capacity \
  --attention 16 --experts 256 --width 6144 --tokens-per-rank 8192 --lanes 4
```

These example dimensions require 131072 rows per expert. Even with sparse
routing, all sources can select the same expert. Each lane reserves about
48 GiB per Attention rank and 3 GiB per FFN rank. Four lanes reserve about
192 GiB and 12 GiB respectively. Actual transfers use only the header and
active rows. This estimate excludes model weights, KV cache, DeepEP buffers,
temporary tensors, allocator overhead and any native transport allocations.

Add `--budget-mib 24576` to limit the estimate to 24 GiB of slots per
Attention rank. The example then fails with a maximum of 1023 tokens per
rank. At 1024 tokens the headers alone push the allocation 8192 bytes over
budget. The optional budget is for offline planning only. The connector
enforces the frame limit before connecting and never reduces capacity
automatically. Size for the largest single-stage fallback as well as
profiling and padding. Dividing the capacity by the lane count can break
fallback.

## Process setup

The AFD control store listens on `host:port`. Run one separate StepMesh
scheduler per Attention rank on that same host, on ports `port + 1 + rank`.
For the example run the following in two separate shells with `A_RANK` set
to 0 and 1 respectively. Set `RDMA_IP` to the configured host address.
Check GPU availability with `nvidia-smi` before running on a shared host.

```bash
DMLC_ROLE=scheduler DMLC_NUM_WORKER=1 DMLC_NUM_SERVER=2 DMLC_GROUP_SIZE=1 \
DMLC_PS_ROOT_URI="$RDMA_IP" DMLC_NODE_HOST="$RDMA_IP" \
DMLC_PS_ROOT_PORT=$((29181 + A_RANK)) DMLC_ENABLE_RDMA=ibverbs \
DMLC_INTERFACE=auto STEPMESH_GPU=0 STEPMESH_SPLIT_QP_LAG=0 \
python3 -c 'import torch, fserver_lib as mesh; mesh.init(); mesh.stop()'
```

Set `DMLC_NODE_HOST` to each worker's own RDMA interface address. Leave
group-specific DMLC variables unset on A and F workers. The connector
assigns them from the validated topology. Each scheduler serves one worker
and F/A servers. Stop the participating processes together after draining
all requests. Native StepMesh shutdown includes a group barrier.

## Data flow

DeepEP dispatch returns one row per token and destination rank. The A rank
expands every local top-k match into a separate expert batch and retains the
row indices and weights. It issues one directed request per F before waiting.
Each frame carries a 64-byte header with magic, version, sequence, layer,
lane, first global expert, total rows and width. Single-expert F ranks retain
the v1 wire layout. Grouped v2 frames add one int64 row count per local
expert padded to a multiple of 64 bytes, followed by BF16 groups in increasing
expert order. Zero counts keep the slots of idle experts. A fully idle F
receives and replies with just the header and counts. Reply sizes and group
boundaries must match the request. Warmup registers maximum lengths.
Update both roles together because the startup handshake now includes E.

The F rank passes local slot zero for a single expert or cumulative group
ends for multiple experts. Every received row has one route with unit weight.
The A rank accumulates the returned rows in FP32 using the original route
weights, then invokes DeepEP combine with BF16 rows and the dispatch handle.
Shared experts and model-specific output scaling remain with the model.

## Host tests

```bash
python -m pytest tests/unit/connectors/gpu/stepmesh
```

The CPU tests use in-memory network peers and a file store. They exercise
one, two and three outstanding batches per layer, including reverse-order
drains, stale contexts, empty experts and reuse across layers and steps.
The CPU and CUDA checks share the [SwiGLU workload](../../tests/gpu/stepmesh_workload.py).

## DBO and XBO in eager mode

Remove the explicit `"num_lanes": 1` from the JSON above when enabling
microbatching. Use the same flags on both roles, or configure the FFN's
lane capacity explicitly to match Attention. Retain the model-specific
restrictions on microbatching.

| Schedule | Attention flags | Lanes when inferred |
| --- | --- | --- |
| Ordinary eager | `--enforce-eager` | 1 |
| DBO | `--enforce-eager --enable-dbo` | 2 |
| XBO | `--enforce-eager --ubatch-size 3` | 3 |
| XBO | `--enforce-eager --ubatch-size 4` | 4 |

Use `--ubatch-size` alone for XBO. With DBO enabled vLLM selects two
microbatches. The native DP handshake and thresholds determine whether
a step uses one or multiple stages. The AFD control payload carries the
active stage IDs starting at zero. A single-stage fallback reuses lane
zero without reallocating buffers. Increasing capacity alone does not
enable native scheduling.

## Stage ordering

Each Attention microbatch yields after dispatch and any local shared
expert calculation. It combines its result when the native ring returns
control to it, then immediately proceeds to its next layer. For three
stages the first two layers follow this order, where D is dispatch and
C is combine. Both A ranks must issue identical collective orders.

```text
D0 D1 D2   C0 D0'   C1 D1'   C2 D2'   C0' C1' C2'
```

StepMesh preposts the matching return buffer with each push. The FFN
runner posts each reply before receiving the next stage. Each A keeps a
separate dispatch handle, indices and routing weights per stage. Each F
receives requests in submission order and returns the matching context.
Drain the previous request before reusing a stage. A failed native transfer
requires restarting the group. Each stage advances its own layer sequence.

Stage operations wait for the caller's stream, then signal their completion
back to it. `synchronize_lanes()` joins the recorded CUDA events. It does
not receive outstanding network replies. The DeepEP buffer is shared on
each A. The checks below cover state isolation, scheduling order and
routing correctness. Measure throughput separately.
Graph capture and replay remain disabled. The eager path reads dynamic
counts on the host and calls native StepMesh waits from Python.

## Single-node 2A4F check

Run [the launcher](../../tests/gpu/stepmesh_ep2.py) from the afd-plugin
repository root. It uses the connector factory and a minimal model config,
two synthetic MoE layers, hidden width 6144 and top-2 routing. Only A0 and
A1 join the Gloo process group used to bootstrap DeepEP 1.2.1. Two local
StepMesh schedulers start automatically. Reserve four consecutive TCP ports
for the control store, the two schedulers and the A group, respectively.

Check the plan anywhere without importing CUDA or contacting a host.

```bash
python3 -m tests.gpu.stepmesh_ep2 --host 192.0.2.10 --gpus 0,1,2,3,4,5 --dry-run
```

For the hardware run use a compatible vLLM, PyTorch, DeepEP 1.2.1 and the
directed CUDA build of the sibling StepMesh repository. Set `RDMA_IP` to
the local RDMA address. Check `nvidia-smi` on the host first, since container
process listings can be incomplete. Select six idle physical GPU indices
in A0,A1,F0,F1,F2,F3 order with NVLink between the two A devices and
GPUDirect RDMA working. The launcher checks again before spawning and
rejects selected GPUs with compute clients, nonzero utilization, more than
8 MiB used, or unknown occupancy. These checks do not reserve the GPUs.

```bash
export PYTHONPATH="$PWD:$PWD/../StepMesh/cuda_build:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$PWD/../StepMesh/cuda_build/deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" --stages 1
```

Start with a single stage. After it passes, repeat with `--stages 2` and
`--stages 3 --repeats 5`. Each repeat uses uneven batches, idle experts,
and two experts at capacity. F checks received row counts. A evaluates all
four synthetic experts on the original tokens and applies top-2 weights,
rounding each owner's sum to BF16 before addition. The reference splits or
pads source rows to match each expert's expected GEMM batch size, calculated
from the input routes alone. Different batch sizes can change FP32 reduction
order and cause a one-ULP difference after BF16 rounding. Both A ranks must report
`max_abs_error=0.0` and all processes must exit cleanly. The parent stops its
own children on failure or timeout (default 240 seconds). This standalone
check does not load a model checkpoint or run the vLLM scheduler.

### Token-level checks

Add `--check-tokens` to the standalone launcher. The flag defaults to off.
For a single host with six verified idle GPUs, set the addresses, paths
and GPU indices as above, then run the following commands. The launcher
also checks availability immediately before each run.

```bash
python3 -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
  --check-tokens --stages 1 --repeats 5
for stages in 2 3 4; do
  python3 -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
    --check-tokens --native-ubatching --stages "$stages" --repeats 5 || break
done
```

The [checker](../../afd_plugin/connectors/gpu/stepmesh/token_check.py)
uses deterministic synthetic activations. Their first eight BF16 values
encode four bytes of step ID followed by one byte each for layer, stage,
source rank and source row. This test format supports up to 256 source
rows per rank and stage. The StepMesh wire format is unchanged. The test
regenerates original inputs and routes on every worker. Only the checked
row order travels through the debug store. No expert activations or
computed answers travel through that store.

| Boundary | Invariant |
| --- | --- |
| CP1.input | Full source rows, global top-k IDs and weights match the case. |
| CP2.dispatch | Each destination sees one copy of every expected token, in any order, with correct local IDs and active weights. |
| CP3.split | Every local expert receives the correct ordered subsequence, including empty batches. |
| CP4.receive | F checks the independent routing set and every value in the sender's order. |
| CP5.expert | F checks each SwiGLU row against a separate calculation from regenerated inputs and the same weights. |
| CP6.return | A independently recomputes and compares every returned expert row before weighting. |
| CP7.combine | A reconstructs the weighted result from the original routes in source order with one BF16 rounding per owner. |

An output row is associated with its input through the verified expert
order. Its numerical result replaces the input stamp. The checker verifies
the number of calls at every boundary, including zero-row frames. Look for
`checked rows` on all six ranks, zero maximum errors on both A ranks and a
final `PASS` with `token_checks=True`. In this top-2 test, CP3 through CP6
each see twice as many rows as CP1. CP2 counts token/destination pairs.
The extra synchronization and recomputation make this a correctness test
only. Leave the flag off when measuring throughput.

The [negative tests](../../tests/unit/connectors/gpu/stepmesh/test_token_check.py)
inject stale stamps, duplicated rows, flipped expert batches, altered
weights and payloads, reply permutations and skipped boundaries.

#### Token checks observed on six H20 GPUs

All four five-repeat runs had zero maximum absolute error on both
Attention ranks. The counts below sum rows over ranks, stages and both
layers. The CP3 through CP6 column gives the count at **each** boundary.

| Schedule | CP1 input | CP2 token/destination | CP3 through CP6 per boundary | CP7 output |
| --- | ---: | ---: | ---: | ---: |
| Eager | 580 | 740 | 1,160 | 580 |
| DBO 2 | 1,300 | 1,676 | 2,600 | 1,300 |
| XBO 3 | 1,932 | 2,456 | 3,864 | 1,932 |
| XBO 4 | 2,488 | 3,192 | 4,976 | 2,488 |
| Total | 6,300 | 8,064 | 12,600 | 6,300 |

### Observed single-node results

Six H20 GPUs passed with PyTorch 2.11.0+cu130, DeepEP 1.2.1+73b6ea4
and the directed StepMesh CUDA build. The standalone launcher used
vLLM 0.26.0 for metadata imports. This check does not establish compatibility
of the full plugin with that vLLM release.

| Eager stages | Repeats | Dispatch/combine rounds | F row counts | A0 / A1 max absolute error |
| --- | --- | --- | --- | --- |
| 1 | 5 | 30 | All matched | 0 / 0 |
| 2 | 5 | 60 | All matched | 0 / 0 |
| 3 | 5 | 90 | All matched | 0 / 0 |

Each round counts one layer and stage across both A ranks. The three runs
checked 3,480 output rows in total. They cover connector correctness with
synthetic experts. They do not measure overlap, latency or throughput.

### Native microbatch verification

After checking host availability, use the same environment as above.
The launcher checks the selected devices before each run.

```bash
for stages in 2 3 4; do
  python3 -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
    --native-ubatching --stages "$stages" --repeats 5 || break
done
```

The test uses vLLM's native microbatch contexts and shared expert wrapper,
the AFD yield operator, the routed FFN reply loop and real transports.
Each repeat interleaves a single-stage fallback with three scheduled
steps, each on two MoE layers. The harness checks both A traces,
each shared output, all F row counts and the dense reference at zero
tolerance. The following six-H20 runs used vLLM 0.26.0 and DeepEP 1.2.1.

| Schedule | Repeats | Dispatch/combine rounds including fallback | A0 / A1 max absolute error |
| --- | --- | --- | --- |
| DBO 2 | 5 | 70 | 0 / 0 |
| XBO 3 | 5 | 100 | 0 / 0 |
| XBO 4 | 5 | 130 | 0 / 0 |

The harness supplies the microbatch inputs and stage counts directly.
Full ModelRunnerV2 batch selection, checkpoint loading, auxiliary stream
events specific to vLLM 0.34.0 and end-to-end serving remain unverified.

## Fixed-work benchmark

The [benchmark](../../tests/gpu/stepmesh_benchmark.py) compares one, two,
three and four stages over the same two synthetic routed MoE layers. One
step processes the same 48 original rows per A across all four modes.
Every source generates the same tensor, top-2 routes and scores before
slicing. Each group of four rows visits every expert twice. Use a token
count divisible by four times the stage count. Multiples of 48 work across
all four modes. Each F receives 48, 24, 16 or 12 rows per stage per layer
at the default batch size.

Preview the plan without torch, a CUDA device or a connection to a host.

```bash
python3 -m tests.gpu.stepmesh_ep2 --host 192.0.2.10 --gpus 0,1,2,3,4,5 \
  --benchmark --stages 3 --dry-run
```

For real measurements, first check host availability with `nvidia-smi`
and use the single-node setup above. Use the same devices, clock settings
and token count for each comparison. The launcher rechecks all six devices
on every invocation. Benchmark mode selects the native microbatch ring
automatically for multiple stages.

```bash
for stages in 1 2 3 4; do
  python3 -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus "$IDLE_GPUS" \
    --benchmark --stages "$stages" --tokens-per-rank 48 \
    --warmup 5 --iterations 30 || break
done
```

A0 prints one JSON record. Keep it only after all workers exit and the
parent prints `PASS benchmark`. Raw `rank_ms` series are ordered A0, A1.
The aggregate uses the slower A for each synchronized step. `p50_ms` is
the median and `p95_ms` uses the nearest rank. `tokens_per_second` divides
the source tokens across both A ranks by mean step time. Each original
token counts once across layers and top-2 duplicates.

The measured interval includes metadata publication, thread handoffs,
routing transfers, FFN compute, response waits and completion of the A
streams. Input creation, reference evaluation, the pre-step A barrier and
warmup are excluded. The last warmup and last measured outputs are checked
against a dense reference outside the timer at zero tolerance. The seven
debug checkpoints run separately. This is an isolated MoE benchmark with
no Attention kernels, full model generation or shared experts. The two
layers use independent prebuilt inputs and synthetic SwiGLU weights.

Add `--nvtx` in a **separate** profiling run to label Attention steps,
DeepEP dispatch, expert split, StepMesh submit, receive, reply, collect,
expert compute and DeepEP combine. Inspect all worker processes in Nsight
Systems. The ranges mark host enqueue and wait regions. Check the associated
GPU kernels and streams to establish whether work actually overlaps. The
launcher timing path and NVTX traces still require hardware verification.

## GLM-5.3 prefix and first MoE

For the GLM-5.3 `GlmMoeDsaForCausalLM` checkpoint, use the decoded BF16
directory with StepMesh. The Attention wrapper retains DSA, dense layers
0–2, gate, correction bias and shared MLP. The FFN architecture resolves to
`AFDGlmMoeDsaRoutedExperts`. With TP1 and static EP, each F loads its
contiguous expert range. The native sparse shell also loads its gate
parameters for compatibility. Routing happens on A. Each F applies
the selected unweighted SwiGLU to every row.
The router uses sigmoid scores plus bias for selection, normalizes the
unbiased scores and scales routed contributions once by 2.5. The shared
output is added without this scaling.

### Extract a local prefix

From the repository root, set `SRC` to the source checkpoint directory and
`DEST` to a writable parent. All commands use local files. The first command
only needs the config and index. Export destinations must be new directories.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
TOOLS=afd_plugin/model_executor/models
python "$TOOLS/glm53_weights.py" "$SRC"
python "$TOOLS/glm53_weights.py" "$SRC" --output "$DEST/fp8"
python "$TOOLS/glm53_weights.py" "$SRC" --output "$DEST/bf16" --bf16
python "$TOOLS/glm53_moe.py" "$DEST/bf16" --verify-export "$SRC" "$DEST/fp8"
python "$TOOLS/glm53_moe.py" "$DEST/bf16" --capture "$DEST/moe3.safetensors"
python "$TOOLS/glm53_moe.py" "$DEST/bf16" --input "$DEST/moe3.safetensors"
```

The audited 141-shard index has SHA-256
`e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf`.
It uses shards 38–40 for layer 3's MoE, 1 and 20 for the remaining prefix
tensors and 141 for the final norm. Always resolve names using the local
index. Keep tokenizer files, chat template, generation config and license.
A staging directory containing just these six original shards and the full
index is incomplete as a standalone model.

The two exports retain all 256 experts, embed tokens, final norm and
independent LM head. Each expert has one shard. Layer 3 shares its DSA
index with the preceding group. Both per-layer arrays are sliced to four
entries and MTP depth is zero. The FP8 export preserves source bytes. The
BF16 export multiplies E4M3 weights by block inverse scales in FP32, rounds
to BF16, removes scales and quantization settings and preserves unquantized
tensors including the FP32 correction bias. This changes runtime precision.
Use the same BF16 directory on both sides of a parity comparison.

### CPU acceptance and scope

The tools need PyTorch and safetensors. Capture also uses Transformers
(tested with 5.14.1) and the local tokenizer. It rejects missing, unexpected
or mismatched model keys. A CPU forward saves the layer 3 input, output,
expert IDs and route weights. The oracle compares a token-by-token FP32
calculation against expert-grouped arithmetic with BF16 return and owner
reductions. For native captures, IDs must match after sorting paired routes,
weights use atol 1e-6 and rtol 1e-5, and every token's relative L2 error
against the native MoE output must be within 2%. This tolerance budgets for
several BF16 roundings. It is a smoke-test threshold for this workload.
With no input or capture option the tool uses seeded synthetic hidden states.

A seven-token CPU capture selected 40 experts across 56 routes. The maximum
absolute route weight difference was 1.20e-7 or less. Maximum per-token
relative L2 was 0.00469 or less. The prefix applies the original final norm
and LM head early. Use its logits only for a finite-value smoke check.
These tests do not exercise vLLM workers, DeepEP, RDMA or GPU kernels.
### Two Attention and four FFN ranks with all 256 experts

Use the configuration above with the decoded model on both roles. Keep
`n_routed_experts=256` and `num_experts_per_tok=8`. The same model also
supports 16A/256F (one expert per FFN) by changing only the role counts,
DP sizes and scheduler topology.

| Attention | FFN | StepMesh server rank | Global expert IDs |
| --- | --- | --- | --- |
| A0 | F0 | 0 | 0–63 |
| A0 | F1 | 1 | 64–127 |
| A1 | F2 | 0 | 128–191 |
| A1 | F3 | 1 | 192–255 |

For 128 tokens per A, one lane needs approximately 96 MiB of registered
slots per A and 48 MiB per F. Each F holds 4.5 GiB of BF16 routed weights
for the one sparse layer, excluding other allocations.

```bash
python -m afd_plugin.connectors.gpu.stepmesh.capacity \
  --attention 2 --ffn-ranks 4 --experts 256 --top-k 8 \
  --width 6144 --tokens-per-rank 128 --lanes 1
```

For a standalone six-GPU check, place the captured native activations at
`$DEST/prefix-moe.safetensors` using the capture command above with that
filename. Keep the decoded checkpoint at `$DEST/bf16`. Preview without
accessing devices, then remove `--dry-run` only when six GPUs are idle.

```bash
python -m tests.gpu.stepmesh_ep2 --host "$RDMA_IP" --gpus 0,1,2,3,4,5 \
  --glm53-dir "$DEST" --repeats 2 --dry-run
```

This one-stage replay splits input tokens by source parity (up to 16 per
source), recalculates the routes and checks the native Top-8 pairs. Each F
loads 64 BF16 expert shards and runs reference projections on its active
slots. A adds the shared output and compares each token against the capture.
The launcher exercises connector transport independently of the vLLM model
runner. The default synthetic launcher still uses four experts and Top-2.
CPU tests cover both layouts. A shared six-H20 run on 2026-12-25 passed
two eager replays of seven tokens with 56 routes per replay. The maximum
per-token relative L2 errors were 0.00479349 on A0 and 0.00450246 on A1.
See the [run record](STEPMESH_GLM53_DEVELOPMENT.md) for the launcher settings.

## EP16 routing regression

Run the following offline test on a CPU with PyTorch.

```bash
python -m pytest tests/unit/connectors/gpu/stepmesh/test_deepep_comm.py
```

Sixteen simulated source ranks exercise the connector's dispatch expansion,
weighting and combine with 256 expert IDs. The test uses five top-8 tokens
per source, including eight routes to one owner, eight owners, two owners
and a common hot spot. Each expert writes a separate output channel so
incorrect assignments cannot cancel in the sum. All 80 source rows must
be restored after 208 token/destination rows and 640 expert rows. This
test uses in-memory collectives and synthetic replies. It does not launch
256 servers or load a GLM checkpoint.

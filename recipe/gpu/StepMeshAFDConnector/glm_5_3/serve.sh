#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# One process group per invocation. Start the two schedulers first.
set -euo pipefail
role=${1:?choose scheduler0, scheduler1, attention or ffn}
: "${RDMA_IP:?set the address of A0}" "${MODEL_PATH:?set the four-layer BF16 directory}"
export VLLM_USE_V2_MODEL_RUNNER=1
export DMLC_NODE_HOST="$RDMA_IP" DMLC_INTERFACE="${DMLC_INTERFACE:-auto}"
export STEPMESH_BIND_CPU_CORE=0 STEPMESH_SPLIT_QP_LAG=0
port=${AFD_PORT:-29180}
a=${A_GPUS:-0,1}
f=${F_GPUS:-2,3,4,5}
stages=${AFD_STAGES:-1}
aggregation=${AFD_AGGREGATION:-attention}
case "$aggregation" in
  attention|ffn|ffn_precise) ;;
  *) echo 'Invalid AFD_AGGREGATION' >&2; exit 2 ;;
esac
micro=()
max_seqs=2
if [[ ${GLM_GRAPH_TRACE:-0} == 1 || -n ${AFD_LIVE_TRACE:-} ]]; then max_seqs=16; fi
case "$stages" in
  1) ;;
  2) micro=(--enable-dbo) ;;
  3|4) micro=(--ubatch-size "$stages") ;;
  *) echo 'AFD_STAGES must be 1 (single), 2 (DBO), 3 or 4 (XBO)' >&2; exit 2 ;;
esac
if ((stages > 1)); then
  max_seqs=16
  # This small validation deployment splits decode only. Keep prefill above
  # the 256-token scheduler limit on both sides.
  micro+=(--dbo-decode-token-threshold "$stages" --dbo-prefill-token-threshold 1024)
fi

case "$role" in
  scheduler0|scheduler1)
    i=${role#scheduler}
    IFS=, read -ra devices <<< "$a"
    export CUDA_VISIBLE_DEVICES="${devices[$i]}" STEPMESH_GPU=0
    export DMLC_ROLE=scheduler DMLC_NUM_WORKER=1 DMLC_NUM_SERVER=2
    export DMLC_NODE_RANK=0 DMLC_GROUP_SIZE=1 DMLC_INSTANCE_ID=0 DMLC_RANK_OFFSET=0
    export DMLC_PS_ROOT_URI="$RDMA_IP" DMLC_PS_ROOT_PORT=$((port + 1 + i))
    export DMLC_ENABLE_RDMA=ibverbs
    cmd=(python3 -c 'import torch, fserver_lib as mesh; mesh.init(); mesh.stop()')
    ;;
  attention|ffn)
    execution=(--enforce-eager)
    graph_option=""
    default=0
    if [[ ${AFD_GRAPH_MAX_ROWS:-0} != 0 ]]; then default=1; fi
    a_graph=${AFD_ATTENTION_CUDA_GRAPH:-$default}
    f_graph=${AFD_FFN_CUDA_GRAPH:-$default}
    case "$a_graph:$f_graph" in
      0:0) roles=none ;;
      1:0) roles=attention ;;
      0:1) roles=ffn ;;
      1:1) roles=both ;;
      *) echo 'Graph switches must be 0 or 1' >&2; exit 2 ;;
    esac
    if [[ $roles != none ]]; then
      rows=${AFD_GRAPH_MAX_ROWS:-128}
      [[ $rows =~ ^[1-9][0-9]{0,5}$ ]] || { echo 'Invalid graph row capacity' >&2; exit 2; }
      max_seqs=16
      graph_option=$(printf ',"graph_max_rows":%d,"graph_roles":"%s"' "$rows" "$roles")
    fi
    if [[ $roles == both || $roles == "$role" ]]; then
      sizes=4,8,12
      if [[ $stages == 3 ]]; then sizes=3,6,9,12; fi
      execution=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":['"$sizes"']}')
    fi
    config=$(printf '{"afd":{"role":"%s","connector":"StepMeshAFDConnector","host":"%s","port":%d,"num_attention_ranks":2,"num_ffn_ranks":4,"compute_gate_on_attention":true,"afd_process_group_timeout_s":600,"connector_extra_config":{"capacity_tokens_per_rank":256,"num_lanes":%d,"aggregation":"%s"%s}}}' "$role" "$RDMA_IP" "$port" "$stages" "$aggregation" "$graph_option")
    common=(--tensor-parallel-size 1 --enable-expert-parallel "${execution[@]}"
      --dtype bfloat16 "${micro[@]}" --max-num-seqs "$max_seqs" --max-model-len 256
      --max-num-batched-tokens 256 --additional-config "$config")
    if [[ "$role" == attention ]]; then
      export CUDA_VISIBLE_DEVICES="$a"
      if [[ ${GLM_GRAPH_TRACE:-0} == 1 || -n ${AFD_LIVE_TRACE:-} ]]; then
        common+=(--no-enable-prefix-caching)
      fi
      # Leave time for both mesh barriers and DeepEP destruction before TERM.
      export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="${VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS:-15}"
      cmd=(vllm serve "$MODEL_PATH" --data-parallel-size 2 --served-model-name glm4l
        --host 127.0.0.1 --port 29401 --shutdown-timeout 30
        --kv-cache-memory-bytes 536870912
        --gpu-memory-utilization "${A_MEMORY_FRACTION:-0.20}" "${common[@]}")
    else
      export CUDA_VISIBLE_DEVICES="$f"
      cmd=(torchrun --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1
        --master-port 29550 -m afd_plugin.ffn_faas serve "$MODEL_PATH"
        --backend gpu-stepmesh --data-parallel-size 4 --status-port 29700 "${common[@]}")
    fi
    ;;
  *) echo "Unknown role: $role" >&2; exit 2 ;;
esac

if [[ ${2:-} == --dry-run ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%s scheduler_port=%s\n' "$CUDA_VISIBLE_DEVICES" "${DMLC_PS_ROOT_PORT:-none}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi
[[ $# == 1 ]] || { echo 'Only --dry-run is accepted' >&2; exit 2; }
nvidia-smi
exec "${cmd[@]}"

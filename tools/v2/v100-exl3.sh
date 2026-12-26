#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-host reference profile. 1 foreground process per stage; no auto-pack.
set -euo pipefail
fail() { printf 'v100-exl3: %s\n' "$*" >&2; exit 1; }
[[ $# == 2 && ( $1 == plan || $1 == serve ) && ( $2 == 0 || $2 == 1 ) ]] ||
  fail 'Usage: tools/v2/v100-exl3.sh {plan|serve} {0|1}'
mode=$1; s=$2
: "${OUT:?absolute build directory}" "${CUDA_HOME:?CUDA toolkit}" "${DATA:?prepared directory}"
[[ $DATA = /* && $OUT = /* && $CUDA_HOME = /* ]] || fail 'Use absolute paths'
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cli=$OUT/target/release/onecat
[[ -x $cli && -r $OUT/build/lib1cat_sm70.so ]] || fail 'Use the matching CLI and SM70 library'
# Hold a shared lock across the receipt check and the lifetime of this stage.
# Never pack or modify the model on startup.
exec 8<"$DATA"
flock -n -s 8 || fail 'Preparation in progress'
"$root/prepare.sh" --check >&2

# Host-specific: adapt these 2 physical NVLink groups and NUMA nodes together.
masks=("${MASK0:-0,1,2,3}" "${MASK1:-4,5,6,7}")
nodes=("${CPU0:-0}" "${CPU1:-1}")
master=${MASTER:-29500}; port=${PORT:-18000}
for p in "$master" "$port"; do
  [[ $p =~ ^[1-9][0-9]{0,4}$ ]] || fail 'Invalid port'
  (( p >= 1024 && p <= 65535 )) || fail 'Port outside 1024–65535'
done
[[ $port != "$master" && ${nodes[s]} =~ ^[0-9]+$ ]] || fail 'Use distinct ports and a numeric NUMA node'
for mask in "${masks[@]}"; do
  [[ $mask =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){3}$ ]] || fail 'Expected 4 nvidia-smi indices per mask'
done
[[ $(printf '%s\n' "${masks[@]}" | tr ',' '\n' | sort -u | wc -l) == 8 ]] || fail 'GPU groups must be disjoint'
IFS=, read -ra physical <<< "${masks[s]}"
uuids=()
for id in "${physical[@]}"; do
  info=$(nvidia-smi -i "$id" --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
  IFS=, read -r uuid free load <<< "${info// /}"
  [[ $uuid == GPU-* && $free =~ ^[0-9]+$ && $load == 0 ]] || fail "GPU $id: busy or unreadable"
  (( free >= 31743 )) || fail "GPU $id: need at least 31743 MiB free"
  apps=$(nvidia-smi -i "$id" --query-compute-apps=pid --format=csv,noheader,nounits)
  [[ -z $apps ]] || fail "GPU $id: another compute process is present"
  uuids+=("$uuid")
done
uuid_mask=$(IFS=,; echo "${uuids[*]}")
unset ONECAT_DSPARK_DIR
export CUDA_VISIBLE_DEVICES="$uuid_mask" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_DISABLE=1
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 RUST_LOG=info RUST_BACKTRACE=1
export ONECAT_ENGRAM_DIR="$DATA/engram-view"
export LD_LIBRARY_PATH="$OUT/build:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
runner=(numactl --cpunodebind="${nodes[s]}" "$cli" "$mode"
  --model "$DATA/model-view" --pack-dir "$DATA/packs/pp$s" --devices '0,1,2,3'
  --tp 4 --pp 2 --pp-stage "$s" --kv-codec fp16 --mtp-steps 5
  --max-context 262144 --max-concurrency 4 --gpu-memory-util 0.943 --prefill-chunk 1024)
if [[ $mode == plan ]]; then
  plan=$("${runner[@]}" --json)
  printf '%s\n' "$plan"
  jq -e --argjson s "$s" '
    .tp_size==4 and .pp_size==2 and .sm_version=="SM70" and .nvlink_full_mesh and
    .mtp_steps==5 and .spec_dynamic and .enable_cudagraph and .graph_buckets==[1,2,4] and
    .enable_prefix_cache and .block_size==16 and .devices==[0,1,2,3] and
    .max_context==262144 and .max_concurrency==4 and .prefill_chunk==1024 and
    .exl3_partition.split==20 and .exl3_partition.ep==false and .exl3_partition.staging_blocks==16 and
    .kernels.kv_codec=="fp16" and .kernels.moe=="sm70_moe_exl3_mul1_v1" and
    .accel.gemm.active and .accel.moe.active and .accel.moe.policy=="exl3_mul1_v1" and
    .accel.spec.active and .vram.kv_capacity_tokens>=1048576 and
    (if $s==0 then .exl3_partition.dspark==null and .vram.kv_block_bytes==7680
     else .exl3_partition.dspark.arena_bytes>0 and .vram.kv_block_bytes==5120 end)
  ' <<< "$plan" >/dev/null || fail "PP$s plan does not meet the measured profile"
  exit 0
fi
exec "${runner[@]}" --pp-master "127.0.0.1:$master" --host 127.0.0.1 --port "$port" \
  --served-name deepseek-v4.1-flash --cors-allow-origin none

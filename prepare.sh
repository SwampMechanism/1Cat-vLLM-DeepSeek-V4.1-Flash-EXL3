#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Offline preparation for the pinned Flash EXL3 release. Never runs plan or serve.
set -euo pipefail
shopt -s inherit_errexit
umask 077
export LC_ALL=C TZ=UTC
fail() { printf 'prepare: %s\n' "$*" >&2; exit 1; }
usage() {
  printf '%s\n' 'Usage: ./prepare.sh [--dry-run] [--vision] [CHECKPOINT]' \
    '       ./prepare.sh --check' \
    'DATA: existing dedicated directory. OUT and CUDA_HOME: see the build guide.' \
    "CHECKPOINT defaults to \$DATA/weights; accepts the repo or its model/ directory." \
    "ORIG defaults to \$DATA/engram-originals (original shards 47 and 48)." \
    '--dry-run: inspect paths, caches and free space without writing or reading weight payloads.' \
    '--check: check existing preparation receipts only. --vision: opt in before startup.'
}
mode=prepare; vision=0; source_dir=''
for arg in "$@"; do
  case $arg in
    -h|--help) usage; exit 0 ;;
    --check|--dry-run) [[ $mode == prepare ]] || fail 'Choose one inspection mode'; mode=${arg#--} ;;
    --vision) vision=1 ;;
    -*) fail "Unknown option: $arg" ;;
    *) [[ -z $source_dir ]] || fail 'Supply only one checkpoint'; source_dir=$arg ;;
  esac
done
[[ $mode != check || ( -z $source_dir && $vision == 0 ) ]] || fail '--check takes no other arguments'
: "${DATA:?Set DATA to an existing directory on a dedicated volume}"
[[ $DATA = /* && -d $DATA ]] || fail 'DATA must be an existing absolute directory'
DATA=$(realpath -e -- "$DATA")
for cmd in flock jq sha256sum stat; do command -v "$cmd" >/dev/null || fail "Missing $cmd"; done
exec 9<"$DATA"
if [[ $mode == prepare ]]; then flock -n -x 9; else flock -n -s 9; fi || fail 'Another preparation is active'
model=$DATA/model-view
view=$DATA/engram-view
packs=$DATA/packs
marker=$model/.require-dsv41-vision
receipt=.onecat-prepared-v1
# SHA-256 of model/MANIFEST.sha256 at 2d9428a036f1d31cc5069ed020a86aea66de8f1a.
manifest=82b551a2e765003a1a9bf6efc73d58360220761ee875bcda30ba0cde81e5c86a
inputs=(MANIFEST.sha256 config.json tokenizer.json tokenizer_config.json chat_template.jinja
        exl3_moe_plan.json model.safetensors.index.json model-dense-0000{1..5}.safetensors
        model-experts-L{00..39}.safetensors)
tables=(model-0004{7,8}-of-00048.safetensors)
ranks=(rank{0..3}.1cw)
# File identities are a fast stale-cache check for immutable inputs, not payload hashes.
stamp() (
  cd -- "$1"; shift
  for f in "$@"; do [[ -f $f && -s $f ]] || fail "Missing or empty: $PWD/$f"; done
  stat -Lc '%n %d %i %s %y %z' -- "$@"
)
inspect() (
  cd -- "$1"
  printf '%s\n' "$manifest pp2-tp4-20+20-mul1-v1-dspark5"
  case $2 in
    model) stamp . "${inputs[@]}" generation_config.json ;;
    engram)
      for file in engram_small.safetensors engram-01.rows engram-14.rows; do
        [[ ! -e $file ]] || fail "Mixed legacy and split Engram files: $PWD/$file"
      done
      stamp . "${tables[@]}" engram_hash.safetensors engram_small.safetensors.index.json ;;
    pp0|pp1)
      jq -e --argjson s "${2#pp}" '
        .model_arch=="DeepseekV41ForCausalLM" and .pp_size==2 and .tp_size==4 and
        .pp_stage==$s and .pp_partition==[20,20] and .start_layer==($s*20) and
        .end_layer==($s*20+20) and .num_experts==384 and .shard_lm_head==true and
        .routed_layout=="exl3_mul1_v1" and .onecat_placement=="tp" and
        (.widths_fnv64|length)==2 and
        (if $s==1 then (.dspark_manifest_hashes|length)==8 else .dspark_manifest_hashes==null end)
      ' stage_info.json >/dev/null || fail "Wrong $2 stage or DSpark metadata"
      stamp . stage_info.json config.json tokenizer.json tokenizer_config.json chat_template.jinja \
        generation_config.json "${ranks[@]}"
      if [[ $2 == pp1 ]]; then
        [[ ! -e dsv41_dspark/stage_info.json ]] || fail 'Unexpected stage metadata inside the draft'
        stamp . dsv41_dspark/config.json dsv41_dspark/rank{0..3}.1cw
      else
        [[ ! -e dsv41_dspark && ! -L dsv41_dspark ]] || fail 'Unexpected PP0 draft'
      fi ;;
  esac
)
components=(model engram pp0 pp1)
dirs=("$model" "$view" "$packs/pp0" "$packs/pp1")
missing=()
[[ ! -L $packs ]] || fail 'packs must not be a symlink'
for i in "${!dirs[@]}"; do
  dir=${dirs[i]}; kind=${components[i]}
  if [[ ! -e $dir && ! -L $dir ]]; then
    [[ $mode != check ]] || fail "Not prepared: $dir"
    missing+=("$i"); printf 'Build %s\n' "$dir"; continue
  fi
  [[ -d $dir && ! -L $dir && -f $dir/$receipt ]] || fail "Unmanaged or incomplete: $dir. Use a fresh DATA directory."
  actual=$(inspect "$dir" "$kind")
  [[ $actual == "$(<"$dir/$receipt")" ]] || fail "Stale $kind receipt: $dir. Do not mix or repair packs in place."
  printf 'Reuse %s\n' "$dir"
done
for dir in "$model" "$packs/pp0" "$packs/pp1"; do
  for file in "$dir"/{,engram/}engram_small.safetensors.index.json; do
    [[ ! -e $file ]] || fail "Engram override would shadow the verified view: $file"
  done
done
[[ ! -L $marker && ( ! -e $marker || -f $marker ) ]] || fail 'Invalid vision marker'
if [[ $mode == check ]]; then
  if [[ -f $marker ]]; then echo 'Vision required'; else echo 'Text only'; fi
  exit 0
fi
: "${OUT:?Set OUT as in the build guide}" "${CUDA_HOME:?CUDA toolkit directory}"
[[ $OUT = /* && $CUDA_HOME = /* ]] || fail 'OUT and CUDA_HOME must be absolute'
cli=$OUT/target/release/onecat
adapter=$OUT/target/release/examples/engram1214
dseh=$(realpath -e -- "$(dirname -- "$0")/assets/engram-1214/engram_hash.bin")
[[ -x $cli && -x $adapter && -r $OUT/build/lib1cat_sm70.so ]] || fail 'Build onecat, lib1cat_sm70.so and the engram1214 example first'
export LD_LIBRARY_PATH="$OUT/build:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
unset ONECAT_DSPARK_DIR ONECAT_ENGRAM_DIR
src=$(realpath -e -- "${source_dir:-$DATA/weights}")
if [[ -f $src/model/MANIFEST.sha256 ]]; then src=$src/model; fi
orig=$(realpath -e -- "${ORIG:-$DATA/engram-originals}")
[[ $DATA/ != "$orig/"* && $DATA/ != "$src/"* ]] || fail 'Keep DATA outside the source directories'
printf '%s  %s\n' "$manifest" "$src/MANIFEST.sha256" | sha256sum --strict --quiet --check -
printf '%s  %s\n' 659cc86ca69dca3ddc82bbc2710b138256dcb983f1135eddb76da392a7665431 "$dseh" | sha256sum --strict --quiet --check -
source_stamp=$(stamp "$src" "${inputs[@]}")
table_stamp=$(stamp "$orig" "${tables[@]}")
# Catch truncated downloads and LFS pointers before reading the 45 checkpoint shards.
[[ $(stat -Lc %s "$orig/${tables[0]}") == 101535150936 &&
   $(stat -Lc %s "$orig/${tables[1]}") == 101537926640 ]] || fail 'Unexpected byte counts for Engram shards 47/48'
check_sources() {
  local current
  if [[ -d $model ]]; then
    current=$(stamp "$model" "${inputs[@]}"); [[ $current == "$source_stamp" ]] || fail 'Changed checkpoint or different model view'
  fi
  if [[ -d $view ]]; then
    current=$(stamp "$view" "${tables[@]}"); [[ $current == "$table_stamp" ]] || fail 'Changed Engram files or different view'
  fi
}
check_sources
# Reserve 230 GiB on a fresh run; do not charge for a completed stage twice.
need=0
if [[ ! -d $packs/pp0 ]]; then need=$((need+120)); fi
if [[ ! -d $packs/pp1 ]]; then need=$((need+110)); fi
if (( need )); then
  dev=$(stat -Lc %d "$DATA"); rootdev=$(stat -Lc %d /)
  [[ $dev != "$rootdev" ]] || fail 'Refusing to pack on the system filesystem'
  if [[ -e $packs ]]; then
    [[ -d $packs && $(stat -Lc %d "$packs") == "$dev" ]] || fail 'packs must be on the DATA filesystem'
  fi
  free=$(df -B1 --output=avail -- "$DATA" | tail -n 1)
  [[ $free =~ ^[[:space:]]*[0-9]+$ ]] || fail 'Could not determine available space'
  (( free >= need*1024**3 )) || fail "Need $need GiB free on $DATA"
  printf 'Space: %d GiB available, %d GiB required\n' "$((free/1024**3))" "$need"
fi
if (( vision )) && [[ ! -f $marker ]]; then echo 'Will enable still-image input'; fi
[[ $mode != dry-run ]] || exit 0
work=''
trap 'if [[ -n $work ]]; then printf "Incomplete preparation; inspect %s before retrying.\n" "$work" >&2; fi' EXIT
for i in "${missing[@]}"; do
  dir=${dirs[i]}; kind=${components[i]}
  # Stage beside the destination so mv cannot fall back to a cross-mount copy.
  if [[ $kind == pp0 || $kind == pp1 ]]; then mkdir -p -- "$packs"; fi
  work=$(mktemp -d -- "${dir%/*}/.prepare-$kind.XXXXXXXX")
  tmp=$work/new
  case $kind in
    model)
      mkdir -- "$tmp"
      for name in "${inputs[@]}"; do ln -s -- "$src/$name" "$tmp/$name"; done
      echo 'Verifying the 45 shards and runtime metadata (full read)'
      # Require a pinned checksum for every linked runtime file, not the card or calibration assets.
      ( cd -- "$tmp"
        printf '%s\n' "${inputs[@]:1}" | awk 'NR==FNR {hash[$2]=$1; next}
          !($1 in hash) {exit 1} {print hash[$1] "  " $1}' MANIFEST.sha256 - |
          sha256sum --strict --quiet --check -
      )
      printf '%s\n' '{"do_sample":true,"temperature":1,"top_p":1,"top_k":64}' > "$tmp/generation_config.json" ;;
    engram) "$adapter" "$dseh" "$orig" --rehash "$tmp" ;;
    pp0|pp1)
      draft=(); if [[ $kind == pp1 ]]; then draft=(--dspark-dir "$model"); fi
      "$cli" pack --model "$model" --tp 4 --pp 2 --layer-split 20,20 --pp-stage "${kind#pp}" \
        --out "$tmp" "${draft[@]}" ;;
  esac
  inspect "$tmp" "$kind" > "$tmp/$receipt"
  if [[ $kind == model ]]; then
    [[ $(stamp "$tmp" "${inputs[@]}") == "$source_stamp" ]] || fail 'Checkpoint changed while verifying'
  elif [[ $kind == engram ]]; then
    [[ $(stamp "$tmp" "${tables[@]}") == "$table_stamp" ]] || fail 'Engram files changed while verifying'
  fi
  check_sources
  mv -Tn -- "$tmp" "$dir"
  rmdir -- "$work"; work=''
  check_sources
done
if (( vision )) && [[ ! -f $marker ]]; then ( set -C; : > "$marker" ); fi
printf 'Prepared PP2 × TP4 + DSpark5. Run both plans before serving.\n'

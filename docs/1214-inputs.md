# Prepare and serve DeepSeek V4.1 Flash EXL3

This is the **single-host, eight-V100** setup for our [measured checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw). Use the `v100-exl3` branch and [build the CLI and SM70 library together](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile). The recorded runs reused prepared packs. The commands below document the fresh setup from the public inputs; we have not repeated that entire workflow on a clean machine for this publication.

The model name alone is not enough to establish compatibility. This profile uses a 40-layer, 5,120-wide target with 384 routed experts per layer, top-6 routing, 2,304 intermediate channels, MUL1 codes, the matching MLA schedule and Engram layers 1 and 14. The [packer](../crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) and [planner](../crates/onecat-plan/src/exl3.rs) check those assumptions. Do not substitute another revision's tables or a dense checkpoint.

## External inputs

| Input | What goes where |
| --- | --- |
| [Checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/tree/2d9428a036f1d31cc5069ed020a86aea66de8f1a/model) | The **`model/` subdirectory** contains five dense and 40 expert shards, config, tokenizer and `exl3_moe_plan.json`. Do not point `--model` at the repository root. The dense edits are already applied. |
| DSpark5 | The same checkpoint contains three draft layers with 128 experts. Use the **same path** for `MODEL` and `DSPARK` when packing stage 1. The draft retains MXFP4 experts and FP8 projections. |
| [Original Engram tables](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | Original shards 47 and 48, stored together outside `model/`. The [reader](../crates/onecat-models/src/deepseek_v41/engram_1214.rs) checks their exact sizes, offsets and hashes. Keep them available after setup. |
| [DSEH v1 metadata](../assets/engram-1214/) | Included with the engine. It maps tokenizer IDs to Engram buckets. It is **not** a substitute for the two embedding shards. |

Allow about **420 GB** for the downloads alone (216.50 GB checkpoint and 203.07 GB tables), plus hundreds of GB for stage packs, build products and caches. Use a dedicated volume, not a small system partition. The example assumes Bash, a current Hugging Face `hf` CLI for optional downloads, GNU coreutils and a filesystem supporting hard links. The runtime itself uses neither Python nor PyTorch.

### Download or use verified local files

From the source root, set `DATA` to an absolute directory on that volume. If you already have the exact files, set `WEIGHTS` and `ORIG` to those locations and skip both `hf download` commands. Use the `OUT`, `CUDA_HOME`, Cargo and library settings from the build guide.

```bash
set -euo pipefail
: "${DATA:?absolute data directory}" "${OUT:?absolute build directory}" "${CUDA_HOME:?CUDA toolkit}"
[[ $DATA = /* && $OUT = /* && -d $DATA ]]
WEIGHTS="$DATA/weights"
ORIG="$DATA/engram-originals"
DSEH="$PWD/assets/engram-1214/engram_hash.bin"
VIEW="$DATA/engram-view"
PACK_ROOT="$DATA/packs"
MODEL="$DATA/model-view"
DSPARK="$MODEL"
cli="$OUT/target/release/onecat"
df -h "$DATA"
```

Only after checking available space:

```bash
hf download mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw \
  --revision 2d9428a036f1d31cc5069ed020a86aea66de8f1a --local-dir "$WEIGHTS"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir "$ORIG"
```

Verify the manifests. Hashing these files reads hundreds of GB. For a pre-existing model-only download, verify `model/MANIFEST.sha256` from inside `model/` instead of the full repository manifest, and use the [published Engram checksums](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/ENGRAM.sha256).

```bash
( cd "$WEIGHTS" && sha256sum --strict --check SHA256SUMS )
( cd "$ORIG" && sha256sum --strict --check "$WEIGHTS/ENGRAM.sha256" )
printf '%s  %s\n' 659cc86ca69dca3ddc82bbc2710b138256dcb983f1135eddb76da392a7665431 "$DSEH" | sha256sum --strict --check
```

## Prepare once, only if needed

Skip this section if you already have the corresponding prepared model view, Engram view and packs. Always use new destinations. The model view below uses **hard links** on the same filesystem so that it can carry two local settings without copying the checkpoint. Never edit existing files through these links. On another filesystem use a separate verified copy instead.

```bash
[[ ! -e $MODEL && ! -L $MODEL && ! -e $VIEW && ! -L $VIEW ]]
[[ ! -e $PACK_ROOT/pp0 && ! -e $PACK_ROOT/pp1 ]]
mkdir -p "$PACK_ROOT"
mkdir "$MODEL"
cp -al "$WEIGHTS/model/." "$MODEL/"
# Add only new files. Do not overwrite a supplied generation configuration.
[[ ! -e $MODEL/generation_config.json && ! -L $MODEL/generation_config.json ]]
( set -C; printf '%s\n' '{"do_sample":true,"temperature":1,"top_p":1,"top_k":64}' > "$MODEL/generation_config.json" )
```

For **still images**, first check the [tower and VL bias requirements](1214-vision.md#enable-images-on-b-only), then create the opt-in marker in this new view: `( set -C; : > "$MODEL/.require-dsv41-vision" )`. Without it the HTTP API rejects media. A text-only pack does not supply the tower. Both processes must see the same model view.

The adapter below checks the original shards again, links them into a fresh view and writes the index last. It does not convert the embeddings to a second row store. The stage packer rearranges existing EXL3 codes; it does not recalibrate or requantize weights.

```bash
cargo run --manifest-path crates/Cargo.toml --locked --offline --release \
  -p onecat-models --example engram1214 -- "$DSEH" "$ORIG" --rehash "$VIEW"
"$cli" pack --model "$MODEL" --tp 4 --pp 2 --layer-split 20,20 --pp-stage 0 \
  --out "$PACK_ROOT/pp0"
"$cli" pack --model "$MODEL" --tp 4 --pp 2 --layer-split 20,20 --pp-stage 1 \
  --out "$PACK_ROOT/pp1" --dspark-dir "$DSPARK"
```

Check both `stage_info.json` files: `exl3_mul1_v1`, `tp` placement (not `--exl3-ep`), partition `[20,20]`, four target ranks on each stage and four **paired** draft ranks in `pp1/dsv41_dspark/`. Preserve the matching manifests. Do not set `--dspark-dir` on `serve` for these packs. Moving or replacing the original tables invalidates the recorded file identities; create a new validated Engram view rather than editing its stamps.

## Plan before serving

Use an idle, reserved host. Check `nvidia-smi topo -m` for **two disjoint four-card NVLink groups**. The planner’s peer-access flag alone does not establish the physical links. Adapt the masks below to actual PCI ordering. Ensure sufficient host memory, memlock, local storage bandwidth and a loadable `libnccl.so.2`. Use two unused loopback ports, one for PP control and one for the API.

Run the following block in **both** terminals after setting `DATA`, `OUT` and `CUDA_HOME` to the same absolute paths. Remove competing `engram/` indexes from the configuration: the pack and model roots take precedence over `ONECAT_ENGRAM_DIR`.

```bash
: "${DATA:?}" "${OUT:?}" "${CUDA_HOME:?}"
cli="$OUT/target/release/onecat"
MODEL="$DATA/model-view"; PACK_ROOT="$DATA/packs"; VIEW="$DATA/engram-view"
MASK0=0,1,2,3; MASK1=4,5,6,7
MASTER=29500; PORT=18000
[[ $MASTER != "$PORT" && -x $cli && -d $PACK_ROOT/pp0 && -d $PACK_ROOT/pp1/dsv41_dspark ]] || exit 1
[[ -r $MODEL/config.json && -r $VIEW/engram_small.safetensors.index.json ]] || exit 1
unset NVIDIA_VISIBLE_DEVICES ONECAT_DSPARK_DIR
export ONECAT_ENGRAM_DIR="$VIEW" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_DISABLE=1
export LD_LIBRARY_PATH="$OUT/build:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
stage() {
  local s=$1 mask=$2 mode=$3; shift 3
  CUDA_VISIBLE_DEVICES="$mask" "$cli" "$mode" --model "$MODEL" --devices 0,1,2,3 \
    --tp 4 --pp 2 --pp-stage "$s" --pack-dir "$PACK_ROOT/pp$s" --kv-codec fp16 \
    --mtp-steps 5 --max-context 262144 --max-concurrency 4 \
    --gpu-memory-util 0.943 --prefill-chunk 1024 "$@"
}
args=(--pp-master "127.0.0.1:$MASTER" --host 127.0.0.1 --port "$PORT" \
      --served-name deepseek-v4.1-flash --cors-allow-origin none)
```

Run both plans once before starting either process:

```bash
stage 0 "$MASK0" plan --json
stage 1 "$MASK1" plan --json
```

Require SM70, full peer access, active EXL3, FP16 KV and five draft steps on both plans. Only stage 1 should budget a draft arena. The measured four-slot configuration requires **at least 1,048,576 `vram.kv_capacity_tokens` on each stage**. The coordinator takes the minimum, not the sum. The post-load scheduler exposed 65,536 usable 16-token blocks after reserving 16 for staging. This describes memory capacity, not measured concurrency.

## Start the server

Start stage 0 in terminal 1, then promptly start stage 1 in terminal 2. Neither can serve by itself. Both see local device indices 0–3 after masking. Stage 0 owns HTTP.

```bash
# Terminal 1
stage 0 "$MASK0" serve "${args[@]}"
```

```bash
# Terminal 2
stage 1 "$MASK1" serve "${args[@]}"
```

Check graph capture, dynamic DSpark5, prefix reuse, actual KV capacity and the [Vision startup indicators](1214-vision.md) if using images. Keep the endpoint private. With the example port, in a third terminal:

```bash
curl -fsS http://127.0.0.1:18000/ready
curl -fsS http://127.0.0.1:18000/v1/1cat/status
curl -fsSN http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain tensor parallelism in two sentences."}],"temperature":1,"top_p":1,"top_k":64,"min_p":0,"max_tokens":256,"stream":true}'
```

This request checks the interface, not throughput. Read the [synchronization limitation](deepseek-v41-1214-sm70.md#markov-synchronization-limitation) before running competing workloads. To roll back, restore both binaries, libraries, packs and settings together; do not mix wire protocols or builds.

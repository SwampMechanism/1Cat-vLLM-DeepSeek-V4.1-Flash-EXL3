# Prepare and serve DeepSeek V4.1 Flash EXL3

[Build](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Inputs](#external-inputs) · [Pack once](#prepare-once-only-if-needed) · [Our launch parameters](#reference-launch) · [Plan](#plan-before-serving) · [Serve](#start-the-server) · [Send a request](#send-a-request)

This is the single-host **8× V100-SXM2 32 GiB** profile on `v100-exl3`. The measurements used existing packs. The scripts here make the setup explicit; they were not used to generate the historical measurements. They never download weights, stop a process or change a system service.

## External inputs

| Input | Location and purpose |
| --- | --- |
| [EXL3 2.90 bpw release](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/tree/2d9428a036f1d31cc5069ed020a86aea66de8f1a/model) | `$DATA/weights/model/`: 5 dense + 40 expert Safetensors shards, tokenizer, configuration, index, expert plan and `MANIFEST.sha256`. The OpenUncensored edits are already applied. Do not overlay them again. |
| DSpark5 | Already inside that checkpoint: 3 draft layers with 128 experts. The draft uses MXFP4 experts and FP8 projections. No separate draft download. |
| [Engram embeddings](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | `$DATA/engram-originals/`: original shards 47 and 48, outside the model directory. Keep them available and immutable. The [adapter](../crates/onecat-models/examples/engram1214.rs) verifies headers, lengths and SHA-256 and links them into a small view. |
| [DSEH metadata](../assets/engram-1214/) | Included in this repo. Maps tokenizer IDs to Engram buckets. It does not contain the embedding tables. |

**Storage:** 216.50 GB of model files + 203.07 GB of Engram + approximately 218 GB of `.1cw` = **about 638 GB** of data. These are decimal GB, before filesystem overhead, downloads in progress, build products or caches. For a fresh install allow **at least 230 GiB free after the downloads** on a dedicated volume. The helper refuses to write new packs on the root filesystem. It uses symlinks, not another copy of the inputs.

### Download or use verified local files

Use Linux, Bash ≥4.4, GNU coreutils, `awk`, `jq`, `flock` and a filesystem supporting symlinks, file locks and directory renames. For the launch profile also install `numactl`, NVIDIA drivers with `nvidia-smi` and `libnccl.so.2`. Build `onecat`, `lib1cat_sm70.so` and the `engram1214` example using the [build guide](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile). Use the same absolute paths in each terminal; substitute your own directories:

```bash
export DATA=/path/to/dedicated-volume/flash-exl3
export OUT=/path/to/onecat-build
export CUDA_HOME=/usr/local/cuda-12.8
mkdir -p -- "$DATA"
df -h "$DATA"
```

From the repository root, download only if needed. The optional `hf` client is not an inference dependency.

```bash
hf download mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw \
  --revision 2d9428a036f1d31cc5069ed020a86aea66de8f1a \
  --include 'model/*' --local-dir "$DATA/weights"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir "$DATA/engram-originals"
```

## Prepare once, only if needed

```bash
./prepare.sh --dry-run     # check paths, small pins, existing receipts and space; no writes
./prepare.sh               # verify inputs, prepare Engram, pack PP0 and PP1
./prepare.sh --check       # later: check all 4 prepared directories without repacking
```

For existing downloads, replace `./prepare.sh` with `ORIG=/path/to/tables ./prepare.sh /path/to/checkpoint`. It accepts either the download root or its `model/` directory. The automatic path pins the published manifest. If your weights differ, do not rename them or bypass validation. The [packer](../crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) and [planner](../crates/onecat-plan/src/exl3.rs) require compatible expert geometry, attention schedule, tokenizer, Engram and draft tensors.

**Optional images:** use `./prepare.sh --vision` instead, or rerun it with the same paths while both stages are stopped. This adds `.require-dsv41-vision` in the private model view, not in your download. Omitting `--vision` on a later run does not remove the marker. Read the [Vision requirements and rollback notes](1214-vision.md#enable-images-on-b-only).

### What `.1cw` does

`.1cw` is OneCat's local rank-file format, **not another quantization**. The [packer](../crates/onecat-weights/src/pack_dsv41.rs) arranges existing EXL3 codes, scales and descriptors into the [layout consumed by the SM70 kernels](1214-kernels.md#why-the-rank-widths-differ). Only the target's routed experts use EXL3. Packing also prepares the other tensors for their native execution paths and writes rank metadata. It does not recalibrate experts or run inference.

```text
$DATA/
  model-view/                 links to the checkpoint + local sampling defaults
  engram-view/                2 links, hash sidecar and validated projection index
  packs/pp0/                  stage_info.json + rank0.1cw … rank3.1cw   (layers 0–19)
  packs/pp1/                  stage_info.json + rank0.1cw … rank3.1cw   (layers 20–39)
  packs/pp1/dsv41_dspark/     rank0.1cw … rank3.1cw                     (draft)
```

| Historical `stage_info.json` | `pack_elapsed_s` | Target rank files only |
| --- | ---: | ---: |
| PP0 | 626.998 s (10 min 27 s) | 112,139,144,960 bytes |
| PP1, including draft preparation | 441.048 s (7 min 21 s) | 96,490,573,056 bytes |

These are **separate stage timers**, not an end-to-end install time. They exclude download, the helper's checkpoint verification and the adapter's 203 GB read. The additional 4 draft files are budgeted at ~9.26 GB and are not part of the stage JSON's `total_disk_bytes`. Actual wall time depends heavily on storage and CPU. Reusing the packs skips conversion, not model loading.

The 2 pack commands inside [`prepare.sh`](../prepare.sh) have this shape (shown for reference; **do not run again** against populated directories):

```text
onecat pack --model MODEL --tp 4 --pp 2 --layer-split 20,20 --pp-stage 0 --out NEW_PP0
onecat pack --model MODEL --tp 4 --pp 2 --layer-split 20,20 --pp-stage 1 --out NEW_PP1 --dspark-dir MODEL
```

`MODEL` is the same view for both stages. `--dspark-dir` is only for packing PP1. The engine [pairs the target and draft manifests](../crates/onecat-weights/src/pack_dsv41_dspark.rs); never swap draft directories between packs. We distribute the original EXL3 checkpoint because `.1cw` depends on partition, TP size, expert placement and layout version. Changing the port, sampling parameters or enabling images on B does not require repacking. Keep the original files: Vision reads the tower and routing biases from them.

### Reuse and recovery

- The helper checks the pinned manifest and verifies all linked runtime files on first preparation. It calls `engram1214 --rehash` for the original tables. The packer reopens the finalized ranks. Each completed directory is published by rename. A second invocation reuses the completed stages, even after an interrupted PP1.
- `--check` compares file identities (device, inode, size, modification and change times), stage metadata and expected files, not a full cryptographic reread. Keep the files immutable. `onecat plan` checks rank manifests, routing widths and PP1/draft pairing separately.
- A failed preparation leaves a private `.prepare-*` directory alongside its intended destination (`$DATA` or `$DATA/packs`). Check space before retrying. The helper refuses to overwrite unrecognized or stale outputs. For replaced inputs, use a fresh `DATA` directory and the explicit input paths. Do not copy receipts or edit Engram stamps. Older manually prepared packs have no receipts; keep using their original launcher and compare its arguments with the profile below.

## Reference launch

[**Executable reference: `tools/v2/v100-exl3.sh`**](../tools/v2/v100-exl3.sh). The [concurrent profile](1214-concurrency.md) uses the same launch settings as build 10 / Vision B, with [additional build features](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile). The concurrent runs had Vision enabled; `--vision` is a preparation option, not a `serve` flag. Paths and ports are examples. This is not a system service installer.

| Setting | PP0 | PP1 |
| --- | --- | --- |
| Physical cards, in `nvidia-smi` order | `MASK0=0,1,2,3` | `MASK1=4,5,6,7` |
| CPU binding | `numactl --cpunodebind=0` | `numactl --cpunodebind=1` |
| CUDA mask | UUIDs of group 0 | UUIDs of group 1 |
| Local indices after masking | `--devices 0,1,2,3` | `--devices 0,1,2,3` |
| Stage | `--pp-stage 0` | `--pp-stage 1` |
| HTTP / draft | HTTP coordinator | Native DSpark5 |

```text
--model MODEL --pack-dir PACK_ROOT/ppSTAGE --devices 0,1,2,3
--pp 2 --tp 4 --pp-stage STAGE --kv-codec fp16 --mtp-steps 5
--max-context 262144 --max-concurrency 4 --gpu-memory-util 0.943 --prefill-chunk 1024
```

CUDA Graphs, prefix caching and dynamic speculation are on by default. The measured graph buckets were `[1,2,4]`. Both processes use `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_CACHE_DISABLE=1`, `NCCL_SOCKET_IFNAME=lo`, `NCCL_IB_DISABLE=1`, `RUST_LOG=info`, `RUST_BACKTRACE=1` and `ONECAT_ENGRAM_DIR=$DATA/engram-view`. The build directory precedes CUDA `lib64` on the library path. Verify the resolved NCCL and SM70 libraries on your host. The measured service allowed unlimited memlock and 524,288 open files. The launcher does not change host limits or bind memory to NUMA nodes.

## Plan before serving

Use a reserved, idle host. Inspect `nvidia-smi topo -m` and `numactl --hardware` first. Each group needs a full NVLink mesh: the planner's peer-access flag alone does not prove physical topology. If needed, set `MASK0`, `MASK1`, `CPU0`, `CPU1`, `MASTER` (PP control port) and `PORT` (HTTP) **identically in both terminals**. The launcher resolves physical indices to UUIDs, requires disjoint groups and checks for idle cards with ≥31,743 MiB free and no compute clients. Those checks are not a reservation.

```bash
./tools/v2/v100-exl3.sh plan 0 && ./tools/v2/v100-exl3.sh plan 1
```

Stop if either plan fails. Require SM70, TP placement, `.accel.moe.policy` set to `exl3_mul1_v1` (not the experimental warp reader), FP16 KV and 5 draft steps on **both** stages, but a draft arena only on PP1. The launcher checks at least **1,048,576 `vram.kv_capacity_tokens` per stage**. The coordinator takes the minimum, not the sum. After loading, the scheduler exposed 65,536 usable 16-token blocks with 16 staging blocks reserved. This describes memory capacity, not measured concurrency.

## Start the server

After both plans succeed, start PP0 in terminal 1, then promptly start PP1 in terminal 2. Both need `DATA`, `OUT`, `CUDA_HOME` and any overrides above. Each command stays in the foreground. PP1 retries the coordinator connection for up to 120 s. If a stage exits, stop its peer before retrying.

```bash
# Terminal 1
./tools/v2/v100-exl3.sh serve 0
```

```bash
# Terminal 2
./tools/v2/v100-exl3.sh serve 1
```

Both use `--pp-master 127.0.0.1:29500 --host 127.0.0.1 --port 18000 --served-name deepseek-v4.1-flash --cors-allow-origin none` by default. Only PP0 serves HTTP. Verify graph capture, DSpark5, prefix reuse and KV capacity. Check the [startup logs](deepseek-v41-1214-sm70.md#profile-requirements) for `owner=true` on both stages, `compact=true` on PP1 and the [Vision indicators](1214-vision.md) if applicable. For pairing, look for `C4 isolated target graphs ready` on all 8 ranks. A [separate event](1214-concurrency.md#what-changed) confirms actual paired execution. Keep the endpoint private. Avoid competing workloads because of the [Markov limitation](deepseek-v41-1214-sm70.md#markov-synchronization-limitation).

## Send a request

From terminal 3 with the default port. This is an interface example, not a benchmark. The private generation config sets `do_sample=true`, temperature 1, top-p 1 and top-k 64; the request spells out the sampling settings explicitly.

```bash
curl -fsS http://127.0.0.1:18000/ready
curl -fsS http://127.0.0.1:18000/v1/1cat/status
curl -fsSN http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Explain tensor parallelism in 2 sentences."}],"temperature":1,"top_p":1,"top_k":64,"min_p":0,"max_tokens":256,"stream":true}'
```

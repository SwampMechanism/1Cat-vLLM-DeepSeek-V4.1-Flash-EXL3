# 1Cat-vLLM · DeepSeek V4.1 Flash EXL3 on 8× V100

**[EXL3 2.90 bpw checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) · [Build](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Pack](docs/1214-inputs.md#prepare-once-only-if-needed) · [Launch profile](docs/1214-inputs.md#reference-launch) · [Kernels](docs/1214-kernels.md) · [Concurrency](docs/1214-concurrency.md) · [Single-client benchmarks](docs/1214-results.md) · [Vision](docs/1214-vision.md)**

This fork serves **DeepSeek V4.1 Flash with mixed-bit EXL3 experts** on a single host with 8× Tesla V100-SXM2 32 GiB. It supports a **262,144-token context**, dynamic **DSpark5** speculative decoding and optional still images. Inference runs in Rust and ahead-of-time CUDA kernels for Volta (SM70), without PyTorch.

**Four simultaneous clients:** [246.25 output tok/s in total](docs/1214-concurrency.md), up from 206.60 with separate target passes. The new path shares model work between compatible requests while keeping each client's sampling and draft state separate. On two warm 4K workloads, all 82 parallel responses at 2–4 clients matched their respective single-client token IDs.

**Coding agents with tools.** Across live DeepSeek Harness sessions with tool calls, we observed **115–130 tok/s**, most often **125–130 tok/s**. Individual requests sometimes reached **200+ tok/s**. These are observed generation rates, not estimates of how long a task takes with tool execution included. The [controlled benchmarks](#what-we-measured) below are separate.

> [!IMPORTANT]
> Use **`v100-exl3`** for this fork. `main` is an unmodified upstream snapshot. We measured the [Flash 1214 Uncensored checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw). Other checkpoints need compatible expert geometry, attention and Engram layouts. The [packer](crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) checks the configuration and tensor headers, not just the model name.

## What changed from OneCat

[OneCat V2 at `9dd6571`](https://github.com/1CatAI/1Cat-vLLM/tree/9dd65715389f0fa4dcf8be2f3f204a9fb962ca32) already had a Rust server, a DeepSeek runner, sparse attention and DSpark5. Its published V4.1 Flash deployment used native MXFP4 experts across 4 nodes and 16 V100s. Our target was a different checkpoint on **1 node, 2 pipeline stages and 4 GPUs per stage**. That changed how the engine splits weights, budgets memory, moves work between stages and decides which speculative state to keep.

### Mixed-bit experts on Volta

Only the backbone’s **15,360 routed experts** use EXL3. The **2.90 bpw** figure averages their 2-, 3-, 4- and 5-bit codes. Attention, shared experts, vision and the DSpark5 drafter keep their native weight formats. The [checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) already includes the OpenUncensored dense edits.

- **Packing.** Dividing 2,304 channels equally across 4 GPUs would split the 128-channel Hadamard transforms. The [packer](crates/onecat-weights/src/pack_dsv41_exl3/) keeps whole groups, rotates **640 / 640 / 512 / 512** channels across ranks by layer and aligns each expert’s gate, up and down projections. It copies existing codes into `.1cw` without requantizing them.
- **Execution.** A 6-row verification step selects 6 experts per row. The [MoE kernel](csrc/sm70/kernels/moe/moe_exl3.cu) groups the resulting 36 routes on the GPU. The [MUL1 decoder](csrc/sm70/kernels/moe/exl3_strip.cuh) feeds weights directly into Volta tensor-core registers, without writing a dense expert matrix to GPU memory.
- **Small vs large batches.** During verification, multiple blocks split a dot product to keep more of the V100 busy. During prefill, warps reuse decoded weights across rows. The kernel merges partial sums before activation and accumulates the final FP32 outputs in the original route order. [Follow all 36 routes](docs/1214-kernels.md#follow-the-36-slots).

### Long context on 32 GiB cards

- **Attention history.** A [128-token ring](crates/onecat-models/src/deepseek_v41/kv.rs) holds recent rows. Only compressed latent and index history grows with context, distributed across the 4 GPUs in each stage. On long verification steps, the engine sends small queries to the GPUs that own the keys instead of repeatedly reading remote history.
- **Sparse selection.** Layer 20 builds a shortlist of history blocks. Layers 24, 28, 32 and 36 can [score just those candidates](docs/1214-kernels.md#how-the-same-6-queries-reach-history) during verification. Each layer still chooses its own 512 positions. Prefill uses a different optimization: it computes dense scores and reduces a smaller candidate set.
- **Engram and prefix reuse.** The [1214 adapter](crates/onecat-models/examples/engram1214.rs) reads the original split tables without making another 203 GB copy. On a prefix hit, the engine restores the window alongside the cached pages, rebuilds Engram history and replays the tail needed by DSpark5. Cached pages alone are insufficient.

### Keeping both pipeline stages in sync

- **Prefill.** Stage 0 can start the next text chunk while stage 1 finishes the current one, even if the [prompt contains images](docs/1214-vision.md#rolling-prefill-around-images). The [scheduler](crates/onecat-engine/src/scheduler/pp_lookahead.rs) reserves at most 1 chunk ahead, drains before image rows and resumes on eligible text pairs. It waits for the matching acknowledgement before publishing cached state.
- **Speculative decoding.** The native drafter runs on stage 1. Both stages [agree on K5 or K6](crates/onecat-engine/src/pp_worker/adaptive_b1.rs): 1 anchor plus 4 or 5 proposals. For sampled proposals, the verifier receives the [proposal probabilities](crates/onecat-engine/src/pp_worker/sparse_q.rs) needed to correct a rejection. Only accepted input rows advance the compressor and Engram history.
- **Concurrent requests.** The scheduler [rotates prompt chunks](crates/onecat-engine/src/scheduler/batch.rs) without mixing requests in one prefill. At four clients, [compatible pairs](crates/onecat-engine/src/pp_worker/paired_rows.rs) can share a target pass. Each request still has its own seed, acceptance decision, rollback and next five proposals. [How the pairs work](docs/1214-concurrency.md#what-changed)
- **Still images.** [Vision B](docs/1214-vision.md) encodes images on stage 0 and applies image-specific expert routing on both stages during prefill. It clears the image mask before text generation and reuses the text packs.

The [fork changelog](CHANGELOG.md#deepseek-v41-flash-exl3-on-volta) covers the remaining changes, including pack validation, NVLink coordination, memory accounting, telemetry, tests and binary compatibility.

## Run this fork

```bash
git clone --branch v100-exl3 --single-branch https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3.git
cd 1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3
```

| Measured profile | Setting |
| --- | --- |
| Host | Linux, 8× V100-SXM2 32 GiB in 2 NVLink groups of 4, CUDA 12.8, NCCL |
| Placement | PP2 × TP4, layers 0–19 on stage 0, layers 20–39 and DSpark5 on stage 1 |
| Memory | FP16 KV, 16-token pages, 1,024-token prefill chunks, prefix reuse enabled |
| Sampling | Temperature 1, top-p 1, sampling top-k 64. Sparse attention selects 512 positions independently. |
| Capacity | The KV budget fits 4 full contexts. We measured concurrency at 4,096 input tokens, not four full-length requests. |

1. **[Build the engine and Engram adapter](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile)** with Rust 1.95.0, CMake, Ninja and the listed flags. Use the same CLI and native library on both stages.
2. **[Download the inputs](docs/1214-inputs.md#external-inputs).** The checkpoint is **216.50 GB** and Engram shards 47/48 add **203.07 GB**. The small [Engram lookup file](assets/engram-1214/) is included. Allow **230 GiB free** on a dedicated volume after downloading.
3. **[Pack once](docs/1214-inputs.md#prepare-once-only-if-needed).** With `DATA`, `OUT` and `CUDA_HOME` set, run [`./prepare.sh --dry-run`](prepare.sh), then `./prepare.sh` or `./prepare.sh --vision` for [images](docs/1214-vision.md#enable-images-on-b-only). This rearranges existing codes into local [`.1cw` rank files](docs/1214-inputs.md#what-1cw-does) for PP2 × TP4. It does **not** quantize them again. Reuse the packs on restart.
4. **[Check both plans](docs/1214-inputs.md#plan-before-serving)**, then [start both stages](docs/1214-inputs.md#start-the-server). The [reference launcher](tools/v2/v100-exl3.sh) maps GPU indices to UUIDs, binds CPUs per NUMA node and sets `--mtp-steps 5`. Stage 0 serves the HTTP API.

> [!WARNING]
> This measured branch predates [OneCat #1893](https://github.com/1CatAI/1Cat-vLLM/pull/1893). Its Markov kernel still uses a grid-wide synchronization point that can hang under contention. The upstream report concerned PP4, not a reproduction on our PP2 host. The tests below shared **one** engine on dedicated GPUs. They do not establish safety under competing GPU workloads. [Details](docs/deepseek-v41-1214-sm70.md#markov-synchronization-limitation)

## What we measured

### One to four clients

**8× V100, PP2 × TP4, dynamic DSpark5.** Median output tok/s for synchronized requests with 4,096 input tokens each (3,968 cached). “Shared” counts tokens only while every client was generating. “Full request” includes time to first token and the last client’s tail. Both are **totals**, not single-stream speeds.

| Active clients | Shared, before pairing | Shared, now | Mean per client, now | Full request, now | Replies matching solo¹ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 103.90 | 104.33 | 104.33 | 100.83 | Reference |
| 2 | 204.19 | 204.29 | 102.14 | 187.93 | 20/20 |
| 3 | 205.77 | 205.96 | 68.65 | 189.38 | 30/30 |
| 4 | 206.60 | **246.25** | **61.56** | **222.36** | **32/32** |

¹ Complete responses, including separate staggered starts excluded from speed. The four-client change was **+19.2%** during shared generation and **+16.6%** end to end. This compares two runs with matching warm-up, outputs and DSpark work. When we repeated the control after other traffic, one solo response per task differed. [All runs, limitations and Pi checks](docs/1214-concurrency.md) · [Recalculate from 220 waves](docs/1214-data/README.md#concurrent-requests)

### Single-client workloads on the earlier build

These controlled runs used **build 10 + Vision B**, text requests, 1 active sequence and dynamic DSpark5. Server decode excludes time to first token (TTFT). The scripted session uses total post-first tokens divided by total decode time. Independent requests use the mean of per-response rates.

| Workload | Server decode | Conditions |
| --- | ---: | --- |
| [Scripted Harness baseline](docs/1214-results.md#coding-session) | **125.58 tok/s** | 10 turns, 93,495 output tokens including reasoning. Tools disabled, unlike the live sessions above. |
| [Long reasoning](docs/1214-results.md#longer-reasoning-near-the-context-limit) | **111.86 tok/s** | 3 replies × 1,024 tokens. 261,056 input, 260,928 cached. |
| [Synthetic copy](docs/1214-results.md#predictable-text-and-draft-acceptance) | **222.59 tok/s** | 8 replies × 583 tokens. DSpark accepted 99.79% of proposals on this predictable text. |

**[Fresh input](docs/1214-results.md#fresh-input):** 3,059 and 3,117 **input tok/s** at 16,421 and 48,109 uncached tokens, respectively. Server TTFT averaged 5.37 and 15.43 s over 3 requests per size. A separate 261,056-token prime with no cache hit took **101.46 s** to first token.

### Decode as the context grows

[Same counting task](docs/1214-results.md#fixed-task-increasing-context), 6 warm replies of 256 tokens per length, excluding 1 prime per length. The full report includes client timings and cache hits.

| Input tokens | 332 | 64,000 | 97,000 | 130,000 | 193,509 | 261,056 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Server tok/s | 120.61 | 120.16 | 116.10 | 115.73 | 114.24 | 111.58 |

[Recalculate from counters](docs/1214-data/) · [Generate the 62 synthetic requests](docs/1214-data/README.md#recreate-the-synthetic-requests) · [Earlier implementations and operator comparisons](docs/1214-history.md). The historical comparisons are within our development line, not against stock OneCat.

## What we checked

[Validation history by build](docs/1214-history.md#test-coverage-by-build) is separate from the performance run above.

- **[Concurrent profile](docs/1214-concurrency.md):** 36,736 parallel output IDs checked against solo responses. Separate Pi client checks matched 26/26 with thinking off and 26/26 with high reasoning effort. Seven image requests passed separately. These are regression checks, not a model-quality score.
- **Text build 10:** 776 Rust tests passed with default features (2 ignored), 806 with the measured features (3 ignored), and [21 CTests](docs/1214-data/ctest-10.txt) passed. We also exercised the TP4 paths on both GPU groups. These are separate configurations, not cumulative counts.
- **Vision B:** 18/18 matched text responses reproduced the text build’s output-ID hashes both before and after image checks. [9 synthetic checks](docs/vision-media-10.csv) covered images, ordering, repeat requests, invalid PNG rejection and recovery. Only filtered Rust suites were rerun for B. [Vision test report](docs/1214-vision.md)
- **Checkpoint quality:** the [weight evaluation](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/EVALUATION.md) found **96.502% next-token agreement** with MXFP4 experts under teacher forcing and identical dense edits. This is not answer accuracy or a validation of the serving kernels.

The published prompts are synthetic. No private prompts, generated response text, model weights or server logs are included.

## Credits and license

Built on [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM). Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored), [philbert440](https://github.com/philbert440/deepseek-v4.1-v100) for the SM70 H128/MUL1 work, and [Turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3. The [model card](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw#credits) credits the quantization toolchain. OpenAI via Pi assisted with implementation, inspection and documentation.

Engine: [Apache-2.0](LICENSE) and [third-party notices](NOTICE). The checkpoint and [tokenizer-derived metadata](assets/engram-1214/LICENSE) have separate MIT terms. This is an independent fork, not an official release by OneCat or DeepSeek.

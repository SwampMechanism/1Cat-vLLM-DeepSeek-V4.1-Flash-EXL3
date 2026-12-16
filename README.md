# 1Cat-vLLM · DeepSeek V4.1 Flash EXL3 on 8× V100

**[EXL3 2.90 bpw checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) · [Build](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Pack](docs/1214-inputs.md#prepare-once-only-if-needed) · [Launch profile](docs/1214-inputs.md#reference-launch) · [Kernels](docs/1214-kernels.md) · [Benchmarks](docs/1214-results.md) · [Vision](docs/1214-vision.md)**

We built this fork to run **DeepSeek V4.1 Flash with mixed-bit EXL3 experts** on 1 host with 8× Tesla V100-SXM2 32 GiB. The server supports a **262,144-token context**, dynamic **DSpark5** speculative decoding and optional still-image input. It uses Rust and ahead-of-time CUDA kernels for Volta (SM70), with no PyTorch in the inference path.

In a [10-turn coding session](docs/1214-results.md#coding-session), DeepSeek Harness recorded **125.63 output tokens/s** over 93,495 tokens including reasoning, with tools disabled. On a separate task with **261,056 input tokens** and a warm prefix, the same server averaged **111.86 output tokens/s** over 3 replies of 1,024 tokens each. [Measurements and methodology](#what-we-measured).

> [!IMPORTANT]
> Use **`v100-exl3`** for this fork. `main` is an unmodified upstream snapshot. We measured the [Flash 1214 Uncensored checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw). Other checkpoints need compatible expert geometry, attention and Engram layouts. The [packer](crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) checks the configuration and tensor headers, not just the model name.

## What changed from OneCat

We started from [OneCat V2 at `9dd6571`](https://github.com/1CatAI/1Cat-vLLM/tree/9dd65715389f0fa4dcf8be2f3f204a9fb962ca32). It already had a Rust server, a DeepSeek runner and native SM70 kernels. What it lacked was a way to serve this mixed-width checkpoint. We kept the existing runner and changed how it stores, executes and verifies the model.

| Area | What this fork adds |
| --- | --- |
| [Expert layout](crates/onecat-weights/src/pack_dsv41_exl3/) | Pack 15,360 routed experts into `.1cw` without expanding them to FP16. A uniform TP4 split of 2,304 channels would cut 128-channel transform groups. Instead we rotate **640 / 640 / 512 / 512** channels across ranks by layer. |
| [Volta kernels](docs/1214-kernels.md#inside-a-strip) | Decode mixed-bit MUL1 strips directly into registers for Volta tensor cores. The GPU groups work by expert, but the final FP32 reduction follows the original route order. The shared expert stays on its native path. |
| [Engram](crates/onecat-models/src/deepseek_v41/engram_io.rs) | Read codes and scales directly from the 2 original 1214 table shards, without another 203 GB copy. |
| [Long context](docs/1214-kernels.md#how-the-same-6-queries-reach-history) | Keep a 128-token local window, distribute FP16 latent and index history across the 4 GPUs in each stage, and restore the window and Engram state with the cached prefix. Reuse attention candidates and score history where it resides. |
| [DSpark5](crates/onecat-engine/src/pp_worker/group_draft.rs) | Run the native drafter on the final stage. Both stages agree on the verification width. The verifier uses the actual proposal distribution for rejection correction and commits only the accepted state. |
| [Still images](docs/1214-vision.md) | Encode images on the first stage, apply vision routing biases on both stages and clear image state before text decoding. Image input is opt-in. |

### How the kernels handle a small batch

A single DSpark5 verification step can present **6 rows** to a layer: 1 anchor and 5 proposals. Each row selects 6 experts. The [EXL3 kernel](csrc/sm70/kernels/moe/moe_exl3.cu) groups the 36 resulting slots by expert ID without a CPU round trip. For small batches, multiple thread blocks split the dot product so more of the V100 can work at once. For larger prefills, the kernel instead reuses decoded weights across rows.

The [kernel walkthrough](docs/1214-kernels.md) follows those 36 slots through H128 transforms, trellis decoding, `m8n8k4` tensor-core instructions and ordered FP32 reduction. It also shows how sparse MLA scores long histories and which state survives a rejected draft.

**What 2.90 bpw means:** only the main model’s routed experts use EXL3. Their codes use 2, 3, 4 or 5 bits. Attention, shared experts, vision and the drafter retain the checkpoint’s native formats. The [weight release](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) already includes the OpenUncensored dense edits. Do not apply a second overlay.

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
| Capacity | 4 full contexts fit the measured KV budget. Throughput below is for **1 active request**, not 4. |

1. **[Build the engine and Engram adapter](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile)** with Rust 1.95.0, CMake, Ninja and the listed flags. Use the same CLI and native library on both stages.
2. **[Download the inputs](docs/1214-inputs.md#external-inputs).** The checkpoint is **216.50 GB** and Engram shards 47/48 add **203.07 GB**. The small [Engram lookup file](assets/engram-1214/) is included. Allow **230 GiB free** on a dedicated volume after downloading.
3. **[Pack once](docs/1214-inputs.md#prepare-once-only-if-needed).** With `DATA`, `OUT` and `CUDA_HOME` set, run [`./prepare.sh --dry-run`](prepare.sh), then `./prepare.sh` or `./prepare.sh --vision` for [images](docs/1214-vision.md#enable-images-on-b-only). This rearranges existing codes into local [`.1cw` rank files](docs/1214-inputs.md#what-1cw-does) for PP2 × TP4. It does **not** quantize them again. Reuse the packs on restart.
4. **[Check both plans](docs/1214-inputs.md#plan-before-serving)**, then [start both stages](docs/1214-inputs.md#start-the-server). The [reference launcher](tools/v2/v100-exl3.sh) maps GPU indices to UUIDs, binds CPUs per NUMA node and sets `--mtp-steps 5`. Stage 0 serves the HTTP API.

> [!WARNING]
> This measured branch predates [OneCat #1893](https://github.com/1CatAI/1Cat-vLLM/pull/1893). Its Markov kernel still uses a grid-wide synchronization point that can hang under contention. The upstream report concerned PP4, not a reproduction on our PP2 host. We have not qualified this branch for competing workloads or production concurrency. [Details](docs/deepseek-v41-1214-sm70.md#markov-synchronization-limitation)

## What we measured

**Same server throughout: build 10 + Vision B**, text requests, 1 active sequence, dynamic DSpark5. For each response, server decode counts all tokens after the first and excludes time to first token (TTFT). We average those rates within each workload. Fresh input uses a different clock and unit.

| Workload | Mean server decode | Conditions |
| --- | ---: | --- |
| [Coding session](docs/1214-results.md#coding-session) | **126.05 tok/s** | Mean of 10 turns, no tools. Over the full session: **125.58** server, **125.63** client decode, **123.46** including TTFT and gaps. |
| [Long reasoning](docs/1214-results.md#longer-reasoning-near-the-context-limit) | **111.86 tok/s** | 3 replies × 1,024 tokens. 261,056 input, 260,928 cached. |
| [Synthetic copy](docs/1214-results.md#predictable-text-and-draft-acceptance) | **222.59 tok/s** | 8 replies × 583 tokens. Best 223.45. DSpark accepted 99.79% of proposals. |
| [Marker and repeated rows](docs/1214-results.md#predictable-text-and-draft-acceptance) | **226.19 tok/s** | 1 reply × 640 tokens after 16,464 uncached tokens. This is not an agent rate or a hardware limit. |

**[Fresh input](docs/1214-results.md#fresh-input):** 3,059 and 3,117 **input tok/s** at 16,421 and 48,109 uncached tokens, respectively. Server TTFT averaged 5.37 and 15.43 s over 3 requests per size. A separate 261,056-token prime with no cache hit took **101.46 s** to first token.

### Decode as the context grows

[Same counting task](docs/1214-results.md#fixed-task-increasing-context), 6 warm replies of 256 tokens per length, excluding 1 prime per length. The client clock runs from the first to the last streamed token ID.

| Input tokens | 332 | 64,000 | 97,000 | 130,000 | 193,509 | 261,056 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Server tok/s | 120.61 | 120.16 | 116.10 | 115.73 | 114.24 | 111.58 |
| Client tok/s | 120.59 | 120.15 | 116.09 | 115.72 | 114.22 | 111.49 |

[Recalculate from counters](docs/1214-data/) · [Generate the 62 synthetic requests](docs/1214-data/README.md#recreate-the-synthetic-requests) · [Earlier implementations and operator comparisons](docs/1214-history.md). The historical comparisons are within our development line, not against stock OneCat.

## What we checked

[Validation history by build](docs/1214-history.md#test-coverage-by-build) is separate from the performance run above.

- **Text build 10:** 776 Rust tests passed with default features (2 ignored), 806 with the measured features (3 ignored), and [21 CTests](docs/1214-data/ctest-10.txt) passed. We also exercised the TP4 paths on both GPU groups. These are separate configurations, not cumulative counts.
- **Vision B:** 18/18 matched text responses reproduced the text build’s output-ID hashes both before and after image checks. [9 synthetic checks](docs/vision-media-10.csv) covered images, ordering, repeat requests, invalid PNG rejection and recovery. Only filtered Rust suites were rerun for B. [Vision test report](docs/1214-vision.md)
- **Checkpoint quality:** the [weight evaluation](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/EVALUATION.md) found **96.502% next-token agreement** with MXFP4 experts under teacher forcing and identical dense edits. This is not answer accuracy or a validation of the serving kernels.

The published prompts are synthetic. No private prompts, generated response text, model weights or server logs are included.

## Credits and license

Built on [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM). Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored), [philbert440](https://github.com/philbert440/deepseek-v4.1-v100) for the SM70 H128/MUL1 work, and [Turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3. The [model card](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw#credits) credits the quantization toolchain. OpenAI via Pi assisted with implementation, inspection and documentation.

Engine: [Apache-2.0](LICENSE) and [third-party notices](NOTICE). The checkpoint and [tokenizer-derived metadata](assets/engram-1214/LICENSE) have separate MIT terms. This is an independent fork, not an official release by OneCat or DeepSeek.

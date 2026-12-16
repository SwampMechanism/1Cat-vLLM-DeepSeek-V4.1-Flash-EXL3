# 1Cat-vLLM · DeepSeek V4.1 Flash EXL3 on 8× V100

**[EXL3 2.90 bpw checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) · [Build](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Prepare and serve](docs/1214-inputs.md) · [Benchmarks](docs/1214-results.md) · [Vision](docs/1214-vision.md)**

We built this fork to run **DeepSeek V4.1 Flash with mixed-bit EXL3 experts** on a single host with eight 32 GiB Tesla V100-SXM2 GPUs. The server supports a **262,144-token context**, dynamic **DSpark5** speculative decoding and optional still-image input. It uses Rust and ahead-of-time CUDA kernels for Volta (SM70), with no PyTorch in the inference path.

In our ten-turn coding run the client recorded **127.47 output tokens/s** over 90,873 generated tokens. In a separate reasoning run with **261,056 input tokens**, the server averaged **116.36 output tokens/s** with a warm prefix. Both were single-stream experiments. See [what we measured](#what-we-measured) for the builds, clocks and cache conditions.

> [!IMPORTANT]
> Use **`v100-exl3`** for this fork. `main` is an unmodified upstream snapshot. We measured the [Flash 1214 Uncensored checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw). Other checkpoints need compatible expert geometry, attention and Engram layouts. The [packer](crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) checks the configuration and tensor headers, not just the model name.

## What changed from OneCat

We started from [OneCat V2 at `9dd6571`](https://github.com/1CatAI/1Cat-vLLM/tree/9dd65715389f0fa4dcf8be2f3f204a9fb962ca32). It already had a Rust server, a DeepSeek runner and native SM70 kernels. What it lacked was a way to serve this mixed-width checkpoint. We kept the existing runner and changed how it stores, executes and verifies the model.

| Area | What this fork adds |
| --- | --- |
| [Expert layout](crates/onecat-weights/src/pack_dsv41_exl3/) | Pack 15,360 routed experts into `.1cw` without expanding them to FP16. A uniform TP4 split of 2,304 channels would cut 128-channel transform groups. Instead we rotate **640 / 640 / 512 / 512** channels across ranks by layer. |
| [Volta kernels](csrc/sm70/kernels/moe/moe_exl3.cu) | Group selected routes on the GPU, decode mixed-width MUL1 codes into Volta tensor-core operands and accumulate in FP32. The shared expert stays on its native path. |
| [Engram](crates/onecat-models/src/deepseek_v41/engram_io.rs) | Read codes and scales directly from the two original 1214 table shards. No second interleaved copy of the tables is required. |
| [Long context](crates/onecat-models/src/deepseek_v41/kv.rs) | Keep a 128-token local window, distribute FP16 latent and index history across the four GPUs in each stage, and restore the window and Engram state with the cached prefix. Reuse attention candidates and score history where it resides. |
| [DSpark5](crates/onecat-engine/src/pp_worker/group_draft.rs) | Run the native drafter on the final stage. Both stages agree on the verification width. The verifier uses the actual proposal distribution for rejection correction and commits only the accepted state. |
| [Still images](docs/1214-vision.md) | Encode images on the first stage, apply vision routing biases on both stages and clear image state before text decoding. Image input is opt-in. |

**What 2.90 bpw means:** only the main model’s routed experts use EXL3. Their codes use 2, 3, 4 or 5 bits. Attention, shared experts, vision and the drafter retain the checkpoint’s native formats. The [weight release](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) already includes the OpenUncensored dense edits. Do not apply a second overlay.

## Run this fork

```bash
git clone --branch v100-exl3 --single-branch https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3.git
cd 1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3
```

| Measured profile | Setting |
| --- | --- |
| Host | Linux, 8× V100-SXM2 32 GiB in two four-GPU NVLink groups, CUDA 12.8, NCCL |
| Placement | PP2 × TP4, layers 0–19 on stage 0, layers 20–39 and DSpark5 on stage 1 |
| Memory | FP16 KV, 16-token pages, 1,024-token prefill chunks, prefix reuse enabled |
| Sampling | Temperature 1, top-p 1, sampling top-k 64. Sparse attention selects 512 positions independently. |
| Capacity | Four full contexts fit the measured KV budget. Throughput below is for **one active request**, not four. |

1. **[Build the engine](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile)** with Rust 1.95.0, CMake, Ninja and the listed feature flags. Keep the CLI and native library from the same build on both stages.
2. **[Prepare the inputs](docs/1214-inputs.md#external-inputs).** The checkpoint is **216.50 GB** and the two external Engram shards add **203.07 GB**. Allow extra space for the stage packs and build. Use the checkpoint’s `model/` subdirectory. The small [Engram lookup file](assets/engram-1214/) is included; weights and embedding tables are not.
3. **[Pack, plan and start both stages](docs/1214-inputs.md#prepare-once-only-if-needed)** with `--mtp-steps 5`. For images, [enable Vision](docs/1214-vision.md#enable-images-on-b-only) before startup. Stage 0 serves the HTTP API.

> [!WARNING]
> This measured branch predates [OneCat #1893](https://github.com/1CatAI/1Cat-vLLM/pull/1893). Its Markov kernel still uses a grid-wide synchronization point that can hang under contention. The upstream report concerned PP4, not a reproduction on our PP2 host. We have not qualified this branch for competing workloads or production concurrency. [Details](docs/deepseek-v41-1214-sm70.md#markov-synchronization-limitation)

## What we measured

These are measurements of **our development builds**, not a comparison against stock OneCat. Build 08 was an earlier text server, 10 was the later text server, and Vision B is the image-capable derivative in this checkout. We reused prepared packs. Each row below is a separate workload.

| Workload | Result | How to read it |
| --- | ---: | --- |
| [Coding session · 08](docs/1214-data/harness.csv) | **127.47 tok/s** | Ten scripted DeepSeek Harness turns, including reasoning, no live tools. 90,873 output tokens in 712.924 s of client decode; **125.30 tok/s** including first-token waits and gaps. |
| [Long reasoning · 10](docs/1214-data/long-10.csv) | **116.36 tok/s** | Three 1,024-token replies. Of 261,056 input tokens, 260,928 were cached. |
| [Text with Vision enabled · B](docs/1214-vision.md#matched-text-requests) | **111.59 tok/s** | Six warmed 256-token replies at 261,056 input tokens before image requests. A different task from the reasoning run. |
| [Fresh input · 10](docs/1214-data/prefill-10.csv) | **3,069 / 3,137 input tok/s** | 16,421 and 48,109 uncached tokens, respectively. Server time to first token: **5.35 / 15.33 s**. One observation per size; not decode speed. |
| [Synthetic copy · 08](docs/1214-data/synthetic-08.csv) | **223.04 tok/s** | Eight warmed responses with predictable text and high draft acceptance. Not representative of coding or reasoning. |

### Decode as the context grows

We ran the same subset-counting task on two versions of our EXL3 + DSpark5 server. Each cell is the mean server decode rate for six warmed seeds, 256 output tokens per response, excluding the first token. For each paired request the output IDs and speculation counters matched.

| Input tokens | 332 | 64,000 | 97,000 | 130,000 | 193,509 | 261,056 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier build 07d (tok/s) | 121.27 | 117.99 | 107.59 | 110.42 | 104.72 | 104.17 |
| Text build 10 (tok/s) | 121.93 | 119.91 | 113.06 | 115.40 | 111.39 | 113.33 |

At 261,056 tokens, time per verification round fell from **27.68 to 25.45 ms** at the same output yield. That accounts for the **8.79%** gain over 07d. Most of the gain was already present in 09. The final 09 → 10 change missed our improvement threshold. [Method and intermediate builds](docs/1214-results.md) · [Per-request counters](docs/1214-data/sweep.csv)

## What we checked

- **Text build 10:** 776 Rust tests passed with default features (2 ignored), 806 with the measured features (3 ignored), and [21 CTests](docs/1214-data/ctest-10.txt) passed. We also exercised the TP4 paths on both GPU groups. These are separate configurations, not cumulative counts.
- **Vision B:** 18/18 matched text responses reproduced the text build’s output-ID hashes both before and after image checks. [Nine synthetic checks](docs/vision-media-10.csv) covered images, ordering, repeat requests, invalid PNG rejection and recovery. Only filtered Rust suites were rerun for B. [Vision test report](docs/1214-vision.md)
- **Checkpoint quality:** the [weight evaluation](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/EVALUATION.md) found **96.502% next-token agreement** with MXFP4 experts under teacher forcing and identical dense edits. This is not answer accuracy or a validation of the serving kernels.

[Recompute the published tables](docs/1214-data/) from saved counters without a GPU. No private prompts, response text, model weights or server logs are included.

## Credits and license

Built on [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM). Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored), [philbert440](https://github.com/philbert440/deepseek-v4.1-v100) for the SM70 H128/MUL1 work, and [Turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3. The [model card](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw#credits) credits the quantization toolchain. OpenAI via Pi assisted with implementation, inspection and documentation.

Engine: [Apache-2.0](LICENSE) and [third-party notices](NOTICE). The checkpoint and [tokenizer-derived metadata](assets/engram-1214/LICENSE) have separate MIT terms. This is an independent fork, not an official release by OneCat or DeepSeek.

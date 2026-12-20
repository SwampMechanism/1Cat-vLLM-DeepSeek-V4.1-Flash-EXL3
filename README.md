# DeepSeek V4.1 Flash EXL3 on 8× V100

[EXL3 weights](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw) · [Build and run](#run-this-fork) · [Full benchmarks](docs/1214-results.md)

A single-host Rust/CUDA fork of 1Cat-vLLM for Flash 1214 on 8× V100-SXM2 32 GiB. Supports **262,144 tokens per request**, dynamic DSpark5 and still images. Only routed experts in the main model use EXL3 (2.90 bits per weight, codes only).

## What we measured

**Single client · December 20, 2026.** The deployed build (S10 + S11 + C16) beat G3, our previous build, on all 12 requests. Each had 4,096 input tokens (3,968 cached) and 768 output tokens.

| Synthetic task | G3 tok/s | Deployed tok/s | Gain | Full HTTP, deployed |
| --- | ---: | ---: | ---: | ---: |
| Coding · 6 requests | 105.20 | 118.05 | +12.48% | 115.53 |
| Reasoning · 6 requests | 127.44 | 143.53 | +12.03% | 139.88 |
| **Both tasks** | **122.84** | **138.04** | **+12.24%** | **134.58** |

Both builds needed 3,360 verification rounds. Median time per round fell from **23.58 to 20.98 ms**. Time to first token (TTFT) stayed near 149 ms.

Rates are medians in output tokens/s. Decode excludes the first token. Full HTTP includes the entire request. Gains use the median change across matched pairs.

### Long context and verification width

Separate pre-deployment runs with 128 uncached tokens per prompt. Each arrow compares G3 with S10 + S11 + C16.

| Input tokens | DSpark5 | Pairs | Decode tok/s, G3 → new | Gain | TTFT, ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | Dynamic | 12 | 122.84 → 137.96 | +12.17% | 149 → 148 |
| 4,096 | Fixed K6 | 6 | 99.63 → 112.31 | +12.87% | 149 → 149 |
| 64,000 | Dynamic | 2 | 97.14 → 108.73 | +11.93% | 349 → 331 |
| 196,000 | Dynamic | 2 | 94.60 → 106.25 | +12.31% | 706 → 783 |

At 196k, TTFT increased on both warm repeats. The initial request with only 32 cached tokens took about 70 s to first token on both builds.

### One to four clients

**Total throughput across clients** before deployment. Each client had a warm 4,096-token prompt and generated 512 tokens.

| Clients | Pairs | Decode tok/s, G3 → new | Gain | All streaming, new | Full HTTP, new |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 101.28 → 113.82 | +12.37% | 113.82 | 110.36 |
| 2 | 2 | 187.46 → 209.23 | +11.61% | 218.55 | 203.30 |
| 3 | 1 | 188.49 → 210.27 | +11.55% | 220.73 | 206.33 |
| 4 | 1 | 221.97 → **225.90** | +1.77% | **239.94** | 222.56 |

Decode runs from the first token of the fastest starter to the last token of the final response. “All streaming” counts only the time when every client was generating.

- **Mixed traffic:** when a 4K–32K prompt arrived mid-stream, both requests finished 7.96% sooner (median of 4 pairs). The longest pause barely changed: 620 → 612 ms.
- **[Validation](docs/1214-short-paths.md#evidence-and-limits):** output IDs matched in 55/55 pairs and 14/14 deployment repeats including warm-ups. All 7 image checks passed after deployment.
- **[Earlier Harness sessions](docs/1214-results.md#coding-session):** with tools enabled we observed 115–130 tok/s, usually 125–130, occasionally above 200 on individual requests. These rates exclude tool execution.

## Run this fork

```bash
git clone --branch v100-exl3 --single-branch https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3.git
cd 1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3
```

1. [Build the measured profile](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) on Linux with CUDA 12.8, NCCL and Rust 1.95.0. Use `onecat` and `lib1cat_sm70.so` from the same build (ABI 20316) on both stages.
2. [Download and pack](docs/1214-inputs.md#external-inputs) the checkpoint and Engram shards 47/48. Leave at least **230 GiB free** on a dedicated volume after downloading. Use `./prepare.sh --vision` for the measured setup. Reuse compatible `.1cw` packs.
3. [Check both plans and start the server](docs/1214-inputs.md#reference-launch). The profile uses 2 NVLink groups of 4 GPUs (PP2 × TP4), FP16 KV, `--mtp-steps 5` and 1,024-token prefill chunks. The KV budget fits 4 full contexts; the concurrency test used 4K prompts.

> [!WARNING]
> Use dedicated GPUs. The [grouped Markov kernel](docs/deepseek-v41-1214-sm70.md#markov-synchronization-limitation) can hang under competing GPU workloads. We did not reproduce the upstream PP4 hang on our PP2 host.

## What changed from OneCat

For each of 15,360 routed experts, the [packer](docs/1214-kernels.md) splits 2,304 channels across 4 GPUs as 640/640/512/512. This keeps 128-channel transforms intact without requantizing. Attention, shared experts, Vision and DSpark5 retain their native formats.

[Short-step optimizations](docs/1214-short-paths.md#activation): S10 specializes expert and FP8 projections. S11 reuses attention history across layers within a forward pass. C16 projects both `wo_a` banks in 1 launch for 5 or 6 rows, not the paired 10- or 12-row passes at 4 clients.

## Credits and license

Built on [OneCat](https://github.com/1CatAI/1Cat-vLLM) and [1CatRT](https://github.com/1CatAI/1CatRT). Thanks to [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored), [philbert440](https://github.com/philbert440/deepseek-v4.1-v100) for SM70 H128/MUL1 and [Turboderp](https://github.com/turboderp-org/exllamav3) for ExLlamaV3. [Quantization credits](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw#credits). OpenAI via Pi assisted with implementation, inspection and documentation.

Independent fork. Engine: [Apache-2.0](LICENSE) and [third-party notices](NOTICE). The checkpoint and [tokenizer-derived metadata](assets/engram-1214/LICENSE) have separate MIT terms.

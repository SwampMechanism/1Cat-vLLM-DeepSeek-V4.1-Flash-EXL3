# What was measured on eight V100s

The [integrated reference](deepseek-v41-1214-sm70.md) ran one sequence across PP2 × TP4 on eight 32 GiB V100-SXM2 GPUs with dynamic DSpark5. All full-model results use the [Flash 1214 Uncensored EXL3 checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw), but not the same engine build. The model card’s 97.29 tok/s is from the earlier 29-response session below. Builds 08, 10 and Vision B were later experiments, not repeated measurements of that session. [Saved counters, build identities and formulas](1214-data/).

## Fresh input, build 10

| Fresh input tokens | Cached | Server TTFT | Input / server TTFT | Client TTFT | Input / client TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,421 | 0 | 5.350078 s | 3,069.30 tok/s | 5.430115 s | 3,024.06 tok/s |
| 48,109 | 0 | 15.334365 s | 3,137.33 tok/s | 15.492585 s | 3,105.29 tok/s |

These are two independent prompt sizes, **one clean sample per size**, not a confidence interval or pure GPU prefill. The clock includes production of the first token. Each streaming request used a different synthetic weather register, seed 230715, temperature 1, top-p 1, top-k 64, thinking off and one output token. Usage and server counters agreed on the input, one completion and zero post-first decode tokens. Overlapping or incomplete attempts are excluded.

For a length check, older zero-hit requests on 10 reached 3,033 at 65,216, 2,983 at 97,984, 2,764 at 193,509 and 2,567 input tok/s at 261,056. These were different prompts. Do not extrapolate 3,100 to every context or treat a warm prefix as processed input.

## Output, by workload

| Workload | Build | Decode rate | What it means |
| --- | --- | ---: | --- |
| Headless DeepSeek Harness, ten coding turns | 08 | **127.47 tok/s** | 90,873 output tokens / 712.924 s in the client session counter. Server: 127.40. Including TTFT and gaps: 125.30 over 725.25 s. |
| Predictable copy, 8 warmed responses | 08 | **223.04 tok/s** | Server mean, 223.00 over SSE. Each prompt: 50,084 tokens, 48,016 cached. Each response: 583 tokens. Best server response: 224.185. |
| Synthetic marker retrieval | 08 | **226.351 tok/s** | One 640-token response after 16,464 fresh tokens. This is a high-acceptance case, not an agent peak. |
| Reasoning, 261,056 input tokens | 10 | **116.36 tok/s** | Three seeds, 260,928 tokens cached and 1,024 output tokens each. |
| Separate matched subset-counting sweep at the same length | 10 | **113.33 tok/s** | Six warmed responses of 256 tokens each. See [matched sweep](deepseek-v41-1214-sm70.md#late-internal-tuning-matched-decode-sweep). |

The Harness ran the normal agent loop with scripted follow-ups about calendar code, no external tools, project files or manual pauses. Output includes reasoning; the input reached 16,115, not 90,873 tokens. Two turns reached the token limit. Per-turn client rates ranged from 119.36 to 139.18 tok/s. Reports of bursts near 200 in other live agent sessions are not substantiated as whole-response rates by this trace. The server clock counts post-first tokens and excludes TTFT. Separate physical runs are never combined into a single timed session.

## From an operator to a working model

1. **Operator only.** Early layer-zero replay: 396.97 µs versus 624.64 µs for an adapted control at six rows. Real banks, synthetic routing, four shard shapes in sequence on one card. No router, shared expert, TP or PP time. Not a whole-server speedup.
2. **First service, ABI 20306.** Brought the model, split Engram, window and history, scheduler, two-stage transport and draft up together. An early 12-second window recorded 648 decoded tokens. A readiness check or a short window is not a sustained benchmark.
3. **Prefill and speculation.** ABI 20307 recorded 54,076 post-first tokens over 555.841482 s across 29 sequential replies (97.29 tok/s). Later iterations changed proposal selection, acceptance correction, rollback, verified graph pairing and ownership of state.
4. **Long-context tuning.** Builds 07c/07d, 08, 09 and 10 progressively changed selection, compact attention and verifier execution. The late 07d→10 comparison measures that tuning only. The final 09→10 experiment missed its combined throughput criterion. None of these rows measures a matched end-to-end comparison against a different engine.

## Matched decode sweep

Six warmed seeds per length after excluding one prime, a single active sequence, 256 generated tokens each. Temperature 1, top-p 1, top-k 64, thinking enabled. The same prompt and output IDs, prefix splits, verification rounds, widths and speculation counters matched per seed and length across all four builds. These are server output tok/s, calculated per response after the first token, then averaged.

| Input tokens | 07d | 08 | 09 | 10 | 07d → 10 ms/round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 332 | 121.27 | 121.91 | 121.99 | 121.93 | 22.532 → 22.409 |
| 64,000 | 117.99 | 120.14 | 120.08 | 119.91 | 25.084 → 24.680 |
| 97,000 | 107.59 | 110.99 | 112.90 | 113.06 | 25.862 → 24.609 |
| 130,000 | 110.42 | 115.30 | 115.12 | 115.40 | 25.716 → 24.606 |
| 193,509 | 104.72 | 111.42 | 111.31 | 111.39 | 26.538 → 24.949 |
| 261,056 | 104.17 | 112.98 | 112.83 | 113.33 | 27.683 → 25.445 |

At 261,056, 07d → 10 gained 8.79%. In contrast, 09 → 10 gained 0.07% at 193,509 and 0.44% at 261,056 on the server, short of our 0.5% threshold on both lengths and both clocks. We did not subtract profiling overhead. [Timing pairs](1214-data/decode.csv) · [Four-build data](1214-data/sweep.csv) · [Limits and a divergent prime](deepseek-v41-1214-sm70.md#late-internal-tuning-matched-decode-sweep).

## Test coverage by build

| Build | Recorded checks | Limits |
| --- | --- | --- |
| 10, text | Rust workspace: 776 passed / 2 ignored by default, 806 / 3 with the measured features. [21 CTests](1214-data/ctest-10.txt) on the second GPU group and targeted TP4 checks on both. | The two Rust configurations overlap. These counts are not a new run on Vision B. |
| 09 vs 10 | Both passed [12 paired requests](1214-data/quality.csv): arithmetic, binary search, 4K retrieval and Chinese KV-cache questions, three seeds each. | A small regression panel, not broad model quality. |
| Vision B | Rust filters `vision` (35 passed) and `deepseek_vit` (3 passed), [18 text triplets and nine media checks](1214-vision.md). | No full Rust workspace or CTest rerun on B. No concurrent mixed load. |

The [checkpoint report](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw/blob/2d9428a036f1d31cc5069ed020a86aea66de8f1a/EVALUATION.md) is separate. With identical dense edits, teacher forcing gave 221,776 / 229,815 matching next-token predictions against MXFP4 and a mean NLL change of +0.005594 nats/token. That measures the weights, not the correctness of this server or its generated answers.

Historical [SHA-256 prefixes for CLI / native library](1214-data/builds.csv): 08 `0976de6db430` / `a9b84bb84acb`, 10 `c72fba050821` / `9655cff0ea73`. ABI numbers alone do not identify artifacts. Do not mix versions or attribute these measurements to new builds.

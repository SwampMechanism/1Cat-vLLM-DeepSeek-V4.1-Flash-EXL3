# One to four concurrent clients on 8× V100

[Build](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Launch](1214-inputs.md#reference-launch) · [Wave data](1214-data/concurrency.csv) · [Recalculate or recreate requests](1214-data/README.md#concurrent-requests) · [Earlier single-client workloads](1214-results.md)

**Four clients generated 246.25 output tokens/s together, up from 206.60 (+19.19%).** Counting the full HTTP requests, throughput rose from 190.72 to 222.36 tokens/s (+16.59%). Two and three clients stayed within 0.1% of the isolated-row control during shared generation. The four-client optimization shares the target model pass, not the sampling decision.

These are measurements from December 18, 2026 (UTC) on one dedicated host. For the newer G3 control and S10 + S11 + C16 results, see the [December 20 client comparison](1214-short-paths.md#concurrent-clients-and-prompt-arrival). The December 18 tests cover two **warm 4,096-token** workloads, not concurrent 262K prompts, cold admission, mixed media traffic or a saturated request queue.

## Matched comparison

The control (`t19a3`) ran a separate target pass for each sampled row. The paired build (`t20a1`) ran the same workloads after deployment. Rates are medians in output tokens/s, including reasoning. C denotes the number of clients. A wave is one group of requests issued together.

| C | Timed waves per run | Shared, control → paired | Full HTTP, control → paired | Paired mean per client | Paired slowest client | TTFT, ms, control → paired | Parallel replies matching solo¹ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 103.90 → 104.33 | 100.45 → 100.83 | 104.33 | 104.33 | 153.71 → 153.58 | Reference |
| 2 | 6 | 204.19 → 204.29 | 187.71 → 187.93 | 102.14 | 100.12 | 221.76 → 219.44 | 20/20 |
| 3 | 6 | 205.77 → 205.96 | 189.57 → 189.38 | 68.65 | 66.63 | 283.82 → 284.47 | 30/30 |
| 4 | 4 | **206.60 → 246.25** | **190.72 → 222.36** | **61.56** | **59.30** | 369.16 → 374.18 | **32/32** |

¹ Includes the staggered checks, not just timed waves. Each of the 82 parallel responses matched the output IDs of the corresponding solo request in the same run: 36,736 IDs in total, including 14,336 at C4. All eight solo responses also matched across the two runs. This tests sampled outputs, not all logits or answer quality.

At C4, the slowest client rose from 49.80 to 59.30 tokens/s while median time to first token increased by about 5 ms. The shared interval covered 89.3% of the first-to-last token span in the deployed run. The two tasks differed considerably: **226.01** tokens/s for the coding task and **266.71** for the reasoning task. Each has only two timed C4 waves, in opposite submission orders.

### All five runs

Each row below is a separate run of 44 waves. No timings are combined across runs. Shared rates use only simultaneous generation. The last column compares the ID sequences of parallel replies with the same requests in the **first** isolated-row run.

| Run | C1 | C2 | C3 | C4 | C4 full HTTP | Own solo | vs first `t19a3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stable18a` · original grouped verification | 105.86 | 134.44 | 141.45 | 262.74 | 222.23 | 0/82 | 0/82 |
| `t19a3` · isolated rows | 103.90 | 204.19 | 205.77 | 206.60 | 190.72 | 82/82 | 82/82 |
| `t19a3-repeat` · later on the same server process | 105.66 | 204.36 | 204.95 | 204.93 | 190.24 | 82/82 | 58/82 |
| `t20a1-lab` · paired, before deployment | 104.17 | 204.29 | 205.67 | 239.44 | 217.83 | 82/82 | 82/82 |
| `t20a1` · paired, after deployment | 104.33 | 204.29 | 205.96 | **246.25** | **222.36** | 82/82 | 82/82 |

**Why not use 262.74 as the baseline?** The older grouped path produced different tokens under concurrency. It had passed a different check against another build at the same batch shapes, not against solo decoding. Its higher C4 shared rate is a historical reference, not a comparison at identical work. The new path remains 6.3% below it on that clock, with nearly the same full-request throughput.

**Why keep two controls?** In the later `t19a3` run, lane 0 changed even when run alone, once per task. Only 6/8 solo and 58/82 parallel responses matched the first run, including 24/32 at C4. The first task's four priming requests hit 0/0/32/32 cached tokens initially and 0/32/32/32 later. The first prime took five rounds initially and six later. Both runs still showed 3,968 cached tokens on every measured request. The cause is unresolved; equal cache counts do not establish identical state.

We selected the first complete control **after** discovering this discrepancy. Both paired runs matched its entire sequence, including the eight primes, input and output hashes, cache counts, K5/K6 rows, proposals, acceptances and trims. We did not substitute individual responses from the other control. Part of the later control overlapped a CPU build. This was not a randomized or interleaved trial.

## Measurement protocol

- **Server:** 8× V100-SXM2 32 GiB, PP2 × TP4, Vision enabled, dynamic DSpark5, FP16 KV, 16-token pages, 1,024-token chunks, prefix reuse and CUDA graphs. Same packs and native library throughout. Only the [checkpoint's backbone routed experts](../README.md#mixed-bit-experts-on-volta) use EXL3.
- **Traffic:** synthetic coding conversation (`agent`, 512 output IDs) followed by a counting problem (`reason`, 384 IDs), with no cache flush between tasks. Thinking on, temperature 1, top-p 1, top-k 64, fixed seed per lane. We checked usage, complete streams, server identity and HTTP counter deltas for unrelated traffic.
- **Schedule per task:** four 16-token primes, four warm singles, eight synchronized waves and six waves with 18 ms between successive releases. Only the warm singles and synchronized waves contribute rates. Primes were not uniformly cold. Each timed prompt had 128 fresh tokens.
- **Shared generation:** start at the latest first ID, end at the earliest last ID. Count IDs arriving in that one interval `(start, end]` across all streams and divide by its duration. Mean per client divides the unrounded total by C. Slowest uses the smallest stream count in the same interval. Coverage divides the interval by the span from the earliest first ID to the latest last ID.
- **Full HTTP:** all output IDs divided by time from the first request start to the last response end, including prompt processing and tails. TTFT is the median client time to first ID within each wave. Report medians of wave measurements, not sums of independent rates or durations.
- **Parity:** compare complete SHA-256 digests of output ID sequences and cumulative prefixes every 16 IDs. The paired runs also recorded a cumulative digest after each ID for within-run comparisons. [Public counters](1214-data/README.md#concurrent-requests) support recalculation of rates and checks on the reported counts, not independent rehashing of undisclosed responses.

## What changed

1. **Isolate prompts and sampled rows.** The [scheduler](../crates/onecat-engine/src/scheduler/batch.rs) rotates through eligible prompt chunks without reordering decode rows. It does not split a prompt on an uncommitted peer suffix. Each [adaptive trial](../crates/onecat-engine/src/pp_worker/adaptive_b1.rs) keeps its own anchor, K5/K6 decision, proposal probabilities and random seed. The [launch checks](../crates/onecat-engine/src/pp_worker/dspark_launch.rs) project the next seed from the tokens actually returned and bound the isolated PP2 pipeline to two outstanding physical frames.
2. **Share only compatible target forwards.** At four active clients, [adjacent ready rows](../crates/onecat-engine/src/pp_worker/paired_rows.rs) may share a forward when they have the same K and graph horizon (512, 1,024 or 32,768), separate state slots and non-overlapping writable pages. Read-only prefix pages may be shared. This requires eligible sampled rows with independent proposal packets, temperature 1, top-k 64, top-p 1, min-p 0, no penalties, masks or logprobs. Longer or incompatible rows run separately. No request waits for a fourth client to arrive.
3. **Keep shape-sensitive math narrow.** A pair has 10 or 12 target rows. [Selected projections](../crates/onecat-models/src/deepseek_v41/pair_math.rs) still operate on two slices of 5 or 6. The indexer keeps FP32 scoring, and the [512-channel expert partitions](1214-kernels.md#follow-the-36-slots) keep four gate/up partial sums. Independent seeds alone would not preserve the solo arithmetic.
4. **Finish independently.** On stage 1, [both rejection samplers](../crates/onecat-engine/src/pp_worker/paired_tail.rs) consume their own logits before either draft reuses that buffer. Each row commits separately and gets five new proposals. The two ordered replies may have different accepted lengths. A pair releases its pipeline slot only after the second reply.

Use the [complete build flags](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) on both stages. `C4 isolated target graphs ready` on all eight ranks confirms capture. `C4 joint target independent B1 replies` confirms use; it logs the first pair and every 32nd per K, not every forward. A prelaunch message alone does not establish pairing. The [Markov synchronization limitation](deepseek-v41-1214-sm70.md#markov-synchronization-limitation) still applies under competing workloads.

## Separate checks and build identity

- **Before deployment:** 13/13 late starts (30–290 ms), 36/36 reordered responses and 9/9 identical simultaneous copies matched solo. After six cancellations at 96 IDs, all six partial prefixes, 12 surviving streams and six replacements matched. These checks are outside the timing tables.
- **Pi 1.9.1 after deployment:** four synthetic two-turn coding tasks, clean profiles, tools disabled. In each completed series, 8 solo and 26 parallel responses ended normally. All 26 parallel replies matched solo with thinking off (4,661 IDs) and again with high reasoning effort (16,478 IDs). An earlier high-effort attempt hit a 2,048-token client cap on solo request six. We excluded that incomplete run and started a new series with a 6,144-token cap. The system prompt can differ between profiles; comparisons are within each series.
- **Vision after deployment:** seven separate PNG checks passed, including colors, digit recognition, reversed image order and a repeated request. The text-only startup check is not counted.
- **Artifacts:** measured CLI SHA-256 prefixes were `3d0afc98771e` (`stable18a`), `b6fbf1f9c5fa` (`t19a3`) and `c56d20f9804c` (both `t20a1` runs). All reused ABI 20313 library `9655cff0ea73`. For publication we moved launch helpers into `dspark_launch.rs` to meet the 800-line limit, adjusted imports and comments, and checked the function bodies against the measured source. The rebuilt CLI is **not** the binary used for the GPU timings.
- **Publication build:** with GPUs hidden, `cargo test --workspace --lib` passed 790 tests (3 ignored) with the measured features and 755 (2 ignored) with default features. These suites overlap. Both profiles passed all-target Clippy with warnings denied. Formatting, source hygiene, the feature-enabled release build (`badf20ffb10b`) and ELF checks passed. The reused SM70 library passed the strict PTX audit (2,015 kernels, 0 failures, maximum local memory 0 B). We did not rerun GPU inference or CUDA tests on the rearranged tree.

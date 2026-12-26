# DeepSeek V4.1 Flash EXL3 benchmarks on 8× V100

[Launch settings](1214-inputs.md#reference-launch) · [Counters and recalculation](1214-data/) · [Implementation comparisons](1214-history.md) · [Image tests](1214-vision.md#synthetic-media-on-b)

## Deployed S10 + S11 + C16 · December 20, 2026

**Median single-client decode rose from 122.84 to 138.04 output tokens/s.** All 12 requests were faster than on G3. Both builds took 3,360 verification rounds to deliver 9,204 post-first tokens. Median server time per round fell from 23.58 to 20.98 ms. Client time to first token stayed near 149 ms.

| Synthetic workload | Pairs | G3 decode tok/s | Deployed decode tok/s | Median paired change | Full HTTP tok/s, G3 → deployed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coding | 6 | 105.20 | 118.05 | +12.48% | 103.18 → 115.53 |
| Reasoning | 6 | 127.44 | 143.53 | +12.03% | 124.54 → 139.88 |
| Both tasks | 12 | 122.84 | **138.04** | **+12.24%** | 120.12 → 134.58 |

This is a post-deployment repeat of the [matched G3 comparison](1214-short-paths.md#matched-measurements), using the same G3 control. The pre-deployment result was +12.17%. These are separate runs, not 24 independent pairs. The table reports medians of client rates and of per-request ratios. Each request had 4,096 input tokens (3,968 cached) and 768 output tokens. Decode excludes the first ID; full HTTP includes prompt processing and response completion.

- **Setup:** [G3](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/commit/40c225575c8e9c2c66fcb30015c42116f9458510) → [S10 + S11 + C16](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/commit/11f8a99ba13d0d1260e432f4143599cd71b3dcd0), ABI 20316, PP2 × TP4, FP16 KV, dynamic DSpark5 and Vision. The same packs were used throughout. Only the backbone routed experts use EXL3.
- **Checks:** all 14 responses, including two primers, matched both prior runs on output ID hashes and logical DSpark work. Seven separate image checks passed. [Deployment counters](1214-data/short-paths-deployed.csv) · [Control and original trial](1214-data/short-paths.csv) · [Recalculate both](1214-short-paths.md#recalculate-from-the-csv).
- **Other workloads:** the [original trial](1214-short-paths.md) also covered fixed K6, warm 64k and 196k prompts, [one to four clients and mixed arrivals](1214-short-paths.md#concurrent-clients-and-prompt-arrival). At 196k, decode improved but the first token arrived later on both repeats. The four-client wave gained 1.77% in aggregate decode. These workloads were not repeated after deployment.

## Historical measurements · build 10 + Vision B

The sections below describe the earlier build. For the subsequent paired-target experiment, see [December 18 concurrency results](1214-concurrency.md).

All controlled benchmarks below used **1 running build**: the Vision B derivative of 10, using the [Flash 1214 EXL3 2.90 bpw checkpoint](https://huggingface.co/mltv/DeepSeek-V4.1-Flash-1214-Uncensored-EXL3-2.90bpw). All benchmark requests were text-only. The server stayed up between workloads; there was no cache flush or repacking. These are measurements of the deployment, not of a new compilation or a comparison against stock OneCat.

| Setting | Value |
| --- | --- |
| Hardware | 8× Tesla V100-SXM2 32 GiB, single host, PP2 × TP4, 20 + 20 layers |
| Engine | ABI 20313, CLI SHA-256 `7f0d16c72f98…`, SM70 library `9655cff0ea73…` · [full identifiers](1214-vision.md) |
| Scheduler | 1 active request, 4 slots configured, 262,144 tokens per slot, FP16 KV, prefix cache, CUDA Graphs, 1,024-token prefill chunks |
| Sampling | Temperature 1, top-p 1, top-k 64, dynamic DSpark5. A K5/K6 verification round checks the anchor plus 4/5 proposals. |

**How we count.** TTFT (time to first token) includes the first output token. Server decode tok/s = `(output tokens − 1) / sum of post-first intervals in seconds`. For the streaming client, divide the same count by the first-to-last token-ID arrival span. Tables below average **per-response rates**, not durations. A session total is computed separately, over just that continuous session. No panel includes the time of any other run.

## Coding session

**Live agent sessions with tools (observed).** In everyday DeepSeek Harness use, generation ranged from **115–130 tok/s**, usually **125–130 tok/s**. Individual requests sometimes reached **200+ tok/s**. These observations are separate from the saved benchmark counters. They describe generation speed, not the time spent running tools or completing an entire task.

**Controlled baseline without tools.** DeepSeek Harness ran [10 scripted prompts](1214-data/harness-prompts.ru.txt) in a fresh headless session about building a calendar in Python and SQLite. Reasoning effort was high. The client submitted each turn after the previous reply, without tool calls, project files, retries or human pauses. Only this run contributes to the table below.

| Clock | Numerator | Denominator | Output tok/s |
| --- | ---: | ---: | ---: |
| Harness decode | 93,495 output tokens | 744.184 s | **125.63** |
| Server decode | 93,485 post-first tokens | 744.413526 s | **125.58** |
| Session wall time | 93,495 output tokens | 757.281 s | **123.46** |

The client counts all generated tokens, including reasoning. The server excludes 1 token per turn. The wall clock includes 12.690 s of client TTFT plus gaps. DSpark accepted 46.82% of proposals. The largest input was **16,957 tokens**, not the cumulative 93,495 generated tokens. The first reply reached the 16,384-token cap; the other 9 completed normally. [Per-turn counters](1214-data/harness-10b.csv) · [Client version and settings](1214-data/)

## Fixed task, increasing context

Count subsets with a specified sum modulo 12. The longer requests prepend a synthetic weather archive and its acknowledgement. Thinking is on, with 1 inert function declaration and no tool execution. For each length we exclude the prime (seed 230719), then measure seeds 230715–230718, 230720 and 230721. Every response reached **256 output tokens**, so the rate uses 255 intervals. These are throughput samples, not graded solutions.

| Input | Cached | Fresh | Server tok/s | Client tok/s | Server TTFT (ms) | Client TTFT (ms) | Tokens/round | ms/round |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 332 | 192 | 140 | 120.61 | 120.59 | 135 | 138 | 2.733 | 22.66 |
| 64,000 | 63,872 | 128 | 120.16 | 120.15 | 147 | 337 | 2.960 | 24.63 |
| 97,000 | 96,864 | 136 | 116.10 | 116.09 | 163 | 461 | 2.860 | 24.64 |
| 130,000 | 129,872 | 128 | 115.73 | 115.72 | 163 | 543 | 2.854 | 24.66 |
| 193,509 | 193,376 | 133 | 114.24 | 114.22 | 187 | 781 | 2.851 | 24.94 |
| 261,056 | 260,928 | 128 | **111.58** | 111.49 | 197 | 900 | 2.831 | 25.37 |

The client clock starts at the HTTP POST; the server clock starts at submission to the engine. The client still sends the full prompt on a cache hit. At 261,056 tokens the 6 individual server rates ranged from 106.02 to 122.58 tok/s. The same seed need not follow the same trajectory at different lengths. The changing number of tokens emitted per round matters as well as the cost of each round.

## Longer reasoning near the context limit

A separate task asks for the distribution of a sample median drawn without replacement from synthetic rainfall data. Thinking is on, no tools. **261,056 input + 1,024 output = 262,080 tokens**, leaving 64 below the configured limit.

| Request | Cached | Fresh | Server TTFT | Client TTFT | Server decode tok/s | Client decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prime, 230715 | 0 | 261,056 | 101.459 s | 102.088 s | 90.74 | 90.73 |
| Mean of 230716–230718 | 260,928 | 128 | 0.203 s | 0.964 s | **111.86** | 111.85 |

The 3 warm server rates were **104.02, 106.52 and 125.03 tok/s**. The prime processed 2,573.03 input tok/s to first token and is not part of the warm average. The seed and generated sequence also changed; this is not a controlled estimate of the decode benefit of caching.

## Fresh input

Alternate 3 distinct registers of each size, seed 230715, thinking off, 1 output token. **0 cached tokens** in all 6 requests. These rates are `fresh input / TTFT` including first-token generation, not isolated GPU throughput. No post-first decode is timed.

| Input | Mean server TTFT | Mean client TTFT | Server input tok/s | Client input tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 16,421 | 5.367 s | 5.450 s | **3,059.41** | 3,013.14 |
| 48,109 | 15.433 s | 15.573 s | **3,117.36** | 3,089.22 |

## Predictable text and draft acceptance

**Synthetic copy averaged 222.59 server tok/s** over 8 replies of 583 tokens. Each request had 50,084 input tokens, 48,016 cached. After 1 excluded prime, we alternated blocks in `ABBA BAAB` order: A contains successive rows and B repeats a single row. Seeds 230715–230718 each appear twice. Thinking was off. All 8 replies matched a nonempty prefix of their source block; the cap did not require a full transcription.

DSpark accepted **99.79%** of proposals before output trimming. Copy emitted 582 post-first tokens in 100 rounds per reply, or **5.82 tokens/round**. The fixed task at 261,056 tokens averaged only **2.83 tokens/round**. Each round cost about the same (26.15 vs 25.37 ms), but the predictable text let the server emit more tokens each time. Copy measures that effect, not a hardware limit or a typical agent session.

## Measurement checks

The [62-request panel](1214-data/workloads-10b.csv) contains 8 primes, 53 timed samples for the tables above and 1 separate retrieval check. Request 10 asked for a marker followed by repeated rows. We verified the marker and kept its counters in the CSV, but it is neither a copy repeat nor a separate throughput benchmark. The [request generator](1214-data/request.awk) reproduces the parsed JSON objects, not necessarily the original JSON field order. We checked request counts, completion length, streamed ID counts, fresh + cached input, post-first token counts, verification widths and draft accounting. The synthetic client used loopback. The separate Harness client used a local network connection. We excluded an interrupted earlier Harness attempt after overlapping traffic; none of its counters enter these results.

The historical build 10 + Vision B timings do not establish output quality, simultaneous-request throughput, a fixed-width DSpark comparison, or reliability under contention. See [the Markov synchronization limitation](deepseek-v41-1214-sm70.md#markov-synchronization-limitation) and [test scope by build](1214-history.md#test-coverage-by-build).

# Benchmark data and reproduction

## Concurrent requests

[Report and build identities](../1214-concurrency.md) · [Wave counters](concurrency.csv) · [Launch settings](../1214-inputs.md#reference-launch)

Run from the repository root. These commands need no GPU, network or server. The last command prints one synthetic JSON body without a trailing newline.

```bash
cd docs/1214-data
export LC_ALL=C
sha256sum --strict --check SHA256SUMS
awk -f concurrency.awk concurrency.csv
awk -v task=agent -v lane=0 -v prime=0 -f concurrency-request.awk
```

[concurrency.awk](concurrency.awk) checks the schedule, output counts, DSpark accounting and matched work, then prints medians by run and client count. The file contains **220 waves, 490 requests**: five separate runs, each with 22 waves per task. `t19a3-repeat` is a later measurement of the same control process. `t20a1-lab` and `t20a1` used the same paired binary on separate starts. Do not pool their timings.

| Columns | Meaning |
| --- | --- |
| `wave`, `phase`, `clients`, `lanes` | Zero-based wave per task. `L210` means lanes 2, 1 and 0 in submission order, not guaranteed server admission order. |
| `output_each`, `cached_each` | Per-request output and cached input tokens. All inputs have 4,096 tokens. |
| `shared_tokens`, `min_shared_tokens`, `shared_s` | Sum and minimum across streams over the same interval (latest first ID, earliest last ID]. Divide by `shared_s` for aggregate and slowest rates. |
| `span_s`, `wall_s`, `ttft_ms` | First-to-last ID span across all clients, full HTTP span, and median client time to first ID. Coverage = `shared_s / span_s`. Full HTTP rate = `clients × output_each / wall_s`. |
| `k5_rows`, `k6_rows`, `accepted`, `trim` | Logical verifier rows, accepted proposals and cap trimming. `k5_rows + k6_rows + accepted − trim = clients × (output_each − 1)`. These are not physical forward counts. |
| `solo_equal`, `reference_equal` | Numbers of complete responses matching their own warm solo run (blank for singles) or the corresponding wave in the first `t19a3` run. Calculated before export. No response text, token IDs or hashes are published. |

**Recreate the traffic.** [concurrency-request.awk](concurrency-request.awk) takes `task=agent` or `reason`, `lane=0` through `3`, and `prime=1` only for a prime, otherwise `0`. The 16 unique bodies matched the request hashes across all 490 observations. Seeds are 230715 (`agent`) or 231125 (`reason`) plus the lane and 100 for a prime. Output caps are 16 for primes, otherwise 512 and 384 respectively.

On a reserved server, follow one run in CSV order: `agent` then `reason` without a cache flush. Send one body per lane to `/v1/chat/completions`, releasing clients together for `sync` or 18 ms apart for `offset`. Wait for all streams to finish before the next wave. Record monotonic arrival times for streamed IDs, not just visible text. Check usage and server counter deltas for unrelated traffic. Only `warm` and `sync` contribute to rates; include `offset` in parity counts. See [measurement limits](../1214-concurrency.md#all-five-runs) before comparing runs with different cache histories.

## Single-client results: 10 + Vision B

[Report](../1214-results.md) · [Server configuration](../1214-inputs.md#reference-launch) · [Artifact identifiers](../1214-vision.md)

These 2 tables cover separate workloads on the same running server: 8× V100-SXM2 32 GiB, PP2 × TP4, FP16 KV, dynamic DSpark5, 1 active request. Do not add their durations or combine them with development runs. The [observations from live sessions with tools](../1214-results.md#coding-session) are not derived from these tables.

- [workloads-10b.csv](workloads-10b.csv): 62 sequential HTTP requests, **including** 8 primes. `server_ttft_s` and `client_ttft_s` are seconds to first token. `server_decode_s` is the sum of post-first intervals. `client_decode_s` is the span from first to last streamed ID. Exclude the 8 `prime=1` rows and the single `suite=marker` retrieval check, leaving 53 performance samples. Use `decode / seconds` for output and `fresh / TTFT` for the 1-token fresh-input probes. `k5` and `k6` count verifier rounds, including the anchor. `trim = rounds + accepted − decode` tracks the final output cap.
- [harness-10b.csv](harness-10b.csv): 10 scripted turns in 1 session **without tools**. The client counts **all** output tokens, the server counts `output_tokens − 1` post-first tokens per turn. Use the last `session_tokens` and `session_ms` or sum the per-turn columns, never both. Server times here are in **microseconds**, client counters in **milliseconds**, elapsed wall time in **seconds**. The wall clock starts just before the first turn and ends when the final reply completes.

[harness-prompts.ru.txt](harness-prompts.ru.txt) contains the 10 scripted Russian coding prompts, 1 per line. We used `@deepseek-ai/dsh` and `@deepseek-ai/dsh-session-stats` 0.3.0-rc.2, a new headless session, high reasoning effort, a limit of 16,384 output tokens per turn, and no tools, retries or project context. Feed the lines in order, waiting for the previous turn to finish. The client manages chat history. Generated answers and internal prompts are not included, so future runs can take different paths.

### Recalculate without a GPU

From the repository root. These commands use only the saved tables; no network or model is needed.

```bash
cd docs/1214-data
export LC_ALL=C
sha256sum --strict --check SHA256SUMS
awk -f report.awk workloads-10b.csv harness-10b.csv
```

[report.awk](report.awk) checks the row counts, sweep seed order, input splits, output counts, draft widths and session totals. It prints the client and server rates, TTFTs, acceptance, tokens/round, ms/round and server range. The first 2 rows are **input** tokens/s. All other rates are **output** tokens/s.

### Recreate the synthetic requests

[request.awk](request.awk) renders 1 JSON body to stdout without making a request. We checked all 62 parsed JSON objects against the submitted bodies, including prompts, tool declaration, seeds, limits and sampling. This does not replay the separate interactive Harness session or guarantee identical output IDs or cache hits.

```bash
# From docs/1214-data: inspect the short task and its first measured seed.
LC_ALL=C awk -v id=18 -f request.awk workloads-10b.csv | jq .
```

| IDs | Workload | Treatment |
| --- | --- | --- |
| 1–9 | Copy | Prime at 1, then 8 copies sharing 48,016 cached tokens |
| 10 | Marker retrieval | 1 uncached question, 640 output tokens. Checked for the expected stamp, not included in the throughput summary. |
| 11–16 | Fresh prefill | 3 distinct prompts per size; check `cached=0` |
| 17–58 | Fixed task | 6 lengths × 7 requests; primes at 17, 24, 31, 38, 45 and 52 |
| 59–62 | Long reasoning | Prime at 59, then 3 responses of 1,024 tokens |

To collect your own data, use a reserved server with the [same profile](../1214-inputs.md#reference-launch). Submit one body at a time in ID order to `/v1/chat/completions`. A repeated run may already have cached prefixes. Check `/ready`, `/v1/1cat/status` and `/metrics` before and after each request. Exclude runs with concurrent traffic or changed workers. Match streamed IDs to completion usage and check the deltas of `onecat_time_to_first_token_seconds_sum`, `onecat_time_per_output_token_seconds_sum` and their counts. Use a monotonic clock for arrival times. The client rate is not the last-step gauge from the server.

## Historical implementation results

These tables support [development history](../1214-history.md) and the [Vision A/B checks](../1214-vision.md). They are not extra samples for the report above. A historical clock snapshot showed 1,530/877 MHz SM/memory; we did not establish that clocks were locked.

| File | Contents |
| --- | --- |
| [builds.csv](builds.csv) | ABI and CLI / shared library SHA-256 for the text builds. B has a different CLI. |
| [harness.csv](harness.csv) | 10 coding turns on 08, same counter conventions as `harness-10b.csv`. |
| [prefill-10.csv](prefill-10.csv) | 2 fresh input probes on text 10. |
| [long-10.csv](long-10.csv) | Long-context checks. Only `role=reason` contributes to the 3-seed reasoning mean. |
| [sweep.csv](sweep.csv) · [decode.csv](decode.csv) | 4 builds × 6 lengths × (1 prime + 6 seeds). The 36 paired 07d vs 10 rows are a subset, not extra samples. |
| [synthetic-08.csv](synthetic-08.csv) | Copy and marker tasks. The copy average excludes the prime. |
| [exl3-l00.csv](exl3-l00.csv) | Early layer-0 operator on 1 V100. `holdout,tp4all,6` compares maxima of per-shard medians, not multi-GPU wall time. |
| [quality.csv](quality.csv) · [ctest-10.txt](ctest-10.txt) | 4 cases × 3 seeds on 09 and 10. The text 10 CTest list contains test names, not an execution log. |
| [Vision text](../vision-10.csv) · [media](../vision-media-10.csv) | 3 sequential windows, 18 matched requests each. The 9 `checks` rows are distinct from the `separate` request. |

In the historical sweep `ttft`, `client_ttft` and `tpot` are seconds; `tpot` is the **sum** of post-first intervals. Use `sse_tps` for the client clock. Blank comparison fields identify reference rows. Pairing flags refer to checks made before export. Public tables omit private prompts, outputs and their hashes. Short strings in the media table are synthetic labels.

```bash
# Historical only; from docs/1214-data
LC_ALL=C awk -f summary.awk prefill-10.csv harness.csv long-10.csv synthetic-08.csv sweep.csv ../vision-10.csv
```

For paired round costs and sampling see [the tuning notes](../deepseek-v41-1214-sm70.md#late-internal-tuning-matched-decode-sweep). These project-generated tables are distributed with the [engine](../../LICENSE); model and tokenizer terms are separate.

# PP2 streaming latency: one decoder and a second prompt

[Build](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) · [Launch](1214-inputs.md#reference-launch) · [Per-wave counters](1214-data/streaming.csv) · [Earlier C1–C4 experiments](1214-concurrency.md)

**The longest gap fell from 942 to 632 ms across ten matched prompt pairs.** The first client received smaller bursts more often while the second prompt loaded. This reduced the worst stalls, not the time needed to compute an isolated response.

## A is streaming when B arrives

A started from a warm 4,096-token prompt. After receiving 48 output IDs, the client submitted B with 32 cached tokens and a 32-token output limit. The table covers all ten pairs with B inputs of 4,096–20,480 tokens. Gaps are measured across the **entire** response from A, not clipped at B's arrival or first token.

| Metric | M5 | G3 |
|---|---:|---:|
| Median of A's largest gap per response | 916 ms | 602 ms |
| Worst gap in any response from A | 942 ms | 632 ms |
| Gaps over 700 / 500 / 250 ms, total | 42 / 61 / 61 | 0 / 60 / 101 |
| Median of A's per-response p99 gap | 105 ms | 343 ms |
| Median fraction of time already silent for over 250 ms | 28.83% | 21.26% |
| Median time to B's first ID | 4.928 s | 5.029 s |
| Median time from A's start to both requests finishing | 12.113 s | 12.086 s |

M5 let two prompt chunks run back to back. G3 can fit [one independent verification](../crates/onecat-engine/src/pp_worker/stream_prefill.rs) between them. A receives the result after the first acknowledgement and the matching verification reply, without waiting for the second chunk to finish. The [scheduler](../crates/onecat-engine/src/scheduler/pp_lookahead.rs) checks page capacity, slot ownership and sampling eligibility. It discards a cancelled decoder's result without freeing the live prompt. The latency counters charge only the exposed tail of the overlapping verification.

There were 41 such verifications delivering 86 of A's output IDs. Some long gaps split into two shorter ones, so both the 250 ms count and median p99 increased. The median paired change in B's first-token time was **+0.99%** (worst +3.17%); completion time for the pair changed by **−0.28%**. In the six controls outside this length range, the path did not run and the median largest gap was 601 → 602 ms.

## A alone

Each task used three seeds in two orders, 768 output IDs per request. Median decode rates in output tokens/s, excluding the first ID:

| Synthetic task | M5 | G3 | Gaps over 35 ms, total |
|---|---:|---:|---:|
| Coding conversation | 105.96 | 105.06 | 18 → 0 |
| Subset-counting problem | 126.82 | 127.09 | 8 → 2 |

Across these 12 requests the median paired rate change was **+0.21%**; 7/12 were faster. The median largest gap fell from 40.42 to 25.60 ms. The two remaining gaps over 35 ms followed ID 674 on the same problem in both passes. The next two IDs arrived together. This is a delivery measurement, not a bound on GPU time or UI latency.

A separate receiver experiment used normal / `TCP_QUICKACK` / `TCP_QUICKACK` / normal on the same warm input. M5 had five gaps above 35 ms on each normal connection and none with quick acknowledgements. With [TCP_NODELAY](../crates/onecat-serve/src/lib.rs) in G3, none of the four trials had such a gap. All produced the same 768 IDs in 266 rounds. G3 also stages [sampling parameters](../crates/onecat-engine/src/pp_worker/stage_step_spec.rs) early on PP1 and can use a local 5,120-token graph on PP0 within a logical 8,192-token tier. The comparison does not isolate the speed of these changes.

## Measured scope

- December 20, 2026 UTC, one host, 8× V100-SXM2 32 GiB, PP2 × TP4, Vision, dynamic DSpark5, FP16 KV, 1,024-token chunks, prefix caching, four 262,144-token slots. This is capacity, not a four-full-context benchmark. Only backbone routed experts use EXL3. Both runs reused the same packs and SM70 library (`f74a221ebb6b…`, ABI 20316).
- **M5** ([source](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/commit/157d455ca6f7b8d3edc1b30ff28b4650ed4b31e8), CLI `e92cf925bd8a…`) enabled `pp-graph-profile`. **G3** (CLI `e5b42c3a84a3…`) replaced that feature with `pp-mixed-bridge`, `pp-fast-sample` and `pp-local-b1`. Native timer support was compiled into both. The results are for dynamic speculation, not a fixed-width comparison.
- The two runs matched on request bodies, tokenized prompts, cached counts, output ID hashes and logical DSpark work in **31/31** measured waves: 12 solo, three A-only references and 16 pairs. Check both streams and compare each A with its own reference. HTTP and engine counters excluded competing work. Matching the first shared prefix split mattered: on a preliminary build a different warm-up produced different IDs despite 3,968 cached tokens. No general determinism or task-quality claim follows.
- Separately checked cancellation of either side, slot reuse, replay, graph boundary crossings, warm C1–C4 and image input. Abruptly disconnected SSE requests do not contribute to completed HTTP token usage; engine decode counters include partial work. The G3 build passed 1,099 Rust tests (7 ignored), Clippy with and without the profile, and strict SM70 PTX audit (2,459 kernels, zero failures). The published `crates`, `csrc` and `tools` trees match the build manifests. No new hardware runs were made for publication.

## Recalculate from the CSV

Rows alternate M5 and G3. `gold` is the A-only reference; `outside` is a mixed control. K5/K6, accepted and trimmed counts cover the whole wave. `a_span_ms` runs from first to last ID. Each SSE event has one monotonic arrival time; simultaneous IDs have no positive gap. p99 uses nearest rank on positive gaps. Divide `excess250_ms` (sum of `max(gap_ms − 250, 0)`) by `a_span_ms` for the silent fraction. `a_active_tps` counts IDs after B starts through the earlier of B's first and A's last ID. `wall_ms` measures the whole wave including prefill. Paired percentages use the median of per-pair ratios, not the ratio of column medians.

```bash
cd docs/1214-data
sha256sum --check --quiet SHA256SUMS
LC_ALL=C gawk -F, '
function median(a,   s,n) { n=asort(a,s); return (s[int((n+1)/2)]+s[int((n+2)/2)])/2 }
NR==1 {next}
$15+$16+$17-$18 != $8-1+31*($10>0) {exit 1}
$4=="mixed" {
    if ($3=="M5") {ref=$20; old[++n]=$20; before+=$25}
    else {now[n]=$20; ratio[n]=$20/ref; after+=$25}
}
$4=="agent" || $4=="reason" {
    rate=1000*($8-1)/$19
    if ($3=="M5") base=rate; else speed[++m]=rate/base
}
END {
    if (n!=10 || m!=12) exit 1
    printf "Median max gap %.1f -> %.1f ms (%+.2f%%); >700 ms: %d -> %d\n", median(old),median(now),100*(median(ratio)-1),before,after
    printf "Solo decode: %+.2f%% paired\n",100*(median(speed)-1)
}' streaming.csv
```

To reconstruct the synthetic requests, use the message text and JSON fields in [the concurrent request generator](1214-data/concurrency-request.awk), **not its four-lane defaults**. Substitute the CSV lane in `Summit-{31+lane}`, generate `int((input−224)/17)` rows, and use the recorded padding count, seed and output limit. A always has 4,096 inputs (3,968 cached). B uses the coding task. Prime each A with a 32-ID response before measurement. The recorded comparisons additionally checked the shared-prefix history (first two distinct coding inputs cold, then 32-token hits before warming each full prompt). The CSV contains counters and synthetic parameters, not raw server logs, user prompts or generated tokens.

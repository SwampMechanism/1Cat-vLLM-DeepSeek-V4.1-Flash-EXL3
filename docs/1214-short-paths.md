# Short target steps on G3: S10, S11 and C16

**Single-client decode was 12.17% faster before deployment and 12.24% faster in the [deployed repeat](1214-results.md).** Each result is the median of 12 paired rate changes with dynamic DSpark5. All 12 improved in both runs. The same 9,204 decode tokens took the same 2,500 K5 and 860 K6 rounds on each build. The gain came from shorter rounds, not more accepted tokens. These results measure all three changes together against G3, not individual contributions.

## Matched measurements

The tables below report the original pre-deployment comparison on 8× V100-SXM2 32 GiB, PP2 × TP4, Vision enabled, FP16 KV. All rates are medians. Decode uses streamed IDs **after** the first ID. TTFT is measured by the loopback client from HTTP submission to first ID. Each scored prompt had 128 uncached tokens. The two tasks used different synthetic 4,096-token prompts, three seeds each and 768 output IDs. Dynamic ran both orders. Fixed K6 used separate server starts with `--no-spec-dynamic` and one order.

| Profile and task | Pairs | Decode tokens/s, G3 → new | Paired change | Server ms/round, G3 → new | TTFT ms, G3 → new |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamic, coding | 6 | 105.20 → 118.12 | +12.36% | 23.75 → 21.14 | 153 → 153 |
| Dynamic, reasoning | 6 | 127.44 → 143.44 | +12.02% | 23.41 → 20.88 | 146 → 144 |
| Dynamic, both tasks | 12 | 122.84 → 137.96 | +12.17% | 23.58 → 21.00 | 149 → 148 |
| Fixed K6, both tasks | 6 | 99.63 → 112.31 | +12.87% | 25.84 → 22.87 | 149 → 149 |
| Dynamic, 64,000 input | 2 | 97.14 → 108.73 | +11.93% | 24.82 → 22.17 | 349 → 331 |
| Dynamic, 196,000 input | 2 | 94.60 → 106.25 | +12.31% | 25.59 → 22.79 | 706 → 783 |

The long-context rows each repeat a single seed with 512 output IDs, not two independent tasks. At 196k the first ID arrived later on both repeats (760 → 810 and 651 → 756 ms), even though end-to-end throughput improved from 83.85 to 91.55 tokens/s. This does **not** establish faster prefill. Loading the 196k primer with only 32 cached tokens took about 70 s to first ID on both builds.

### Concurrent clients and prompt arrival

Each client requested 512 IDs from its own warm 4,096-token prompt. Reported rates are **aggregate**, using one elapsed interval per wave, not summed single-client rates. The projection for a paired 10/12-row C4 graph is outside the C16 specialization. There was only one wave each at three and four clients; the small C4 change is not a robust speedup estimate. The repeated lane shared by C1 through C4 returned identical IDs in these waves. This is a sample check: the inherited [FP16 LM head](../csrc/sm70/kernels/gemm/fp16_m8_packed.cu) can use different reductions above eight rows.

| Clients | Pairs | Decode tokens/s, G3 → new | Paired change | End-to-end tokens/s, G3 → new |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 101.28 → 113.82 | +12.37% | 98.48 → 110.36 |
| 2 | 2 | 187.46 → 209.23 | +11.61% | 182.81 → 203.30 |
| 3 | 1 | 188.49 → 210.27 | +11.55% | 185.55 → 206.33 |
| 4 | 1 | 221.97 → 225.90 | +1.77% | 218.87 → 222.56 |

If the clock is restricted to the time when **all four clients** were generating, the same four-client wave measured 235.52 → 239.94 tokens/s. The table instead spans the earliest first ID through the latest last ID. The [December 18 comparison](1214-concurrency.md) used different builds and workloads.

Separately, after 48 IDs of a 1,024-ID response, a second client sent 4,096, 8,192, 16,384 or 32,768 prompt tokens (32 cached) and requested 32 IDs. Across the four pairs, the worst gap anywhere in the first response was 620 → 612 ms. The median paired change in time to both completions was −7.96%; second-client TTFT changed by −0.65%. The large prefill pauses remain.

### Evidence and limits

- December 20, 2026 UTC. G3 at `40c2255` (CLI / SM70 SHA-256 prefixes `e5b42c3a84a3` / `f74a221ebb6b`); combined profile `daaac586019d` / `4729fba6cd05`. Same packs, `temperature=1`, `top_p=1`, `top_k=64`, `--mtp-steps 5`. The dynamic control was an already-running instance. The candidate reproduced the shared 32-token prefix split before warming its private prefixes. Server histories outside those requests were not identical.
- [Paired counters](1214-data/short-paths.csv): 41 waves per build, including primers and the isolated reference. All 55 streams per build matched on request body, seed, input ID hash, cached count, length and output ID hash (28,096 IDs each). K5/K6, proposals, acceptance, trimming and delivered counts matched per wave. HTTP and inference counters excluded other requests in the measurement windows. This is not a proof of logit equality across batch sizes or a general quality evaluation.
- Recorded K5/K6 graphs had the layer counts below on both stages. Timing samples confirmed short replays at 5,120/8,192, long replays at 65,536 and 196,608, and fixed K6 at 262,144. The last number is a graph limit, not a measured prompt length. Separate logs confirmed joint C4 and mixed verification. Cancellation and replacement completed at two and four clients. All nine image/text fixture checks passed.
- Profile Rust tests: 1,109 passed, 8 ignored. Default Rust tests: 1,050 passed, 6 ignored. Clippy with `-D warnings` passed both. Native CTest: 26/26 on the first group and 6/6 selected checks on the second. Both groups passed ordered DirectPush, grouped Markov and TP4 MLA checks. The FP8 check matched all 24 shape/row combinations, eager and graph. Strict PTX audit: 2,482 kernels, 0 failures, 0 B maximum local memory. `doctor` reported SM/memory clocks of 1530/877 MHz, not a guarantee of sustained clocks.

### Recalculate from the CSV

Use `(output_total − clients) × 1000 / span_ms` for decode and `output_total × 1000 / wall_ms` for end-to-end. The span runs from the earliest first ID to the latest last ID. `overlap_tps` uses only the interval when all clients are streaming. For one client, `decode_us / (1000 × (k5 + k6))` gives server ms/round. Percentages use the median of **within-pair ratios**, not the ratio of the displayed medians.

The [deployment CSV](1214-data/short-paths-deployed.csv) adds only the 14 new single-client responses. Match `deployed` to the original `quiet` rows by `wave`. Waves 0 and 1 are primers. The remaining 12 use coding seeds 239300–239302 and reasoning seeds 239310–239312 in two orders. The same G3 rows are the denominator for both comparisons. Recalculate the two results separately:

```bash
cd docs/1214-data
sha256sum --check --quiet SHA256SUMS
LC_ALL=C gawk -F, '
FNR == 1 { next }
$11 + $12 + $13 - $14 != $10 - $5 { bad=1; exit }
($1 == "quiet" || $1 == "deployed") && $4 != "prime" {
  rate=1000*($10-$5)/$16
  if ($3 == "G3") { base[$2]=rate; next }
  if (!($2 in base) || seen[$1,$2]++) { bad=1; exit }
  ratio[$1][$2]=rate/base[$2]
}
END {
  if (bad || length(base)!=12) exit 1
  split("quiet deployed", series, " ")
  for (i=1; i<=2; i++) {
    if (asort(ratio[series[i]], sorted)!=12) exit 1
    printf "%s: %+.2f%%\n", series[i], 100*((sorted[6]+sorted[7])/2-1)
  }
}' short-paths.csv short-paths-deployed.csv
```

## Activation

Start with the [complete build profile](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile) on both stages. No new `serve` switch, pack format or quantization step is needed. Use a matching CLI and native library (currently ABI 20317). S10/S11/C16 originally used ABI 20316 descriptors; that library does not provide the combined text router and routed projection entry point. The control for this experiment was the G3 build at `40c2255` with its original flags, not the default build of this checkout.

| Path | Selection | Work saved |
| --- | --- | --- |
| S10 | CMake `ONECAT_TARGET12_FP8`, `ONECAT_TARGET12_EXL3`, `ONECAT_TARGET12_VERIFY2`, `ONECAT_TARGET12_VERIFY3`; Cargo `onecat-models/{target12-fused,engram-b1-prep}`, `onecat-engine/pp-target12-owner` | Schedule short routed EXL3 projections and prefetch both operands on M5/M6. Specialize aligned single-bank FP8 projections. Push `wo_b` partials while writing the local result. Bound ordinary single-request graph widths and admit owner scoring separately from verify. |
| S11 | `onecat-models/target12-reuse` | For eligible single-request target passes, stage selected FP16 history and validity masks in the unused tail of a dedicated 16 MiB attention output. Subsequent layers in the same index group can read it locally. |
| C16 | `onecat-models/chain13` (requires S11) | For eligible five- and six-row target passes, project both `wo_a` QPN8 banks with one 16-column grid. Write the two output groups in place without a separate concatenation or a cross-stream join. The 16 is a tile width, not a draft length. |

The single-request (B1) verify shapes contain the anchor and four or five proposed tokens. The draft model remains DSpark5. Only the backbone's routed experts use EXL3. The grouped `wo_a` path does not apply to the draft, prefill, ordinary M1 or the paired 10/12-row target graph. Short shape dispatch in the native library checks actual GEMM or expert descriptors; it is not a claim that every layer or every call hits a fast path.

## What to check

1. **Admission.** Require a colocated PP2 × TP4 20+20 split, FP16 striped KV, full NVLink within each TP group, chunk 1024, capacity for four 262144-token contexts, and the expected 1214 geometry. Inspect `reuse11 TP4 preflight` on both stages. A negative collective vote disables the path before capture. Never continue on an individual rank after a failed launch.
2. **Recording.** `PP B1 graph recordings (per-graph layer counts)` reports only confirmed captures on rank zero of each stage. For a fully admitted K5/K6 graph, expect PP0 to fill three times and hit 15 times, PP1 to fill five times and hit 15 times, with 20 grouped `wo_a` and 20 ordered `wo_b` projections per stage. M1 should have no grouped `wo_a`. PP0 layers 0 and 1 do not use compressed history. Every replay refills the rows and masks at each index source. A hit from an earlier request or an earlier replay is not allowed.
3. **Use.** A capture is not a replay. Check sampled `pp_component_timing` records against the recorded stage, row count and graph limit; check logical K5/K6 counters, output length and actual cache hits separately. PP0 can use a physical limit of 5120 while PP1 uses 8192. Ordinary B1 tiers are independent. For multi-client tests also check `C4 joint target independent B1 replies`.
4. **Arithmetic.** The direct receiver restores TP rank order before the single FP16 rounding. Aligned FP32 score reductions on G3 no longer need a dummy element. For the plain `[N,K]=[5120,576]` QPN8 projection, the current `K % 64` launcher selects twelve contiguous groups of three K16 tiles, not the older four-way cyclic partition. The optimized kernel preserves both scale boundaries and that summation order.

The [developer commands](deepseek-v41-1214-sm70.md#optional-developer-checks) include the `bench_target12_fp8 --check` dispatch and bitwise check, the `test_mla_reuse` synthetic fill/hit and grouped projection test, and the ignored-by-default `target12_tp4_parity` GPU test. `test_mla_reuse` uses four **local** stripes on one V100; it is not a peer-transport test. Run the separate TP4 suites on both groups. The [grouped Markov limitation](deepseek-v41-1214-sm70.md#markov-synchronization-limitation) still applies.

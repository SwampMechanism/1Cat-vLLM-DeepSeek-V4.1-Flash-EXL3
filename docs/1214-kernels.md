# DeepSeek V4.1 Flash EXL3: a routed MoE pass on Volta (SM70)

Take 1 sequence (B1) at verification width K6: an anchor plus 5 proposals. Each target layer routes 6 rows of width 5,120 to **36 slots**, not necessarily 36 distinct experts.
The GPU groups slots by expert to reuse weights, then sums by original slot to keep scheduling order out of the arithmetic.

OneCat `9dd6571` already had MXFP4 experts, sparse MLA and DSpark5. `v100-exl3` adds packed EXL3 for the **target's routed experts** and changes history storage and verification.
The [reference profile](1214-inputs.md#reference-launch) uses PP2 × TP4, layers 0–19 / 20–39, FP16 KV and no expert parallelism (EP).

## Why the rank widths differ

An equal split of 2,304 channels at 576 cuts through a 128-channel Hadamard transform. [exl3_tp_slice](../crates/onecat-weights/src/exl3.rs#L20) instead divides 18 whole groups
as 5/5/4/4, rotating the extra groups from `global_layer % 4`. Each rank owns a contiguous slice of **every** expert. Its `I = 640` or `512` outputs of W1 (gate)
and W3 (up) align with the inputs of W2 (down). The nonlinearity stays local; only the resulting hidden vectors need a TP sum.

The [packer](../crates/onecat-weights/src/pack_dsv41_exl3/mod.rs#L169) copies pairs of 16×16 trellis tiles into `.1cw` strips of 32 outputs, ordered by strip then input tile, without requantizing.
Each global ID addresses a [record](../csrc/sm70/include/onecat/ops_moe.h#L226): `(offset in 32-bit words, local scale row, twice_bits, 0)`.
Each FP16 scale row holds 6 vectors: `SU1, SU3, SV1, SV3, SU2, SV2`. W1/W3/W2 share a rate, but adjacent experts can differ.
The [digit plan](../crates/onecat-weights/src/pack_dsv41_exl3/plan.rs#L122) uses 2/3/4/5 bits; the decoder also accepts 2.5 (`twice_bits=5`, not plan digit `5`). The reported 2.90 bpw counts routed codes only.

## Follow the 36 slots

[run_target_moe_block](../crates/onecat-models/src/deepseek_v41/moe.rs#L213) takes FP16 rows from the FP32 mHC transition. The [router](../csrc/sm70/kernels/moe/moe_mxfp4_mid_prefill.cu#L787)
selects 6 of 384 experts by `sqrt(softplus(logit)) + bias` but normalizes the **unbiased** winning scores, scaling by 1.5. In the standalone path, global IDs and FP32 weights enter
[moe_exl3_forward_fp32](../crates/onecat-ops/src/moe.rs#L330). The [CUDA sequence](../csrc/sm70/kernels/moe/moe_exl3.cu#L460) per chunk is `prepare → W1/W3 → activate → W2 → reduce`.

For eligible B1 text verification graphs, the [combined path](../csrc/sm70/kernels/moe/moe_exl3.cu#L676) writes the same route outputs but [prepares the inputs during selection](../csrc/sm70/kernels/moe/exl3_flow.cuh#L152).
It splits the tile range after 11 tiles for 5 rows and after 13 for 6 rows. Each stream runs its own W1/W3, activation and W2 chain. Reduction waits for both chains and the shared expert, then consumes the slots in the original order.
Score pairs must stay separate from the active projection workspace: several blocks still read them while others start writing the plan. The [entry point](../csrc/sm70/include/onecat/ops_moe.h#L278) rejects overlap before submission. Only `UNSUPPORTED` allows fallback.
The [capture pass](../crates/onecat-models/src/deepseek_v41/reuse.rs#L130), not a diagnostic counter, controls admission. A failed graph preparation cannot opt an eager retry into this route.

The FP8 shared expert keeps its 576-channel shard. Direct QPN8 projections can overlap routing at ≤64 rows. Above 256 rows, prefill can fork **after** routing
if both projections fit the auxiliary workspace. This avoids concurrent cuBLAS use. Otherwise the shared branch runs on the main stream.

During `prepare`, [block 0](../csrc/sm70/kernels/moe/moe_exl3.cu#L77) counts valid routes by expert, reserves tiles and records `gathered row → slot` and `slot → scale row`
in 2 int16 arrays. Other blocks independently validate and transform inputs. Invalid or unowned slots get scale row `-1`.
Integer atomics allocate work, never sum outputs. Duplicate IDs keep distinct slots `6 × token + route`. Each tile selects its own bit-width specialization;
excess blocks exit on the device count. The same CUDA graph can replay different routes without a host sort, per-rate launches or count readback.

### Inside a strip

W1 and W3 share a grid but have different input scales `SU`. Each consumes `FP16(H128(x × SU))`. Scaling and the [butterflies](../csrc/sm70/kernels/moe/moe_exl3.cu#L141)
run in FP32: 4 values per lane, then 5 XOR-shuffle stages across 32 lanes. Normalization by `1/√128` makes H128 its own inverse.

A weight's trellis state is a **16-bit sliding window**, not an independent code. It wraps to the end of the same tile. At 2.5 bits it advances by 2, 3, 2, 3 bits.
[Lane::Packet](../csrc/sm70/kernels/moe/exl3_strip.cuh#L42) reads 3–6 words and uses funnel shifts to align 4 runs of 4 states.
[MUL1](../csrc/sm70/kernels/moe/exl3_strip.cuh#L29) multiplies each state by `0x83dcd12d` modulo 2³². Unsigned `DP4A` sums the 4 product bytes into `0x6400`.
Those bits encode `1024 + sum` as FP16; a `half2` FMA maps each pair to weights. **DP4A does not quantize activations.**

[dot](../csrc/sm70/kernels/moe/exl3_strip.cuh#L153) feeds those registers directly to 4 Volta `mma.sync.aligned.m8n8k4.row.col` instructions per 16 input channels
per active row group: FP16 operands, FP32 accumulators. Even a lane missing an input row supplies its weight column. No dense weight matrix goes to global memory.

### How the grid changes with row count

[choose](../csrc/sm70/kernels/moe/moe_exl3.cu#L347) uses chunk rows `m`, not live expert counts. [exl3_mixed](../csrc/sm70/kernels/moe/exl3_strip.cuh#L223) launches 128 threads per block.
Grid X covers output columns, Y bounds expert tiles (doubled for gate/up), and Z splits the dot-product dimension K across blocks.

At small `m`, 4 warps cooperate on 32 columns and up to 8 routes. Each takes a contiguous K range. XORing odd rows' column indices with 4 avoids shared-memory
bank collisions; the reader undoes it and sums warp partials in order 0→3. **Split-K** adds blocks when there are few tiles. With sufficient scratch,
W1/W3 use 4 splits at `m ≤ 2` and also at `m = 3–6` for `I = 512`, otherwise 2 through `m = 16`, then 1. W2 uses 1 in TP4; whole-expert EP can use 4 at `m ≤ 2`.

For **`m = 6`** on the standalone path, W1/W3 launch **`(16,72,4)`** at `I = 512` and **`(20,72,2)`** at `I = 640`: 36 possible tiles × 2 projections give Y = 72.
W2 launches **`(160,36,1)`** on both because it projects back to 5,120 columns.
At `m ≥ 32` W2 switches to 4 independent 32-column strips per block. W1/W3 follow at `m > 64`, when grouping also grows to 16 routes:
a warp can reuse decoded weights across 2 groups of 8 rows instead of combining partial sums.

[Scratch planning](../csrc/sm70/kernels/moe/moe_exl3.cu#L413) reduces splits before balancing chunks to avoid a tiny tail on a different arithmetic path.
Activation overwrites dead gate/up inputs. In wide unsplit prefill W2 can reclaim W1/W3 results too, fitting 1,024 rows × 6 slots in 160 MiB at either width.

[Rust](../crates/onecat-models/src/deepseek_v41/moe.rs#L461) normally selects tuning 0, including **single-row** K5/K6 verification.
In a [paired target pass](1214-concurrency.md#what-changed), `m = 10` or `12`. At `I = 512` tuning 3 keeps the **four** gate/up partials used at `m = 5` or `6`, rather than the two the larger shape would normally select. At `I = 640` both shapes use two.
Eligible [ordinary B1 decode graphs](../crates/onecat-engine/src/pp_worker/decode_b1.rs)
at horizons 512/1,024 select tuning 11: 1 token publishes 6 direct tiles without grouping. The [experimental reader](../csrc/sm70/kernels/moe/exl3_volta.cuh) (14) uses
aligned loads and warp exchange for 2/3/4 bits, scalar reads for 2.5/5 bits. The reference build does not select it.

### Where rounding and order matter

[Activation](../csrc/sm70/kernels/moe/moe_exl3.cu#L222) adds FP32 splits in increasing Z order **before** H128 and output scales `SV1/SV3`. Applying SiLU to partials would change the function.
It computes `SiLU(min(gate, 10)) × clamp(up, −10, 10)` in FP32, applies `SU2` and H128, then rounds to FP16 for W2. Only the up branch has a lower clamp.

At `m ≤ 8`, [exl3_reduce_six](../csrc/sm70/kernels/moe/moe_exl3.cu#L296) assigns a warp per route for the W2 inverse H128. It stages `weight × value` separately from `SV2`
so warp 0 can multiply-add in slot order 0→5, like the serial epilogue. The stream joins the shared branch just before this epilogue and adds its FP16 result once per row.
Rust then runs the TP AllReduce in FP32. Fixed route order does not imply bitwise equality across different K partitions.

## How the same 6 queries reach history

[MLA](../crates/onecat-models/src/deepseek_v41/mla.rs#L605) precedes the MoE. Its [window ring](../csrc/sm70/kernels/attention/mla_attn_cache.cuh) reserves `128 + max_step` rows per sequence slot:
writing a whole step before reading must not evict the accepted tail. Only [latent and index history](../csrc/sm70/kernels/attention/mla_history.cuh) grows by 16-token pages.
Rank `r` owns rows `4j + r` within each compressed page. A [TP barrier](../crates/onecat-models/src/deepseek_v41/kv.rs#L141) publishes writes before peer reads.
At 512 latent + 128 index FP16 elements per row, [PP0](../crates/onecat-plan/src/exl3_kv.rs) stores 3 ratio-2 (C2) sources (L2/8/14) × 2 rows = 7,680 bytes per rank per page;
PP1 stores 1 ratio-1 source (L20) × 4 rows = 5,120. Rings and scratch are extra.

The [graph horizon](../crates/onecat-engine/src/pp_worker/adaptive_verify.rs#L167) bounds work, not visibility. A query at `p` sees `floor((p+1)/ratio)` history rows.
If the entire bound fits 512 keys, scoring is unnecessary. For sampled B1 K5/K6, [parallel radix selection](../csrc/sm70/kernels/attention/mla_indexer_parallel.cu) splits FP32 source rows
across 32 blocks, resolving ties by original ordinal. [Eligible horizons](../crates/onecat-ops/src/mla.rs#L161) are 65,536, 67,584 and 98,304–262,144 in steps of 32,768.

At eligible tiers from 131,072, [owners](../csrc/sm70/kernels/attention/mla_indexer_owner.cuh) gather small Q/weight packets instead of repeatedly fetching remote keys.
They [reuse keys](../csrc/sm70/kernels/attention/mla_indexer_simt.cuh) across queries, retain 128 ordered FP32 FMAs per dot and match the dense FP32 reducer. ABI 20313 paired `(0+2)+(1+3)`; the current LL and RS+AG paths instead accumulate ranks in order `0,1,2,3` (RS+AG starts with +0). This is not a cross-build bitwise guarantee.
A gather and remap restore logical column order. Ranks [agree before capture](../crates/onecat-models/src/deepseek_v41/verify.rs#L196); no unilateral retry after launch.

Above 16,384 **live** keys, L20 also [selects 2,047 blocks](../csrc/sm70/kernels/attention/mla_indexer_causal.cu#L779) by max score over 8 keys and pins the newest block.
L24/28/32/36 choose their **own** top 512 from these candidates. At [verify tiers](../crates/onecat-models/src/deepseek_v41/verify.rs#L27) starting at 98,304 they can
[score only candidates](../csrc/sm70/kernels/attention/mla_indexer_verify.cuh). The [ordinal path](../csrc/sm70/kernels/attention/mla_indexer_ordinal.cuh) addresses the candidate list by position. Its [Top512 selector](../csrc/sm70/kernels/attention/mla_indexer_orbit.cuh) uses the full FP32 score and original ordinal to resolve ties. By contrast, [compact prefill](../csrc/sm70/kernels/attention/mla_indexer_compact.cuh) still computes dense scores,
then gathers FP16 scores for a smaller reduction, preserving the scalar tail. [Split decode attention](../csrc/sm70/kernels/attention/mla_attn_hmma.cu#L567) consumes the window
and selected keys in tiles of 32, with FP32 softmax statistics but FP16 partial vectors and output.

## What survives a step

[Prompt lookahead](../crates/onecat-engine/src/pp_worker/stream_prefill.rs) reserves at most 1 successor; publication waits for the matching acknowledgement.
A prefix hit needs matching pages and a [window snapshot](../crates/onecat-models/src/deepseek_v41/kv.rs#L204). Engram at L1/14 rebuilds history from a [3-token seed](../crates/onecat-models/src/deepseek_v41/engram_host.rs#L325)
and shares [split-table reads](../crates/onecat-models/src/deepseek_v41/engram_fast.rs) across ranks. The scheduler leaves a [128-token replay tail](../crates/onecat-engine/src/engine/mod.rs#L201) for DSpark5.

The [draft W2 kernel](../csrc/sm70/kernels/moe/moe_mxfp4_decode.cu) uses one FP32 row per route in shared memory for fused H=5120, I=576, top-3 chunks through 32 rows. This includes 5, 10, 15 and 20 draft rows. Each output column sums `(route0 + route1) + route2` before adding the shared expert once. Otherwise warp arrival order can affect rounding even for a fixed seed. The [order test](../csrc/sm70/tests/test_mxfp4_order.cu) compares with isolated routes and repeats both eager and graph launches. This tests accumulation order, not absolute GEMM accuracy or end-to-end determinism.

PP1's MXFP4 drafter supplies 5 proposals. [Paired K5/K6 graphs](../crates/onecat-engine/src/pp_worker/adaptive_b1.rs#L243) verify 4 or 5 plus the anchor. On eligible sampled B1 steps,
[16 group winners](../csrc/sm70/kernels/spec_decode/v41_markov_persistent.cuh#L308) define [proposal masses](../crates/onecat-engine/src/pp_worker/sparse_q.rs#L121). After a draw departs from the greedy path, later proposals are deterministic; proposal 5 always is.
The verifier needs the full proposal `q`, not just the drawn ID: [rejection](../csrc/sm70/kernels/spec_decode/rejection_sparse.cuh) samples in proportion to `max(p−q, 0)` over the target distribution `p` (top 64).
[Commit](../crates/onecat-models/src/deepseek_v41/verify.rs#L364) advances C2 and Engram through accepted input rows only. The [persistent Markov synchronization risk](deepseek-v41-1214-sm70.md#markov-synchronization-limitation) remains.

[Vision B](1214-vision.md) reuses SM70 operators in a [Rust tower](../crates/onecat-vision/src/deepseek_vit_gpu.rs#L215) on PP0. Both stages apply a separate router bias to image spans during prefill, not decode.

## Evidence and attribution

[Early layer-0 replay](1214-data/exl3-l00.csv), `holdout,tp4all,6`: adapted philbert440 rev31 control **624.64 µs** vs early default **396.97 µs** (1.5735×; max relative L2 0.00020784919).
Real banks, synthetic routes, CUDA graphs, 4 shards run sequentially on 1 V100; each time is the maximum of 4 shard medians. No router, shared expert, transport or other layers.
The same holdout reports 1.6410× at `m = 1` and 1.4134× at `m = 256`. These are not timings of the current kernels or [whole-server gains](1214-history.md#matched-decode-sweep).
The [harness](../csrc/sm70/tests/bench_exl3.cu) does not include the external control. The [scalar oracle](../csrc/sm70/tests/test_exl3.cu#L39) checks a different question: agreement with an independent decoder on synthetic banks.

[Credits](../NOTICE): H128 and MUL1 arithmetic adapted from philbert440's SM70 implementation (Apache-2.0); trellis format and MUL1 codebook from Turboderp's ExLlamaV3 (MIT).

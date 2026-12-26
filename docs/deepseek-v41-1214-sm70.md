# DeepSeek V4.1 Flash on 8× V100: routed EXL3, PP2 × TP4

[Kernel walkthrough](1214-kernels.md) · [Build](#rebuild-the-measured-profile) · [Pack and launch](1214-inputs.md) · [Deployed benchmarks](1214-results.md) · [S10 + S11 + C16 comparison](1214-short-paths.md) · [Streaming latency](1214-streaming.md) · [Earlier concurrency tests](1214-concurrency.md)

This is an experimental V2 profile for a **specific 1214 derivative**, not a conversion of a dense checkpoint or a general EXL3 loader. Only the **backbone routed experts** use mixed-rate EXL3 MUL1. Keep the other backbone weights, shared path and the separate DSpark5 sidecar in their checkpoint formats. The measured run used FP16 KV, native sparse attention with `index_topk=512`, and dynamic sampled verification. The sampling parameter `top_k=64` is unrelated to the attention budget.

The fork started at `9dd65715389f0fa4dcf8be2f3f204a9fb962ca32`. This tree integrates [1CatRT `dda0dd0e`](https://github.com/1CatAI/1CatRT/commit/dda0dd0ef416697d28b19a355f2cc60cf89420aa) with the 1214 runner from [Atlas `58cd5a8`](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/commit/58cd5a867e7adc27babb8ff54804961649da941f). See the [ABI 20401 experiment matrix](1214-abi20401.md) for additional, separately gated paths. Do not copy this runner over a different DCP implementation. The **whole-model** comparisons below are within this development line, not against upstream, other quantizations or other engines. The earlier operator-only comparison is labelled separately. The tested input averages 2.90 bits per routed weight (codes only), not per model weight. Neither the checkpoint nor any prebuilt artifacts are included.

## From checkpoint to a serving model

The starting point was a V2 checkout with a DeepSeek runner but **no routed EXL3 path** for this model. Adding a GEMM was insufficient: the source format, TP axes, memory plan, attention history, prefix state and speculative execution must agree. The stages below describe what this implementation adds, not work expected from a checkpoint author.

1. **Read the right model.** A target config may contain `dspark_n_routed_experts`; that field alone must not select a standalone drafter. An `expert_dtype` hint is not proof of the routed layout. Check actual headers and companion tensors. Validate the 40-layer, H=5120, I=2304, 384-expert, top-6 target separately from the draft weights. For the tested derivative this means 15,360 routed experts and 46,080 W1/W3/W2 matrices. These are not 46,080 newly quantized dense weights.
2. **Pack without expanding the bank.** The `.1cw` contract `exl3_mul1_v1` carries paired trellis tiles, FP16 scales and per-expert metadata. A digit plan's `5` means 5 bits; a doubled-width metadata value of `5` means 2.5. Reject inconsistent projection widths or a wrong MUL1 marker; keep byte sizes wide enough for banks over 4 GiB. H128 transforms cannot split at 2304/4 = 576 channels. Rotate 640/640/512/512 widths across ranks by layer, keeping the W2 input axis aligned with W1/W3 outputs. Whole-expert placement is a separate pack option, not the measured run.
3. **Run packed experts on Volta.** Group routes on the GPU, apply H128 and decode trellis strips directly for HMMA.884, with FP16 operands and FP32 accumulation. Sum split-K partials before the nonlinearity, reuse scratch between gate/up and down, then reduce in route order. The shared branch is not an EXL3 expert. Check post-load arena sizes including resident replicas, not just bytes on disk.
4. **Adapt the 1214 state.** `crates/onecat-models/examples/engram1214.rs` builds a checked view of separate table shards 47/48 and a DSEH hash. The reader for layers 1 and 14 handles split codes/scales, coalesces short-step reads and shares work among ranks. Do not substitute a legacy interleaved table. File identity checks matter when relocating the view. This is a model adapter, not a rewrite of model weights or the tokenizer.
5. **Separate the 128-token local window from history.** Use stable per-slot rings with extra space for the in-flight step, and stripe latent/index history across TP4. For this FP16 profile the history costs 7,680 bytes per 16-token page per PP0 rank and 5,120 per PP1 rank, excluding rings, snapshots and scratch. Publish prefix checkpoints only after the corresponding state is complete. Restore pages, window and Engram state together, replay the required tail and commit only accepted speculative rows. Keep padding out of the history. Prefill lookahead is bounded by page reservations and ordered acknowledgements.
6. **Make both stages agree.** Validate stage geometry, distinct devices, placement, arena and graph capabilities. Keep draft weights on the last stage. Pair the eligible B1 verify graphs before choosing K5 vs K6. For grouped stochastic proposals, transport the proposal distribution, bind it to its sequence and anchor, and use rejection correction over the full positive residual, not just proposed IDs. This does not lower the target's sampling top-k or change the attention budget.
7. **Optimize and observe the working path.** At eligible verify tiers, score only candidates for the 4 compact consumers. Compact prefill instead gathers from dense scores to reduce selection work. Select in parallel on eligible FP32 source rows, score local TP4 stripes directly and retain the ordered merge. Avoid redundant B1 host allocations while still sending the actual staged block table. Separate delivered tokens from proposed tokens and rolling wall time from a last-step gauge. Optional graph events measure nested costs, not additive stage times.

## What to review

| Area | Contract and entry points |
| --- | --- |
| Pack and admission | `crates/onecat-weights/src/pack_dsv41_exl3/` streams ordered expert banks and handles uneven TP shards. `onecat-plan/src/exl3*.rs` and `onecat-engine/src/packed_{plan,dspark}.rs` check rank geometry, layout and arena sizes, including a separate TP4 draft arena on the final stage. The measured run reused prepared packs, not a fresh conversion. |
| Expert execution | `csrc/sm70/kernels/moe/{moe_exl3.cu,exl3_*.cuh}` and Rust sys/ops bindings decode MUL1 strips into Volta MMA operands. Review H128 transforms, scratch, route grouping, FP32 accumulation and ordered reduction separately from the shared expert path. See [NOTICE](../NOTICE) for philbert440 and ExLlamaV3 attribution. |
| Long context | `onecat-models/src/deepseek_v41/{engram*,kv,mla,verify}.rs`, `onecat-plan/src/exl3_kv.rs` and the scheduler maintain a local window, paged latent/index history, Engram state and prefix checkpoints. Verify page staging, partial acceptance and rollback together. A repeated prompt alone does not guarantee the same prefill splits. |
| Selection | For sampled B1 verify tiles (K5/K6), graph limits of 65,536, 67,584 and 98,304–262,144 in steps of 32,768 can use FP32 split-row radix selection on C2 source layers 2/8/14 and C1 layer 20. From 98,304, 4 consumers can evaluate the L20 candidate list. From 131,072, eligible TP4 sources score on history owners, exchange and remap the stripes. With `mla-medium-owner`, [startup preflight](../crates/onecat-models/src/deepseek_v41/medium_owner.rs) can also admit graph horizons 32,768, 65,536, 67,584 and 98,304 for K5/K6. Source and consumer eligibility are separate. Shorter or ineligible tiles retain their reference paths. Do not switch collective paths after a per-rank launch error. |
| Scheduling and delivery | `onecat-engine/src/pp_worker/` handles prefill handoff, sparse proposals, verification and correction, paired graph limits, active slot resets and frame encoding. K5/K6 include the anchor: 4 or 5 proposals, not guaranteed output. The model still has an ordinary decode path. Server rolling wall rates, the last completed step and per-response decode are distinct. |

### Markov synchronization limitation

The ungrouped default build uses the split scan and reduction from upstream [#1893](https://github.com/1CatAI/1CatRT/pull/1893). The **grouped profile below** still uses the [persistent Markov grid](../csrc/sm70/kernels/spec_decode/v41_markov_persistent.cuh) and its non-cooperative rendezvous. The upstream PP4 hang under concurrent NCCL work was not reproduced on this PP2 host. The split path is not a drop-in replacement: it must carry group winners and their proposal masses through both phases. Progress under contention is not established.

### Opt-in experiments (not part of the measured profile)

Start from the profile below. Use a clean build directory per variant, change **one** option at a time, keep PP2 × TP4, the same `.1cw` packs, native FP16 LM head and DSpark5. The following options are off by default. They do not change the pack or select another ABI within this tree. Keep the exact CLI/library pair together across both stages.

| Build delta | Selection and control | What to check before measuring |
|---|---|---|
| CMake `-DONECAT_PROPOSAL_STEP=ON` | Proposal builds only. One stream-ordered grid per transition; the last CTA exchanges winners, other CTAs retire. No per-step host synchronization. Keep the 80-way partition, tile order, per-workspace counter, conditional Q16/Q32 packets and shadow record. | `test_markov_tile4` checks the captured node chain, IDs, score bits and counter wrap. Run `test_markov_groups` on **each** TP4 mesh. The peer polls still require progress on every rank. Check contention and round time, not just the number of launches. |
| CMake `-DONECAT_EXL3_PANEL32=ON` | Standard TP4 EXL3 prefill only, H5120, I512/640, top-6, policy 0, actual unsplit chunk >256. One unpack feeds up to four eight-row groups. Short tails skip inactive groups within the same MT32 kernel, so they still pay its register cost. Policy 11 is the MT16 control at these sizes. | `test_exl3`: tile counts, eager/replay, mixed rates and exact FP32 parity. Check distribution of per-expert hits, active tiles and cold/follow-up TTFT. A tile count reduction alone does not imply a speedup. |
| CMake `-DONECAT_EXL3_ZIP4_W13=ON` or `-DONECAT_EXL3_ZIP4_W2=ON` | Requires both CMake `ONECAT_EXL3_FLOW_ZIP` and Cargo `onecat-models/exl3-flow-zip` in the runner. Only K2/K3/K4 in the two-wave M5/M6 projections. Four compressed packets, on-demand activations; I640 W2 has a two-packet tail. K2.5/K5 keep the scalar reader. | `test_exl3_flow` on both widths, including graph replay, routing, weights, partials and final sums. Isolate W13 from W2 before combining. |
| Append `,onecat-models/engram-assoc4` to `feat` | Four-way LRU instead of direct mapping for both Engram readers. Same 2²⁰ rows and 8 MiB directory per table, 544 MiB in total. Reader scheduling, file validation, rollback and row encoding are unchanged. | Run the model crate's Engram tests with and without this feature. Compare misses, I/O wait and round latency on the same routes, with matched cache state. |

Design references: [OneCatRT Wave 11](https://github.com/1CatAI/1CatRT/commit/699c5369c3763f735007aa766f5c46324238c1e3) for per-transition last-CTA reduction and four-packet prefetch, [PLI](https://github.com/ProprietaryLegal/Volta-8X-AmPLIfy-DeepSeek-V4.1-Flash-1214-EXL3-8xV100-SXM2-PP2xTP4/commit/a3dde207cc51a46373e24e435db6cd37034fdce3) for wider panel reuse, [Voltaseek](https://github.com/luis-7654/voltaseek/commit/f008ae15c3fe009a316aace6ede48de8fe212dd6) for collision-tolerant Engram caching. The implementations here extend the local operators; donor measurements are not measurements of these variants.

## Rebuild the measured profile

For the original **ABI 20317** measurements, check out [the complete Atlas revision](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/tree/58cd5a867e7adc27babb8ff54804961649da941f) and follow its instructions instead. The commands here build the **ABI 20401 port control**. They do not reproduce the historical binary or certify numerical parity. The control combines two-wave expert execution and exact candidate selection with conditional Q32 verification and restored-prefix prefill on G3 with [S10, S11 and C16](1214-short-paths.md) and [Vision](1214-vision.md). For the earlier G3 + S10/S11/C16 build, use [its source and recipe together](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/blob/11f8a99ba13d0d1260e432f4143599cd71b3dcd0/docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile). ABI 20313 and the older tables describe earlier builds. The [M5 → G3 comparison](1214-streaming.md) predates these additions. Use Linux, Bash, CUDA 12.8.93 with SM70, CMake ≥3.20, a compatible C++20 compiler, Ninja and Rust 1.95.0. Serving requires `libnccl.so.2`; optional audits also use rustfmt, Clippy, ShellCheck, `readelf` and `cuobjdump`. Keep the CLI and library from the same build on both stages, even if another build reports the same ABI. Never use either upstream ABI 20400 or Atlas ABI 20317 libraries with this binary. This is a colocated 1214 profile. The unmodified upstream checkout is needed for stock V4.1 INT8+DCP and disaggregated PD. A stock config-only estimate is not admission of such a pack.

**Private client only:** the final `feat+=` line enables a CPU cache for a single trusted client connecting directly over HTTP/1.1. Omit that entire line for a shared server or a proxy. `warm-token-private` asserts isolation; it does not enforce it. Direct mode can qualify without an API key, and the server cannot detect all connection pooling.

From the repository root, set `OUT` to a new absolute path **outside the checkout**. Populate the Cargo cache once if needed. The subsequent build runs offline. Use the feature and CMake flags below, not a default release.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export OUT=/path/to/onecat-build
mkdir -p -- "$OUT"
cargo fetch --manifest-path crates/Cargo.toml --locked
```

```bash
set -euo pipefail
: "${CUDA_HOME:?CUDA 12.8}" "${OUT:?empty build directory}"
[[ $OUT = /* && $CUDA_HOME = /* && -x $CUDA_HOME/bin/nvcc ]]
export PATH="$CUDA_HOME/bin:$PATH" RUSTUP_TOOLCHAIN=1.95.0
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_TARGET_DIR="$OUT/target" ONECAT_SM70_LIB_DIR="$OUT/build"
export LD_LIBRARY_PATH="$OUT/build:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
feat=onecat-models/mla-compact-prefill,onecat-models/engram-fast-prep,onecat-models/mla-parallel-verify
feat+=,onecat-engine/pp-prefill-handoff,onecat-engine/pp-sparse-q,onecat-engine/pp-long-paired
feat+=,onecat-engine/pp-compact-verify,onecat-engine/pp-owner-verify
feat+=,onecat-engine/pp-stable-overlap,onecat-engine/pp-isolated-rows,onecat-engine/pp-c4-target
feat+=,onecat-engine/pp-near-verify,onecat-engine/pp-mixed-pair,onecat-engine/pp-agent-cache
feat+=,onecat-engine/pp-mixed-bridge,onecat-engine/pp-fast-sample,onecat-engine/pp-local-b1
feat+=,onecat-models/target12-fused,onecat-engine/pp-target12-owner,onecat-models/engram-b1-prep
feat+=,onecat-models/target12-reuse,onecat-models/chain13
feat+=,onecat-engine/pp-wide-q,onecat-models/ll-post-ffn,onecat-models/mla-medium-owner
feat+=,onecat-engine/pp-restore-pipe
# Dedicated direct client only. Omit the next line for shared or proxied service.
feat+=,onecat-serve/warm-token-direct,onecat-serve/warm-token-private,onecat-serve/warm-token-timing
feat+=,onecat-models/exl3-flow-zip
extra=()
# Insert any optional experiment delta here, before configuring a fresh build.
cmake -S csrc/sm70 -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DONECAT_TARGET_FAST=ON -DONECAT_GRAPH_TIMERS=ON -DONECAT_PROPOSAL_SHADOW=ON \
  -DONECAT_PROPOSAL_TILE4=ON -DONECAT_RADIX_FAST=ON -DONECAT_PROPOSAL_GROUPS=ON \
  -DONECAT_TEST_MLA_COMPACT_TP4=ON \
  -DONECAT_TARGET12_FP8=ON -DONECAT_TARGET12_EXL3=ON \
  -DONECAT_TARGET12_VERIFY2=ON -DONECAT_TARGET12_VERIFY3=ON \
  -DONECAT_VERIFY_TC=OFF -DONECAT_VERIFY_TOPK=ON \
  -DONECAT_MHC_WAVE26=ON -DONECAT_MLA_HIT2=ON \
  -DONECAT_EXL3_FLOW_ZIP=ON -DONECAT_ORDINAL_VERIFY=ON -DONECAT_ORBIT_SELECT=ON \
  -DONECAT_ATLAS_FP16=ON -DONECAT_ATLAS_ENGRAM=ON -DONECAT_ATLAS_MOE=ON "${extra[@]}"
cmake --build "$OUT/build" -j 3 --target 1cat_sm70
common=(--manifest-path crates/Cargo.toml --workspace --locked --offline)
cargo build "${common[@]}" --release --features "$feat"
cargo build --manifest-path crates/Cargo.toml --locked --offline --release \
  -p onecat-models --example engram1214
cli=$OUT/target/release/onecat
ls -l "$cli" "$OUT/build/lib1cat_sm70.so" "$OUT/target/release/examples/engram1214"
```

`pp-c4-target` enables the [concurrent profile](1214-concurrency.md), including isolated rows. `pp-near-verify`, `pp-mixed-pair` and `pp-agent-cache` add an 8,192-token verify tier, bounded turns and extra MLA snapshots subject to the full KV capacity requirement. `pp-mixed-bridge`, `pp-fast-sample` and `pp-local-b1` enable an independent verification between prompt chunks, early sampling setup and an optional 5,120-token physical graph on PP0. `target12-fused`, `pp-target12-owner`, `engram-b1-prep`, `target12-reuse`, `chain13` and the four `ONECAT_TARGET12_*` options enable the [short target paths](1214-short-paths.md#activation).

- **Routed experts:** `exl3-flow-zip` and `ONECAT_EXL3_FLOW_ZIP` enable the [two-wave route](../csrc/sm70/kernels/moe/moe_exl3.cu) on eligible text-only B1 verify graphs (5 or 6 rows). Look for `EXL3 route preflight` with all four votes per stage and `EXL3 route recordings` with 10 narrow and 10 wide layers per rank for each width. Ordinary one-row decode, eager forwards and the draft model keep their original routes. [Buffer and event rules](../csrc/core/include/onecat/ops_moe.h#L334) apply to direct callers; only an unsupported route may be retried with separate operations.
- **Long verify:** `ONECAT_ORDINAL_VERIFY` addresses compact candidate scores by ordinal. `ONECAT_ORBIT_SELECT` uses [exact threshold selection](../csrc/sm70/kernels/attention/mla_indexer_orbit.cuh) with deterministic tie handling. These options affect eligible late consumers of the layer-20 candidate list, not the sampler or KV format.
- **DSpark5:** `pp-wide-q` conditions each subsequent proposal on the sampled token. Q32 uses 8 ID stripes per TP rank, not global top-32. It changes neither sampling `top_k=64` nor attention `index_topk=512`. Keep `ONECAT_PROPOSAL_GROUPS=ON` and use matching Rust and native builds on both stages. Old proposal layouts are incompatible. Paired verification keeps the two FP16 output projections separate to preserve single-request accumulation order.
- **Prefill:** `pp-restore-pipe` allows one eligible successor chunk after a restored prefix. It does not enable live decode-tail reuse. Leave `pp-tail-shadow` and `pp-tail-reuse` off.
- **Tokenization:** the [direct cache](../crates/onecat-serve/src/warm_token_cache.rs) is independent of KV reuse. Look for `qualified=true direct=true shadow=false` in `DS41 text boundary qualification`. One router slot holds rendered text and IDs (up to 2,000,000 bytes and 262,144 IDs; 120-second expiry). A hit requires the same accepted TCP connection and an exact qualified text prefix. Reconnecting misses. HTTP/2 and detected proxy headers bypass reuse.

These are build options, **not** additional `serve` flags. Native graph timers and proposal shadow support are compiled in; Rust `pp-graph-profile`, `pp-q-profile`, `pp-c1-timing` and `warm-token-shadow` are off. Neither the default build nor `--all-features` matches this profile. Reuse existing compatible packs.

**For deployment, continue to [prepare the inputs](1214-inputs.md#external-inputs).** A regular workspace build does not create the offline example automatically.

### Optional developer checks

These commands are not startup steps or a report of fresh test results. Continue in the build shell so `common`, `feat`, `cli` and the library paths remain set. Keep the device mask local to the CPU checks.

```bash
cmake --build "$OUT/build" -j 3
cmake --build "$OUT/build" -j 3 --target test_mla_tp4 test_markov_groups bench_target12_fp8 test_mla_reuse
(
  export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
  "$OUT/build/test_abi_layout"
  shellcheck -s bash --severity=error prepare.sh tools/v2/*.sh
  cargo fmt --manifest-path crates/Cargo.toml --all -- --check
  bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . "$OUT/build"
  cargo clippy "${common[@]}" --all-targets -- -D warnings
  cargo clippy "${common[@]}" --all-targets --features "$feat" -- -D warnings
  cargo test "${common[@]}"
  cargo test "${common[@]}" --features "$feat"
  bash tools/v2/check_v2_hygiene.sh --check-elf "$OUT/target/release"
  "$cli" audit-ptx "$OUT/build/lib1cat_sm70.so" --strict
)
```

On a **reserved, idle** 8× V100 system only, confirm mapping, topology and library resolution before device tests. Adapt both masks to actual NVLink groups. Inspect `doctor --json` for `healthy=true`, 8 GPUs and ABI 20401. The CTest invocation below is for the second group, not 2 runs of the suite.

```bash
unset NVIDIA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$cli" doctor --json
( cd "$OUT/build"
  export CUDA_VISIBLE_DEVICES=0
  ./bench_target12_fp8 --check
  ./test_mla_reuse
  ./test_local_topk_ties
  ./test_mhc_wave26
  ./test_radix_b1 --parallel
  ./test_mxfp4_order
  ./test_sparse_q; ./test_exl3; ./test_graph_timers; ./test_radix_b1; ./test_markov_tile4; ./test_mla_layout
  for mask in 0,1,2,3 4,5,6,7; do
    export CUDA_VISIBLE_DEVICES=$mask
    ./test_markov_groups
    ./test_exl3_flow
    for test in target12_tp4_parity ll_post_ffn_tp4_parity; do
      cargo test --manifest-path "$OLDPWD/crates/Cargo.toml" --locked --offline -p onecat-models \
        --features target12-fused,chain13,engram-b1-prep,mla-compact-prefill,mla-parallel-verify,ll-post-ffn,mla-medium-owner,exl3-flow-zip \
        --lib "$test" -- --ignored --nocapture --test-threads=1
    done
    for mode in --tp4-index --tp4 --tp4-verify --tp4-owner --tp4-medium; do ./test_mla_tp4 "$mode"; done
  done
  ./test_mla_tp4 --tp4-compact
  ctest --test-dir . -j1 --timeout 150 --output-on-failure
)
```

### Profile requirements

See the [launch profile and NUMA settings](1214-inputs.md#reference-launch). The 2 stage packs of 20 layers each must match the 1214 tokenizer/config, Engram data and `DSparkDeepseekV41ForCausalLM` sidecar. Use `ONECAT_ENGRAM_DIR` for a validated read-only view. Do not reuse unrelated packs or silently substitute another KV codec. On a dedicated host check `onecat plan --json` on **each** stage before serving. Common options for each process, using stage-local device indices after setting its 4-device mask:

```text
--model MODEL --devices 0,1,2,3 --tp 4 --pp 2 --pp-stage STAGE --pack-dir PACK_ROOT/ppSTAGE
--kv-codec fp16 --mtp-steps 5 --max-context 262144 --max-concurrency 4
--gpu-memory-util 0.943 --prefill-chunk 1024
```

**Plan:** use disjoint masks. Verify TP4 peer access, EP off, the 20+20 split, `.accel.moe.policy == "exl3_mul1_v1"`, the PP1-only draft arena and capacity. Check the physical NVLink topology separately.

**Serve:** add the same private `--pp-master` on both stages. Confirm graphs, prefix caching and dynamic DSpark5. Look for `owner=true` in `PP owner verify scoring` on both stages and `compact=true` in `PP FP32 verify scoring` on PP1. These are [startup checks](../crates/onecat-engine/src/pp_worker/stage_worker_init.rs), not plan fields. For [four-client pairing](1214-concurrency.md#what-changed), also check `C4 isolated target graphs ready` on all eight ranks. The event `C4 joint target independent B1 replies` confirms actual use, not just graph capture. Roll back both stages and their exact native libraries together; do not mix wire protocols, ABIs or pack layouts.

## Historical evidence by implementation

These are separate experiments. See [concurrency](1214-concurrency.md) and [earlier single-client benchmarks](1214-results.md) for the workload tables.

- **Working agent loop.** A separate 10-turn DeepSeek Harness run on the earlier integrated 08 build generated 90,873 output tokens including reasoning over 712.924 seconds of decode. Harness reported **127.47 tok/s**, the server 127.40, and the rate including TTFT and elapsed gaps was 125.30. The workload was scripted calendar programming in a headless session, without real tools. 2 turns reached the 16,384 output limit. Maximum input was 16,115, **not** 90,873. This is not a measurement of revision 10 at 262K.
- **Early routed-operator check.** On actual 1214 layer-zero banks, an early implementation took **396.97 µs vs 624.64 µs** for an adapted Philbert rev31 control at M=6 (1.57×). 4 TP shards (2 widths: 512 and 640) ran sequentially on 1 V100. Synthetic routes, CUDA graph replay, maximum of the 4 rank medians. This excludes the router, shared expert, transport and other layers. Neither a whole-model comparison nor the final binary. Source: [layer-zero counters](1214-data/exl3-l00.csv), holdout/TP4, seed 81.
- **Serving at long context.** A different, 3-seed reasoning workload at 261,056 input and 1,024 output tokens averaged **116.36 tok/s** on 10. A separate cold retrieval check at that length found the target marker. Retrieval and capped reasoning are not agent workloads.

### Late internal tuning: matched decode sweep

`07d` is an earlier **working EXL3 + DSpark5** configuration with owner scoring, not stock `main`. `10` includes subsequent parallel selection, compact consumer admission at 98,304, direct owner addressing, B1 host changes and optional graph profiling (enabled here). Git tree IDs: `8a0dd4a7bcaeee24f70ccb9e2923de9da256e32d` and `c20a6c88e47ae4d8dbf2df388bf60bc76a93878e`. These are historical tree identities, not release commits.

| Input tokens | Server tok/s 07d → 10 | SSE tok/s 07d → 10 | Server ms/round 07d → 10 | 10 post-first tokens/round |
| ---: | ---: | ---: | ---: | ---: |
| 332 | 121.27 → 121.93 | 121.26 → 121.92 | 22.532 → 22.409 | 2.733 |
| 64,000 | 117.99 → 119.91 | 117.97 → 119.90 | 25.084 → 24.680 | 2.960 |
| 97,000 | 107.59 → 113.06 | 107.58 → 113.05 | 25.862 → 24.609 | 2.784 |
| 130,000 | 110.42 → 115.40 | 110.40 → 115.38 | 25.716 → 24.606 | 2.840 |
| 193,509 | 104.72 → 111.39 | 104.70 → 111.38 | 26.538 → 24.949 | 2.779 |
| 261,056 | 104.17 → 113.33 | 104.16 → 113.25 | 27.683 → 25.445 | 2.883 |

6 warmed seeds per length, 1 physical run per build. 1 excluded prime (230719), then 230715–230718, 230720 and 230721 per length. Same subset-counting task with a synthetic history and an inert tool declaration, thinking on, temperature 1, top-p 1, top-k 64. Responses were capped at 256 tokens and are **not** a correctness benchmark. Matching means the same input, cached/fresh split, result ID hash, rounds, K distribution and speculation counters **across builds at a given seed and length**, not across lengths.

The first token belongs to TTFT. For each response, divide the remaining 255 tokens by the server TPOT sum in seconds; SSE uses first-to-last ID arrival time. Average per-response rates, not durations from separate runs. The [paired timings](1214-data/decode.csv) omit output hashes. The [4-build sweep](1214-data/sweep.csv) retains per-request match flags. From the repository root, recompute the input length, both server rates, candidate ms/round and seed wins:

```bash
CSV=docs/1214-data/decode.csv
LC_ALL=C awk -F, 'NR>1 {
  n[$1]++; base[$1]+=$4/$8; test[$1]+=$4/$9; wall[$1]+=1000*$9/$7; wins[$1]+=($9<$8)
} END { for (k in n) printf "%d %.3f %.3f %.3f %d/%d\n",k,base[k]/n[k],test[k]/n[k],wall[k]/n[k],wins[k],n[k] }' \
  "$CSV" | sort -n
```

At 261,056 the 6-seed mean is **8.79%** above 07d in server decode, with 128 fresh prompt tokens per warmed request. This is not cold prefill performance. Most of the improvement preceded 10: **09 → 10** was +0.07% at 193,509 and +0.44% at 261,056, below the required +0.5% on both lengths and both clocks. No profiling overhead was subtracted. In a separate diagnostic of 08 after other workloads, a 64,000-token prime produced different IDs; do not assume identical cache history or universal reproducibility from a seed.

4 longer requests crossed 65,536. For complete 16-round K5 windows with the same output offer within the same request, 5 of 9 groups slowed down; the median change was +0.036 ms/round. This excludes the transition interval itself. At 261,056 the cost of scoring more keys can still grow despite a fixed top-512 result. Yield also depends on the generated sequence. There is no guaranteed throughput floor.

These are dynamic-policy measurements only. Fixed-width Track A, broad task quality, production concurrency, other checkpoints and a port to newer upstream DCP are not established here.

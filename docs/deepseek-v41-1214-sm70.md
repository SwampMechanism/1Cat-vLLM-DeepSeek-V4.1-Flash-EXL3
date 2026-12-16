# DeepSeek V4.1 Flash on eight V100s: routed EXL3, PP2 × TP4

This is an experimental V2 profile for a **specific 1214 derivative**, not a conversion of a dense checkpoint or a general EXL3 loader. Only the **backbone routed experts** use mixed-rate EXL3 MUL1. Keep the other backbone weights, shared path and the separate DSpark5 sidecar in their checkpoint formats. The measured run used FP16 KV, native sparse attention with `index_topk=512`, and dynamic sampled verification. The sampling parameter `top_k=64` is unrelated to the attention budget.

The tested code was developed from `9dd65715389f0fa4dcf8be2f3f204a9fb962ca32`. Do not copy it over a newer DCP implementation. The **whole-model** comparisons below are within this development line, not against upstream, other quantizations or other engines. The earlier operator-only comparison is labelled separately. The tested input averages 2.90 bits per routed weight (codes only), not per model weight. Neither the checkpoint nor any prebuilt artifacts are included.

## From checkpoint to a serving model

The starting point was a V2 checkout with a DeepSeek runner but **no routed EXL3 path** for this model. Adding a GEMM was insufficient: the source format, TP axes, memory plan, attention history, prefix state and speculative execution must agree. The stages below describe what this implementation adds, not work expected from a checkpoint author.

1. **Read the right model.** A target config may contain `dspark_n_routed_experts`; that field alone must not select a standalone drafter. An `expert_dtype` hint is not proof of the routed layout. Check actual headers and companion tensors. Validate the 40-layer, H=5120, I=2304, 384-expert, top-6 target separately from the draft weights. For the tested derivative this means 15,360 routed experts and 46,080 W1/W3/W2 matrices. These are not 46,080 newly quantized dense weights.
2. **Pack without expanding the bank.** The `.1cw` contract `exl3_mul1_v1` carries paired trellis tiles, FP16 scales and per-expert metadata. A digit plan's `5` means five bits; a doubled-width metadata value of `5` means 2.5. Reject inconsistent projection widths or a wrong MUL1 marker; keep byte sizes wide enough for banks over 4 GiB. H128 transforms cannot split at 2304/4 = 576 channels. Rotate 640/640/512/512 widths across ranks by layer, keeping the W2 input axis aligned with W1/W3 outputs. Whole-expert placement is a separate pack option, not the measured run.
3. **Run packed experts on Volta.** Group routes on the GPU, apply H128 and decode trellis strips directly for HMMA.884, with FP16 operands and FP32 accumulation. Sum split-K partials before the nonlinearity, reuse scratch between gate/up and down, then reduce in route order. The shared branch is not an EXL3 expert. Check post-load arena sizes including resident replicas, not just bytes on disk.
4. **Adapt the 1214 state.** `crates/onecat-models/examples/engram1214.rs` builds a checked view of separate table shards 47/48 and a DSEH hash. The reader for layers 1 and 14 handles split codes/scales, coalesces short-step reads and shares work among ranks. Do not substitute a legacy interleaved table. File identity checks matter when relocating the view. This is a model adapter, not a rewrite of model weights or the tokenizer.
5. **Separate the 128-token local window from history.** Use stable per-slot rings with extra space for the in-flight step, and stripe latent/index history across TP4. For this FP16 profile the history costs 7,680 bytes per 16-token page per PP0 rank and 5,120 per PP1 rank, excluding rings, snapshots and scratch. Publish prefix checkpoints only after the corresponding state is complete. Restore pages, window and Engram state together, replay the required tail and commit only accepted speculative rows. Keep padding out of the history. Prefill lookahead is bounded by page reservations and ordered acknowledgements.
6. **Make both stages agree.** Validate stage geometry, distinct devices, placement, arena and graph capabilities. Keep draft weights on the last stage. Pair the eligible B1 verify graphs before choosing K5 vs K6. For grouped stochastic proposals, transport the proposal distribution, bind it to its sequence and anchor, and use rejection correction over the full positive residual, not just proposed IDs. This does not lower the target's sampling top-k or change the attention budget.
7. **Optimize and observe the working path.** Avoid recomputing full rows for the four compact consumers. Select in parallel on eligible FP32 source rows, score local TP4 stripes directly and retain the ordered merge. Avoid redundant B1 host allocations while still sending the actual staged block table. Separate delivered tokens from proposed tokens and rolling wall time from a last-step gauge. Optional graph events measure nested costs, not additive stage times.

## What to review

| Area | Contract and entry points |
| --- | --- |
| Pack and admission | `crates/onecat-weights/src/pack_dsv41_exl3/` streams ordered expert banks and handles uneven TP shards. `onecat-plan/src/exl3*.rs` and `onecat-engine/src/packed_{plan,dspark}.rs` check rank geometry, layout and arena sizes, including a separate TP4 draft arena on the final stage. The measured run reused prepared packs, not a fresh conversion. |
| Expert execution | `csrc/sm70/kernels/moe/{moe_exl3.cu,exl3_*.cuh}` and Rust sys/ops bindings decode MUL1 strips into Volta MMA operands. Review H128 transforms, scratch, route grouping, FP32 accumulation and ordered reduction separately from the shared expert path. See [NOTICE](../NOTICE) for philbert440 and ExLlamaV3 attribution. |
| Long context | `onecat-models/src/deepseek_v41/{engram*,kv,mla,verify}.rs`, `onecat-plan/src/exl3_kv.rs` and the scheduler maintain a local window, paged latent/index history, Engram state and prefix checkpoints. Verify page staging, partial acceptance and rollback together. A repeated prompt alone does not guarantee the same prefill splits. |
| Selection | For sampled B1 verify tiles (K5/K6), graph limits from 65536 through 262144 can use FP32 split-row radix selection on C2 source layers 2/8/14 and C1 layer 20. At 98304 and above, four consumers can evaluate the L20 candidate list. From 131072, eligible TP4 sources score on history owners, exchange and remap the stripes. Source and consumer eligibility are separate. Shorter or ineligible tiles retain their reference paths. Do not switch collective paths after a per-rank launch error. |
| Scheduling and delivery | `onecat-engine/src/pp_worker/` handles prefill handoff, sparse proposals, verification and correction, paired graph limits, active slot resets and frame encoding. K5/K6 include the anchor: four or five proposals, not guaranteed output. The model still has an ordinary decode path. Server rolling wall rates, the last completed step and per-response decode are distinct. |

### Markov synchronization limitation

This reference retains the original non-cooperative, persistent Markov grid rendezvous in `csrc/sm70/kernels/spec_decode/v41_markov_5step.cu`. Upstream [#1893](https://github.com/1CatAI/1Cat-vLLM/pull/1893) reports a PP4 failure under concurrent NCCL work and separates scan and reduction using kernel boundaries. That report is not a reproduction on this PP2 deployment. Do not drop the upstream file into this fork: its grouped winners and proposal data are consumed by the verifier. Port both phases with that contract intact, check progress under contention, then requalify proposals, acceptance, rollback and timing. The results here predate that work.

## Rebuild the measured profile

The checkout includes the [Vision derivative](1214-vision.md); the historical text timing trees below do not. Use an isolated Linux checkout, CUDA 12.8.93 with SM70, CMake 3.20 or later, a compatible C++20 compiler, Ninja, Rust 1.95.0 with rustfmt and Clippy, and ShellCheck. The PP deployment also requires `libnccl.so.2`. Run the commands from the repository root using Bash. Set `CUDA_HOME` to your toolkit directory and `OUT` to an empty absolute directory outside the source tree. The build below is offline. On a fresh machine, populate the dependency cache first with `cargo +1.95.0 fetch --manifest-path crates/Cargo.toml --locked`. These are the material flags and checks; a default release is **not** the measured build. Keep workers, CLI and shared library from the same build even when both versions report ABI 20313.

```bash
set -euo pipefail
: "${CUDA_HOME:?CUDA 12.8}" "${OUT:?empty build directory}"
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export PATH="$CUDA_HOME/bin:$PATH" RUSTUP_TOOLCHAIN=1.95.0
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_TARGET_DIR="$OUT/target" ONECAT_SM70_LIB_DIR="$OUT/build"
export LD_LIBRARY_PATH="$OUT/build:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
feat=onecat-models/mla-compact-prefill,onecat-models/engram-fast-prep,onecat-models/mla-parallel-verify
feat+=,onecat-engine/pp-prefill-handoff,onecat-engine/pp-sparse-q,onecat-engine/pp-long-paired
feat+=,onecat-engine/pp-compact-verify,onecat-engine/pp-owner-verify,onecat-engine/pp-graph-profile
cmake -S csrc/sm70 -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DONECAT_TARGET_FAST=ON -DONECAT_GRAPH_TIMERS=ON -DONECAT_PROPOSAL_SHADOW=ON \
  -DONECAT_PROPOSAL_TILE4=ON -DONECAT_RADIX_FAST=ON -DONECAT_PROPOSAL_GROUPS=ON \
  -DONECAT_TEST_MLA_COMPACT_TP4=ON
cmake --build "$OUT/build" -j 3
cmake --build "$OUT/build" -j 3 --target test_mla_tp4 test_markov_groups
"$OUT/build/test_abi_layout"
shellcheck -s bash --severity=error tools/v2/*.sh
cargo fmt --manifest-path crates/Cargo.toml --all -- --check
bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . "$OUT/build"
common=(--manifest-path crates/Cargo.toml --workspace --locked --offline)
cargo clippy "${common[@]}" --all-targets -- -D warnings
cargo clippy "${common[@]}" --all-targets --features "$feat" -- -D warnings
cargo test "${common[@]}"
cargo test "${common[@]}" --features "$feat"
cargo build "${common[@]}" --release --features "$feat"
bash tools/v2/check_v2_hygiene.sh --check-elf "$OUT/target/release"
cli=$OUT/target/release/onecat
"$cli" audit-ptx "$OUT/build/lib1cat_sm70.so" --strict
```

On a **reserved, idle** eight-V100 system only, confirm mapping, topology and library resolution before device tests. Adapt the two masks to actual NVLink groups. Inspect the `doctor --json` result for `healthy=true`, eight GPUs and ABI 20313; check the loaded library path, not just the exit code. The CTest invocation below is for the second group, not two runs of the suite.

```bash
unset NVIDIA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_CACHE_DISABLE=1 NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$cli" doctor --json
( cd "$OUT/build"
  export CUDA_VISIBLE_DEVICES=0
  ./test_radix_b1 --parallel
  ./test_sparse_q; ./test_exl3; ./test_graph_timers; ./test_radix_b1; ./test_markov_tile4; ./test_mla_layout
  for mask in 0,1,2,3 4,5,6,7; do
    export CUDA_VISIBLE_DEVICES=$mask
    ./test_markov_groups
    for mode in --tp4-index --tp4 --tp4-verify --tp4-owner; do ./test_mla_tp4 "$mode"; done
  done
  ./test_mla_tp4 --tp4-compact
  ctest --test-dir . -j1 --timeout 150 --output-on-failure
)
```

### Profile requirements

The two 20-layer stage packs must match the 1214 tokenizer/config, Engram data and `DSparkDeepseekV41ForCausalLM` sidecar. Use `ONECAT_ENGRAM_DIR` for a validated read-only view. Do not reuse unrelated packs or silently substitute another KV codec. On a dedicated host check `onecat plan --json` on **each** stage before serving. Common options for each process, using stage-local device indices after setting its four-device mask:

```text
--model MODEL --devices 0,1,2,3 --tp 4 --pp 2 --pp-stage STAGE --pack-dir PACK_ROOT/ppSTAGE
--kv-codec fp16 --mtp-steps 5 --max-context 262144 --max-concurrency 4
--gpu-memory-util 0.943 --prefill-chunk 1024
```

Use stages 0 and 1 with a common private `--pp-master` and disjoint GPU masks. Verify TP4 NVLink, EP off, the 20+20 split, the EXL3 MUL1 layout, the PP1-only draft arena and capacity before admitting traffic. Confirm graphs, prefix caching, dynamic DSpark5, `owner=true` on both stages and `compact=true` on PP1. The measured concurrency was **one**, not four. Roll back both stages and their exact native libraries together; do not mix wire protocols, ABIs or pack layouts.

## Evidence at different scales

- **Working agent loop.** A separate ten-turn DeepSeek Harness run on the earlier integrated 08 build generated 90,873 output tokens including reasoning over 712.924 seconds of decode. Harness reported **127.47 tok/s**, the server 127.40, and the rate including TTFT and elapsed gaps was 125.30. The workload was scripted calendar programming in a headless session, without real tools. Two turns reached the 16,384 output limit. Maximum input was 16,115, **not** 90,873. This is not a measurement of revision 10 at 262K.
- **Early routed-operator check.** On actual 1214 layer-zero banks, an early implementation took **396.97 µs vs 624.64 µs** for an adapted Philbert rev31 control at M=6 (1.57×). Four TP shard shapes ran sequentially on one V100, synthetic routes, CUDA graph replay, maximum of the four rank medians. This excludes the router, shared expert, transport and other layers. Neither a whole-model comparison nor the final binary. Source: [layer-zero counters](1214-data/exl3-l00.csv), holdout/TP4, seed 81.
- **Serving at long context.** A different, three-seed reasoning workload at 261,056 input and 1,024 output tokens averaged **116.36 tok/s** on 10. A separate cold retrieval check at that length found the target marker. Retrieval and capped reasoning are not agent workloads.

### Late internal tuning: matched decode sweep

`07d` is an earlier **working EXL3 + DSpark5** configuration with owner scoring, not stock `main`. `10` includes subsequent parallel selection, compact consumer admission at 98304, direct owner addressing, B1 host changes and optional graph profiling (enabled here). Git tree IDs: `8a0dd4a7bcaeee24f70ccb9e2923de9da256e32d` and `c20a6c88e47ae4d8dbf2df388bf60bc76a93878e`. The submission adds documentation and attribution; these are tree identities, not release commits.

| Input tokens | Server tok/s 07d → 10 | SSE tok/s 07d → 10 | Server ms/round 07d → 10 | 10 post-first tokens/round |
| ---: | ---: | ---: | ---: | ---: |
| 332 | 121.27 → 121.93 | 121.26 → 121.92 | 22.532 → 22.409 | 2.733 |
| 64000 | 117.99 → 119.91 | 117.97 → 119.90 | 25.084 → 24.680 | 2.960 |
| 97000 | 107.59 → 113.06 | 107.58 → 113.05 | 25.862 → 24.609 | 2.784 |
| 130000 | 110.42 → 115.40 | 110.40 → 115.38 | 25.716 → 24.606 | 2.840 |
| 193509 | 104.72 → 111.39 | 104.70 → 111.38 | 26.538 → 24.949 | 2.779 |
| 261056 | 104.17 → 113.33 | 104.16 → 113.25 | 27.683 → 25.445 | 2.883 |

Six warmed seeds per length, one physical run per build. One excluded prime (230719), then 230715–230718, 230720 and 230721 per length. Same subset-counting task with a synthetic history and an inert tool declaration, thinking on, temperature 1, top-p 1, top-k 64. Responses were capped at 256 tokens and are **not** a correctness benchmark. Matching means the same input, cached/fresh split, result ID hash, rounds, K distribution and speculation counters **across builds at a given seed and length**, not across lengths.

The first token belongs to TTFT. For each response, divide the remaining 255 tokens by the server TPOT sum in seconds; SSE uses first-to-last ID arrival time. Average per-response rates, not durations from separate runs. The [paired timings](1214-data/decode.csv) omit output hashes. The [four-build sweep](1214-data/sweep.csv) retains per-request match flags. From the repository root, recompute the input length, both server rates, candidate ms/round and seed wins:

```bash
CSV=docs/1214-data/decode.csv
LC_ALL=C awk -F, 'NR>1 {
  n[$1]++; base[$1]+=$4/$8; test[$1]+=$4/$9; wall[$1]+=1000*$9/$7; wins[$1]+=($9<$8)
} END { for (k in n) printf "%d %.3f %.3f %.3f %d/%d\n",k,base[k]/n[k],test[k]/n[k],wall[k]/n[k],wins[k],n[k] }' \
  "$CSV" | sort -n
```

At 261056 the six-seed mean is **8.79%** above 07d in server decode, with 128 fresh prompt tokens per warmed request. This is not cold prefill performance. Most of the improvement preceded 10: **09 → 10** was +0.07% at 193509 and +0.44% at 261056, below the required +0.5% on both lengths and both clocks. No profiling overhead was subtracted. In a separate diagnostic of 08 after other workloads, a 64000 prime produced different IDs; do not assume identical cache history or universal reproducibility from a seed.

Four longer requests crossed 65536. For complete 16-round K5 windows with the same output offer within the same request, five of nine groups slowed down; the median change was +0.036 ms/round. This excludes the transition interval itself. At 261056 the cost of scoring more keys can still grow despite a fixed top-512 result. Yield also depends on the generated sequence. There is no guaranteed throughput floor.

These are dynamic-policy measurements only. Fixed-width Track A, broad task quality, production concurrency, other checkpoints and a port to newer upstream DCP are not established here.

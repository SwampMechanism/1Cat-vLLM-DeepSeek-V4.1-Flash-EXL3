# Changelog

## DeepSeek V4.1 Flash EXL3 on Volta

**Fork: `v100-exl3` · ABI `20313` · 8× V100-SXM2 32 GiB.** [Launch guide](docs/1214-inputs.md) · [Kernel walkthrough](docs/1214-kernels.md) · [Measurements](docs/1214-results.md) · [Development history](docs/1214-history.md)

The starting point was [OneCat V2 `9dd6571`](https://github.com/1CatAI/1Cat-vLLM/tree/9dd65715389f0fa4dcf8be2f3f204a9fb962ca32), which already supported DeepSeek, MXFP4 routed experts, sparse MLA, pipeline parallelism and DSpark5. We adapted those components to the **1214 mixed-bit checkpoint** and a **single-host PP2 × TP4** deployment. The [engine integration](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/compare/9dd6571...c519a51) added 73 files and modified 116 under `crates/` and `csrc/`, including tests and build definitions. The changes below describe that baseline, not later upstream releases.

### 2026-12-18 · Concurrent decoding on PP2

- **Keep sampled requests independent.** Rotate prefill chunks without changing decode order. Preserve per-request checkpoint boundaries and keep uncommitted peer suffixes out of prefix planning. Track each sequence’s K5/K6 choice, proposal distribution, anchor and projected seed separately across prelaunch, cancellation and slot reuse.
- **Overlap two pipeline stages.** [Bound outstanding forwards](crates/onecat-engine/src/pp_worker/dspark_launch.rs) by physical frames, not client count. Carry unfinished work across rounds and drain stale replies before recycling a slot. Two or three clients can use independent single-row trials; no dummy fourth request is needed.
- **Share the target pass at four clients.** [Pair compatible rows](crates/onecat-engine/src/pp_worker/paired_rows.rs) only after both stages report the required graphs. Keep width-sensitive projections and EXL3 split order consistent with solo verification. [Sample and draft separately](crates/onecat-engine/src/pp_worker/paired_tail.rs) before returning two ordered replies. No change to CUDA, C ABI, model weights or packs. Rebuild **both** stages with the [new Cargo features](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile).
- **Publish [one-to-four-client benchmarks](docs/1214-concurrency.md).** With four clients, shared generation rose from 206.60 to 246.25 output tok/s versus isolated rows. Includes the earlier non-matching implementation, the repeated control, both paired runs, offline counter analysis and synthetic request generation.

### After Vision B

- **Resume [rolling prefill around images](docs/1214-vision.md#rolling-prefill-around-images).** An image elsewhere in a prompt no longer serializes all PP2 text chunks. Check both scheduled chunks before reserving KV, keep vision rows on the ordinary path and use image-aware Radix keys when crossing periodic saves. No pack, kernel, ABI or launch changes.

### Checkpoint and rank layout

- **Distinguish the backbone from its draft model.** A backbone config can contain DSpark fields and a generic `fp4` expert hint. [Model detection](crates/onecat-plan/src/model_config.rs) and the [packer](crates/onecat-weights/src/pack_dsv41_exl3/plan.rs) check the actual projection tensors, bit plan and MUL1 layout. The runtime refuses a layer containing both MXFP4 and EXL3 routed banks.
- **Keep mixed rates within a layer.** The [EXL3 packer](crates/onecat-weights/src/pack_dsv41_exl3/mod.rs) writes paired trellis tiles, FP16 scales and per-expert offsets and widths into `.1cw`. Neighbouring experts can use different rates. The 40 layers × 384 routed experts × 3 projections give **46,080 matrices**. Their codes are rearranged, not recalibrated. The shared expert, attention, vision and DSpark5 weights do not go through EXL3.
- **Keep transforms intact across GPUs.** Each expert has 18 groups of 128 intermediate channels. [TP slicing](crates/onecat-weights/src/exl3.rs) rotates a 5/5/4/4 group split by layer and gives the down projection the same channel boundaries as the gate and up projections. Each rank can apply the nonlinearity locally. Whole-expert placement is a separate option, not the published profile.
- **Bind the draft to the target.** The [DSpark preflight](crates/onecat-weights/src/pack_dsv41_dspark/preflight.rs) validates the native draft tensors separately. The last stage pairs 4 target and 4 draft rank manifests. The [loader](crates/onecat-engine/src/packed_plan.rs) checks the draft again before staging so a replacement after planning is detected.

### Volta expert execution

- **Group routes without a CPU sort.** [GPU preparation](csrc/sm70/kernels/moe/moe_exl3.cu) records both the expert grouping and the original token/route slots. The same captured graph can handle different routing decisions without reading counts back to the host or launching a separate grid for each bit rate.
- **Decode where the weights are consumed.** The [strip reader](csrc/sm70/kernels/moe/exl3_strip.cuh) reconstructs trellis states and feeds MUL1 values to `m8n8k4` tensor-core instructions as FP16 operands with FP32 accumulators. No dense expert bank is written to global memory. [Attribution for H128, MUL1 and the trellis format](NOTICE).
- **Choose work by batch size.** Small verification batches split the projection across thread blocks. Prefill reuses decoded strips across rows and reuses temporary buffers between projections. FP32 partials are merged before SiLU. The final reduction visits the original 6 route slots in order and adds the native shared expert once. [Dispatch and arithmetic](docs/1214-kernels.md#how-the-grid-changes-with-row-count).

### Memory planning, attention and prefix reuse

- **Budget each stage from its rank files.** The [planner](crates/onecat-plan/src/exl3.rs) accounts for resident weight arenas, scratch, window snapshots, staging blocks and the PP1-only draft arena. It checks available memory and the configured utilization limit. The usable context pool is bounded by the smaller stage, not the sum of their capacities.
- **Separate the local window from growing history.** [Slot-local rings](crates/onecat-models/src/deepseek_v41/kv.rs) hold 128 recent tokens plus room for the in-flight step. Compressed latent and index rows are striped across TP4. Under the measured split, [FP16 history](crates/onecat-plan/src/exl3_kv.rs) costs 7,680 bytes per 16-token page per PP0 rank and 5,120 per PP1 rank, excluding rings and scratch.
- **Move queries instead of fetching every remote key.** At eligible long-context graph sizes, [owner scoring](csrc/sm70/kernels/attention/mla_indexer_owner.cuh) sends queries to the ranks that hold the keys. [Parallel selection](csrc/sm70/kernels/attention/mla_indexer_parallel.cu) splits long rows across blocks and resolves ties by position. The results are merged back into logical order.
- **Reuse candidates without sharing the final answer.** Layer 20 supplies candidate blocks to layers 24/28/32/36. Each consumer chooses its own 512 keys. [Verification](csrc/sm70/kernels/attention/mla_indexer_verify.cuh) can skip scoring non-candidates; [prefill](csrc/sm70/kernels/attention/mla_indexer_compact.cuh) still scores full rows but reduces a shorter list.
- **Restore complete sequence state.** A prefix hit must match cached pages and a [window checkpoint](https://github.com/SwampMechanism/1Cat-vLLM-DeepSeek-V4.1-Flash-EXL3/blob/d32c64a910163b2f4792667736a23145f26d079e/crates/onecat-engine/src/scheduler/hybrid_checkpoint.rs). The engine restores the local window, reconstructs Engram history and leaves a 128-token replay tail for DSpark5. Pending or padded draft rows must not become reusable history.

### Engram and image input

- **Use the original Engram tables.** The [offline adapter](crates/onecat-models/examples/engram1214.rs) verifies the 2 original shards and builds a view with [tokenizer-derived metadata](assets/engram-1214/). The [runtime reader](crates/onecat-models/src/deepseek_v41/engram_io.rs) checks headers and file identity and reads separate codes and scales directly. It needs neither a second 203 GB interleaved copy nor a full rehash at each launch.
- **Share short reads.** Layers 1 and 14 use [reusable read commands](crates/onecat-models/src/deepseek_v41/engram_fast.rs) shared by TP ranks for short steps. Bulk prefill keeps the existing worker pools. A 3-token history follows the sequence through verification and partial acceptance.
- **Add opt-in still images.** The [HTTP layer](crates/onecat-serve/src/vision_expand.rs) checks image admission and expands image spans. The [Rust vision tower](crates/onecat-vision/src/deepseek_vit_gpu.rs) runs on PP0. Both stages apply the image-specific router bias only to image rows during prefill. Image boundaries break Engram history, and decode/verify clear image masks. [Vision B](docs/1214-vision.md) reads these weights from the checkpoint and reuses the text packs.

### Pipeline, sampling and communication

- **Check both stages before starting transfers.** The [PP handshake](crates/onecat-engine/src/pp_worker/admission.rs) compares the ABI, layer split, boundary size, placement, width hashes, reader policy and scheduling options. It checks physical GPU UUIDs, since each process can legitimately call its devices `0,1,2,3`.
- **Overlap prompt chunks without publishing unfinished state.** The [PP2 prefill path](crates/onecat-engine/src/pp_worker/stream_prefill.rs) can submit chunk `n+1` before reading the acknowledgement for `n`. It must validate that acknowledgement before reserving `n+2`. The [scheduler](crates/onecat-engine/src/scheduler/pp_lookahead.rs) checks that a prefix save cannot change the successor’s page table.
- **Adapt verification width across both stages.** [Paired graphs](crates/onecat-engine/src/pp_worker/adaptive_b1.rs) let an eligible single sequence verify 4 or 5 proposals plus the anchor. K5 can use the held-out fifth proposal to estimate the extra yield of K6 without another model forward pass.
- **Correct sampled proposals after rejection.** On eligible steps, [16 group winners](crates/onecat-engine/src/pp_worker/sparse_q.rs) define the sparse proposal distribution `q`. The verifier receives the distribution with the step, not just the sampled ID. [Rejection sampling](csrc/sm70/kernels/spec_decode/rejection_sparse.cuh) draws from the positive part of `p − q` over the target distribution `p`, including tokens the drafter did not choose.
- **Handle partial acceptance and cancellation.** [Commit](crates/onecat-models/src/deepseek_v41/verify.rs#L364) advances compressor and Engram state through accepted inputs only. When a slot is recycled, the [coordinator](crates/onecat-engine/src/pp_worker/verify_contract.rs) drains old replies without applying them and removes pending copies and commits for that slot.
- **Coordinate NVLink failure paths.** [TP4 initialization](csrc/sm70/comm/nvlink_p2p_ll.cu) waits for all 4 ranks before handing out handles. The [broadcast path](csrc/sm70/comm/nvlink_comm_init.cu) keeps ranks on the same barrier sequence after an error and drains outstanding peer reads before buffers can be released. These changes do **not** resolve the separate [Markov synchronization limitation](docs/deepseek-v41-1214-sm70.md#markov-synchronization-limitation).

### Deployment, diagnostics and validation

- **Keep the native library and Rust CLI together.** The C ABI changed from `20301` at the fork point to `20313`. [C++ layout checks](csrc/sm70/runtime/abi_layout.cpp) and [Rust layout tests](crates/onecat-sys/src/abi_layout_tests.rs) cover the interface. Use the same build on both stages; matching ABI numbers alone do not identify the binaries.
- **Make the measured settings reproducible.** [`prepare.sh`](prepare.sh) verifies the pinned inputs and prepares each stage independently. The [reference launcher](tools/v2/v100-exl3.sh) maps physical indices to UUIDs, applies CPU affinity per NUMA node and exposes separate `plan` and `serve` commands. [Build flags and optional checks](docs/deepseek-v41-1214-sm70.md#rebuild-the-measured-profile).
- **Distinguish time scales.** The [10-second rolling window](crates/onecat-engine/src/engine/rolling.rs) includes idle time. [Sampled graph timings](crates/onecat-engine/src/pp_worker/stage_worker_timing.rs) describe individual steps. The [benchmark report](docs/1214-results.md) uses per-request counters and a separate continuous Harness session. None of these clocks is interchangeable with a live agent session including tool execution.
- **Test the boundaries separately.** Added a [scalar EXL3 decoder comparison](csrc/sm70/tests/test_exl3.cu), [TP4 MLA checks](csrc/sm70/tests/test_mla_tp4.cu), [sparse rejection tests](csrc/sm70/tests/test_sparse_q.cu) and [prefix/slot tests](crates/onecat-engine/src/scheduler/pp_window_tests.rs). See [test coverage by build](docs/1214-history.md#test-coverage-by-build) for what ran on text 10 versus Vision B.

---

## Upstream OneCat V2 history

The entries below are inherited from OneCat. Their ABI, deployment examples and performance claims do not describe this fork.

> Legacy V1 (`v1.6.1`, Python/PyTorch) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## [2.3.0] — Pure-Rust + AOT SM70 Full-Parity Release (C ABI `20300`)

### Added

#### SM70 Kernels & Quantization (`csrc/sm70/`)
- **Gemma 4 FP8 / NVFP4 / WNA16 Native GeGLU MoE**: Added native GeGLU (`OnecatMoeActivation::GeluApprox`) fused MoE dispatch across FP8, NVFP4, and WNA16 quantization formats alongside zero-spill GPU `logit_softcap_mask_fp16`.
- **Inkling-2-Mini TensorCore Prefill**: Accelerated `rel_paged_attention` and `moe_softcap_swiglu` prefill with grouped cuBLAS and Volta HMMA884 TensorCore paths (`lmem == 0B`).
- **Native Dynamic Multi-Tenant LoRA Kernel**: Added `onecat_lora_bgmv_add_fp16` (`csrc/sm70/kernels/gemm/lora_bgmv.cu`) with 3-way C ABI layout verification and zero local memory spills.
- **GPU Sampler Parity**: Added true per-sequence independent `seeds` in batched decode/spec-verify and `top_k > 64` support with `min_p` filtering and exact `logprobs`/`top_logprobs`.
- **Multi-Architecture Backend Query C ABI**: Added `onecat_query_backend_info()` and `OnecatBackendCaps` bitmask reporting (`wmma_fp16`, `nvlink_p2p_ll`, `fp8_emulated`, `lora_bgmv`, `moe_geglu`, plus future `sm80`/`sm89`/`sm90` capability flags).

#### Engine, Recurrent L2 HiCache & Multi-Node PP4 (`crates/onecat-{engine,kv,models,plan}/`)
- **Dynamic Multi-Tenant LoRA Lifecycle & RadixCache Tenant Isolation**: Added `LoraAdapterInfo`, runtime `load_lora_adapter` / `unload_lora_adapter` / `list_lora_adapters` / `has_lora_adapter`, `submit_with_lora`, and per-adapter RadixCache tenant isolation so concurrent adapters never cross-contaminate cached prefixes.
- **Full Recurrent L2 HiCache (Qwen4 & Inkling-2)**: Added CPU pinned-RAM L2 HiCache state snapshot and restore for Qwen4 (`QSA+PLE` + GDN) and Inkling-2 (`SConv`) synchronized with paged KV blocks.
- **Multi-Node `PP4×TP4` Sampling & Grammar Parity**: Extended the PP4 coordinator and stage wire protocol with full `token_mask` (llguidance structured output), `logit_bias`, and `logprobs`/`top_logprobs` parity.
- **`v3.0`-Ready `ArchBackend` Plugin Boundary**: Added `onecat_plan::backend::{ArchBackend, BackendCapabilities, resolve_backend_library}` mapping compute capabilities to `lib1cat_sm70.so`, `lib1cat_sm80.so`, `lib1cat_sm89.so`, and `lib1cat_sm90.so`.

#### Serving, Multimodal & Elastic DP Router (`crates/onecat-{serve,vision}/`)
- **vLLM-Compatible Dynamic LoRA HTTP API**: Added `POST /v1/load_lora_adapter` and `POST /v1/unload_lora_adapter` (`crates/onecat-serve/src/lora_api.rs`), dynamic LoRA adapter cards on `GET /v1/models`, and per-request adapter routing across `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`.
- **Pure-Rust Audio WAV / Log-Mel Frontend**: Added `#![forbid(unsafe_code)]` WAV decoding, resampling, and Log-Mel spectrogram extraction (`onecat-vision/src/audio*.rs`, `onecat-serve/src/audio_input.rs`) with SSRF and payload size hardening.
- **Elastic DP Router (`onecat router`)**: Added live KV-pressure telemetry scoring from `/v1/1cat/status` and hot worker administration endpoints (`GET /v1/router/workers`, `POST /v1/router/workers`, `DELETE /v1/router/workers` with graceful drain).

#### CLI, Docker & Nightly V100 CI (`crates/onecat-cli/`, `docker/`, `.github/workflows/`)
- **CLI `--lora name=path` Preloading**: Added repeatable `--lora NAME=PATH` flag to `onecat serve` (without expanding `EngineConfig`, which remains within its `<= 25` field cap).
- **Enhanced `onecat doctor` Backend Diagnostics**: Displays active native backend plugin identity, ABI version, SM range, capability flag list, resolved library path, and matching `v3.0` backend plugin target names for non-SM70 GPUs in both human-readable and `--json` outputs.
- **Nightly V100 CI Workflow**: Added `.github/workflows/v2-nightly-v100.yml` (`schedule` + `workflow_dispatch` on `[self-hosted, linux, v100]`) running AOT SM70 build, full CTests, `cargo fmt`/`clippy`/`test`/`build`, 20/20 hygiene + ELF audit, `shellcheck`, `onecat audit-ptx --strict`, and `onecat doctor --json`.
- **Hardened Lean Docker Runtime (`docker/Dockerfile.v2`)**: Multi-stage CUDA 12.8 + `rust-toolchain.toml` pinned Rust build with `test_abi_layout`, `audit-ptx --strict`, `/health` `HEALTHCHECK`, non-root `onecat` runtime user, and zero Python / zero `libtorch`.

### Changed & Hardened
- Upgraded C ABI lockstep to `20300` with 294/294 1:1 C ABI header ↔ Rust FFI symbol parity and automated `sizeof`/`offsetof` layout verification.
- Fenced Qwen4 Layer-1 PLE async `copy_stream` writes behind `compute_stream` via `d_emb_safe` to eliminate multi-chunk long-context races with zero decode overhead.
- Hardened 20/20 source, FFI, ELF, and internal leak hygiene gates in `tools/v2/check_v2_hygiene.sh`.

---

## [2.0.0 – 2.2.x] — Pure-Rust + AOT SM70 Rewrite

- Replaced legacy Python/PyTorch V1 runtime with the 6-layer acyclic Rust 2024 + AOT `sm_70` CUDA 12.8 architecture (`onecat` + `lib1cat_sm70.so`).
- Delivered 6 zero-`unsafe` modular model families (`qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `llama_qwen`, `inkling2`), pure-Rust `.1cw` streaming packer & cache, RadixCache prefix caching, adaptive speculative decoding (`MTP` / `DFlash2` / `DSpark5`), SM70 Vision Tower, OpenAI/Anthropic/Responses APIs, and Prefix-Aware DP Router.

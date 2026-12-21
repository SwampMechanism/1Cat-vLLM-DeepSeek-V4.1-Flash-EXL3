// SPDX-License-Identifier: Apache-2.0
// B1 FP16 history reuse and its optional grouped projection. Compile the
// kernels together so preflight can load the exact handles used by capture.
#include "mla_attn_reuse_hmma.cuh"
#include "../gemm/fp8_qpn8_grouped.cuh"

namespace {
namespace cache = onecat::mla_cache;
namespace fp8 = onecat::sm70::target12_fp8;
using onecat::mla_reuse::kHitSmem;
using onecat::mla_reuse::mla3_split;
using onecat::mla_reuse::v41_mla_attn_hmma_dec_combine_kernel;

static_assert(ONECAT_ABI_VERSION == 20316u && ONECAT_MLA_ROPE_STEP == -1);
static_assert(sizeof(OnecatStream) == 8 && sizeof(OnecatMlaHistory) == 48 &&
              sizeof(OnecatMlaWindow) == 16 && sizeof(OnecatMlaAttnDesc) == 208 &&
              sizeof(OnecatGemmFp8Desc) == 80);

constexpr int kGraphPitch = 262144 / 16 + 1;
constexpr int kChunks = (128 + 512) / 32;
constexpr int kSmem = sizeof(half) * (16 * 520 + 32 * 520) +
                      sizeof(float) * (2 * 16 * 40) + sizeof(half) * (16 * 40) +
                      sizeof(float) * (8 * 256);
constexpr size_t kHeadBytes = 512 * sizeof(half);
constexpr size_t kStatBytes = kChunks * 16 * sizeof(float);
constexpr size_t kWorkspacePerToken = 2 * kStatBytes + kChunks * 16 * kHeadBytes;
static_assert(kSmem == 64512 && kStatBytes % 256 == 0 && sizeof(unsigned) == 4);

// The ordinary output occupies only the prefix on short steps. Keep selected
// rows and per-split validity masks out of the workspace reused between layers.
constexpr size_t kOut = 1024 * 16 * kHeadBytes;
constexpr size_t kRows = 12u << 20;
constexpr size_t kMasks = kRows + 6 * 512 * kHeadBytes + 256;
static_assert(6 * 16 * kHeadBytes <= kRows && kMasks + 6 * kChunks * sizeof(unsigned) <= kOut);
static_assert(kRows % 256 == 0 && kMasks % 256 == 0);

bool valid_span(const void* p, size_t bytes, size_t alignment) {
  const auto base = reinterpret_cast<uintptr_t>(p);
  return base && base % alignment == 0 && base <= UINTPTR_MAX - bytes;
}

bool disjoint(const void* a, size_t na, const void* b, size_t nb) {
  const auto x = reinterpret_cast<uintptr_t>(a);
  const auto y = reinterpret_cast<uintptr_t>(b);
  return x + na <= y || y + nb <= x;
}

bool valid_output(const void* out, size_t bytes) {
  return bytes == kOut && valid_span(out, bytes, 16);
}

bool valid_attention(const OnecatMlaAttnDesc& d, size_t bytes) {
  const int m = d.num_tokens;
  if (!(m == 1 || m == 5 || m == 6) || d.num_q_heads != 16 || d.head_dim != 512 ||
      d.block_size != 16 || d.window_size != 128 || d.topk != 512 ||
      d.max_blocks_per_seq < 1 || d.max_blocks_per_seq > kGraphPitch ||
      !((d.ratio == 2 && d.max_position == ONECAT_MLA_ROPE_STEP) ||
        (d.ratio == 1 && d.max_position == 262144)) ||
      !valid_output(d.out_fp16, bytes) || d.history.shards != 4 || d.history.packed ||
      !d.comp_cache_fp16 || !d.topk_indices || d.window.slots != 5 ||
      d.window.stride != 1152 || !std::isfinite(d.softmax_scale) ||
      !cache::valid_window(d.window, d.win_cache_fp16, d.head_dim, m, d.window_size) ||
      !cache::valid_history(d, d.head_dim) || d.workspace_bytes < m * kWorkspacePerToken ||
      !valid_span(d.workspace, d.workspace_bytes, 16) ||
      !disjoint(d.workspace, d.workspace_bytes, d.out_fp16, bytes)) {
    return false;
  }

  // All inputs, including every peer stripe, must be separate from both
  // writable allocations. The local compressed base was checked by valid_history.
  const auto input = [&](const void* p, size_t n, size_t alignment) {
    return valid_span(p, n, alignment) && disjoint(p, n, d.out_fp16, bytes) &&
           disjoint(p, n, d.workspace, d.workspace_bytes);
  };
  const size_t stripe = size_t(d.history.blocks) * (16 / d.ratio) * kHeadBytes / 4;
  for (auto p : d.history.peers) {
    if (!input(reinterpret_cast<const void*>(p), stripe, 16)) return false;
  }
  const size_t rope_rows = d.ratio == 2 ? m : d.max_position;
  return input(d.q_fp16, m * 16 * kHeadBytes, 16) &&
         input(d.win_cache_fp16, 5 * 1152 * kHeadBytes, 16) &&
         input(d.window.state_slots, 4, 4) && input(d.token_to_seq, m * 4, 4) &&
         input(d.positions, m * 4, 4) && input(d.block_table, d.max_blocks_per_seq * 4, 4) &&
         input(d.topk_indices, m * 512 * 4, 4) && input(d.attn_sink_fp32, 16 * 4, 4) &&
         input(d.cos_sin_cache, rope_rows * 64 * 4, 4);
}

bool valid_projection(const OnecatGemmFp8Desc& d) {
  if ((d.m != 5 && d.m != 6) || d.n != 2048 || d.k != 4096 || d.bias ||
      d.layout != ONECAT_LAYOUT_FP8_QPN8 || d.block_n != 32 || d.block_k != 32) {
    return false;
  }
  const size_t y_bytes = d.m * d.n * sizeof(half);
  const auto input = [&](const void* p, size_t n, size_t alignment) {
    return valid_span(p, n, alignment) && disjoint(p, n, d.output, y_bytes);
  };
  return valid_span(d.output, y_bytes, 2) && input(d.input, 2 * d.m * d.k * sizeof(half), 16) &&
         input(d.weight_codes, d.n * d.k, 16) &&
         input(d.weight_scales, (d.n / 32) * (d.k / 32) * sizeof(float), 4);
}
}  // namespace

extern "C" OnecatStatus onecat_attn_mla_reuse_preload(
    const void* out, size_t out_bytes, int32_t device, bool grouped,
    bool* available, OnecatStream stream) {
  if (!available) {
    onecat::detail::set_last_error("MLA reuse preload: null availability result");
    return ONECAT_ERR_INVALID_ARG;
  }
  // A capability veto is allowed only at preflight. CUDA errors are fatal,
  // including cudaErrorNotSupported, and never turn into a fallback vote.
  *available = false;
  const auto cu = onecat::detail::unwrap_stream(stream);
  const int owner = onecat::detail::unwrap_stream_device(stream);
  if (!cu || device < 0 || owner != device || !valid_output(out, out_bytes)) return ONECAT_OK;
  onecat::detail::ScopedDevice guard(owner);
  ONECAT_CUDA_CHECK(guard.err);
  cudaStreamCaptureStatus status{};
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(cu, &status));
  if (status != cudaStreamCaptureStatusNone) {
    onecat::detail::set_last_error("MLA reuse preload must precede graph capture");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaDeviceProp prop{};
  ONECAT_CUDA_CHECK(cudaGetDeviceProperties(&prop, owner));
  if (prop.major != 7 || prop.minor != 0 || prop.multiProcessorCount != 80 ||
      prop.sharedMemPerBlockOptin < kSmem + 512) return ONECAT_OK;
  cudaPointerAttributes a{};
  ONECAT_CUDA_CHECK(cudaPointerGetAttributes(&a, out));
  if (a.type != cudaMemoryTypeDevice || a.device != owner || a.devicePointer != out) {
    return ONECAT_OK;
  }

  constexpr auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
  ONECAT_CUDA_CHECK(cudaFuncSetAttribute(mla3_split<true>, attr, kSmem));
  ONECAT_CUDA_CHECK(cudaFuncSetAttribute(mla3_split<false>, attr, kSmem));
  cudaFuncAttributes fill{}, hit{}, combine{};
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&fill, mla3_split<true>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&hit, mla3_split<false>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&combine, v41_mla_attn_hmma_dec_combine_kernel));
  if (fill.binaryVersion != 70 || hit.binaryVersion != 70 || combine.binaryVersion != 70 ||
      fill.maxDynamicSharedSizeBytes < kSmem || hit.maxDynamicSharedSizeBytes < kSmem ||
      fill.maxThreadsPerBlock < 256 || hit.maxThreadsPerBlock < 256 ||
      combine.maxThreadsPerBlock < 128) return ONECAT_OK;
  if (grouped) {
    cudaFuncAttributes proj{};
    ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&proj, fp8::grouped13));
    if (proj.binaryVersion != 70 || proj.maxThreadsPerBlock < 256) return ONECAT_OK;
  }
#ifdef ONECAT_MLA_HIT2
  // Optional scheduling choice, not a veto on reuse. The measured hit fits
  // the default block limit; two CTAs need the 96 KiB SM carveout. Load and
  // configure only this handle, on the owning device and outside capture.
  int blocks = 0;
  if (prop.sharedMemPerMultiprocessor >= 96 * 1024) {
    ONECAT_CUDA_CHECK(cudaFuncSetAttribute(mla3_split<false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes compact{};
    ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&compact, mla3_split<false, true>));
    if (compact.binaryVersion == 70 && compact.maxThreadsPerBlock >= 256 &&
        compact.maxDynamicSharedSizeBytes >= kHitSmem && !compact.localSizeBytes &&
        compact.numRegs <= 128) {
      ONECAT_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks, mla3_split<false, true>, 256, kHitSmem));
    }
  }
  stream->mla_hit2_ready.store(blocks == 2, std::memory_order_release);
#endif
  *available = true;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_attn_mla_reuse_invrope_fp16(
    const OnecatMlaAttnDesc* desc, size_t out_bytes, bool fill, OnecatStream stream) {
  if (desc && desc->num_tokens == 0) return ONECAT_OK;
  const auto cu = onecat::detail::unwrap_stream(stream);
  const int owner = onecat::detail::unwrap_stream_device(stream);
  if (!cu || owner < 0 || !desc || !valid_attention(*desc, out_bytes)) {
    onecat::detail::set_last_error("MLA reuse: invalid stream, history, output or scratch layout");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(owner);
  ONECAT_CUDA_CHECK(guard.err);
  const auto& d = *desc;
  const int m = d.num_tokens;
  auto* ws = static_cast<uint8_t*>(d.workspace);
  auto* pm = reinterpret_cast<float*>(ws);
  auto* pl = reinterpret_cast<float*>(ws + m * kStatBytes);
  auto* po = reinterpret_cast<half*>(ws + 2 * m * kStatBytes);
  auto* out = static_cast<uint8_t*>(d.out_fp16);
  auto* rows = reinterpret_cast<half*>(out + kRows);
  auto* masks = reinterpret_cast<unsigned*>(out + kMasks);
  const dim3 grid(m, kChunks);
  // valid_attention already binds dense TP4, ratio 2/step or 1/absolute,
  // and the S11 workspace. Shorter live horizons keep the same graph pitch.
  if (fill) {
    mla3_split<true><<<grid, 256, kSmem, cu>>>(d, po, pm, pl, rows, masks);
#ifdef ONECAT_MLA_HIT2
  } else if ((m == 5 || m == 6) && d.max_blocks_per_seq == kGraphPitch &&
             d.softmax_scale == 1.0f / std::sqrt(512.0f) &&
             stream->mla_hit2_ready.load(std::memory_order_acquire)) {
    mla3_split<false, true><<<grid, 256, kHitSmem, cu>>>(d, po, pm, pl, rows, masks);
#endif
  } else {
    mla3_split<false><<<grid, 256, kSmem, cu>>>(d, po, pm, pl, rows, masks);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  v41_mla_attn_hmma_dec_combine_kernel<<<dim3(m, 16), 128, 0, cu>>>(
      po, pm, pl, d.attn_sink_fp32, d.cos_sin_cache, d.positions,
      static_cast<half*>(d.out_fp16), m, kChunks, d.max_position);
  return onecat::sm70::check_kernel_launch("MLA reuse combine");
}

extern "C" OnecatStatus onecat_attn_mla_grouped_qpn8(
    const OnecatGemmFp8Desc* desc, OnecatStream stream) {
  if (desc && desc->m == 0) return ONECAT_OK;
  const auto cu = onecat::detail::unwrap_stream(stream);
  const int owner = onecat::detail::unwrap_stream_device(stream);
  if (!cu || owner < 0 || !desc || !valid_projection(*desc)) {
    onecat::detail::set_last_error("MLA grouped QPN8: invalid stream, shape or buffer layout");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(owner);
  ONECAT_CUDA_CHECK(guard.err);
  constexpr int C = fp8::kGroupedCols;
  fp8::grouped13<<<dim3(32 / C, 64), dim3(32, C / 2), 0, cu>>>(
      static_cast<const uint4*>(desc->input), static_cast<const uint4*>(desc->weight_codes),
      static_cast<const float*>(desc->weight_scales), static_cast<half*>(desc->output), desc->m);
  return onecat::sm70::check_kernel_launch("MLA grouped QPN8");
}

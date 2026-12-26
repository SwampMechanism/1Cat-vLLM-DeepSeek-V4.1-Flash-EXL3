// SPDX-License-Identifier: Apache-2.0
// Multi-CTA FP32 radix selection for full-history decode and verify sources.
// No score mutation or host visibility of the live length. Each phase is a
// separate node in the same stream: a row never spins on a non-resident CTA.
#include "kernels/attention/mla_common.cuh"

namespace {
constexpr int kParts = 32, kThreads = 256, kWarps = kThreads / 32;
constexpr int kWidth = 8, kBlocks = 2048, kTop = 512;
constexpr unsigned kAll = 0xffffffffu;
constexpr size_t kScratch = 512u << 10;

struct alignas(16) RowState {
  uint32_t hist[kParts][256];
  uint32_t pivot, rem;
  uint2 counts[kParts * kWarps];
};
static_assert(2 * 6 * sizeof(RowState) <= kScratch);

// C1 also publishes max-of-eight block IDs. The partial or last full
// block is pinned and excluded from that selection, not from dense top-k.
struct Row {
  const float* scores;
  int id, n, k;
  bool list;

  __device__ __forceinline__ explicit Row(const OnecatMlaTopkCausalDesc& d) {
    list = int(blockIdx.y) >= d.num_rows;
    id = int(blockIdx.y) - (list ? d.num_rows : 0);
    const int pos = __ldg(d.positions + id);
    // Clamp in token space before adding one, including the INT_MAX sentinel.
    const int last = min(max(pos, -1), d.ratio * d.max_comp_len - 1);
    const int live = d.ratio == 1 ? last + 1 : (last + 1) / 2;
    n = !list ? live : (live > kBlocks * kWidth ? (live - 1) / kWidth : 0);
    k = list ? kBlocks - 1 : kTop;
    scores = static_cast<const float*>(d.scores) + id * d.max_comp_len;
  }

  __device__ __forceinline__ uint32_t key(int i) const {
    if (!list) return float_to_ordered_u32(__ldg(scores + i));
    const auto* p = reinterpret_cast<const float4*>(scores + i * kWidth);
    const float4 a = __ldg(p), b = __ldg(p + 1);
    return max(max(max(float_to_ordered_u32(a.x), float_to_ordered_u32(a.y)),
                   max(float_to_ordered_u32(a.z), float_to_ordered_u32(a.w))),
               max(max(float_to_ordered_u32(b.x), float_to_ordered_u32(b.y)),
                   max(float_to_ordered_u32(b.z), float_to_ordered_u32(b.w))));
  }
};

// Prefix histogram. One counter file per warp; coalesce equal high digits
// before the shared atomic. The histogram partition need not be contiguous.
__global__ __launch_bounds__(kThreads, 4) void mla_split_hist(
    const __grid_constant__ OnecatMlaTopkCausalDesc d, RowState* state, int shift) {
  const Row row(d);
  if (row.n <= row.k) return;
  auto& s = state[blockIdx.y];
  const int t = threadIdx.x, lane = t % 32;
  __shared__ uint32_t bins[kWarps][256];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) bins[w][t] = 0;
  __syncthreads();
  const uint32_t prefix = shift == 24 ? 0 : s.pivot;
  const uint32_t mask = 0xffffff00u << shift;
  for (int i = int(blockIdx.x) * kThreads + t; i < row.n; i += kParts * kThreads) {
    const uint32_t key = row.key(i);
    if ((key & mask) == prefix) {
      const int bucket = (key >> shift) & 255;
      const uint32_t peers = __match_any_sync(__activemask(), bucket);
      if (lane == __ffs(peers) - 1) atomicAdd(&bins[t / 32][bucket], __popc(peers));
    }
  }
  __syncthreads();
  uint32_t count = 0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) count += bins[w][t];
  s.hist[blockIdx.x][t] = count;
}

__device__ __forceinline__ uint32_t scan(uint32_t n) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t v = __shfl_up_sync(kAll, n, off);
    if (int(threadIdx.x % 32) >= off) n += v;
  }
  return n;
}

__global__ __launch_bounds__(kThreads) void mla_split_pivot(
    const __grid_constant__ OnecatMlaTopkCausalDesc d, RowState* state, int shift) {
  const Row row(d);
  if (row.n <= row.k) return;
  auto& s = state[blockIdx.y];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const uint32_t bucket = 255 - t;
  const uint32_t rem = shift == 24 ? row.k : s.rem;
  const uint32_t prefix = shift == 24 ? 0 : s.pivot;
  uint32_t n = 0;
#pragma unroll 8
  for (int p = 0; p < kParts; ++p) n += s.hist[p][bucket];
  const uint32_t inc = scan(n);
  __shared__ uint32_t offsets[kWarps];
  if (lane == 31) offsets[warp] = inc;
  __syncthreads();
  if (!warp) {
    const uint32_t count = lane < kWarps ? offsets[lane] : 0;
    const uint32_t sum = scan(count);
    if (lane < kWarps) offsets[lane] = sum - count;
  }
  __syncthreads();
  const uint32_t hi = offsets[warp] + inc;
  if (hi >= rem && hi - n < rem) {
    s.pivot = prefix | (bucket << shift);
    s.rem = rem - (hi - n);
  }
}

// A warp owns one contiguous ordinal interval. Greater keys are emitted
// first, ties second, in ascending original ordinal within each group.
// Counts and offsets depend only on integer comparisons, not CTA arrival.
template <bool Emit>
__global__ __launch_bounds__(kThreads, 3) void mla_split_scatter(
    const __grid_constant__ OnecatMlaTopkCausalDesc d, RowState* state, int32_t* blocks) {
  const Row row(d);
  const int t = threadIdx.x, lane = t % 32;
  const int warp = int(blockIdx.x) * kWarps + t / 32;
  int32_t* out = row.list ? blocks + row.id * kBlocks : d.out_topk_i32 + row.id * kTop;
  if (row.n <= row.k) {
    if constexpr (Emit) {
      if (!row.list && blockIdx.x == 0) {
        for (int i = t; i < row.k; i += kThreads) out[i] = i < row.n ? i : -1;
      }
    }
    return;
  }
  auto& s = state[blockIdx.y];
  const int all = kParts * kThreads;
  const int span = ((row.n + all - 1) / all) * 32;
  const int begin = span * warp, end = min(begin + span, row.n);
  const uint32_t pivot = s.pivot, tie = row.k - s.rem;
  uint32_t gt = 0, eq = 0;
  if constexpr (Emit) {
    if (row.list && !warp && !lane) out[row.k] = row.n;
    const uint2 own = s.counts[warp];
    if (!(own.x | own.y)) return;
    // Each lane handles a strided subset of all earlier warp counts.
    for (int w = lane; w < warp; w += 32) {
      const uint2 item = s.counts[w];
      gt += item.x;
      eq += item.y;
    }
    gt = __shfl_sync(kAll, scan(gt), 31);
    eq = tie + __shfl_sync(kAll, scan(eq), 31);
    if (!own.x && eq >= uint32_t(row.k)) return;
  }
  for (int base = begin; base < end; base += 32) {
    const int i = base + lane;
    const uint32_t key = i < end ? row.key(i) : 0;
    const uint32_t above = __ballot_sync(kAll, i < end && key > pivot);
    const uint32_t equal = __ballot_sync(kAll, i < end && key == pivot);
    if constexpr (Emit) {
      const uint32_t bit = 1u << lane;
      if ((above | equal) & bit) {
        const uint32_t dst = (key > pivot ? gt : eq) +
            __popc((bit - 1) & (key > pivot ? above : equal));
        if (dst < uint32_t(row.k)) out[dst] = i;
      }
    }
    gt += __popc(above);
    eq += __popc(equal);
  }
  if constexpr (!Emit) {
    if (!lane) s.counts[warp] = make_uint2(gt, eq);
  }
}

bool regions_valid(const OnecatMlaTopkCausalDesc& d, int32_t* blocks, void* scratch,
                   size_t bytes) {
  const size_t rows = d.num_rows;
  const uintptr_t p[] = {uintptr_t(d.scores), uintptr_t(d.positions),
                         uintptr_t(d.out_topk_i32), uintptr_t(scratch), uintptr_t(blocks)};
  const size_t n[] = {rows * d.max_comp_len * 4, rows * 4, rows * kTop * 4,
                      bytes, rows * kBlocks * 4};
  for (int i = 0; i < (blocks ? 5 : 4); ++i) {
    if (!p[i] || (p[i] & 3u) || n[i] > UINTPTR_MAX - p[i]) return false;
    for (int j = 0; j < i; ++j) {
      if (p[i] < p[j] + n[j] && p[j] < p[i] + n[i]) return false;
    }
  }
  return true;
}
}  // namespace

extern "C" OnecatStatus onecat_attn_mla_index_topk_parallel_fp32(
    const OnecatMlaTopkCausalDesc* d, int32_t* blocks, void* scratch,
    size_t scratch_bytes, OnecatStream stream) {
  if (!d || !stream || !onecat::detail::unwrap_stream(stream) || !scratch || !d->scores ||
      !d->positions || !d->out_topk_i32) {
    onecat::detail::set_last_error("MLA parallel topk: missing descriptor, stream or pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int64_t h = int64_t(d->max_comp_len) * d->ratio;
  const bool decode = d->num_rows == 1;
  if ((!decode && d->num_rows != 5 && d->num_rows != 6) || d->topk != kTop ||
      d->ratio != (blocks ? 1 : 2) || d->max_pages_cap < d->max_comp_len ||
      (h != 67584 && (h < (decode ? 32768 : 65536) || h > 262144 || h % 32768)) ||
      scratch_bytes < kScratch || ((uintptr_t(scratch) | uintptr_t(d->scores)) & 15u)) {
    onecat::detail::set_last_error("MLA parallel topk: unsupported shape or scratch");
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!regions_valid(*d, blocks, scratch, scratch_bytes)) {
    onecat::detail::set_last_error("MLA parallel topk: invalid or overlapping ranges");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = onecat::detail::unwrap_stream(stream);
  auto* work = static_cast<RowState*>(scratch);
  const int jobs = d->num_rows * (blocks ? 2 : 1);
  const dim3 grid(kParts, jobs);
  for (int shift = 24; shift >= 0; shift -= 8) {
    mla_split_hist<<<grid, kThreads, 0, cu>>>(*d, work, shift);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    mla_split_pivot<<<dim3(1, jobs), kThreads, 0, cu>>>(*d, work, shift);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  mla_split_scatter<false><<<grid, kThreads, 0, cu>>>(*d, work, blocks);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  mla_split_scatter<true><<<grid, kThreads, 0, cu>>>(*d, work, blocks);
  return onecat::detail::check_cuda(cudaGetLastError(), "MLA parallel topk");
}

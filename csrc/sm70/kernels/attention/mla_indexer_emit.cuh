// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// FP16 causal selector: one CTA per dense row, no global scratch.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
  #include "mla_indexer_simt.cuh"
  #define ONECAT_EMIT_HD __host__ __device__
#else
  #define ONECAT_EMIT_HD
#endif

namespace {

// Shared with the original FP16 radix path. Both signs of NaN rank last;
// the two signed zeros remain distinct. No floating-point comparisons.
ONECAT_EMIT_HD constexpr uint32_t ordered_half_bits(uint32_t bits) {
  if ((bits & 0x7FFFu) > 0x7C00u) return 0u;
  const uint32_t mask = (bits & 0x8000u) ? 0xFFFFu : 0x8000u;
  return (bits ^ mask) & 0xFFFFu;
}

#ifdef __CUDACC__
__device__ __forceinline__ uint32_t half_to_ordered_u16(__half h) {
  return ordered_half_bits(__half_as_ushort(h));
}
#endif

#if defined(ONECAT_INDEX_EMIT) && ONECAT_INDEX_EMIT
namespace index_emit {
constexpr int kTop = 512, kWarps = 16, kThreads = 32 * kWarps;
constexpr int kMaxSegment = 16384, kCache = 128;
static_assert(kMaxSegment <= 65536);  // 16-bit segment-relative offsets.
static_assert(2 * kWarps == 32 && kTop == kThreads);

// Admission uses score columns, never token counts or host reads of positions.
// Leave small tiles (including verify-sized tails) on the original selector.
constexpr bool eligible(int rows, int cap, int topk) {
  return rows > 8 && topk == kTop && cap >= kMaxSegment &&
         cap <= kWarps * kMaxSegment;
}

// Contiguous, whole-ballot segments balance the two scans even for C2.
ONECAT_EMIT_HD constexpr int span(int visible) {
  return (visible + kThreads - 1) / kThreads * 32;
}

ONECAT_EMIT_HD constexpr uint32_t pack(uint32_t key, int offset) {
  return (key << 16) | uint32_t(offset);
}

// Inclusive segment ends are separate for > and ==. Only the tie range is
// clipped; no early tie can displace a strict winner from a later segment.
struct Range {
  int gt, eq, gt_end, eq_end;
  ONECAT_EMIT_HD bool pending() const { return gt < gt_end || eq < eq_end; }
};

ONECAT_EMIT_HD inline Range output_range(const int* ends, int warp) {
  const int tie_start = ends[kWarps - 1];
  const int last = tie_start + ends[kWarps + warp];
  return {warp ? ends[warp - 1] : 0,
          tie_start + (warp ? ends[kWarps + warp - 1] : 0), ends[warp],
          last < kTop ? last : kTop};
}

  #ifdef __CUDACC__
constexpr unsigned kFull = 0xFFFFFFFFu;
struct Shared {
  int bins[kWarps][256];
  uint32_t cache[kWarps][kCache];
  int groups[8], ends[2 * kWarps];
  int2 cut;
};

// Group equal digits before updating this warp's counters. A partial warp
// or a split active mask can issue more atomics, never lose an increment.
__device__ __forceinline__ void count_digit(int* bins, int digit) {
  const unsigned peers = __match_any_sync(__activemask(), digit);
  if (int(threadIdx.x & 31) == __ffs(peers) - 1) {
    atomicAdd(bins + digit, __popc(peers));
  }
}

template <int Width>
__device__ __forceinline__ int inclusive(int n) {
    #pragma unroll
  for (int d = 1; d < Width; d <<= 1) {
    const int prev = __shfl_up_sync(kFull, n, d, Width);
    if (int(threadIdx.x % Width) >= d) n += prev;
  }
  return n;
}

// Reduce across segments without destroying the local histograms. A single
// nonempty bin contains the 1-based rank. Return its digit and residual rank.
__device__ __forceinline__ int2 choose(Shared& s, int rank) {
  const int t = threadIdx.x, digit = 255 - t;
  int count = 0, end = 0;
  __syncthreads();
  if (t < 256) {
    #pragma unroll
    for (int w = 0; w < kWarps; ++w) count += s.bins[w][digit];
    end = inclusive<32>(count);
    if (t % 32 == 31) s.groups[t / 32] = end;
  }
  __syncthreads();
  if (t < 256) {
    #pragma unroll
    for (int w = 0; w < 7; ++w) {
      if (w < t / 32) end += s.groups[w];
    }
    if (end - count < rank && rank <= end) {
      s.cut = make_int2(digit, rank - (end - count));
    }
  }
  __syncthreads();
  return s.cut;
}

__global__ __launch_bounds__(kThreads, 2) void mla_index_emit_fp16_kernel(
    const __half* __restrict__ scores, const int32_t* __restrict__ positions,
    int32_t* __restrict__ ids, int ratio, int stride, int cap) {
  __shared__ Shared s;
  const int row = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int n = index_visible(0, __ldg(positions + row), ratio, cap);
  int32_t* out = ids + int64_t(row) * kTop;
  if (n <= kTop) {
    out[t] = t < n ? t : -1;
    return;
  }
  const __half* src = scores + int64_t(row) * stride;
  const int size = span(n), begin = warp * size, end = min(begin + size, n);
  const unsigned lower = (1u << lane) - 1u;
  int* bins = s.bins[warp];
  auto key_at = [&](int col) { return half_to_ordered_u16(__ldg(src + col)); };

    #pragma unroll
  for (int b = lane; b < 256; b += 32) bins[b] = 0;
  __syncwarp();
    #pragma unroll 4
  for (int col = begin + lane; col < end; col += 32) {
    count_digit(bins, key_at(col) >> 8);
  }
  const int2 high = choose(s, kTop);
  const uint32_t floor = uint32_t(high.x) << 8;

  // Second read: histogram the crossing byte and retain all possible
  // winners in index order. Count past capacity, never drop an overflow.
  int candidates = 0;
    #pragma unroll
  for (int b = lane; b < 256; b += 32) bins[b] = 0;
  __syncwarp();
    #pragma unroll 4
  for (int base = begin; base < end; base += 32) {
    const int col = base + lane;
    const uint32_t key = col < end ? key_at(col) : 0u;
    const bool keep = col < end && key >= floor;
    const unsigned mask = __ballot_sync(kFull, keep);
    if (keep) {
      if (key < floor + 256u) count_digit(bins, key & 255u);
      const int slot = candidates + __popc(mask & lower);
      if (slot < kCache) s.cache[warp][slot] = pack(key, col - begin);
    }
    candidates += __popc(mask);
  }
  const int low = choose(s, high.y).x;
  const uint32_t pivot = floor | uint32_t(low);

  // All candidates except those in bins [0,low] are strict winners.
  // Thus no third counting pass, even on a row made entirely of ties.
  int le = 0;
  for (int b = lane; b <= low; b += 32) le += bins[b];
  le = inclusive<32>(le);
  if (lane == 31) {
    s.ends[warp] = candidates - le;
    s.ends[kWarps + warp] = bins[low];
  }
  __syncthreads();
  // One warp scans two independent halves: [strict counts | tie counts].
  if (warp == 0) s.ends[lane] = inclusive<kWarps>(s.ends[lane]);
  __syncthreads();

  // Only overflowing segments reread scores, at most once. No CTA barrier
  // in the output loop. Ballots rank the two disjoint runs independently.
  Range dst = output_range(s.ends, warp);
  const bool cached = candidates <= kCache;
  const int limit = cached ? candidates : end - begin;
  for (int base = 0; base < limit && dst.pending(); base += 32) {
    const int i = base + lane;
    uint32_t key = 0;
    int col = begin + i;
    if (i < limit) {
      if (cached) {
        const uint32_t entry = s.cache[warp][i];
        key = entry >> 16;
        col = begin + int(entry & 0xFFFFu);
      } else {
        key = key_at(col);
      }
    }
    const bool above = i < limit && key > pivot;
    const bool equal = i < limit && key == pivot;
    const unsigned gt = __ballot_sync(kFull, above);
    const unsigned eq = __ballot_sync(kFull, equal);
    if (above || equal) {
      const int slot =
          (above ? dst.gt : dst.eq) + __popc((above ? gt : eq) & lower);
      if (slot < kTop) out[slot] = col;
    }
    dst.gt += __popc(gt);
    dst.eq += __popc(eq);
  }
}

bool try_launch(const OnecatMlaTopkCausalDesc& d, cudaStream_t stream) {
  const int cap = std::min(d.max_comp_len, d.max_pages_cap);
  if (!eligible(d.num_rows, cap, d.topk)) return false;
  mla_index_emit_fp16_kernel<<<d.num_rows, kThreads, 0, stream>>>(
      static_cast<const __half*>(d.scores), d.positions, d.out_topk_i32,
      d.ratio, d.max_comp_len, cap);
  return true;  // The owning ABI entry checks launch status; never retry.
}
  #endif  // __CUDACC__
}  // namespace index_emit
#endif  // ONECAT_INDEX_EMIT
}  // namespace

#undef ONECAT_EMIT_HD

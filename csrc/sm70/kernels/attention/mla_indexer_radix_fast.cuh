// SPDX-License-Identifier: Apache-2.0
// Stable warp-local emission for the long FP32 causal radix selector.
#pragma once

#include "mla_indexer_compact.cuh"

namespace {
constexpr int kRadixWarps = 16;
constexpr int kRadixThreads = 32 * kRadixWarps;

bool use_radix_fast(const OnecatMlaTopkCausalDesc& d) {
  // The post-reduction descriptor has no TP or phase field. Match the TP4
  // verify shape; live lengths and candidate visibility remain device data.
  return (d.num_rows == 5 || d.num_rows == 6) && d.topk == 512 &&
         d.max_comp_len > kCandidateWindow;
}

template <typename LoadKey, typename Position>
__device__ __forceinline__ void radix_scatter_fast(
    LoadKey load_key, Position position, uint32_t visible, uint32_t pivot,
    uint32_t k, uint32_t rem, int32_t* out_row, uint32_t* offsets) {
  constexpr uint32_t kFull = 0xFFFFFFFFu;
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  // Round chunks to whole ballots. Warp, iteration, lane is then exactly
  // ascending ordinal order, even when candidate block IDs are not sorted.
  const uint32_t chunk = (visible + kRadixThreads - 1) / kRadixThreads * 32;
  const uint32_t begin = warp * chunk, end = min(begin + chunk, visible);
  uint32_t n_gt = 0, n_eq = 0;
  for (uint32_t base = begin; base < end; base += 32) {
    const uint32_t col = base + lane;
    const bool valid = col < end;
    const uint32_t key = valid ? load_key(col) : 0u;
    n_gt += __popc(__ballot_sync(kFull, valid && key > pivot));
    n_eq += __popc(__ballot_sync(kFull, valid && key == pivot));
  }

  // Reuse the retired histogram. Warp zero scans the two 16-lane halves
  // independently; no CTA synchronization is needed inside either sweep.
  if (lane == 0) {
    offsets[warp] = n_gt;
    offsets[kRadixWarps + warp] = n_eq;
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t count = offsets[lane];
    uint32_t sum = count;
#pragma unroll
    for (uint32_t off = 1; off < kRadixWarps; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(kFull, sum, off, kRadixWarps);
      if (lane % kRadixWarps >= off) sum += prev;
    }
    offsets[lane] = sum - count;
  }
  __syncthreads();

  // The final radix remainder is exactly the number of ties to retain.
  // Keep the two output ranges disjoint and stop once this warp is done.
  const uint32_t tie_begin = k - rem;
  uint32_t gt = offsets[warp], eq = tie_begin + offsets[kRadixWarps + warp];
  const uint32_t gt_end = gt + n_gt, eq_end = min(k, eq + n_eq);
  const uint32_t lower = (1u << lane) - 1u;
  for (uint32_t base = begin; base < end && (gt < gt_end || eq < eq_end);
       base += 32) {
    const uint32_t col = base + lane;
    const bool valid = col < end;
    const uint32_t key = valid ? load_key(col) : 0u;
    const bool above = valid && key > pivot, tie = valid && key == pivot;
    const uint32_t gm = __ballot_sync(kFull, above);
    const uint32_t em = __ballot_sync(kFull, tie);
    if (above || tie) {
      const uint32_t rank = __popc((above ? gm : em) & lower);
      const uint32_t dst = (above ? gt : eq) + rank;
      if (dst < (above ? tie_begin : k)) out_row[dst] = position(col);
    }
    gt += __popc(gm);
    eq += __popc(em);
  }
}
}  // namespace

// SPDX-License-Identifier: Apache-2.0
// Local FP32 Top512 after the ordinal verify gather. No new collective or ABI.
#pragma once

#include "mla_indexer_compact.cuh"

namespace {
namespace mla_orbit {

constexpr int kTiles = 16, kSpan = 1024, kBins = 512, kSmall = 256;
constexpr int kTop = 512, kPlanes = 4;
constexpr unsigned kFull = 0xffffffffu;
static_assert(kBlockWidth == 8 && kCandidateBlocks == 2048);
static_assert(kCandidateWindow == kTiles * kSpan && kCandidateWindow < 65536);

// One per query. Endpoints are inclusive counts through each descending bin.
// Two counts per word: even after summing all tiles neither half overflows.
struct Directory {
  unsigned ends[kTiles][kBins / 2];
  uint2 entry[kTiles][kSpan];  // full ordered FP32 word and original ordinal
};
static_assert(sizeof(Directory) == 147456 && 16 % alignof(Directory) == 0);

// A monotone partition, NOT a precision conversion. Group the extreme
// exponents on each sign; keep four mantissa bits in the interior. The
// crossing bin is always refined on all 32 bits, including saturated tails.
__device__ __forceinline__ unsigned bucket(unsigned k) {
  const bool positive = k >> 31;
  const unsigned mag = positive ? (k ^ 0x80000000u) : ~k;
  const int digit = min(255, max(0, int(mag >> 19) - 119 * 16));
  return positive ? 255 - digit : 256 + digit;
}

__device__ __forceinline__ unsigned scan(unsigned x) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const unsigned up = __shfl_up_sync(kFull, x, d);
    if (lane >= d) x += up;
  }
  return x;
}

// Search::Compact takes its visibility from positions, not token_to_seq.
// Ratio one and horizon <= page cap are checked at entry. Add unsigned so
// even INT_MAX reaches the empty (nonpositive) identity case without UB.
__device__ __forceinline__ int length(const int32_t* positions, int row, int horizon) {
  const int p = __ldg(positions + row);
  return p < 0 ? 0 : min(horizon, static_cast<int>(static_cast<unsigned>(p) + 1u));
}

template <bool VectorIds>
__global__ __launch_bounds__(256, 3) void orbit_partition(
    const float* __restrict__ planes, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ list, int horizon, Directory* __restrict__ tmp) {
  const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
  const int n = length(positions, row, horizon), visible = candidate_columns(n);
  if (visible <= kTop) return;  // Identity: no directory access in either pass.
  __shared__ unsigned bins[kBins], warps[8];
  __shared__ uint2 sorted[kSpan];
  const int r = t >> 6, chunk = t & 63, group = tile * 64 + chunk;
  const int first = group * 16 + r;
  // 64 lanes per plane, each reading ordinals first + {0,4,8,12}.
  const float4 x = __ldg(reinterpret_cast<const float4*>(planes) +
                         (r * gridDim.y + row) * (kCandidateWindow / 16) + group);
  uint2 ids = make_uint2(2 * group, 2 * group + 1);
  if (n > kCandidateWindow) {
    const auto* blocks = list + row * kCandidateBlocks;
    if constexpr (VectorIds) {
      ids = __ldg(reinterpret_cast<const uint2*>(blocks) + group);
    } else {
      ids = make_uint2(__ldg(blocks + 2 * group), __ldg(blocks + 2 * group + 1));
    }
  }
  bins[t] = bins[t + 256] = 0;
  __syncthreads();
  const float f[] = {x.x, x.y, x.z, x.w};
  unsigned k[4], bin[4], within[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int o = first + 4 * i;
    const unsigned id = i < 2 ? ids.x : ids.y;
    // Malformed logical ID votes as key 0, below NaN/-inf. A valid ID
    // with a missing physical page has a real zero score. Padding never votes.
    const bool live = id <= unsigned((n - 1) / 8) && (id * 8u + (o & 7)) < unsigned(n);
    k[i] = live ? float_to_ordered_u32(f[i]) : 0u;
    bin[i] = bucket(k[i]);
    within[i] = o < visible ? atomicAdd(&bins[bin[i]], 1u) : 0u;
  }
  __syncthreads();
  const int lane = t & 31, w = t >> 5;
  const unsigned a = bins[2 * t], b = bins[2 * t + 1];
  unsigned stop = scan(a + b);
  if (lane == 31) warps[w] = stop;
  __syncthreads();
  if (w == 0) {
    const unsigned count = lane < 8 ? warps[lane] : 0u;
    const unsigned off = scan(count);
    __syncwarp();
    if (lane < 8) warps[lane] = off;
  }
  __syncthreads();
  if (w) stop += warps[w - 1];
  tmp[row].ends[tile][t] = (stop - b) | (stop << 16);
  bins[2 * t] = stop - b - a;
  bins[2 * t + 1] = stop - b;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int o = first + 4 * i;
    if (o < visible) sorted[bins[bin[i]] + within[i]] = make_uint2(k[i], o);
  }
  __syncthreads();
#pragma unroll
  for (int j = t; j < kSpan; j += 256) {
    if (j < warps[7]) tmp[row].entry[tile][j] = sorted[j];
  }
}

// A warp ranks one candidate at a time against the crossing bin. Scratch
// index breaks ties ONLY to elect a unique writer of the pivot value.
__device__ __forceinline__ void small_pivot(const unsigned* keys, int size, int kth,
                                            unsigned* pivot) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = warp; i < size; i += 16) {
    unsigned v = keys[i];
    int ahead = 0;
#pragma unroll 1
    for (int base = 0; base < size; base += 32) {
      int j = base + lane;
      unsigned x = j < size ? keys[j] : 0u;  // padding follows i, even for v == 0
      ahead += __popc(__ballot_sync(kFull, x > v || (x == v && j < i)));
    }
    if (ahead + 1 == kth && !lane) *pivot = v;
  }
}

// Unbounded up to the entire visible row. Reread just the crossing runs,
// one warp per tile, using the retired directory banks for four byte passes.
__device__ __forceinline__ unsigned large_pivot(
    const uint2* data, int begin, int end, unsigned kth,
    unsigned (*banks)[256], unsigned* sums, unsigned* state) {
  const int t = threadIdx.x, w = t >> 5, lane = t & 31;
  unsigned prefix = 0, mask = 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
    for (int i = lane; i < 256; i += 32) banks[w][i] = 0;
    __syncwarp();
    for (int j = begin + lane; j < end; j += 32) {
      const unsigned k = __ldg(data + j).x;
      if ((k & mask) == prefix) atomicAdd(&banks[w][(k >> shift) & 255], 1u);
    }
    __syncthreads();
    unsigned count = 0, through = 0;
    if (t < 256) {
#pragma unroll
      for (int i = 0; i < 16; ++i) count += banks[i][255 - t];
      through = scan(count);
      if (lane == 31) sums[w] = through;
    }
    __syncthreads();
    if (w == 0) {
      unsigned v = lane < 8 ? sums[lane] : 0u;
      unsigned incl = scan(v);
      __syncwarp();
      if (lane < 8) sums[lane] = incl - v;
    }
    __syncthreads();
    if (t < 256) {
      through += sums[w];
      if (through - count < kth && through >= kth) {
        state[0] = 255 - t;
        state[1] = kth - (through - count);
      }
    }
    __syncthreads();
    prefix |= state[0] << shift;
    mask |= 255u << shift;
    kth = state[1];
    __syncthreads();
  }
  return prefix;
}

__device__ __forceinline__ void mark(unsigned* words, unsigned ordinal) {
  atomicOr(words + (ordinal >> 5), 1u << (ordinal & 31));
}

__device__ __forceinline__ void place(unsigned* ord, unsigned bits, int start, int limit) {
  while (bits && start < limit) {
    ord[start++] = threadIdx.x * 32 + __ffs(bits) - 1;
    bits &= bits - 1;
  }
}

__global__ __launch_bounds__(512, 1) void orbit_emit(
    const Directory* __restrict__ tmp, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ list, int horizon, int32_t* __restrict__ out) {
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
  const int n = length(positions, row, horizon), visible = candidate_columns(n);
  out += row * kTop;
  if (visible <= kTop) {
    out[t] = t < visible ? t : -1;
    return;
  }
  __shared__ unsigned banks[kTiles][256], sum[512], cut[3], counts[16], state[2];
  __shared__ unsigned above[512], equal[512], ord[kTop], keys[kSmall], which[kSmall], pivot;
  // Each half CTA accumulates eight tiles. Merge the two partial sums and
  // find the first descending bin whose cumulative count reaches kTop.
  unsigned acc = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = 2 * j + (t >> 8);
    const unsigned x = __ldg(&tmp[row].ends[i][t & 255]);
    banks[i][t & 255] = x;
    acc += x;
  }
  sum[t] = acc;
  above[t] = equal[t] = 0;
  __syncthreads();
  if (t < 256) {
    const unsigned prev = t ? ((sum[t - 1] + sum[t + 255]) >> 16) : 0;
    const unsigned both = acc + sum[t + 256];
    const unsigned mid = both & 65535u, stop = both >> 16;
    if (prev < kTop && stop >= kTop) {
      cut[0] = 2 * t + (mid < kTop);
      cut[1] = mid < kTop ? mid : prev;
      cut[2] = mid < kTop ? stop : mid;
    }
  }
  __syncthreads();
  const unsigned bin = cut[0], size = cut[2] - cut[1], kth = kTop - cut[1];
  const unsigned ends = banks[w][bin >> 1];
  const int begin = bin & 1 ? int(ends & 65535u) : (bin ? int(banks[w][(bin >> 1) - 1] >> 16) : 0);
  const int end = bin & 1 ? int(ends >> 16) : int(ends & 65535u);
  const uint2* data = tmp[row].entry[w];
  if (!lane) counts[w] = end - begin;
  // At most 511 preceding records. One bit per original ordinal, never per ID.
  for (int j = lane; j < begin; j += 32) mark(above, __ldg(data + j).y);
  __syncthreads();  // retire the directory before reusing banks
  if (size <= kSmall) {
    unsigned v = lane < 16 ? counts[lane] : 0;
    const int offset = __shfl_sync(kFull, scan(v) - v, w);
    for (int j = lane; j < end - begin; j += 32) {
      uint2 point = __ldg(data + begin + j);
      keys[offset + j] = point.x;
      which[offset + j] = point.y;
    }
    __syncthreads();
    small_pivot(keys, size, kth, &pivot);
    __syncthreads();
    if (t < size) {
      unsigned k = keys[t];
      if (k >= pivot) mark(k == pivot ? equal : above, which[t]);
    }
  } else {
    unsigned p = large_pivot(data, begin, end, kth, banks, counts, state);
    for (int j = begin + lane; j < end; j += 32) {
      const uint2 point = __ldg(data + j);
      if (point.x >= p) mark(point.x == p ? equal : above, point.y);
    }
  }
  __syncthreads();
  // Packed CTA scan over ascending ordinal words: low half = strict, high
  // half = ties. Only the earliest equal ordinals may fill the suffix.
  unsigned gt = above[t], eq = equal[t];
  unsigned local = __popc(gt) | (__popc(eq) << 16), inclusive = scan(local);
  if (lane == 31) counts[w] = inclusive;
  __syncthreads();
  if (w == 0) {
    unsigned v = lane < 16 ? counts[lane] : 0;
    unsigned u = scan(v);
    __syncwarp();
    if (lane < 16) counts[lane] = u;
  }
  __syncthreads();
  unsigned off = inclusive - local + (w ? counts[w - 1] : 0u);
  unsigned strict = counts[15] & 65535u;
  if (strict >= kTop || strict + (counts[15] >> 16) < kTop) {
    // Impossible for a complete directory, even if every logical ID is bad.
    // No host fault mailbox or rank-local retry in a captured TP graph.
    __trap();
    return;
  }
  place(ord, gt, off & 65535u, strict);
  place(ord, eq, strict + (off >> 16), kTop);
  __syncthreads();
  out[t] = candidate_position(list + row * kCandidateBlocks, n, ord[t]);
}

}  // namespace mla_orbit
}  // namespace

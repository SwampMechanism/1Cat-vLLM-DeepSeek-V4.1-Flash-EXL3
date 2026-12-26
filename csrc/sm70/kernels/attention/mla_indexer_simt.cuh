// SPDX-License-Identifier: Apache-2.0
// Causal MLA indexer: shared address/mask rules and small-row SIMT scoring.
#pragma once

#include "kernels/attention/mla_common.cuh"
#include "kernels/attention/mla_history.cuh"

namespace {
constexpr int kIndexDim = 128;

bool valid_index_score(const OnecatMlaIndexPartialDesc& d) {
  return d.q_idx_fp16 && d.k_idx_cache_fp16 && d.q_weights_fp32 &&
         d.block_table && d.token_to_seq && d.positions && d.out_scores &&
         d.page_size_comp > 0 && d.max_blocks_per_seq > 0 &&
         (d.ratio == 1 || d.ratio == 2) &&
         onecat::mla_history::valid(d.history, d.k_idx_cache_fp16,
                                    d.page_size_comp, kIndexDim);
}

__device__ __forceinline__ int32_t index_cap(int32_t pages, int32_t rows,
                                             int32_t max_comp_len) {
  const int64_t capacity = static_cast<int64_t>(pages) * rows;
  return capacity < max_comp_len ? static_cast<int32_t>(capacity) : max_comp_len;
}

__device__ __forceinline__ int32_t index_visible(int32_t seq, int32_t pos,
                                                 int32_t ratio, int32_t cap) {
  if (seq < 0 || pos < 0) return 0;
  const uint32_t n = (static_cast<uint32_t>(pos) + 1u) / ratio;
  return n < static_cast<uint32_t>(cap) ? static_cast<int32_t>(n) : cap;
}

// Only the first of the 16 lanes staging a key publishes its validity.
template <bool MayBePacked = true>
__device__ __forceinline__ uint4 index_key8(
    const OnecatMlaHistory& history, const __half* cache, const int32_t* blocks,
    int rows, int col, int visible, int d, uint8_t* valid) {
  const __half* key = nullptr;
  if (col < visible) {
    const int page = col / rows;
    key = onecat::mla_history::row_ptr(history, cache, __ldg(blocks + page),
                                       rows, col - page * rows, kIndexDim);
  }
  if (d == 0) *valid = key != nullptr;
  return key ? onecat::mla_history::load8(key, d, kIndexDim,
                                          MayBePacked && history.packed != 0)
             : make_uint4(0u, 0u, 0u, 0u);
}

#if defined(ONECAT_TARGET_FAST) && ONECAT_TARGET_FAST
// The scalar scorer below eight rows is *not* interchangeable with HMMA.
// Keep its 128 ordered FMAs, eight heads in adjacent pairs and left-to-right
// sum of four FP32 partials. Only move the lossless half -> float conversions
// to staging and reuse a K tile across queries of the same sequence.
constexpr int kVerifyRows = 6;
constexpr int kVerifyThreads = kVerifyRows * 64;
constexpr int kVerifyTiles = 2 * 80;  // Two resident CTAs per V100 SM.
constexpr int kVerifyQRowBytes = 8 * kIndexDim * sizeof(__half);
constexpr int kVerifyPacketRowBytes = kVerifyQRowBytes + 8 * sizeof(float);

bool reuse_index_keys(const OnecatMlaIndexPartialDesc& d) {
  // Limit this experiment to long TP4 FP16 score strides. The lower bound
  // supplies at least two waves of 80 tiles; live lengths are device data.
  return d.idx_heads == 8 && (d.num_rows == 5 || d.num_rows == 6) &&
         d.history.shards == 4 && !d.history.packed &&
         d.max_comp_len >= 8192 && d.max_comp_len <= (1 << 20);
}

__device__ __forceinline__ float4 index_expand4(uint32_t lo, uint32_t hi) {
  const float2 a = __half22float2(*reinterpret_cast<const half2*>(&lo));
  const float2 b = __half22float2(*reinterpret_cast<const half2*>(&hi));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float index_dot4(float4 q, float4 k, float acc) {
  acc = fmaf(q.x, k.x, acc);
  acc = fmaf(q.y, k.y, acc);
  acc = fmaf(q.z, k.z, acc);
  return fmaf(q.w, k.w, acc);
}

// Four dense 32-key tiles contribute eight keys each to one owner tile.
// Keep j and j+16 on the same two dot/weight expressions as dense verify,
// even if nvcc contracts a different product in the two head-pair sums.
template <bool Decode>
__device__ __forceinline__ int verify_stripe_column(int j) {
  // One-row dense SIMT pairs columns j and j+32 in a 64-key tile.
  // Each owner keeps 8 keys from each half of two such tiles. Preserve
  // the half (which weighted expression) while packing into 32 lanes.
  if constexpr (Decode) return ((j & 8) << 1) | ((j & 16) >> 1) | (j & 7);
  const int tile = (j >> 2) & 3;
  return tile * 8 + ((j & 16) >> 2) + (j & 3);
}

// Owner admission guarantees unpacked local keys, TP4 and page size 8 or 16.
// For logical column 4*c + rank the local offset is c % (page_size/4).
// The last tile can be partial; do not even fetch a page outside the live span.
__device__ __forceinline__ uint4 owner_key8(const OnecatMlaIndexPartialDesc& d,
                                           const int32_t* blocks, int c, int limit,
                                           int part, uint8_t* valid) {
  const int shift = d.page_size_comp == 16 ? 2 : 1;
  const int pb = c < limit ? __ldg(blocks + (c >> shift)) : -1;
  const bool ok = unsigned(pb) < unsigned(d.history.blocks);
  if (!part) *valid = ok;
  if (!ok) return make_uint4(0, 0, 0, 0);
  const uint64_t row = (uint64_t(pb) << shift) + (c & ((1 << shift) - 1));
  return __ldg(static_cast<const uint4*>(d.k_idx_cache_fp16) + row * 16 + part);
}

// Keep the dense instantiation as the differential reference. Only the
// strictly gated local-stripe call may specialize device address arithmetic.
template <bool LocalStripe = false, bool Decode = false>
__global__ __launch_bounds__(Decode ? 256 : kVerifyThreads, 2) void v41_mla_index_score_verify_kernel(
    const __grid_constant__ OnecatMlaIndexPartialDesc d) {
  static_assert(!Decode || LocalStripe);
  // Decode shares one local K load across the four gathered query ranks,
  // NOT four tokens. The descriptor, positions and table still have one row.
  constexpr int kRows = Decode ? 4 : kVerifyRows;
  __shared__ float4 qs[kRows][8][32];
  __shared__ float4 ks[32][33];
  __shared__ float partial[kRows][4][32];
  __shared__ int2 span[kRows];
  __shared__ uint8_t valid[32];

  const int tid = threadIdx.x, row = tid / 64, t = tid % 64;
  const int pair = t / 16, j = t % 16;
  // grid.y = 1: ordinary dense verify. grid.y = 4: one plane per gathered
  // Q rank, all reading this KV owner's stripe. The generic instantiation
  // can score the same four planes for a raw FP32 differential in the test.
  const bool owned = LocalStripe || gridDim.y == 4;
  const int rows = Decode ? 4 : d.num_rows;
  const int token = Decode ? 0 : row;
  const int plane = Decode ? 0 : int(blockIdx.y) * d.num_rows;
  const int packet_offset = (Decode ? row : plane) * kVerifyPacketRowBytes;
  const int width = owned ? d.max_comp_len / 4 : d.max_comp_len;
  const int first = blockIdx.x * 32;
  const int cap = index_cap(d.max_blocks_per_seq, d.page_size_comp, d.max_comp_len);
  int visible = 0;
  float w0 = 0.f, w1 = 0.f;
  if (row < rows) {
    int seq = __ldg(d.token_to_seq + token);
    visible = index_visible(seq, __ldg(d.positions + token), d.ratio, cap);
    if (owned) {
      // Count columns 4*i + rank AFTER causal compression. Only table row
      // zero exists for B1. Mask dummy rows without breaking K reuse.
      visible = seq == 0 ? (visible + 3 - d.history.rank) / 4 : 0;
      seq = 0;
    }
    if (!t) span[row] = make_int2(seq, visible);
    if (first < visible) {
      const auto* q = static_cast<const uint2*>(d.q_idx_fp16) +
                      packet_offset / sizeof(uint2) + token * 256;
#pragma unroll
      for (int i = t; i < 256; i += 64) {
        const uint2 v = __ldg(q + i);
        qs[row][i / 32][i % 32] = index_expand4(v.x, v.y);
      }
      const float* w = d.q_weights_fp32 + packet_offset / sizeof(float) + token * 8 + pair * 2;
      w0 = __ldg(w);
      w1 = __ldg(w + 1);
    }
    // Partition the masked suffix separately from the live 32-key tiles.
    // This includes every column for negative sequences/positions on replay.
    auto* out = static_cast<float*>(d.out_scores) + (plane + row) * width;
    for (int col = visible + int(blockIdx.x) * 64 + t; col < width;
         col += int(gridDim.x) * 64) {
      out[col] = 0.f;
    }
  }
  __syncthreads();

  // Neither batch identity nor increasing positions are guaranteed by the
  // descriptor. Split runs on device; never use one request's pages for another.
  for (int begin = 0; begin < rows;) {
    const int seq = span[begin].x;
    int end = begin + 1, limit = span[begin].y;
    while (end < rows && span[end].x == seq) {
      limit = max(limit, span[end].y);
      ++end;
    }
    const bool member = row >= begin && row < end;
    begin = end;
    if (first >= limit) continue;
    const auto* blocks = d.block_table + int64_t(seq) * d.max_blocks_per_seq;
    for (int base = first; base < limit; base += int(gridDim.x) * 32) {
      for (int i = tid; i < 32 * 16; i += kRows * 64) {
        const int key = i / 16, part = i % 16;
        uint4 v;
        if constexpr (LocalStripe) {
          v = owner_key8(d, blocks, base + verify_stripe_column<Decode>(key), limit, part, &valid[key]);
        } else {
          const int col = owned ? 4 * (base + verify_stripe_column<false>(key)) + d.history.rank
                                : base + key;
          v = index_key8<false>(
              d.history, static_cast<const half*>(d.k_idx_cache_fp16), blocks,
              d.page_size_comp, col, owned ? 4 * limit : limit, part * 8, &valid[key]);
        }
        ks[key][2 * part] = index_expand4(v.x, v.y);
        ks[key][2 * part + 1] = index_expand4(v.z, v.w);
      }
      __syncthreads();

      if (member && base < visible) {
        float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
        // Expose the next shared loads to the scheduler. Never split an
        // accumulator: each chain still contains the same 128 ordered FMAs.
#pragma unroll (LocalStripe ? 4 : 1)
        for (int i = 0; i < 32; ++i) {
          const float4 k0 = ks[j][i], k1 = ks[j + 16][i];
          const float4 q0 = qs[row][pair * 2][i], q1 = qs[row][pair * 2 + 1][i];
          a00 = index_dot4(q0, k0, a00);
          a01 = index_dot4(q0, k1, a01);
          a10 = index_dot4(q1, k0, a10);
          a11 = index_dot4(q1, k1, a11);
        }
        partial[row][pair][j] = fmaxf(a00, 0.f) * w0 + fmaxf(a10, 0.f) * w1;
        partial[row][pair][j + 16] = fmaxf(a01, 0.f) * w0 + fmaxf(a11, 0.f) * w1;
      }
      __syncthreads();
      const int dst = base + (owned ? verify_stripe_column<Decode>(t) : t);
      if (member && t < 32 && dst < visible) {
        auto* out = static_cast<float*>(d.out_scores) + (plane + row) * width;
        out[dst] = valid[t] ? (((partial[row][0][t] + partial[row][1][t]) +
                                partial[row][2][t]) + partial[row][3][t])
                            : 0.f;
      }
      __syncthreads();  // Protect both partials and validity on tile/run changes.
    }
  }
}
#endif
}  // namespace

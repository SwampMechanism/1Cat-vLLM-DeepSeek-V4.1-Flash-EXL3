// SPDX-License-Identifier: Apache-2.0
// B1 Markov top-1: four independent rows, one packed XOR reduction tree.
#pragma once

#include "kernels/common/sm70_common.cuh"

namespace onecat::sm70::markov_tile4 {

// Same eight FP32 FMAs as mk_dot8_f32, stopping before the warp sum.
__device__ __forceinline__ float lane_dot(uint4 w, float4 lo, float4 hi) {
  float a, b;
  bf16x2_to_f32x2(w.x, a, b);
  float d = __fmaf_rn(a, lo.x, 0.0f);
  d = __fmaf_rn(b, lo.y, d);
  bf16x2_to_f32x2(w.y, a, b);
  d = __fmaf_rn(a, lo.z, d);
  d = __fmaf_rn(b, lo.w, d);
  bf16x2_to_f32x2(w.z, a, b);
  d = __fmaf_rn(a, hi.x, d);
  d = __fmaf_rn(b, hi.y, d);
  bf16x2_to_f32x2(w.w, a, b);
  d = __fmaf_rn(a, hi.z, d);
  return __fmaf_rn(b, hi.w, d);
}

// For each pair (i, i^Bit), i with Bit clear, compute a[i]+a[i^Bit]
// in i and b[i]+b[i^Bit] in i^Bit. Each lane sends the row it won't keep.
// Both results have the original lane-zero tree's low-before-high order.
template <int Bit>
__device__ __forceinline__ float fold(float a, float b, int lane) {
  const bool upper = (lane & Bit) != 0;
  const float peer = __shfl_xor_sync(0xffffffffu, upper ? a : b, Bit);
  return __fadd_rn(upper ? peer : a, upper ? b : peer);
}

__device__ __forceinline__ void consider(float v, int32_t id, float& best,
                                         int32_t& token) {
  // Ordered comparison: skip NaN, but a real -inf beats the INT_MAX sentinel.
  if (v > best || (v == best && id < token)) {
    best = v;
    token = id;
  }
}

// Eight whole warps per CTA. Leave 0..3 rows for the original scalar loop;
// never round a load up into another CTA, step or shard. Only lane 0's pair
// is consumed by that loop and the unchanged CTA reduction.
__device__ __forceinline__ int32_t scan(
    const uint16_t* head, const __half* logits, const float* emb,
    int32_t vocab_start, int32_t begin, int32_t end, int32_t stride,
    int warp, int lane, float& best, int32_t& token) {
  const int32_t tiles = (end - begin) / 4;
  const int32_t tail = begin + tiles * 4;
  if (warp >= tiles) return tail;

  // Stride-9 SMEM isn't float4-aligned. Read once, not once per vocab row.
  const float4 lo = make_float4(emb[0], emb[1], emb[2], emb[3]);
  const float4 hi = make_float4(emb[4], emb[5], emb[6], emb[7]);
#pragma unroll 1
  for (int32_t t = warp; t < tiles; t += 8) {
    // Only the row addresses change. Each 512-byte row is still loaded
    // by one entire warp, and the logit and returned ID use the same stride.
    const int32_t row = begin + 4 * t * stride;
    const int32_t v = row + (lane >> 3) * stride;
    const uint4* w = reinterpret_cast<const uint4*>(
                         head + static_cast<int64_t>(row) * 256) + lane;
    const uint4 w0 = __ldcs(w);
    const uint4 w1 = __ldcs(w + 32 * stride);
    const uint4 w2 = __ldcs(w + 64 * stride);
    const uint4 w3 = __ldcs(w + 96 * stride);
    const float base = __half2float(__ldg(logits + v));

    // XOR 16 selects rows 0/2 and 1/3; XOR 8 selects even/odd. Now each
    // eight-lane segment owns one row and XOR 4,2,1 cannot cross segments.
    const float even = fold<16>(lane_dot(w0, lo, hi), lane_dot(w2, lo, hi), lane);
    const float odd = fold<16>(lane_dot(w1, lo, hi), lane_dot(w3, lo, hi), lane);
    float dot = fold<8>(even, odd, lane);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
    }
    consider(__fadd_rn(base, dot), vocab_start + v, best, token);
  }

  // Merge leaders 0,8,16,24 just once per warp, not once per tile.
#pragma unroll
  for (int off = 16; off >= 8; off >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, best, off);
    const int32_t id = __shfl_xor_sync(0xffffffffu, token, off);
    consider(other, id, best, token);
  }
  return tail;
}

}  // namespace onecat::sm70::markov_tile4

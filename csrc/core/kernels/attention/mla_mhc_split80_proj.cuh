// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Split-80 projection and square-norm partials. Included in the dispatch TU.
#pragma once

__global__ __launch_bounds__(256, 4) void v41_mhc_proj_norm_split80_k20480_kernel(
    const float* __restrict__ hidden_fp32, const __half* __restrict__ fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens) {
  __shared__ float4 s_x[8][64];

  const int32_t split = static_cast<int32_t>(blockIdx.x);
  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t bm = min(8, num_tokens - tok_base);
  if (bm <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (warp < bm) {
    const int32_t tok = tok_base + warp;
    const float4* x4 =
        reinterpret_cast<const float4*>(hidden_fp32 + static_cast<int64_t>(tok) * 20480) +
        split * 64;
    const float4 xv0 = __ldg(x4 + lane);
    const float4 xv1 = __ldg(x4 + lane + 32);
    s_x[warp][lane] = xv0;
    s_x[warp][lane + 32] = xv1;
    float sq = fmaf(xv0.x, xv0.x, fmaf(xv0.y, xv0.y, fmaf(xv0.z, xv0.z, xv0.w * xv0.w)));
    sq = fmaf(xv1.x, xv1.x, fmaf(xv1.y, xv1.y, fmaf(xv1.z, xv1.z, fmaf(xv1.w, xv1.w, sq))));
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    }
    if (lane == 0) {
      partials_fp32[(static_cast<int64_t>(tok) * 25 + 24) * 80 + split] = sq;
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int32_t c = warp * 3 + r;
    const uint2* w4 =
        reinterpret_cast<const uint2*>(fn_fp16 + static_cast<int64_t>(c) * 20480) +
        split * 64;
    const uint2 wu0 = __ldg(w4 + lane);
    const uint2 wu1 = __ldg(w4 + lane + 32);
    const float2 wa0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.x));
    const float2 wb0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.y));
    const float2 wa1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.x));
    const float2 wb1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.y));
    for (int m = 0; m < bm; ++m) {
      const float4 xv0 = s_x[m][lane];
      const float4 xv1 = s_x[m][lane + 32];
      float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
      d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
      }
      if (lane == 0) {
        partials_fp32[(static_cast<int64_t>(tok_base + m) * 25 + c) * 80 + split] = d;
      }
    }
  }
}

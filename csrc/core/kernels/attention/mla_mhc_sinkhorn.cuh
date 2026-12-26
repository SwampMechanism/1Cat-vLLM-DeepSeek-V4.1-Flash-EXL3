// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

// Keep the arithmetic policy independent of how many slices consume the
// partials. Wave26 and its cold-capture control must normalize identically.
namespace onecat::mla_detail {
static __device__ __forceinline__ float mhc_div(float a, float b) {
#ifdef ONECAT_MHC_WAVE26
  return a / b;
#else
  return __fdividef(a, b);
#endif
}

// Every lane participates. Only the first 4x4 tile has active coefficients.
static __device__ __forceinline__ float mhc_balance(float v, int lane, float eps, int iters) {
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (mhc_div(v, rsum) + eps) : 0.0f;

  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? mhc_div(v, csum + eps) : 0.0f;

  for (int it = 1; it < iters; ++it) {
    float rs = v;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    v = (lane < 16) ? mhc_div(v, rs + eps) : 0.0f;

    float cs = v;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    v = (lane < 16) ? mhc_div(v, cs + eps) : 0.0f;
  }
  return v;
}
}  // namespace onecat::mla_detail

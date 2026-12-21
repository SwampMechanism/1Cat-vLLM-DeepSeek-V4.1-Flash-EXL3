// SPDX-License-Identifier: Apache-2.0
// Lab only. Derived from kernels/attention/mla_mhc_split80.cu (1Cat-vLLM).
#pragma once

constexpr int kWaveThreads = 26 * 32;

// Expand the second XOR's operand, NOT the association of the additions.
// For lane i, the other pair starts at i^2D; its second lane is i^2D^D.
template <int D>
__device__ __forceinline__ float wave_sum4(float v) {
  static_assert(D == 1 || D == 4);
  const float x1 = __shfl_xor_sync(0xffffffffu, v, D);
  const float x2 = __shfl_xor_sync(0xffffffffu, v, 2 * D);
  const float x3 = __shfl_xor_sync(0xffffffffu, v, 3 * D);
  return (v + x1) + (x2 + x3);
}

__global__ __launch_bounds__(kWaveThreads, 1) void mhc30_wave26_kernel(
    const float* __restrict__ partials_fp32,
    const float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ collapse_out_fp16,
    const float* __restrict__ scale_fp32, const float* __restrict__ base_fp32,
    float* __restrict__ out_pre_fp32, float* __restrict__ out_post_fp32,
    float* __restrict__ out_comb_fp32, int32_t num_tokens, float norm_eps,
    float hc_eps, int32_t sinkhorn_iters) {
  __shared__ float s_m[26];
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;

  // Exactly one warp for each of the 24 projections and two square sums.
  const float* row = partials_fp32 + (tok * 26 + warp) * 80;
  const float a = __ldg(row + lane), b = __ldg(row + lane + 32);
  const float tail = lane < 16 ? __ldg(row + lane + 64) : 0.0f;
  const int ch = warp == 0 ? 8 + (lane & 15) : (lane & 7);
  float scale = 0.0f, bias = 0.0f;
  if (warp < 2) {
    scale = __ldg(scale_fp32 + (warp == 0 ? 2 : ch >> 2));
    bias = __ldg(base_fp32 + ch);
  }
  float s = a + b;
  if (lane < 16) s += tail;  // No extra +0 for the other lanes.
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, mask);
  }
  if (lane == 0) s_m[warp] = s;
  __syncthreads();

  if (warp >= 2) {
    const float inv_c = rsqrtf(s_m[25] / 5120.0f + norm_eps);
    const float4* c4 = reinterpret_cast<const float4*>(collapse_cbuf_fp32 + tok * 5120);
    const uint2* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
    uint2* o2 = reinterpret_cast<uint2*>(collapse_out_fp16 + tok * 5120);
#pragma unroll
    for (int offset = 0; offset < 1280; offset += kWaveThreads - 64) {
      const int i = tid - 64 + offset;
      if (i >= 1280) continue;
      const float4 v = __ldg(c4 + i);
      const uint2 wu = __ldg(w2 + i);
      const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
      const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
      const half2 h0 = __floats2half2_rn(v.x * inv_c * wa.x, v.y * inv_c * wa.y);
      const half2 h1 = __floats2half2_rn(v.z * inv_c * wb.x, v.w * inv_c * wb.y);
      o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1));
    }
    return;
  }

  const float inv_rms = rsqrtf(s_m[24] / 20480.0f + norm_eps);
  float v = (s_m[ch] * inv_rms) * scale + bias;
  if (warp == 1) {
    const float sig = v41_sigmoid_f32(v);
    if (lane < 4) out_pre_fp32[tok * 4 + lane] = sig + hc_eps;
    if (lane >= 4 && lane < 8) out_post_fp32[tok * 4 + lane - 4] = 2.0f * sig;
    return;
  }

  // Both half-warps have the same 4x4 tile. All XOR masks are <16.
  // No lane predicates on the dependent chain of 40 precise divisions.
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
  v = expf(v - rmax);
  v = v / wave_sum4<1>(v) + hc_eps;
  v = v / (wave_sum4<4>(v) + hc_eps);
  for (int it = 1; it < sinkhorn_iters; ++it) {
    v = v / (wave_sum4<1>(v) + hc_eps);
    v = v / (wave_sum4<4>(v) + hc_eps);
  }
  if (lane < 16) out_comb_fp32[tok * 16 + lane] = v;
}

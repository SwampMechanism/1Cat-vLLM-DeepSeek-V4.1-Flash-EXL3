// SPDX-License-Identifier: Apache-2.0
// Split-K fill/hit variants and the matching inverse-RoPE combine. Preserve
// the ordinary HMMA reduction order and keep its dispatch independent.
#pragma once

#include "kernels/attention/mla_attn_cache.cuh"

namespace onecat::mla_reuse {
namespace {
namespace cache = onecat::mla_cache;

// Two 128-column slices of Q, full K/V, two score tiles and P. PV's store
// scratch aliases the dead Q tile after the score and softmax barriers.
constexpr int kHitSmem = sizeof(half) * (16 * 264 + 32 * 520 + 16 * 40) +
                         sizeof(float) * (2 * 16 * 40);
static_assert(kHitSmem == 48128);

// Decode Volta WMMA Split-K MLA Attention (H=16, D=512, KC=32, 8 warps = 256).
template <bool Fill, bool Compact = false>
__global__ __launch_bounds__(256) void mla3_split(
    const __grid_constant__ OnecatMlaAttnDesc args, __half* __restrict__ opart,
    float* __restrict__ mpart, float* __restrict__ lpart,
    half* __restrict__ rows, unsigned* __restrict__ masks) {
  using namespace nvcuda;
  const auto* q_fp16 = static_cast<const half*>(args.q_fp16);
  const int num_tokens = args.num_tokens;
  const float softmax_scale = args.softmax_scale;
  constexpr int H = 16;
  constexpr int D = 512;
  constexpr int KC = 32;
  constexpr int DEC_WARPS = 8;
  static_assert(!Fill || !Compact);
  constexpr int DK = Compact ? 128 : D / 2;
  constexpr int QLD = 2 * DK + 8;
  constexpr int KLD = D + 8;
  constexpr int SLD = KC + 8;
  constexpr int PLD = KC + 8;
  constexpr size_t Q_OFF = 0;
  constexpr size_t K_OFF = Q_OFF + sizeof(half) * H * QLD;
  constexpr size_t S_OFF = K_OFF + sizeof(half) * KC * KLD;
  constexpr size_t P_OFF = S_OFF + sizeof(float) * 2 * H * SLD;
  constexpr size_t T_OFF = P_OFF + sizeof(half) * H * PLD;

  extern __shared__ __align__(128) unsigned char dsm[];
  half* qs = reinterpret_cast<half*>(dsm + Q_OFF);
  half* ks = reinterpret_cast<half*>(dsm + K_OFF);
  float* sc = reinterpret_cast<float*>(dsm + S_OFF);
  half* ps = reinterpret_cast<half*>(dsm + P_OFF);
  static_assert(!Compact || (T_OFF == kHitSmem && K_OFF >= DEC_WARPS * 256 * sizeof(float)));
  float* stage = reinterpret_cast<float*>(dsm + (Compact ? Q_OFF : T_OFF));
  __shared__ unsigned live_mask;
  __shared__ int window_left;
  __shared__ const half* srcs[KC];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t chunk = static_cast<int32_t>(blockIdx.y);
  const int32_t nchunk = static_cast<int32_t>(gridDim.y);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Only the planning warp needs the slot lookup and ring modulo. Empty
  // splits (including graph padding) produce the same mask as an invalid page.
  if (warp == 0) {
    const auto keys = cache::query_keys(args, tok, __ldg(args.positions + tok));
    const int k0 = chunk * KC;
    const int k = k0 + lane;
    const int ordinal = k - keys.win_count;
    unsigned* valid = masks + tok * nchunk + chunk;
    const half* src = nullptr;
    if constexpr (Fill) {
      src = cache::key_ptr(args, keys, k);
      // Always overwrite, including window-only, all-hole and padded CTAs.
      const unsigned bits = __ballot_sync(0xFFFFFFFFu, ordinal >= 0 && src != nullptr);
      if (lane == 0) *valid = bits;
    } else if (ordinal < 0) {
      src = cache::key_ptr(args, keys, k);  // this layer's ring, never cached
    } else if (k < keys.total && ((__ldg(valid) >> lane) & 1u)) {
      src = rows + (tok * 512 + ordinal) * D;
    }
    srcs[lane] = src;
    const unsigned m = __ballot_sync(0xFFFFFFFFu, src != nullptr);
    if (lane == 0) {
      live_mask = m;
      window_left = keys.win_count - k0;
    }
  }
  __syncthreads();
  const unsigned lm = live_mask;
  if (lm == 0u) {
    if (tid < H) {
      mpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = -1e30f;
      lpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + tid] = 0.0f;
    }
    return;
  }

  const half* qt = q_fp16 + static_cast<size_t>(tok) * H * D;
  uint4 later[2];
  if constexpr (Compact) {
    // Stage [0,128) and [256,384); hold the other two slices in registers.
    const int c = lane * 8;
    const int d = c < DK ? c : c + DK;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int h = warp + i * DEC_WARPS;
      const half* src = qt + h * D + d;
      later[i] = __ldg(reinterpret_cast<const uint4*>(src + DK));
      *reinterpret_cast<uint4*>(qs + h * QLD + c) = __ldg(reinterpret_cast<const uint4*>(src));
    }
    cache::stage_rows<true, false, 8>(ks, srcs, window_left);
  } else {
    for (int i = tid; i < H * (D / 8); i += 256) {
      const int h = i / (D / 8);
      const int c = (i % (D / 8)) * 8;
      *reinterpret_cast<uint4*>(qs + h * QLD + c) =
          __ldg(reinterpret_cast<const uint4*>(qt + h * D + c));
    }
    cache::stage_tile<true>(ks, srcs, window_left, args.history.packed != 0);
  }
  __syncthreads();

  if constexpr (Fill) {
    // K is read-only from the staging barrier onward. Copy its original
    // uint4s, not P or a rounded partial. The next split is a later kernel.
    const int col = (tid & 63) * 8;
    for (int j = tid >> 6; j < KC; j += 4) {
      const int ordinal = j - window_left;
      if (ordinal < 0 || ((lm >> j) & 1u) == 0) continue;
      half* dst = rows + (tok * 512 + ordinal) * D + col;
      *reinterpret_cast<uint4*>(dst) =
          *reinterpret_cast<const uint4*>(ks + j * KLD + col);
    }
  }

  if constexpr (Compact) {
    const int tile = warp & 1;
    const int half_d = warp >> 1;
    // Carry one FP32 accumulator across the refill: 16 MMAs in ascending d.
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    if (warp < 4) wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int off = 0; off < D / 2; off += DK) {
      if (off != 0) {
        __syncthreads();  // all eight warps participate, including non-readers
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int h = warp + i * DEC_WARPS;
          *reinterpret_cast<uint4*>(qs + h * QLD + lane * 8) = later[i];
        }
        __syncthreads();
      }
      if (warp < 4) {
#pragma unroll 1
        for (int j = 0; j < DK; j += 16) {
          const int d = half_d * (D / 2) + off + j;
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
          wmma::load_matrix_sync(a, qs + half_d * DK + j, QLD);
          wmma::load_matrix_sync(b, ks + tile * 16 * KLD + d, KLD);
          wmma::mma_sync(acc, a, b, acc);
        }
      }
    }
    if (warp < 4) {
      wmma::store_matrix_sync(sc + half_d * H * SLD + tile * 16, acc, SLD,
                              wmma::mem_row_major);
    }
  } else if (warp < 4) {
    const int tile = warp & 1;
    const int half_d = warp >> 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll 1
    for (int d = half_d * (D / 2); d < (half_d + 1) * (D / 2); d += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
      wmma::load_matrix_sync(a, qs + d, QLD);
      wmma::load_matrix_sync(b, ks + tile * 16 * KLD + d, KLD);
      wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(sc + half_d * H * SLD + tile * 16, acc, SLD,
                            wmma::mem_row_major);
  }
  __syncthreads();

  for (int h = warp; h < H; h += DEC_WARPS) {
    const bool live = ((lm >> lane) & 1u) != 0u;
    const float raw = sc[h * SLD + lane] + sc[H * SLD + h * SLD + lane];
    const float sv = live ? (raw * softmax_scale) : -INFINITY;
    float m = sv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    }
    const float e = live ? __expf(sv - m) : 0.0f;
    float l = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
    }
    ps[h * PLD + lane] = __float2half(e);
    if (lane == 0) {
      mpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + h] = m;
      lpart[(static_cast<size_t>(tok) * nchunk + chunk) * H + h] = l;
    }
  }
  __syncthreads();

  half* o_tok = opart + (static_cast<size_t>(tok) * nchunk + chunk) * H * D;
  float* st = stage + warp * 256;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa0, pa1;
  wmma::load_matrix_sync(pa0, ps, PLD);
  wmma::load_matrix_sync(pa1, ps + 16, PLD);
#pragma unroll 1
  for (int tile = warp; tile < D / 16; tile += DEC_WARPS) {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b0, b1;
    wmma::load_matrix_sync(b0, ks + tile * 16, KLD);
    wmma::load_matrix_sync(b1, ks + 16 * KLD + tile * 16, KLD);
    wmma::mma_sync(acc, pa0, b0, acc);
    wmma::mma_sync(acc, pa1, b1, acc);
    wmma::store_matrix_sync(st, acc, 16, wmma::mem_row_major);
    __syncwarp();
#pragma unroll
    for (int i = lane; i < 128; i += 32) {
      const int row = i >> 3;
      const int col = (i & 7) * 2;
      *reinterpret_cast<half2*>(o_tok + row * D + tile * 16 + col) =
          __floats2half2_rn(st[row * 16 + col], st[row * 16 + col + 1]);
    }
    __syncwarp();
  }
}

// Decode HMMA combine + optional fused inverse tail-64 RoPE.
__global__ __launch_bounds__(128) void v41_mla_attn_hmma_dec_combine_kernel(
    const __half* __restrict__ opart, const float* __restrict__ mpart,
    const float* __restrict__ lpart, const float* __restrict__ sink,
    const float* __restrict__ cos_sin_cache,
    const int32_t* __restrict__ positions, __half* __restrict__ out_fp16,
    int32_t num_tokens, int32_t nchunk, int32_t max_position) {
  constexpr int H = 16;
  constexpr int D = 512;
  __shared__ float wsh[64];
  __shared__ float inv_l;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  if (tok >= num_tokens || h >= H) return;

  const size_t base = static_cast<size_t>(tok) * nchunk * H + h;
  if (tid < 32) {
    float M = __ldg(sink + h);
    for (int c = tid; c < nchunk; c += 32) {
      if (lpart[base + static_cast<size_t>(c) * H] > 0.0f) {
        M = fmaxf(M, mpart[base + static_cast<size_t>(c) * H]);
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      M = fmaxf(M, __shfl_xor_sync(0xFFFFFFFFu, M, o));
    }
    float L = 0.0f;
    for (int c = tid; c < nchunk; c += 32) {
      const float l = lpart[base + static_cast<size_t>(c) * H];
      const float w =
          (l > 0.0f) ? __expf(mpart[base + static_cast<size_t>(c) * H] - M)
                     : 0.0f;
      wsh[c] = w;
      L += w * l;
    }
    for (int o = 16; o > 0; o >>= 1) {
      L += __shfl_xor_sync(0xFFFFFFFFu, L, o);
    }
    if (tid == 0) inv_l = 1.0f / (L + __expf(__ldg(sink + h) - M));
  }
  __syncthreads();

  const float inv = inv_l;
  const int d = tid * 4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int c = 0; c < nchunk; ++c) {
    const float w = wsh[c];
    if (w == 0.0f) continue;
    const uint2 v = *reinterpret_cast<const uint2*>(
        opart + ((static_cast<size_t>(tok) * nchunk + c) * H + h) * D + d);
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    a0 = fmaf(w, f0.x, a0);
    a1 = fmaf(w, f0.y, a1);
    a2 = fmaf(w, f1.x, a2);
    a3 = fmaf(w, f1.y, a3);
  }

  float v0 = a0 * inv;
  float v1 = a1 * inv;
  float v2 = a2 * inv;
  float v3 = a3 * inv;
  if (cos_sin_cache != nullptr && d >= D - 64) {
    v0 = __half2float(__float2half_rn(v0));
    v1 = __half2float(__float2half_rn(v1));
    v2 = __half2float(__float2half_rn(v2));
    v3 = __half2float(__float2half_rn(v3));
    const int32_t rp = max_position == ONECAT_MLA_ROPE_STEP
                           ? tok : max(0, min(__ldg(positions + tok), max_position - 1));
    const float* cs = cos_sin_cache + static_cast<int64_t>(rp) * 64;
    const int p0 = (d - (D - 64)) >> 1;
    const int p1 = p0 + 1;
    const float c0 = __ldg(cs + p0), s0 = -__ldg(cs + 32 + p0);
    const float c1 = __ldg(cs + p1), s1 = -__ldg(cs + 32 + p1);
    const float r0 = v0 * c0 - v1 * s0;
    const float r1 = v0 * s0 + v1 * c0;
    const float r2 = v2 * c1 - v3 * s1;
    const float r3 = v2 * s1 + v3 * c1;
    v0 = r0;
    v1 = r1;
    v2 = r2;
    v3 = r3;
  }
  const size_t out_off =
      (cos_sin_cache != nullptr)
          ? ((static_cast<size_t>(h >> 3) * num_tokens + tok) * 8 + (h & 7)) * D + d
          : (static_cast<size_t>(tok) * H + h) * D + d;
  auto* output = reinterpret_cast<half2*>(out_fp16 + out_off);
  output[0] = __floats2half2_rn(v0, v1);
  output[1] = __floats2half2_rn(v2, v3);
}

}  // namespace
}  // namespace onecat::mla_reuse

// SPDX-License-Identifier: Apache-2.0
// Plain, bias-free, single-weight QPN8 projections with FP32 32x32 scales.
// Private to the small-M launcher and grouped projections. No workspace.
#pragma once

#include "../common/sm70_common.cuh"

namespace onecat::sm70::target12_fp8 {
namespace {

// QPN8 stores the even and odd bytes of a K8 separately. Put each byte
// directly in the high byte of its half: the sign is already in place. The
// remaining seven bits shift right by ONE, giving exactly E4M3 / 256, even
// for subnormals. The masks discard the two don't-care low bytes of PRMT.
template <int I>
__device__ __forceinline__ unsigned pair_bits(unsigned even, unsigned odd) {
  const unsigned p = __byte_perm(even, odd, 0x4400u + 0x1111u * I);
  return (p & 0x80008000u) | ((p >> 1) & 0x3f803f80u);
}

__device__ __forceinline__ void mma16(MmaAcc8& b, uint4 q, const uint4* a) {
  const uint4 lo = __ldg(a), hi = __ldg(a + 1);
  b.mma(lo.x, lo.y, pair_bits<0>(q.x, q.y), pair_bits<1>(q.x, q.y));
  b.mma(lo.z, lo.w, pair_bits<2>(q.x, q.y), pair_bits<3>(q.x, q.y));
  b.mma(hi.x, hi.y, pair_bits<0>(q.z, q.w), pair_bits<1>(q.z, q.w));
  b.mma(hi.z, hi.w, pair_bits<2>(q.z, q.w), pair_bits<3>(q.z, q.w));
}

// One lookahead packet spans the entire scale block. In particular, there
// is no loop over K16 with a runtime scale-boundary test or division.
struct Packet {
  uint4 lo, hi;

  __device__ __forceinline__ void read(const uint4* q) {
    lo = __ldcs(q);
    hi = __ldcs(q + 32);
  }

  __device__ __forceinline__ MmaAcc8 dot(const uint4* a) const {
    MmaAcc8 b;
    b.zero();
    mma16(b, lo, a);
    mma16(b, hi, a + 2);
    return b;
  }
};

template <int Count, int Stride, class Emit>
__device__ __forceinline__ void blocks(const uint4* q, const uint4* a,
                                       int kb, Emit emit) {
  static_assert(Count > 0);
  Packet cur;
  cur.read(q + kb * 64);
#pragma unroll 2
  for (int i = 0; i < Count - 1; ++i) {
    Packet next;
    next.read(q + (kb + Stride) * 64);
    emit(i, cur.dot(a + kb * 4));
    cur = next;
    kb += Stride;
  }
  emit(Count - 1, cur.dot(a + kb * 4));
}

// Each quadpair owns eight columns. Warp Y and quadpairs above the
// subtile width take independent K slices of the SAME output columns.
template <int Cols>
struct Tile {
  static_assert(Cols == 8 || Cols == 16 || Cols == 32);
  static constexpr int kQuads = Cols / 8;
  const int lane, warp, qp, slot, col, mapped, out;

  __device__ __forceinline__ Tile()
      : lane(threadIdx.x), warp(threadIdx.y), qp((lane >> 2) & 3),
        slot(warp * (32 / Cols) + qp / kQuads),
        col((qp % kQuads) * 8 + (lane & 2)),
        mapped((lane & 19) | ((qp % kQuads + int(blockIdx.x) * kQuads) << 2)),
        out(int(blockIdx.y) * 32 + int(blockIdx.x) * Cols) {}
};

__device__ __forceinline__ void store_row(float* dst, int c, float x0,
                                           float x1, float x4, float x5) {
  *reinterpret_cast<float2*>(dst + c) = make_float2(x0, x1);
  *reinterpret_cast<float2*>(dst + (c ^ 4)) = make_float2(x4, x5);
}

// The final sum is deliberately serial, including the initial add to +0.
// A tree reduction, or even changing the number of splits, is not equivalent.
template <int Cols, int Split, bool Permuted = false>
__device__ __forceinline__ half reduce(const float* p, int col) {
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < Split; ++s) {
    const int slot = Permuted ? (s % 8) * 2 + s / 8 : s;
    sum = __fadd_rn(sum, p[slot * Cols + col]);
  }
  return __float2half_rn(sum);
}

#if defined(ONECAT_TARGET12_FP8) && ONECAT_TARGET12_FP8
// Narrow N, long K: the old grid has only 32..80 CTAs of eight warps.
// Parallelize the independent *unscaled* K32 dots within each of the 16
// original splits, NOT the chain of scaled FMAs. Each producer keeps only
// row 0 of the warp fragment. One thread per (split,column) then replays
// the original chain from shared memory. No extra kernel or global partials.
template <int K, int Cols, int Producers>
__global__ __launch_bounds__(Cols * 16 * Producers, 1)
    void target12_fp8_m1_long_sm70_kernel(const uint4* __restrict__ a,
                                         const uint4* __restrict__ codes,
                                         const float* __restrict__ scales,
                                         half* __restrict__ out) {
  constexpr int width = 16 * Cols;
  static_assert(width * Producers >= K / 32);  // one scale per loader thread
  constexpr int steps = K / (32 * 16);
  constexpr int count = steps / Producers;
  static_assert(K % (32 * 16 * Producers) == 0 && width * Producers <= 1024);
  __shared__ alignas(8) float dots[steps][width];
  __shared__ float sc[K / 32];
  __shared__ float partial[width];
  const Tile<Cols> t{};
  const int tid = t.warp * 32 + t.lane;
  const int split = t.slot % 16;
  const int first = (t.slot / 16) * count;
  const int tile = blockIdx.y;
  const uint4* q = codes + tile * (K / 16) * 32 + t.mapped;
  if (tid < K / 32) sc[tid] = __ldg(scales + tile * (K / 32) + tid) * 256.0f;
  blocks<count, 1>(q, a, split * steps + first, [&](int i, const MmaAcc8& b) {
    if ((t.lane & 17) == 0) {
      store_row(dots[first + i] + split * Cols, t.col, b.v0, b.v1, b.v4, b.v5);
    }
  });
  __syncthreads();
  if (tid < width) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < steps; ++i) {
      sum = __fmaf_rn(dots[i][tid], sc[(tid / Cols) * steps + i], sum);
    }
    partial[tid] = sum;
  }
  __syncthreads();
  if (tid < Cols) out[t.out + tid] = reduce<Cols, 16>(partial, tid);
}

// Shorter splits and the two verify widths: keep the ordered scale chain
// in registers. Single uses just v0/v1/v4/v5, a broadcast A and one SMEM
// row. Verify keeps six rows at most and permutes odd rows by four columns
// so the two rows of each half-warp store hit disjoint bank pairs.
template <int K, int Cols, int Split, bool Single>
__global__ __launch_bounds__(Cols * Split, 512 / (Cols * Split))
    void target12_fp8_proj_sm70_kernel(const uint4* __restrict__ input,
                                      const uint4* __restrict__ codes,
                                      const float* __restrict__ scales,
                                      half* __restrict__ out, int m, int n) {
  constexpr int width = Split * Cols;
  constexpr bool odd = K == 1280 && Split == 16;
  static_assert(!odd || Cols == 16);
  __shared__ alignas(8) float partial[Single ? 1 : 6][width];
  const Tile<Cols> t{};
  const int tile = blockIdx.y;
  const uint4* q = codes + tile * (K / 16) * 32 + t.mapped;
  const float* sc = scales + tile * (K / 32);
  const int row = (t.lane & 3) + ((t.lane & 16) >> 2);
  const uint4* a = input + ((!Single && row < m) ? row * (K / 8) : 0);
  MmaAcc8 total;
  total.zero();
  auto add = [&](int kb, const MmaAcc8& b) {
    const float s = __ldg(sc + kb) * 256.0f;
    total.v0 = __fmaf_rn(b.v0, s, total.v0);
    total.v1 = __fmaf_rn(b.v1, s, total.v1);
    total.v4 = __fmaf_rn(b.v4, s, total.v4);
    total.v5 = __fmaf_rn(b.v5, s, total.v5);
    if constexpr (!Single) {
      total.v2 = __fmaf_rn(b.v2, s, total.v2);
      total.v3 = __fmaf_rn(b.v3, s, total.v3);
      total.v6 = __fmaf_rn(b.v6, s, total.v6);
      total.v7 = __fmaf_rn(b.v7, s, total.v7);
    }
  };

  if constexpr (K == 576 || odd) {
    // The K%64 small-M path splits K=576 into twelve contiguous triples
    // of K16: [2,1] or [1,2]. K=1280 has [2,2,1] or [1,2,2]; pair s
    // with s+8 so both halves of a warp use the same edge schedule.
    static_assert(odd || (Cols == 32 && Split == 12));
    constexpr int groups = K / (16 * Split);
    const int split = odd ? t.warp + (t.qp >> 1) * 8 : t.warp;
    const int g = split * groups;
    const int first = (g + 1) >> 1;
    auto edge = [&](int group) {
      MmaAcc8 b;
      b.zero();
      mma16(b, __ldcs(q + group * 32), a + group * 2);
      add(group >> 1, b);
    };
    if (t.warp & 1) edge(g);
    blocks<groups / 2, 1>(q, a, first,
                          [&](int i, const MmaAcc8& b) { add(first + i, b); });
    if (!(t.warp & 1)) edge(g + groups - 1);
  } else {
    static_assert(K % (32 * Split) == 0);
    constexpr int count = K / (32 * Split);
    const int first = t.slot * count;
    blocks<count, 1>(q, a, first,
                     [&](int i, const MmaAcc8& b) { add(first + i, b); });
  }

  const int base = t.slot * Cols;
  if constexpr (Single) {
    if ((t.lane & 17) == 0) {
      store_row(partial[0] + base, t.col, total.v0, total.v1, total.v4, total.v5);
    }
  } else {
    const int r = (t.lane & 1) + ((t.lane & 16) >> 2);
    const int c = t.col ^ ((r & 1) * 4);
    if (r < m) {
      store_row(partial[r] + base, c, total.v0, total.v1, total.v4, total.v5);
    }
    if (r < 2) {
      store_row(partial[r + 2] + base, c, total.v2, total.v3, total.v6, total.v7);
    }
  }
  __syncthreads();
  for (int r = t.warp; r < (Single ? 1 : m); r += width / 32) {
    if (t.lane < Cols) {
      const int c = t.lane ^ ((r & 1) * 4);
      out[r * n + t.out + t.lane] = reduce<Cols, Split, odd>(partial[r], c);
    }
  }
}

// UNSUPPORTED means no launch was attempted. Do not let cudaErrorNotSupported
// from a failed launch trigger a second projection through the old path.
inline OnecatStatus launched(const char* name) {
  const auto status = check_kernel_launch(name);
  return status == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_CUDA : status;
}

template <int K, int Cols, int Split>
OnecatStatus launch(const uint4* a, const uint4* q, const float* sc, half* out,
                    int m, int n, cudaStream_t stream) {
  const dim3 grid(32 / Cols, n / 32);
  const dim3 block(32, Cols * Split / 32);
  if (m == 1) {
    if constexpr (K == 5120 || K == 4096) {
      // Give N=512 64 CTAs instead of 32; distribute ten dots over five
      // producers. For N=1024..1280 use 64..80 CTAs of sixteen warps.
      if (K == 5120 && n == 512) {
        target12_fp8_m1_long_sm70_kernel<5120, 8, 5>
            <<<dim3(4, n / 32), dim3(32, 20), 0, stream>>>(a, q, sc, out);
      } else {
        target12_fp8_m1_long_sm70_kernel<K, 16, 2>
            <<<grid, dim3(32, 16), 0, stream>>>(a, q, sc, out);
      }
      return launched("target12_fp8_m1_long_sm70_kernel");
    } else {
      target12_fp8_proj_sm70_kernel<K, Cols, Split, true>
          <<<grid, block, 0, stream>>>(a, q, sc, out, m, n);
    }
  } else {
    target12_fp8_proj_sm70_kernel<K, Cols, Split, false>
        <<<grid, block, 0, stream>>>(a, q, sc, out, m, n);
  }
  return launched("target12_fp8_proj_sm70_kernel");
}

// Match the small-M launcher's exact split choices, not general tile heuristics.
inline OnecatStatus try_project(const half* input, const void* codes, const void* scales,
                         half* out, int m, int n, int k, int bn, int bk,
                         cudaStream_t stream) {
  if ((m != 1 && m != 5 && m != 6) || bn != 32 || bk != 32 || !input ||
      !codes || !scales || !out || (reinterpret_cast<uintptr_t>(input) & 15u) ||
      (reinterpret_cast<uintptr_t>(codes) & 15u) ||
      (reinterpret_cast<uintptr_t>(scales) & 3u) || (reinterpret_cast<uintptr_t>(out) & 1u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const auto* a = reinterpret_cast<const uint4*>(input);
  const auto* q = static_cast<const uint4*>(codes);
  const auto* sc = static_cast<const float*>(scales);
  if (n == 5120 && k == 576) return launch<576, 32, 12>(a, q, sc, out, m, n, stream);
  if (k == 5120 && (n == 1280 || n == 512 || n == 1152)) {
    return launch<5120, 16, 16>(a, q, sc, out, m, n, stream);
  }
  if (n == 1024 && k == 4096) return launch<4096, 16, 16>(a, q, sc, out, m, n, stream);
  if (n == 5120 && k == 2048) return launch<2048, 32, 16>(a, q, sc, out, m, n, stream);
  if (n == 8192 && k == 1280) return launch<1280, 32, 8>(a, q, sc, out, m, n, stream);
  if (n == 1024 && k == 1280) return launch<1280, 16, 16>(a, q, sc, out, m, n, stream);
  return ONECAT_ERR_UNSUPPORTED;
}
#endif

}  // namespace
}  // namespace onecat::sm70::target12_fp8

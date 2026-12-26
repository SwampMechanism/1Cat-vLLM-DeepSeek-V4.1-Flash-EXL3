// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Two-wave short EXL3: interleave the transient A operands, not the packed
// weights. Both projections (including the scalar packet rates) consume ZIP.
#pragma once

#include "exl3_target12.cuh"

#ifndef ONECAT_EXL3_ZIP4_W13
#define ONECAT_EXL3_ZIP4_W13 0
#endif
#ifndef ONECAT_EXL3_ZIP4_W2
#define ONECAT_EXL3_ZIP4_W2 0
#endif

namespace onecat::exl3::zip {

// Four lanes own a K16. XOR 2 exchanges one half2, yielding register pairs
// (0,4), (2,6), (1,5), (3,7). Swap destinations 1 and 2 so each consecutive
// pair in memory is exactly one mma884 A operand, in issue order.
__host__ __device__ constexpr int store_pair(int t) {
  return 2 * (t & 1) + ((t >> 1) & 1);
}
static_assert([] {
  for (int t = 0; t < 4; ++t) {
    const int other = t ^ 2, at = store_pair(t);
    const int lo = (t & 2) ? 2 * other + 1 : 2 * t;
    const int hi = (t & 2) ? 2 * t + 1 : 2 * other;
    if (lo != at || hi != at + 4 || store_pair(at) != t) return false;
  }
  return true;
}());

__device__ __forceinline__ void zip4(half* dst, const float (&v)[4]) {
  const half2 p = __floats2half2_rn(v[0], v[1]), q = __floats2half2_rn(v[2], v[3]);
  const unsigned x = __half_as_ushort(p.x) | (unsigned(__half_as_ushort(p.y)) << 16);
  const unsigned y = __half_as_ushort(q.x) | (unsigned(__half_as_ushort(q.y)) << 16);
  const bool right = threadIdx.x & 2;
  const unsigned mate = __shfl_xor_sync(0xffffffffu, right ? x : y, 2);
  const int t = threadIdx.x & 3;
  *reinterpret_cast<uint2*>(dst + 4 * (store_pair(t) - t)) =
      make_uint2(right ? mate : x, right ? y : mate);
}

__device__ __forceinline__ unsigned fma2(unsigned a, unsigned b, unsigned c) {
  unsigned out;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
}

// Unsigned DP4A gives (X,+0), (Y,+0), X,Y in [1024,2044] as halfs.
// Recover (F(X),bias), then (F(X)+0,F(Y)); the broadcast folds into HFMA2's
// H0_H0 source modifier. Adding +0 preserves even the sign: the exact F(t)
// is (887*t - 1360896)/131072, with minimum absolute numerator 238.
template <unsigned L, unsigned R>
__device__ __forceinline__ unsigned recover(unsigned a, unsigned b) {
  const unsigned x = __dp4a(a * L, 0x01010101u, 0x6400u);
  const unsigned y = __dp4a(b * R, 0x01010101u, 0x6400u);
  const unsigned lo = fma2(x, 0x1eee1eeeu, 0xc931c931u);
  unsigned both;
  asm("{ .reg .b16 l,h; mov.b32 {l,h},%1; mov.b32 %0,{l,l}; }" : "=r"(both) : "r"(y));
  return fma2(both, 0x1eee0000u, lo);
}

// Keep the next packet raw until issue. Both K3 consumers load the same
// three words directly; only the circular predecessor needs a shuffle.
template <int K>
struct Raw {
  unsigned w[K];

  template <int J>
  __device__ __forceinline__ void read(const unsigned* p) {
    constexpr int off = J * (16 * K);
    if constexpr (K == 3) {
      w[0] = __ldg(p + off);
      w[1] = __ldg(p + off + 1);
      w[2] = __ldg(p + off + 2);
    } else if constexpr (K == 2) {
      const uint2 a = __ldg(reinterpret_cast<const uint2*>(p + off));
      w[0] = a.x; w[1] = a.y;
    } else {
      static_assert(K == 4);
      const uint4 a = __ldg(reinterpret_cast<const uint4*>(p + off));
      w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    }
  }
};

struct A16 {
  uint4 ab, cd;
  template <int J>
  __device__ __forceinline__ void read(const uint4* x) {
    ab = __ldg(x + 2 * J);
    cd = __ldg(x + 2 * J + 1);
  }
};

struct Fragments {
  uint2 b[4];

  template <int K>
  __device__ __forceinline__ void decode(const Raw<K>& raw, int lane) {
    unsigned v[K + 1];
#pragma unroll
    for (int i = 0; i < K; ++i) v[i + 1] = raw.w[i];
    v[0] = __shfl_sync(0xffffffffu, v[K], VoltaPacket::previous(lane));
    using namespace short_strip2;
    if constexpr (K == 4) {
      const unsigned p = select4(1, lane), q = select4(3, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const unsigned z = __funnelshift_lc(v[i + 1], v[i], phase(4, 0, lane));
        b[i].x = recover<mul, repeated>(__byte_perm(z, 0, 0x4421), __byte_perm(v[i + 1], v[i], p));
        b[i].y = recover<mul, repeated>(z & 65535u, __byte_perm(v[i + 1], v[i], q));
      }
    } else {
      // Decode adjacent columns together. The repeated halfword in K3 run
      // two uses short_strip2's inverse multiplier before the byte sum.
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Runs a = j == 0 ? column<K, 0>(v, lane) : column<K, 2>(v, lane);
        const Runs c = j == 0 ? column<K, 1>(v, lane) : column<K, 3>(v, lane);
        constexpr unsigned m2 = K == 3 ? repeated : mul;
        const unsigned x = recover<mul, mul>(a.x, c.x), y = recover<mul, mul>(a.y, c.y);
        const unsigned z = recover<m2, m2>(a.z, c.z), w = recover<mul, mul>(a.w, c.w);
        if (!j) { b[0].x = x; b[1].x = y; b[2].x = z; b[3].x = w; }
        else { b[0].y = x; b[1].y = y; b[2].y = z; b[3].y = w; }
      }
    }
  }

  __device__ __forceinline__ void dot(const A16& a, float (&sum)[8]) const {
    mma884(sum, a.ab.x, a.ab.y, b[0].x, b[0].y);
    mma884(sum, a.ab.z, a.ab.w, b[1].x, b[1].y);
    mma884(sum, a.cd.x, a.cd.y, b[2].x, b[2].y);
    mma884(sum, a.cd.z, a.cd.w, b[3].x, b[3].y);
  }
};

// Prefetch four compressed packets. Load the corresponding activation
// just before decoding each packet to bound live registers. W13 admits
// 20/40 packets per warp, W2 admits 8/10; only I640 W2 ends with a pair.
template <int K>
__device__ __forceinline__ void pipeline4(const unsigned* base, const half* x, int span,
                                          float (&sum)[8]) {
  const int lane = threadIdx.x & 31;
  const unsigned* p = base + VoltaPacket::group(lane) * K;
  const auto* a = reinterpret_cast<const uint4*>(x);
  Raw<K> codes[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) codes[j].template read<0>(p + j * 16 * K);
#pragma unroll 1
  for (int left = span; left > 0; left -= 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (j >= 2 && left == 2) continue;
      A16 input;
      input.read<0>(a + j * 2);
      Fragments f;
      f.decode(codes[j], lane);
      f.dot(input, sum);
      if (left > 4 + j) codes[j].template read<0>(p + (4 + j) * 16 * K);
    }
    p = reinterpret_cast<const unsigned*>(uintptr_t(p) + 4 * 16 * K * sizeof(unsigned));
    a = reinterpret_cast<const uint4*>(uintptr_t(a) + 8 * sizeof(uint4));
  }
}

// Host admission guarantees a positive, even number of K16 packets per
// contiguous warp interval. Never prefetch beyond the last pair.
template <int K, bool Four>
__device__ __forceinline__ void pipeline(const unsigned* base, const half* x, int span,
                                         float (&sum)[8]) {
  if constexpr (Four) return pipeline4<K>(base, x, span, sum);
  const int lane = threadIdx.x & 31;
  const unsigned* p = base + VoltaPacket::group(lane) * K;
  const auto* a = reinterpret_cast<const uint4*>(x);
  Raw<K> b0, b1;
  A16 even, odd;
  b0.template read<0>(p);
  even.read<0>(a);
#pragma unroll 1
  for (int left = span; left > 0; left -= 2) {
    b1.template read<1>(p);
    odd.read<1>(a);
    Fragments first, second;
    first.decode(b0, lane);
    first.dot(even, sum);
    if (left > 2) {
      b0.template read<2>(p);
      even.read<2>(a);
    }
    second.decode(b1, lane);
    second.dot(odd, sum);
    // The last lane-relative head can advance past one-past-end; advance
    // byte addresses rather than doing out-of-array pointer arithmetic.
    p = reinterpret_cast<const unsigned*>(uintptr_t(p) + 2 * 16 * K * sizeof(unsigned));
    a = reinterpret_cast<const uint4*>(uintptr_t(a) + 4 * sizeof(uint4));
  }
}

template <int B2>
__device__ __forceinline__ void rare(const unsigned* p, const half* x, int span, float (&sum)[8]) {
  using L = Lane<B2>;
  const L lane(fragment_col(threadIdx.x & 31));
#pragma unroll 1
  for (int j = 0; j < span; ++j) {
    typename L::Packet r;
    r.read(p + j * 8 * B2, lane);
    A16 a;
    a.read<0>(reinterpret_cast<const uint4*>(x) + j * 2);
    unsigned pairs[4][2];
    r.unpack(lane.shift, pairs);
    Fragments b;
#pragma unroll
    for (int i = 0; i < 4; ++i) b.b[i] = make_uint2(pairs[i][0], pairs[i][1]);
    b.dot(a, sum);
  }
}

template <bool Gate>
__global__ void __launch_bounds__(128, 8) projection(Matrix m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4 tile = m.tiles[Gate ? blockIdx.y >> 1 : blockIdx.y];
  if (!tile.y) return;
  const int active = tile.y >> 8;
  const int ar = ((lane >> 4) << 2) | (lane & 3);
  // Inactive rows participate in the MMA with the first valid slot, never
  // a potentially skipped slot zero. Only live rows reach global memory.
  const int slot = inline_slot(tile.z, tile.w, ar < active ? ar : 0);
  const int up = Gate ? blockIdx.y & 1 : 0;
  const int k = Gate ? 5120 : m.k, n = Gate ? m.n : 5120;
  const int span = m.span, first = (blockIdx.z * 4 + warp) * span;
  const int bits = tile.y & 255;
  const unsigned* tr = m.codes + tile.x + bits * ((Gate ? up : 2) * (k * n / 64) +
                                                  (blockIdx.x * (k / 16) + first) * 8);
  const half* x = m.x + (up * m.slots + slot) * k + first * 16;
  float sum[8]{};
  constexpr bool four = Gate ? ONECAT_EXL3_ZIP4_W13 : ONECAT_EXL3_ZIP4_W2;
  switch (bits) {
    case 4: pipeline<2, four>(tr, x, span, sum); break;
    case 6: pipeline<3, four>(tr, x, span, sum); break;
    case 8: pipeline<4, four>(tr, x, span, sum); break;
    case 5: rare<5>(tr, x, span, sum); break;
    case 10: rare<10>(tr, x, span, sum); break;
    default: return;
  }
  __shared__ __align__(16) float part[4][8][32];
  const int row = (lane & 1) + ((lane >> 4) << 2);
  const int col = 8 * ((lane >> 2) & 3) + (lane & 2);
  const int d = short_strip::packed_col(row, col);
#pragma unroll
  for (int j = 0; j < 4; j += 2)
    *reinterpret_cast<float4*>(&part[warp][row + j][d]) =
        make_float4(sum[j], sum[j + 1], sum[j + 4], sum[j + 5]);
  __syncthreads();
  const int src = short_strip::packed_col(warp, lane);
  float* y = m.y + (blockIdx.z * (Gate ? 2 : 1) + up) * m.slots * n;
#pragma unroll
  for (int r = warp; r < 8; r += 4) {
    if (r < active) {
      float v = part[0][r][src];
#pragma unroll
      for (int w = 1; w < 4; ++w) v = __fadd_rn(v, part[w][r][src]);
      y[inline_slot(tile.z, tile.w, r) * n + blockIdx.x * 32 + lane] = v;
    }
  }
}

}  // namespace onecat::exl3::zip

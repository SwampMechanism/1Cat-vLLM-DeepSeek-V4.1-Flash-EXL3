// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Short verify: decode four runs from the same exchanged Volta packet.
// MUL1 arithmetic from exl3_strip.cuh.
#pragma once

#include "exl3_strip.cuh"

namespace onecat::exl3::short_strip2 {

// PRMT with two nonzero sources has no zero byte. Repeat the selected
// halfword instead. (1 + 2^16)^-1 == 1 - 2^16 (mod 2^32), so even the
// 32-bit product going INTO unsigned DP4A is identical, for every state.
constexpr unsigned mul = 0x83dcd12du;
constexpr unsigned repeated = mul - (mul << 16);
static_assert(repeated * 0x10001u == mul);

template <unsigned A, unsigned B>
__device__ __forceinline__ unsigned pair(unsigned a, unsigned b) {
  if constexpr (A == mul && B == mul) return mul1_pair(a, b);
  unsigned x = __dp4a(a * A, 0x01010101u, 0x6400u);
  unsigned y = __dp4a(b * B, 0x01010101u, 0x6400u);
  half2 v = __halves2half2(__ushort_as_half(x), __ushort_as_half(y));
  v = __hfma2(v, __half2half2(__ushort_as_half(0x1eee)),
              __half2half2(__ushort_as_half(0xc931)));
  return __half_as_ushort(v.x) | (unsigned(__half_as_ushort(v.y)) << 16);
}

template <unsigned A = mul, unsigned B = mul>
__device__ __forceinline__ void issue(float (&acc)[8], unsigned lo, unsigned hi,
                                      unsigned a, unsigned b, unsigned c, unsigned d) {
  const unsigned b0 = pair<A, B>(a, b);
  const unsigned b1 = pair<A, B>(c, d);
  mma884(acc, lo, hi, b0, b1);
}

// MSB-first from the beginning of the predecessor word. Align all four
// runs of one state index at once. Run stride = 8*K bits, not 4*K.
__host__ __device__ constexpr int phase(int k, int i, int lane) {
  return (k == 2 ? 16 : 8) + (i + 1 + (lane & 4)) * k;
}
__host__ __device__ constexpr unsigned select4(int i, int lane) {
  return i == 1 ? ((lane & 4) ? 0x2121u : 0x4343u)
                : ((lane & 4) ? 0x1010u : 0x3232u);
}

// Trace the three extraction layouts back to the original four run endpoints.
// VoltaPacket already proves the circular word exchange against the wire.
static_assert([] {
  for (int k = 2; k <= 4; ++k) {
    for (int lane = 0; lane < 32; ++lane) {
      for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 4; ++r) {
          const int end = 32 + VoltaPacket::shift(2 * k, lane) + 8 * k * r - (3 - i) * k;
          int start = -1;
          if (k == 4 && (i & 1)) {
            const unsigned ctl = select4(i, lane), low = ctl & 7;
            if (ctl != 0x0101u * (low + 16 * (low + 1))) return false;
            start = 32 * r + 8 * (6 - int(low));
          } else {
            const int s = phase(k, k == 4 ? 0 : i, lane);
            if (s <= 0 || s > 32) return false;
            if (k == 2) start = s + 32 * (r >> 1) + 16 * (r & 1);
            if (k == 3) start = s + (r == 0 ? 8 : r == 1 ? 32 : r == 2 ? 56 : 80);
            if (k == 4) start = s + 32 * r + (i == 0 ? 8 : 16);
          }
          if (start + 16 != end || start < 0 || end > 32 * (k + 1)) return false;
        }
      }
    }
  }
  return true;
}());

struct Runs {
  unsigned x, y, z, w;
};

template <int K, int I>
__device__ __forceinline__ Runs column(const unsigned* v, int lane) {
  const int s = phase(K, I, lane);
  const unsigned a = __funnelshift_lc(v[1], v[0], s);
  const unsigned b = __funnelshift_lc(v[2], v[1], s);
  if constexpr (K == 2) {
    // Starts 0,16,32,48. No more (shift AND mask) sequences.
    return {a >> 16, a & 65535u, b >> 16, b & 65535u};
  } else {
    static_assert(K == 3);
    // Starts 8,32,56,80. Run 2 straddles b:c in BOTH lane classes;
    // its high byte is b[7:0], low byte c[31:24]. No 60/72 select.
    const unsigned c = __funnelshift_lc(v[3], v[2], s);
    return {__byte_perm(a, 0, 0x4421), b >> 16, __byte_perm(c, b, 0x4343), c & 65535u};
  }
}

template <int K>
__device__ __forceinline__ void consume(const unsigned* v, int lane, uint4 lo, uint4 hi,
                                        float (&acc)[8]) {
  if constexpr (K == 4) {
    // Even states from a single shifted word, odd states directly from
    // the two raw words (both start on byte boundaries). Hoist selectors.
    const int s = phase(4, 0, lane);
    const unsigned p = select4(1, lane), q = select4(3, lane);
    const unsigned l[4] = {lo.x, lo.y, lo.z, lo.w}, h[4] = {hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const unsigned a = __funnelshift_lc(v[r + 1], v[r], s);
      issue<mul, repeated>(acc, l[r], h[r], __byte_perm(a, 0, 0x4421),
                           __byte_perm(v[r + 1], v[r], p), a & 65535u,
                           __byte_perm(v[r + 1], v[r], q));
    }
  } else {
    const Runs a = column<K, 0>(v, lane), b = column<K, 1>(v, lane);
    const Runs c = column<K, 2>(v, lane), d = column<K, 3>(v, lane);
    constexpr unsigned z = K == 3 ? repeated : mul;
    issue(acc, lo.x, hi.x, a.x, b.x, c.x, d.x);
    issue(acc, lo.y, hi.y, a.y, b.y, c.y, d.y);
    issue<z, z>(acc, lo.z, hi.z, a.z, b.z, c.z, d.z);
    issue(acc, lo.w, hi.w, a.w, b.w, c.w, d.w);
  }
}

}  // namespace onecat::exl3::short_strip2

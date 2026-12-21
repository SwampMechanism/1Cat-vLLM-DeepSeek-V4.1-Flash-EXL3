// SPDX-License-Identifier: Apache-2.0
// Short routed TP4 projections. Same inline plan, MUL1 codebook, HMMA.884
// fragments, four contiguous warp intervals and split planes as the control.
#pragma once

#include "exl3_strip.cuh"
#ifndef ONECAT_TARGET12_VERIFY3
#define ONECAT_TARGET12_VERIFY3 0
#endif
#ifndef ONECAT_TARGET12_VERIFY2
#define ONECAT_TARGET12_VERIFY2 0
#endif
#if ONECAT_TARGET12_VERIFY2
#include "exl3_short_strip2.cuh"
#endif

namespace onecat::exl3 {

namespace short_strip {

// After the aligned load + exchange, word 0 is the circular predecessor
// and words 1..K hold 32 symbols. Each run needs only its low 16+3*K bits.
// Resolve the word boundaries here instead of a pair of dynamic selects per
// run. In particular K3 run 2 ends at bit 60 or 72, not at a fixed word.
template <int B2>
__device__ __forceinline__ void windows(const unsigned* v, int lane, unsigned (&z)[4]) {
  const int s = VoltaPacket::shift(B2, lane);
  z[0] = __funnelshift_lc(v[1], v[0], s);
  if constexpr (B2 == 4) {
    z[1] = __funnelshift_lc(v[1], v[0], s + 16);
    z[2] = __funnelshift_lc(v[2], v[1], s);
    z[3] = __funnelshift_lc(v[2], v[1], s + 16);
  } else if constexpr (B2 == 6) {
    z[1] = __funnelshift_l(v[2], v[1], s - 8);
    z[2] = (lane & 4) ? __funnelshift_l(v[3], v[2], 8) : v[2] >> 4;
    z[3] = __funnelshift_lc(v[3], v[2], s + 8);
  } else {
    static_assert(B2 == 8);
    z[1] = __funnelshift_lc(v[2], v[1], s);
    z[2] = __funnelshift_lc(v[3], v[2], s);
    z[3] = __funnelshift_lc(v[4], v[3], s);
  }
}

template <int K>
__device__ __forceinline__ void accumulate(float (&acc)[8], unsigned lo, unsigned hi,
                                            unsigned z) {
  const unsigned first = (z >> (3 * K)) & 0xffffu;
  // K4's second state is byte aligned. PRMT selects bytes 1,2,zero,zero.
  const unsigned second = K == 4 ? __byte_perm(z, 0, 0x4421) : (z >> (2 * K)) & 0xffffu;
  const unsigned b0 = mul1_pair(first, second);
  const unsigned b1 = mul1_pair((z >> K) & 0xffffu, z & 0xffffu);
  mma884(acc, lo, hi, b0, b1);
}

#if ONECAT_TARGET12_VERIFY3
// One packet ahead for BOTH operands. Never exchange or decode the future
// packet here: a shuffle would wait on the load we are trying to hide.
template <int B2>
struct Stage {
  uint4 lo, hi;
  unsigned v[B2 / 2 + 1];

  __device__ __forceinline__ void load(const unsigned* strip, const uint4* a, int j, int lane) {
    if constexpr (B2 == 6) {
      // Both K3 consumers load the same three words. Only the circular
      // predecessor needs a shuffle, deferred until this bank is issued.
      const unsigned* p = strip + j * 48 + VoltaPacket::group(lane) * 3;
      v[1] = __ldg(p);
      v[2] = __ldg(p + 1);
      v[3] = __ldg(p + 2);
    } else {
      VoltaPacket::read<B2>(strip + j * (8 * B2), lane, v);
    }
    lo = __ldg(a + 2 * j);
    hi = __ldg(a + 2 * j + 1);
  }
  __device__ __forceinline__ void issue(int lane, float (&acc)[8]) {
    if constexpr (B2 == 6) {
      v[0] = __shfl_sync(0xffffffffu, v[3], VoltaPacket::previous(lane));
    } else {
      VoltaPacket::exchange<B2>(lane, v);
    }
    short_strip2::consume<B2 / 2>(v, lane, lo, hi, acc);
  }
};

static_assert([] {
  for (int lane = 0; lane < 32; ++lane) {
    const int last = 3 * VoltaPacket::group(VoltaPacket::previous(lane)) + 2;
    if (last != packet_word(6, lane, 0)) return false;
    for (int i = 0; i < 3; ++i) {
      if (3 * VoltaPacket::group(lane) + i != packet_word(6, lane, i + 1)) return false;
    }
  }
  return true;
}());
#endif

// M1 and the control paths:
// Prime one raw packet. Issue both vector A loads and the next strip read
// BEFORE expanding the current packet. No shuffle consumes the new LDG here.
// Keep only one A fragment live; deeper fully decoded pipes cost occupancy.
#if ONECAT_TARGET12_VERIFY2
template <int B2, bool Single>
#else
template <int B2>
#endif
__device__ __forceinline__ void walk(const unsigned* __restrict__ strip,
                                      const half* __restrict__ row, int span,
                                      float (&acc)[8]) {
  constexpr int step = 8 * B2;
  const int lane = threadIdx.x & 31;
  const auto* a = reinterpret_cast<const uint4*>(row);
#if ONECAT_TARGET12_VERIFY3
  if constexpr (!Single) {
    // Full M5/M6 calls only. The host admits complete pairs in both
    // projections. Keep the last odd issue in the loop, including W13.
    Stage<B2> even, odd;
    even.load(strip, a, 0, lane);
#pragma unroll 1
    for (int j = 0; j < span; j += 2) {
      odd.load(strip, a, 1, lane);
      even.issue(lane, acc);
      strip += 2 * step;
      a += 4;
      if (j + 2 < span) even.load(strip, a, 0, lane);
      odd.issue(lane, acc);
    }
    return;
  }
#endif
  constexpr int raw = B2 == 8 ? 4 : 2;  // K3 exchanges two words into four.
  unsigned next[raw + 1];
  VoltaPacket::read<B2>(strip, lane, next);
#pragma unroll 1
  for (int j = 0; j < span; ++j) {
    const uint4 lo = __ldg(a + 2 * j);
    const uint4 hi = __ldg(a + 2 * j + 1);
    unsigned v[B2 / 2 + 1];
#pragma unroll
    for (int w = 1; w <= raw; ++w) v[w] = next[w];
    if (j + 1 < span) VoltaPacket::read<B2>(strip + (j + 1) * step, lane, next);
    VoltaPacket::exchange<B2>(lane, v);
#if ONECAT_TARGET12_VERIFY2 && !ONECAT_TARGET12_VERIFY3
    // Only full M5/M6 calls reach this projection with Single == false.
    if constexpr (!Single) {
      short_strip2::consume<B2 / 2>(v, lane, lo, hi, acc);
      continue;
    }
#endif
    unsigned z[4];
    windows<B2>(v, lane, z);
    accumulate<B2 / 2>(acc, lo.x, hi.x, z[0]);
    accumulate<B2 / 2>(acc, lo.y, hi.y, z[1]);
    accumulate<B2 / 2>(acc, lo.z, hi.z, z[2]);
    accumulate<B2 / 2>(acc, lo.w, hi.w, z[3]);
  }
}

// Each lane's two pairs at c and c+4 become one aligned STS.128. Swap
// column bits 1/2, then displace odd rows by half a bank cycle. A warp
// reading one row undoes the layout with lane addresses, not FP operations.
__host__ __device__ constexpr int packed_col(int row, int col) {
  return ((col & ~6) | ((col & 2) << 1) | ((col & 4) >> 1)) ^ ((row & 1) << 4);
}
static_assert([] {
  for (int row = 0; row < 8; ++row) {
    unsigned banks = 0;
    for (int col = 0; col < 32; ++col) banks |= 1u << packed_col(row, col);
    if (banks != 0xffffffffu) return false;
  }
  for (int base = 0; base < 32; base += 8) {
    unsigned banks = 0;
    for (int lane = base; lane < base + 8; ++lane) {
      const int c = 8 * ((lane >> 2) & 3) + (lane & 2);
      const int p = packed_col(lane, c);
      if ((p & 3) || packed_col(lane, c + 4) != p + 2) return false;
      banks |= 15u << p;
    }
    if (banks != 0xffffffffu) return false;
  }
  return true;
}());

}  // namespace short_strip

// One CTA per 32 output columns. Single is the direct six-slot plan; verify
// still groups repeated experts (including >8 occurrences) on every replay.
template <bool Gate, bool Single>
__global__ void __launch_bounds__(128, Gate ? 7 : 8) exl3_target12_project(Matrix m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int id = Gate ? blockIdx.y >> 1 : blockIdx.y;
  const uint4 tile = m.tiles[id];
  if (!tile.y) return;
  const int active = Single ? 1 : tile.y >> 8;
  const unsigned bits = tile.y & 255u;
  const int up = Gate ? blockIdx.y & 1 : 0;
  const int k = Gate ? 5120 : m.k, n = Gate ? m.n : 5120;
  const int n0 = blockIdx.x * 32;
  const int begin = (blockIdx.z * 4 + warp) * m.span;
  const int ar = (lane >> 4) * 4 + (lane & 3);
  // Inactive A rows can broadcast a valid row instead of predicating two
  // LDGs on every iteration. Only live rows are ever published. In particular
  // do not read a padded slot zero: it can be invalid on a graph replay.
  const int slot = Single ? id : inline_slot(tile.z, tile.w, ar < active ? ar : 0);
  const half* x = m.x + (up * m.slots + slot) * k;
  const auto* tr = m.codes + tile.x + (Gate ? up : 2) * (k * n / 64) * bits;
  const auto* strip = tr + (blockIdx.x * (k / 16) + begin) * (8 * bits);
  float acc[1][8]{};
  const int first[1] = {0};
  switch (bits) {
#if ONECAT_TARGET12_VERIFY2
    case 4: short_strip::walk<4, Single>(strip, x + begin * 16, m.span, acc[0]); break;
    case 6: short_strip::walk<6, Single>(strip, x + begin * 16, m.span, acc[0]); break;
    case 8: short_strip::walk<8, Single>(strip, x + begin * 16, m.span, acc[0]); break;
#else
    case 4: short_strip::walk<4>(strip, x + begin * 16, m.span, acc[0]); break;
    case 6: short_strip::walk<6>(strip, x + begin * 16, m.span, acc[0]); break;
    case 8: short_strip::walk<8>(strip, x + begin * 16, m.span, acc[0]); break;
#endif
    // Fractional K2.5 and K5 keep the qualified scalar packet decoder.
    case 5: dot<5, 1, 1, false>(tr, x, k, n0, begin, begin + m.span, first, 1, acc); break;
    case 10: dot<10, 1, 1, false>(tr, x, k, n0, begin, begin + m.span, first, 1, acc); break;
  }
  __shared__ __align__(16) float part[4][Single ? 1 : 8][32];
  const int r = (lane & 1) + (lane >> 4) * 4;
  const int c = 8 * ((lane >> 2) & 3) + (lane & 2);
  const int dest = short_strip::packed_col(r, c);
#pragma unroll
  for (int j = 0; j < (Single ? 1 : 2); ++j) {
    const int rr = r + 2 * j;
    if (rr < active) {
      const int a = 2 * j;
      *reinterpret_cast<float4*>(&part[warp][rr][dest]) = make_float4(
          acc[0][a], acc[0][a + 1], acc[0][a + 4], acc[0][a + 5]);
    }
  }
  __syncthreads();
  const int src = short_strip::packed_col(warp, lane);
  float* y = m.y + (blockIdx.z * (Gate ? 2 : 1) + up) * m.slots * n;
#pragma unroll
  for (int j = 0; j < (Single ? 1 : 2); ++j) {
    const int rr = warp + 4 * j;
    if (rr < active) {
      float v = part[0][rr][src];
#pragma unroll
      for (int w = 1; w < 4; ++w) v += part[w][rr][src];
      const int out = Single ? id : inline_slot(tile.z, tile.w, rr);
      y[out * n + n0 + lane] = v;
    }
  }
}

template <bool Gate>
static void project_target12(Matrix a, int split, cudaStream_t stream) {
  a.span = a.k / (64 * split);
  const dim3 grid(a.n / 32, a.slots * (Gate ? 2 : 1), split);
  if (a.slots == 6) exl3_target12_project<Gate, true><<<grid, 128, 0, stream>>>(a);
  else exl3_target12_project<Gate, false><<<grid, 128, 0, stream>>>(a);
}

}  // namespace onecat::exl3

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from philbert440/deepseek-v4.1-v100, exl3_moe_sm70.cu (Apache-2.0).
// V2: MUL1-only bit windows, SM70 funnel shifts, packed mixed-K records,
// register tiles shared by sparse decode, verification and prefill.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "exl3_volta.cuh"

namespace onecat::exl3 {

__device__ __forceinline__ void mma884(float (&d)[8], unsigned a0, unsigned a1,
                                       unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// DP4A here sums unsigned bytes of the codebook product. Activations remain
// FP16; this is not the approximate INT8 activation algorithm.
__device__ __forceinline__ unsigned mul1_pair(unsigned a, unsigned b) {
  unsigned x = __dp4a(a * 0x83dcd12du, 0x01010101u, 0x6400u);
  unsigned y = __dp4a(b * 0x83dcd12du, 0x01010101u, 0x6400u);
  half2 v = __halves2half2(__ushort_as_half(x), __ushort_as_half(y));
  v = __hfma2(v, __half2half2(__ushort_as_half(0x1eee)),
              __half2half2(__ushort_as_half(0xc931)));
  return __half_as_ushort(v.x) | (unsigned(__half_as_ushort(v.y)) << 16);
}

// One lane consumes four runs of four consecutive states of one 16x16
// tail-biting tile. The last state of a run is at most 15 bits past the
// first. A single SHF aligns all four, including the wrap across word 0.
template <int B2, bool WarpRead = false>
struct Lane {
  static constexpr bool vector = WarpRead && (B2 == 4 || B2 == 6 || B2 == 8);
  // B2 stores twice the rate. Right alignment lets K2 and K3 fit in
  // just 3 and 4 words: the final run can end on the word boundary.
  static constexpr int words = 4 * B2;
  static constexpr int loads = B2 == 4 ? 3 : B2 <= 6 ? 4 : B2 == 8 ? 5 : 6;
  int index[loads];
  int shift;

  __host__ __device__ constexpr explicit Lane(int col) : index{}, shift(0) {
    // The four-state endpoint is in [4,232] symbols. Relative to its word,
    // the packet starts one word earlier: only the first and last load can
    // wrap. Avoid 3-6 non-power-of-two remainders per lane and strip.
    constexpr int last = (232 * B2 / 64) - 1 + loads - 1;
    static_assert(last <= words);
    const int pos = 32 * (col & 7) + 4 * ((col >> 3) & 1);
    const int end = (pos + 4) * B2 / 2;
    const int first = (end >> 5) - 1;
    shift = end & 31;
#pragma unroll
    for (int i = 0; i < loads; ++i) {
      int word = first + i;
      if (i == 0 && word < 0) word += words;
      if (last == words && i == loads - 1 && word == words) word = 0;
      index[i] = (col >> 4) * words + word;
    }
  }

  struct Packet {
    unsigned v[loads];
    __device__ __forceinline__ void read(const unsigned* p, const Lane& l) {
      if constexpr (vector) {
        static_assert(loads == B2 / 2 + 1);
        VoltaPacket::read<B2>(p, threadIdx.x & 31, v);
      } else {
#pragma unroll
        for (int i = 0; i < loads; ++i) v[i] = __ldg(p + l.index[i]);
      }
    }
    __device__ __forceinline__ void unpack(int shift, unsigned (&b)[4][2]) {
      if constexpr (vector) VoltaPacket::exchange<B2>(threadIdx.x & 31, v);
#pragma unroll
      for (int run = 0; run < 4; ++run) {
        unsigned z;
        if constexpr (vector && B2 == 8) {
          z = __funnelshift_lc(v[run + 1], v[run], shift);
        } else {
          int i = (4 * B2 * run) >> 5;
          int s = shift + ((4 * B2 * run) & 31);
          unsigned hi = s >= 32 ? v[i + 1] : v[i];
          unsigned lo = s >= 32 && i + 2 < loads ? v[i + 2] : v[i + 1];
          z = __funnelshift_l(lo, hi, s & 31);
        }
        // floor((pos+1)*B2/2): for B2=5 advances are 2,3,2,3.
        b[run][0] = mul1_pair((z >> (2 * B2 - B2 / 2)) & 65535u,
                              (z >> B2) & 65535u);
        b[run][1] = mul1_pair((z >> (2 * B2 - 3 * B2 / 2)) & 65535u, z & 65535u);
      }
    }
  };
};

// Compile-time proof of the strength reduction above, including the final
// word-boundary run and both halves of the K2.5 strip. No device code.
template <int B2>
constexpr bool windows_match_wire() {
  for (int col = 0; col < 32; ++col) {
    const Lane<B2> lane(col);
    const int pos = (col % 8) * 32 + ((col / 8) % 2) * 4;
    for (int run = 0; run < 4; ++run) {
      const int bits = lane.shift + 4 * B2 * run;
      const int word = bits / 32;
      const int end = (pos + 8 * run + 4) * B2 / 2;
      const int start = (end + 128 * B2 - 32) % (128 * B2);
      const int side = (col / 16) * lane.words;
      if (word >= lane.loads || lane.index[word] != side + start / 32 ||
          bits % 32 != start % 32) return false;
      if (bits % 32 && (word + 1 >= lane.loads ||
          lane.index[word + 1] != side + (start / 32 + 1) % lane.words)) return false;
    }
  }
  return true;
}
static_assert(windows_match_wire<4>() && windows_match_wire<5>() && windows_match_wire<6>() &&
              windows_match_wire<8>() && windows_match_wire<10>());

__host__ __device__ constexpr int partial_col(int row, int col) {
  return col ^ ((row & 1) << 2);
}

// Each half-warp STS.64 should visit every bank exactly once. Readout
// applies the same involution so the order seen by the caller is unchanged.
static_assert([] {
  for (int i = 0; i < 8; i += 2) {
    unsigned banks = 0;
    for (int lane = 0; lane < 16; ++lane) {
      const int r = (lane & 1) + (i & 2);
      const int c = 8 * (lane >> 2) + (lane & 2) + (i & 4);
      const int addr = partial_col(r, c);
      if (partial_col(r, addr) != c || (addr & 1) || addr > 30) return false;
      banks |= 3u << addr;
    }
    if (banks != 0xffffffffu) return false;
  }
  return true;
}());

// Both direct and staged readers consume the same two K8 vectors, in the
// same four-instruction order. No half arithmetic in the staging step.
__device__ __forceinline__ void issue16(float (&sum)[8], uint4 lo, uint4 hi,
                                        const unsigned (&b)[4][2]) {
  mma884(sum, lo.x, hi.x, b[0][0], b[0][1]);
  mma884(sum, lo.y, hi.y, b[1][0], b[1][1]);
  mma884(sum, lo.z, hi.z, b[2][0], b[2][1]);
  mma884(sum, lo.w, hi.w, b[3][0], b[3][1]);
}

// Paired .1cw strip -> four SM70 B fragments, never materializing a weight
// matrix. Circular register prefetch; a lane for a missing row still supplies
// its B column to the quad pair but issues no activation loads or stores.
template <int Bits, int Groups, int P, bool WarpRead>
__device__ __forceinline__ void dot(const unsigned* __restrict__ tr,
                                    const half* __restrict__ x, int k, int n0,
                                    int begin, int end, const int (&row)[Groups],
                                    int active, float (&acc)[Groups][8]) {
  const int lane = threadIdx.x & 31;
  using Reader = Lane<Bits, WarpRead>;
  Reader l(fragment_col(lane));
  if constexpr (Reader::vector) l.shift = VoltaPacket::shift(Bits, lane);
  constexpr int step = 8 * Bits;
  tr += (n0 >> 5) * (k >> 4) * step;
  typename Reader::Packet pipe[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    if (begin + p < end) pipe[p].read(tr + (begin + p) * step, l);
  }
  for (int base = begin; base < end; base += P) {
#pragma unroll
    for (int p = 0; p < P; ++p) {
      int tk = base + p;
      if (tk >= end) break;
      unsigned b[4][2];
      pipe[p].unpack(l.shift, b);
      if (tk + P < end) pipe[p].read(tr + (tk + P) * step, l);
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        // Reuse this K16 packet across all live groups. Keep the loop trip
        // count fixed for unrolling; skip whole groups, never lanes of an MMA.
        if (g != 0 && g * 8 >= active) continue;
        uint4 lo{}, hi{};
        if (row[g] >= 0) {
          const auto* p4 = reinterpret_cast<const uint4*>(x + row[g] * k + tk * 16);
          lo = p4[0];
          hi = p4[1];
        }
        issue16(acc[g], lo, hi, b);
      }
    }
  }
}

// Four N32 warps share a K32 panel. A quartet fetches one contiguous
// row, one uint4 per lane. Store in K8 planes for broadcast in HMMA row
// order. Two extra vectors per plane spread each eight-lane STS.128
// transaction (two rows x four planes) over all 32 banks.
template <int Groups>
struct PanelA {
  static constexpr int height = 8 * Groups, pitch = height + 2;
  uint4 bank[2][4][pitch];

  template <int Bits>
  __device__ __forceinline__ void apply(const unsigned* tr, const half* x, int k, int n0,
                                        const int16_t* rows, int active, float (&acc)[Groups][8]) {
    static_assert(Groups == 2 || Groups == 4);
    const int lane = threadIdx.x & 31;
    const int ar = (lane & 3) + ((lane >> 4) * 4);
    // CTA-uniform: one live octet or less doesn't pay the staging barriers.
    if (active <= 8) {
      const int input[1] = {ar < active ? rows[ar] : -1};
      float tail[1][8]{};
      dot<Bits, 1, 1, false>(tr, x, k, n0, 0, k / 16, input, active, tail);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[0][j] = tail[0][j];
      return;
    }
    const int row = threadIdx.x >> 2, plane = threadIdx.x & 3;
    const auto* src = reinterpret_cast<const uint4*>(x);
    const bool live = row < active;
    if (live) src += rows[row] * (k / 8) + plane;
    constexpr int step = 8 * Bits;
    tr += (n0 / 32) * (k / 16) * step;
    const Lane<Bits> l(fragment_col(lane));
    typename Lane<Bits>::Packet packet;
    packet.read(tr, l);
    if (row < height) bank[0][plane][row] = live ? __ldg(src) : uint4{};
#pragma unroll 1
    for (int t = 0; t < k / 32; ++t) {
      // Volta: prefetch through registers, then publish to the other bank
      // after both MMA steps. The ONLY barrier publishes t and retires all
      // reads of t-1 before its storage can be reused for t+1.
      const bool more = t + 1 < k / 32;
      const uint4 next = live && more ? __ldg(src + 4 * (t + 1)) : uint4{};
      __syncthreads();
      // Keep only one decoded strip live alongside the next A vector.
#pragma unroll 1
      for (int j = 0; j < 2; ++j) {
        unsigned b[4][2];
        packet.unpack(l.shift, b);
        if (j == 0 || more) packet.read(tr + (2 * t + j + 1) * step, l);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
          if (g >= 2 && 8 * g >= active) continue;
          const int r = ar + 8 * g;
          issue16(acc[g], bank[t & 1][2 * j][r], bank[t & 1][2 * j + 1][r], b);
        }
      }
      if (row < height && more) bank[(t & 1) ^ 1][plane][row] = next;
    }
  }
};
static_assert(sizeof(PanelA<2>) == 2304 && sizeof(PanelA<4>) == 4352);

struct Matrix {
  const unsigned* codes;
  const uint4* tiles;  // (expert word offset, 2*K, first gathered row, count)
  const int16_t* rows; // gathered row -> original token/top-k slot
  const int* count;
  const half* x;
  float* y;
  int k, n, slots;
  int span = 0;  // 16-wide K tiles per warp, fixed when the grid is submitted.
};

__host__ __device__ constexpr int inline_slot(unsigned lo, unsigned hi, int row) {
  return ((row < 4 ? lo : hi) >> ((row & 3) * 8)) & 255u;
}
static_assert([] {
  for (int row = 0; row < 8; ++row)
    if (inline_slot(0x83828180u, 0x87868584u, row) != 128 + row) return false;
  return true;
}());

// Small M splits K across four warps. Wide tiles use four independent
// strips and one FP32 accumulator fragment per group of eight rows.
// One tile per CTA, no persistent loop state. Allow five resident blocks
// for either staged height: six forces spills even on MT16 with CUDA 12.8.
template <bool GateUp, bool Coop, int Groups, int P, bool Inline, bool WarpRead,
          bool Single = false, bool SharedA = false>
__global__ void __launch_bounds__(128, (SharedA || Groups == 4) ? 5 : ((Coop && !GateUp) ? 8 : 7))
exl3_mixed(Matrix m) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (Coop ? int(blockIdx.x) : int(blockIdx.x) * 4 + warp) * 32;
  const int span = m.span;
  const int begin = (Coop ? int(blockIdx.z) * 4 + warp : int(blockIdx.z)) * span;
  static_assert(!Inline || (Coop && Groups == 1));
  static_assert(!Single || Inline);
  static_assert(!SharedA || (!Coop && !Inline && !WarpRead && P == 1));
  static_assert(Groups != 4 || (!Coop && !Inline && !WarpRead));
  // Direct single-token tiles keep all four HMMA warps and their original
  // summation order. Only the first accumulator row can reach the output.
  __shared__ float partial[4][Single ? 1 : 8][32];
  const int work = blockIdx.y;
  const int tile_id = GateUp ? work >> 1 : work;
  if constexpr (!Inline) {
    if (tile_id >= *m.count) return;
  }
  {
    const int up = GateUp ? (work & 1) : 0;
    const uint4 tile = m.tiles[tile_id];
    if constexpr (Inline) { if (!tile.y) return; }
    const int16_t* rows = Inline ? nullptr : m.rows + tile.z;
    const int active = Single ? 1 : (Inline ? tile.y >> 8 : tile.w);
    const unsigned bits = Inline ? tile.y & 255u : tile.y;
    int input[Groups];
    if constexpr (!SharedA) {
      const int ar = (lane >> 4) * 4 + (lane & 3);
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const int rr = ar + g * 8;
        if constexpr (Single) input[g] = rr == 0 ? tile_id : -1;
        else input[g] = rr < active ? (Inline ? inline_slot(tile.z, tile.w, rr) : rows[rr]) : -1;
      }
    }
    const auto* tr = m.codes + tile.x + (GateUp ? up : 2) * (m.k * m.n / 64) * bits;
    const half* x = m.x + up * m.k * m.slots;
    float* y = m.y + (int(blockIdx.z) * (GateUp ? 2 : 1) + up) * m.n * m.slots;
    float acc[Groups][8] = {};
    __shared__ PanelA<Groups> panel;
#define EXL3_DOT(B)                                                                                \
    if constexpr (SharedA) panel.template apply<B>(tr, x, m.k, n0, rows, active, acc);              \
    else dot<B, Groups, P, WarpRead>(tr, x, m.k, n0, begin, begin + span, input, active, acc)
    switch (bits) {
      case 4: EXL3_DOT(4); break;
      case 5: EXL3_DOT(5); break;
      case 6: EXL3_DOT(6); break;
      case 8: EXL3_DOT(8); break;
      case 10: EXL3_DOT(10); break;
    }
#undef EXL3_DOT
    const int c = 8 * ((lane >> 2) & 3) + (lane & 2);
    const int r = (lane & 1) + (lane >> 4) * 4;
    if constexpr (Coop) {
      static_assert(Groups == 1);
      // In a half-warp the two rows of an STS.64 previously collided on
      // every bank pair. Permute odd rows by four columns; the transpose
      // read remains a permutation of all 32 banks and the output stays linear.
      const int store_col = partial_col(r, c);
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        int rr = r + (i & 2), cc = store_col ^ (i & 4);
        if (rr < active) {
          partial[warp][rr][cc] = acc[0][i];
          partial[warp][rr][cc + 1] = acc[0][i + 1];
        }
      }
      __syncthreads();
      const int read_col = partial_col(warp, lane);
      // A cooperative tile has at most eight rows: two output rows per warp.
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int rr = warp + 4 * j;
        if (rr < active) {
          float v = partial[0][rr][read_col];
#pragma unroll
          for (int w = 1; w < 4; ++w) v += partial[w][rr][read_col];
          const int slot = Single ? tile_id : (Inline ? inline_slot(tile.z, tile.w, rr) : rows[rr]);
          y[slot * m.n + n0 + lane] = v;
        }
      }
    } else {
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          int rr = g * 8 + r + (i & 2);
          if (rr < active) {
            auto* dst = y + rows[rr] * m.n + n0 + c + (i & 4);
            *reinterpret_cast<float2*>(dst) = make_float2(acc[g][i], acc[g][i + 1]);
          }
        }
      }
    }
  }
}

}  // namespace onecat::exl3

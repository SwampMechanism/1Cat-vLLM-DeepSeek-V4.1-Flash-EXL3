// SPDX-License-Identifier: Apache-2.0
// Optional register layout for Volta mma.m8n8k4. Same MUL1 strip on disk;
// no padding, second weight copy, shared-memory stage or graph-time repack.
#pragma once

#include <cuda_runtime.h>

namespace onecat::exl3 {

// One 32-column strip is two independent 16x16 tail-biting tiles. A group
// contains 32 symbols. Lane bit 3 selects the tile; bit 2 selects the second
// quartet in each run. Both lanes of a group need the same word packet.
__host__ __device__ constexpr int fragment_col(int lane) {
  return 8 * ((lane >> 2) & 3) + (lane >> 4) * 4 + (lane & 3);
}

struct VoltaPacket {
  __host__ __device__ static constexpr int group(int lane) {
    return (lane & 8) + ((lane & 16) >> 2) + (lane & 3);
  }
  __host__ __device__ static constexpr int previous(int lane) {
    // Decrement the three group bits only. Never wrap into the sibling tile.
    const int g = (group(lane) + 7) & 7;
    return (lane & 12) | ((g & 4) << 2) | (g & 3);
  }
  __host__ __device__ static constexpr int first(int b2, int lane) {
    const int g = group(lane);
    // Two K3 groups span six words. Four lanes load aligned pairs at 0,2,2,4.
    if (b2 == 6) return (g / 2) * 6 + 2 * ((lane & 1) + ((lane >> 2) & 1));
    return g * (b2 / 2);
  }
  __host__ __device__ static constexpr int sender3(int lane, int word) {
    switch (word) {
      case 0: return previous(lane) | 4;
      case 1: return lane & ~4;
      case 2: return (lane & ~4) | ((lane & 1) << 2);
      default: return lane | 4;
    }
  }
  __host__ __device__ static constexpr int shift(int b2, int lane) {
    // K4 ends exactly on a word boundary for the second quartet. Use SHF.L
    // with clamp (32 -> lo), not wrap (32 -> hi), for this case.
    return (lane & 4 ? 4 : 2) * b2;
  }

  // Prefetch only the raw aligned vector. Exchanging the *next* packet
  // here would make this iteration's MMA wait for that LDG on Volta.
  template <int B2>
  __device__ static __forceinline__ void read(const unsigned* p, int lane, unsigned* v) {
    static_assert(B2 == 4 || B2 == 6 || B2 == 8);
    p += first(B2, lane);
    if constexpr (B2 == 8) {
      const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
      v[1] = q.x; v[2] = q.y; v[3] = q.z; v[4] = q.w;
    } else {
      const uint2 q = __ldg(reinterpret_cast<const uint2*>(p));
      v[1] = q.x; v[2] = q.y;
    }
  }

  // Reconstruct the current packet exactly once at consumption. All 32 lanes
  // participate, even without a live A row. Loop bounds are warp-uniform.
  template <int B2>
  __device__ static __forceinline__ void exchange(int lane, unsigned* v) {
    if constexpr (B2 == 6) {
      const unsigned u = (lane & 1) ? v[2] : v[1];
      const unsigned w = (lane & 1) ? v[1] : v[2];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[j] = __shfl_sync(0xffffffffu, j == 2 ? w : u, sender3(lane, j));
    } else {
      v[0] = __shfl_sync(0xffffffffu, v[B2 / 2], previous(lane));
    }
  }
};

// Trace each requested word back through the register exchange to its
// physical position. Proof runs at compile time; no device or tensor values.
__host__ __device__ constexpr int packet_word(int b2, int lane, int word) {
  if (b2 == 6) {
    const int src = VoltaPacket::sender3(lane, word);
    return VoltaPacket::first(b2, src) + ((src & 1) ^ int(word == 2));
  }
  if (!word) return VoltaPacket::first(b2, VoltaPacket::previous(lane)) + b2 / 2 - 1;
  return VoltaPacket::first(b2, lane) + word - 1;
}

template <int B2>
constexpr bool volta_windows_match_wire() {
  constexpr int words = 4 * B2, vector = B2 == 8 ? 4 : 2;
  unsigned seen = 0;
  for (int lane = 0; lane < 32; ++lane) {
    const int col = fragment_col(lane);
    seen |= 1u << col;
    const int side = (col / 16) * words;
    const int address = VoltaPacket::first(B2, lane);
    if (address % vector || address < side || address + vector > side + words) return false;
    for (int run = 0; run < 4; ++run) {
      const int bits = VoltaPacket::shift(B2, lane) + 4 * B2 * run;
      const int word = bits / 32;
      const int pos = (col % 8) * 32 + ((col / 8) % 2) * 4 + 8 * run;
      const int start = ((pos + 4) * B2 / 2 + 32 * (words - 1)) % (32 * words);
      if (word > B2 / 2 || bits % 32 != start % 32 ||
          packet_word(B2, lane, word) != side + start / 32) return false;
      if (bits % 32 && (word == B2 / 2 ||
          packet_word(B2, lane, word + 1) != side + (start / 32 + 1) % words)) return false;
    }
  }
  return seen == 0xffffffffu;
}
static_assert(volta_windows_match_wire<4>() && volta_windows_match_wire<6>() &&
              volta_windows_match_wire<8>());

}  // namespace onecat::exl3

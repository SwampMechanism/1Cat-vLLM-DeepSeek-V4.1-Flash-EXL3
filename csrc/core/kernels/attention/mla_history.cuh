// SPDX-License-Identifier: Apache-2.0
// MLA compressed history. Peer mappings and producer/reader ordering belong
// to the caller; the descriptor contains the cache bases, not a device table.
#pragma once

#include "onecat/ops_attention.h"
#include "../common/core_common.cuh"

namespace onecat::mla_history {
namespace detail {

// Constant subscripts keep a by-value kernel argument out of local memory.
__host__ __device__ __forceinline__ uint64_t peer(const OnecatMlaHistory& h,
                                                  int rank) {
  return (rank & 2) ? ((rank & 1) ? h.peers[3] : h.peers[2])
                    : ((rank & 1) ? h.peers[1] : h.peers[0]);
}

__host__ __device__ __forceinline__ bool base_ok(uint64_t p, int packed) {
  return p != 0 && (p & (packed ? 3u : 15u)) == 0;
}

__host__ __device__ __forceinline__ bool local_ok(const OnecatMlaHistory& h,
                                                  const void* local, int rows,
                                                  int dim) {
  const auto p = reinterpret_cast<uintptr_t>(local);
  if (rows <= 0 || dim <= 0 || (dim & 7) || !base_ok(p, h.packed)) return false;
  // Legacy dense descriptors also support other positive page sizes.
  if (h.shards == 0) return h.packed == 0;
  return (rows == 8 || rows == 16) && h.shards == 4 && h.blocks > 0 &&
         unsigned(h.rank) < 4 &&
         (h.packed == 0 || (h.packed == 1 && (dim == 128 || dim == 512))) &&
         peer(h, h.rank) == p;
}

// The scale suffix starts after the dim/2 code bytes. Keep both divisors
// constant even in the runtime-dimension writer.
__device__ __forceinline__ int scale_offset(int col, int dim) {
  return dim / 2 + (dim == 512 ? col / 16 : col / 32);
}

// Positive finite E4M3FN: nearest-even, with a minimum nonzero scale of
// 2^-9. For normals, round to three fraction bits and rebias 127 -> 7.
__device__ __forceinline__ uint8_t e4m3_scale(float x) {
  if (x < 0x1p-6f) return max(1, __float2int_rn(x * 512.0f));
  const uint32_t u = __float_as_uint(fminf(x, 448.0f));
  return ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);
}

// A zero group uses unit scale in either format. UE8M0 rounds amax/6 UP
// to a power of two, floored at the smallest representable FP16 scale.
__device__ __forceinline__ uint8_t scale_byte(float peak, int dim) {
  const float x = peak == 0.0f ? 1.0f : __fdiv_rn(peak, 6.0f);
  if (dim == 512) return e4m3_scale(x);
  return (__float_as_uint(fmaxf(x, 0x1p-24f)) + 0x7fffffu) >> 23;
}

__device__ __forceinline__ half scale_value(uint8_t b, int dim) {
  return dim == 512 ? sm70::fp8_e4m3_to_half(b)
                    : __float2half_rn(sm70::e8m0_to_f32(b));
}

// Non-finite inputs contribute zero to both the peak and the packed values.
// Dense FP16 never goes through this conversion; it preserves every bit.
__device__ __forceinline__ float finite_value(half h) {
  const float x = __half2float(h);
  return fabsf(x) <= 65504.0f ? x : 0.0f;
}

// Compare with the exact scaled midpoints, not a rounded reciprocal. Ties
// go to the even E2M1 code, overflow saturates at +/-6, zero is canonical.
__device__ __forceinline__ unsigned nibble(float x, float scale) {
  const float a = fabsf(x);
  const unsigned m = (a > 0.25f * scale) + (a >= 0.75f * scale) +
                     (a > 1.25f * scale) + (a >= 1.75f * scale) +
                     (a > 2.5f * scale) + (a >= 3.5f * scale) +
                     (a > 5.0f * scale);
  return m | ((x < 0.0f && m != 0) ? 8u : 0u);
}

__device__ __forceinline__ uint32_t decode_pair(uint8_t codes, half2 scale,
                                                bool clamp) {
  const half2 p = sm70::dequant_e2m1_raw_byte_h2(codes, scale);
  uint32_t lo = __half_as_ushort(p.x), hi = __half_as_ushort(p.y);
  // Only UE8M0 2^14 can overflow for a row written here. Move either signed
  // infinity down one encoding to +/-65504 (e.g. 4 * 16384 rounds to inf).
  if (clamp) {
    lo -= (lo & 0x7fffu) == 0x7c00u;
    hi -= (hi & 0x7fffu) == 0x7c00u;
  }
  return lo | (hi << 16);
}

}  // namespace detail

// Validate before capture. Dense rows are uint4 vectors; FP4 rows only need
// uint32_t alignment. Legacy descriptors do not consult rank, peers or blocks.
inline bool valid(const OnecatMlaHistory& h, const void* local, int rows,
                  int dim) {
  if (!detail::local_ok(h, local, rows, dim)) return false;
  return h.shards == 0 || (detail::base_ok(h.peers[0], h.packed) &&
                           detail::base_ok(h.peers[1], h.packed) &&
                           detail::base_ok(h.peers[2], h.packed) &&
                           detail::base_ok(h.peers[3], h.packed));
}

// An FP4 result is an opaque byte address. Each rank keeps rows/4 rows of
// every page, so the page number is identical on all four ranks.
__device__ __forceinline__ const half* row_ptr(const OnecatMlaHistory& h,
                                              const half* local, int pb,
                                              int rows, int offset, int dim) {
  if (pb < 0 || unsigned(offset) >= unsigned(rows) ||
      !detail::local_ok(h, local, rows, dim)) {
    return nullptr;
  }
  const uint64_t row = uint64_t(pb) * rows + offset;
  if (h.shards == 0) return local + row * dim;
  if (pb >= h.blocks) return nullptr;
  const uint64_t base = detail::peer(h, offset & 3);
  if (!detail::base_ok(base, h.packed)) return nullptr;
  const uint64_t stride =
      h.packed ? (dim == 512 ? 288 : 68) : sizeof(half) * dim;
  return reinterpret_cast<const half*>(base + (row >> 2) * stride);
}

// Codes come first (even column in the low nibble), then one byte per group.
// Load exactly one word and one scale, even at the end of a 68-byte row.
__device__ __forceinline__ uint4 load8(const half* row, int col, int dim,
                                       bool packed) {
  if (!row || col < 0 || (col & 7) || dim < 8 || col > dim - 8 ||
      (packed && dim != 128 && dim != 512)) {
    return make_uint4(0, 0, 0, 0);
  }
  if (!packed) return __ldg(reinterpret_cast<const uint4*>(row + col));
  const auto* bytes = reinterpret_cast<const uint8_t*>(row);
  const uint32_t codes =
      __ldg(reinterpret_cast<const uint32_t*>(row) + col / 8);
  const uint8_t b = __ldg(bytes + detail::scale_offset(col, dim));
  const half scale = detail::scale_value(b, dim);
  const half2 s = __halves2half2(scale, scale);
  const bool clamp = dim == 128 && b == 127 + 14;
  return make_uint4(detail::decode_pair(codes, s, clamp),
                    detail::decode_pair(codes >> 8, s, clamp),
                    detail::decode_pair(codes >> 16, s, clamp),
                    detail::decode_pair(codes >> 24, s, clamp));
}

// One entire 128-thread CTA per row. Reject non-owners before touching src;
// row_ptr verifies that the owner's selected base is exactly local.
__device__ __forceinline__ void write_row(
    const OnecatMlaHistory& h, half* local, int pb, int rows, int offset,
    int dim, const half* src) {
  if (!src || (h.shards != 0 && h.rank != (offset & 3))) return;
  auto* dst = const_cast<half*>(row_ptr(h, local, pb, rows, offset, dim));
  if (!dst) return;
  const int tid = threadIdx.x;
  if (!h.packed) {
    if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
      const auto* in = reinterpret_cast<const uint4*>(src);
      auto* out = reinterpret_cast<uint4*>(dst);
      for (int i = tid; i < dim / 8; i += 128) out[i] = in[i];
    } else {
      for (unsigned i = tid; i < unsigned(dim); i += 128) dst[i] = src[i];
    }
    return;
  }

  // Four columns/lane: one full warp for D128, four for D512. XOR masks
  // stay inside each aligned group of eight or four lanes, respectively.
  const int col = tid * 4;
  if (col >= dim) return;
  const float a = detail::finite_value(src[col]);
  const float b = detail::finite_value(src[col + 1]);
  const float c = detail::finite_value(src[col + 2]);
  const float d = detail::finite_value(src[col + 3]);
  float peak = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
  if (dim == 128) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 4));

  const int group = dim == 512 ? 16 : 32;
  const uint8_t sb = detail::scale_byte(peak, dim);
  if ((col & (group - 1)) == 0) {
    reinterpret_cast<uint8_t*>(dst)[detail::scale_offset(col, dim)] = sb;
  }
  const float s = __half2float(detail::scale_value(sb, dim));
  reinterpret_cast<uint16_t*>(dst)[tid] =
      detail::nibble(a, s) | (detail::nibble(b, s) << 4) |
      (detail::nibble(c, s) << 8) | (detail::nibble(d, s) << 12);
}

}  // namespace onecat::mla_history

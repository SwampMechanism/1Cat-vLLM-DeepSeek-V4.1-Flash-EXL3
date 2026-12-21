// SPDX-License-Identifier: Apache-2.0
// MLA window addressing and compressed-key staging shared by SIMT and HMMA.
#pragma once

#include "mla_common.cuh"
#include "mla_history.cuh"

namespace onecat::mla_cache {

constexpr int kWindow = 128;
constexpr int kDim = 512;

// Prep publishes the entire step before the first query runs. Reserve room
// for that step in addition to the preceding window, including on replay.
inline bool valid_window(const OnecatMlaWindow& w, const void* base, int dim,
                         int tokens, int width = kWindow) {
  if (w.stride == 0) return true;
  return dim == kDim && width == kWindow && w.state_slots && w.slots > 1 &&
         w.stride >= int64_t(kWindow) + tokens &&
         int64_t(w.slots) * w.stride <= INT64_MAX / (kDim * 2) &&
         (reinterpret_cast<uintptr_t>(w.state_slots) & 3u) == 0 &&
         (reinterpret_cast<uintptr_t>(base) & 15u) == 0;
}

__host__ __device__ __forceinline__ int compressed_rows(
    const OnecatMlaAttnDesc& d) {
  return d.ratio == 2 && d.block_size > 1 ? d.block_size / 2 : d.block_size;
}

// Dispatch admits only ratios 0, 1 and 2. Keep pos+1 representable even at
// INT_MAX; an unsigned comparison against the result also excludes negative tk.
__device__ __forceinline__ unsigned visible_rows(int pos, int ratio) {
  if (!ratio) return 0;
  const unsigned length = unsigned(pos) + 1u;
  return ratio == 2 ? length / 2 : length;
}

inline bool valid_history(const OnecatMlaAttnDesc& d, int dim) {
  const bool legacy = d.history.shards == 0 && d.history.packed == 0;
  if (!d.ratio || !d.topk) return legacy;
  // The old paged API also allowed window-only calls with absent top-k inputs.
  if (!d.comp_cache_fp16 || !d.topk_indices) return legacy && !d.window.stride;
  if (dim != kDim) return legacy;
  if (!legacy && d.block_size % d.ratio != 0) return false;
  const int rows = compressed_rows(d);
  // The history codec accepts 8/16-row pages. Keep other local FP16 page
  // sizes on the original paged addressing path, never a peer/packed layout.
  if (rows != 8 && rows != 16) {
    return legacy && (reinterpret_cast<uintptr_t>(d.comp_cache_fp16) & 15u) == 0;
  }
  return mla_history::valid(d.history, d.comp_cache_fp16, rows, kDim);
}

// Callers check seq and absolute position before forming either address.
template <typename T>
__device__ __forceinline__ T* ring_base(T* cache, const OnecatMlaWindow& w,
                                        int seq) {
  const int slot = __ldg(w.state_slots + seq);
  // Padded graph rows share the last slot. Neither read nor race to write it.
  if (slot < 0 || slot >= w.slots - 1) return nullptr;
  return cache + int64_t(slot) * w.stride * kDim;
}

template <typename T>
__device__ __forceinline__ T* paged_row(T* cache, const int32_t* pages,
                                        int max_pages, int rows, int pos,
                                        int dim = kDim) {
  const int page = rows == 16 ? pos >> 4 : pos / rows;
  if (page >= max_pages) return nullptr;
  const int pb = __ldg(pages + page);
  if (pb < 0) return nullptr;
  const int offset = rows == 16 ? pos & 15 : pos - page * rows;
  return cache + (int64_t(pb) * rows + offset) * dim;
}

struct Keys {
  const half* window;
  const int32_t* pages;
  const int32_t* indices;
  int first, win_count, total;
  unsigned comp_limit;
};

// Resolve slot and ring wrap once per query, not for each planned key.
// SIMT historically scans all top-k entries; HMMA clips to visible columns.
template <bool ScanAll = false>
__device__ __forceinline__ Keys query_keys(const OnecatMlaAttnDesc& d, int tok,
                                           int pos) {
  const int seq = __ldg(d.token_to_seq + tok);
  if (seq < 0 || pos < 0) return {};
  int first = pos >= d.window_size ? pos - d.window_size + 1 : 0;
  const int count = pos - first + 1;
  const half* base = static_cast<const half*>(d.win_cache_fp16);
  if (d.window.stride) {
    base = ring_base(base, d.window, seq);
    if (!base) return {};
    first %= d.window.stride;
  }
  const unsigned limit = visible_rows(pos, d.ratio);
  const int ncomp = (limit && d.comp_cache_fp16 && d.topk_indices)
                        ? (ScanAll ? d.topk : int(min(unsigned(d.topk), limit)))
                        : 0;
  const int32_t* pages = (!d.window.stride || ncomp)
                             ? d.block_table + int64_t(seq) * d.max_blocks_per_seq
                             : nullptr;
  const int32_t* indices =
      ncomp ? d.topk_indices + int64_t(tok) * d.topk : nullptr;
  return {base, pages, indices, first, count, count + ncomp, limit};
}

__device__ __forceinline__ const half* key_ptr(const OnecatMlaAttnDesc& d,
                                               const Keys& keys, int k) {
  if (k >= keys.total) return nullptr;
  if (k < keys.win_count) {
    int row = keys.first + k;
    if (d.window.stride) {
      // At most one wrap: win_count <= 128 < stride.
      if (row >= d.window.stride) row -= d.window.stride;
      return keys.window + int64_t(row) * kDim;
    }
    return paged_row(keys.window, keys.pages, d.max_blocks_per_seq,
                     d.block_size, row);
  }
  const int tk = __ldg(keys.indices + (k - keys.win_count));
  if (unsigned(tk) >= keys.comp_limit) return nullptr;
  const auto* local = static_cast<const half*>(d.comp_cache_fp16);
  const int rows = compressed_rows(d);
  if (rows != 8 && rows != 16) {
    return paged_row(local, keys.pages, d.max_blocks_per_seq, rows, tk);
  }
  const int page = rows == 8 ? tk >> 3 : tk >> 4;
  if (page >= d.max_blocks_per_seq) return nullptr;
  return mla_history::row_ptr(d.history, local, __ldg(keys.pages + page),
                              rows, tk & (rows - 1), kDim);
}

template <bool Decode>
__device__ __forceinline__ uint4 load_key(const half* row, int col,
                                          bool compressed, bool packed) {
  if (!row) return make_uint4(0, 0, 0, 0);
  if (compressed) return mla_history::load8(row, col, kDim, packed);
  const auto* vec = reinterpret_cast<const uint4*>(row + col);
  if constexpr (Decode) return __ldcg(vec);
  return __ldg(vec);
}

// KC=32, 256 threads, four rows/pass. Only compact local hits request all
// eight passes at once. Keep the shorter live ranges for FP4 expansion.
template <bool Decode, bool Packed, int DenseBatch = 4>
__device__ __forceinline__ void stage_rows(half* ks, const half* const* srcs,
                                          int window_left) {
  static_assert(DenseBatch == 4 || (Decode && !Packed && DenseBatch == 8));
  constexpr int batch = Packed ? (Decode ? 2 : 1) : DenseBatch;
  const int row = int(threadIdx.x) >> 6;
  const int col = (int(threadIdx.x) & 63) * 8;
#pragma unroll 1
  for (int start = row; start < 32; start += 4 * batch) {
    uint4 v[batch];
#pragma unroll
    for (int u = 0; u < batch; ++u) {
      const int j = start + 4 * u;
      v[u] = load_key<Decode>(srcs[j], col, j >= window_left, Packed);
    }
#pragma unroll
    for (int u = 0; u < batch; ++u) {
      const int j = start + 4 * u;
      *reinterpret_cast<uint4*>(ks + j * (kDim + 8) + col) = v[u];
    }
  }
}

template <bool Decode>
__device__ __forceinline__ void stage_tile(half* ks, const half* const* srcs,
                                          int window_left, bool packed) {
  if (packed && window_left < 32) {
    stage_rows<Decode, true>(ks, srcs, window_left);
  } else {
    stage_rows<Decode, false>(ks, srcs, window_left);
  }
}

}  // namespace onecat::mla_cache

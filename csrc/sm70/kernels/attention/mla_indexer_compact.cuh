// SPDX-License-Identifier: Apache-2.0
// Candidate ordinals, not key IDs, define radix traversal and tie order.
#pragma once

#include "mla_common.cuh"

namespace {
constexpr int kBlockWidth = 8, kCandidateBlocks = 2048;
constexpr int kCandidateWindow = kBlockWidth * kCandidateBlocks;

__device__ __forceinline__ int candidate_columns(int length) {
  // Source pins the newest (possibly partial) block in the final slot.
  if (length <= kCandidateWindow) return length;
  return kCandidateWindow - kBlockWidth + 1 + (length - 1) % kBlockWidth;
}

__device__ __forceinline__ int candidate_position(const int32_t* blocks,
                                                   int length, int col) {
  // L20 does not populate the list for these rows, even in a long batch.
  if (length <= kCandidateWindow) return col;
  const uint32_t block = __ldg(blocks + col / kBlockWidth);
  if (block > static_cast<uint32_t>((length - 1) / kBlockWidth)) return -1;
  return static_cast<int>(block) * kBlockWidth + col % kBlockWidth;
}

// FP32 verify scores are written in per-query candidate order. 'length' is
// the no-read sentinel for index_key8; never index a padded lane or a bad ID.
__device__ __forceinline__ int compact_key(const int32_t* lists, int row,
                                           int length, int col) {
  if (col >= candidate_columns(length)) return length;
  const int key = candidate_position(lists + int64_t(row) * kCandidateBlocks, length, col);
  return key >= 0 && key < length ? key : length;
}

// Aligned TP4 RS+AG uses reduce4_sym_fp16_u4: (0+2)+(1+3) in FP32.
// Chunk/slice ownership only swaps operands of these pairs and their sum.
// But each chunk's <8-element scalar tail adds ranks serially! All nonfinal
// chunks are multiples of 8. Append the original final scalar suffix after
// the vector region and read it instead of the corresponding compact lanes.
__host__ __device__ constexpr int scalar_suffix(int rows, int width) {
  return static_cast<int>((static_cast<uint32_t>(rows) * uint32_t(width)) & 7u);
}

__device__ __forceinline__ int compact_column(int row, int rows, int width,
                                              int col, int key) {
  const int first_scalar = width - scalar_suffix(rows, width);
  if (row != rows - 1 || key < first_scalar) return col;
  return kCandidateWindow + (key - first_scalar);
}

__global__ __launch_bounds__(256, 4) void mla_gather_candidates_fp16_kernel(
    const uint16_t* __restrict__ scores, const int32_t* __restrict__ positions,
    const int32_t* __restrict__ blocks, uint16_t* __restrict__ compact,
    int width, int cap) {
  const int row = blockIdx.y, rows = gridDim.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int pos = __ldg(positions + row);
  const int length = pos < 0 ? 0 : min(pos, cap - 1) + 1;
  const auto* src = scores + int64_t(row) * width;
  auto* dst = compact + int64_t(row) * kCandidateWindow;
  const int tail = scalar_suffix(rows, width);
  if (row == rows - 1 && col < tail) {
    const int key = width - tail + col;
    dst[kCandidateWindow + col] = key < length ? __ldg(src + key) : 0;
  }
  // All ranks fill the same fixed extent. Padding is never histogrammed;
  // zero is not a valid masking sentinel when the real scores are negative.
  uint16_t bits = 0;
  if (col < candidate_columns(length)) {
    const int key = candidate_position(blocks + int64_t(row) * kCandidateBlocks,
                                       length, col);
    if (key >= 0 && key < length &&
        compact_column(row, rows, width, col, key) == col) {
      bits = __ldg(src + key);
    }
  }
  dst[col] = bits;
}
}  // namespace

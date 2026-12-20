// SPDX-License-Identifier: Apache-2.0
// Two group-major QPN8 banks in one grid, with no intermediate concat.
#pragma once

#include "fp8_qpn8_target12.cuh"

namespace onecat::sm70::target12_fp8 {
namespace {

constexpr int kGroupedCols = 16;

__global__ __launch_bounds__(256, 2) void grouped13(
    const uint4* __restrict__ x, const uint4* __restrict__ w,
    const float* __restrict__ scales, half* __restrict__ y, int m) {
  constexpr int C = kGroupedCols;
  constexpr int width = 16 * C;
  __shared__ alignas(8) float p[6][width];
  const Tile<C> t{};
  // Y tiles 0..31 and 32..63 index consecutive groups in both W and Y.
  const int group = blockIdx.y / 32;
  const int row = (t.lane & 3) + ((t.lane & 16) >> 2);
  const auto* a = x + (group * m + (row < m ? row : 0)) * 512;
  const auto* q = w + blockIdx.y * 8192 + t.mapped;
  const auto* sc = scales + blockIdx.y * 128;
  MmaAcc8 sum;
  sum.zero();
  // Preserve the 16 contiguous splits, eight scaled dots per split and
  // serial final sum of the two separate projections.
  blocks<8, 1>(q, a, t.slot * 8, [&](int i, const MmaAcc8& b) {
    const float s = __ldg(sc + t.slot * 8 + i) * 256.0f;
    sum.v0 = __fmaf_rn(b.v0, s, sum.v0);
    sum.v1 = __fmaf_rn(b.v1, s, sum.v1);
    sum.v2 = __fmaf_rn(b.v2, s, sum.v2);
    sum.v3 = __fmaf_rn(b.v3, s, sum.v3);
    sum.v4 = __fmaf_rn(b.v4, s, sum.v4);
    sum.v5 = __fmaf_rn(b.v5, s, sum.v5);
    sum.v6 = __fmaf_rn(b.v6, s, sum.v6);
    sum.v7 = __fmaf_rn(b.v7, s, sum.v7);
  });
  const int r = (t.lane & 1) + ((t.lane & 16) >> 2);
  const int c = t.col ^ ((r & 1) * 4);
  if (r < m) store_row(p[r] + t.slot * C, c, sum.v0, sum.v1, sum.v4, sum.v5);
  if (r < 2) store_row(p[r + 2] + t.slot * C, c, sum.v2, sum.v3, sum.v6, sum.v7);
  __syncthreads();
  for (int j = t.warp; j < m; j += width / 32) {
    if (t.lane < C) {
      y[j * 2048 + t.out + t.lane] = reduce<C, 16>(p[j], t.lane ^ ((j & 1) * 4));
    }
  }
}

}  // namespace
}  // namespace onecat::sm70::target12_fp8

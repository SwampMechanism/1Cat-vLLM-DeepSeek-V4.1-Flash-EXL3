// SPDX-License-Identifier: Apache-2.0
// Fused short text routing and ZIP input preparation. Included after the
// routed plan, H128, and activation helpers in moe_exl3.cu.
#pragma once

#include <math_constants.h>

#include "exl3_zip.cuh"

namespace onecat::exl3::zip {

constexpr int kHidden = 5120, kExperts = 384, kTop = 6;
constexpr float kScale = 1.5f, kLimit = 10.f;
constexpr unsigned kAll = 0xffffffffu;

// Same K256 intervals and reduction tree as the single-tile HMMA router.
// Each quad pair loads its own K8 directly, without staging W through SMEM.
__global__ void __launch_bounds__(256, 2) direct_scores(
    const half* __restrict__ x, const half* __restrict__ w,
    const float* __restrict__ bias, float2* __restrict__ pairs, int m) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int row = (lane & 3) + ((lane & 16) >> 2);
  const int k8 = (tid >> 5) * 4 + ((lane >> 2) & 3);
  const uint4* b = reinterpret_cast<const uint4*>(w) + (blockIdx.x * 8 + row) * (kHidden / 8) + k8;
  const uint4* a = reinterpret_cast<const uint4*>(x) + (row < m ? row : 0) * (kHidden / 8) + k8;
  float c[8]{};
#pragma unroll 5
  for (int j = 0; j < kHidden / 256; ++j) {
    const uint4 wb = __ldg(b + j * 32);
    const uint4 xa = row < m ? __ldg(a + j * 32) : make_uint4(0, 0, 0, 0);
    mma884(c, xa.x, xa.y, wb.x, wb.y);
    mma884(c, xa.z, xa.w, wb.z, wb.w);
  }

  __shared__ float red[8][8][9];
  const int warp = tid >> 5, qp = (lane >> 2) & 3, e0 = blockIdx.x * 8;
  const int out_row = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int out_col = lane & 2;
  const float b_e = tid < 64 && bias ? __ldg(bias + e0 + (tid & 7)) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = c[i];
    v += __shfl_xor_sync(kAll, v, 4);
    v += __shfl_xor_sync(kAll, v, 8);
    if (qp == 0) red[warp][out_row | (i & 2)][out_col | (i & 1) | (i & 4)] = v;
  }
  __syncthreads();
  if (tid < 64) {
    const int tok = tid >> 3, col = tid & 7;
    if (tok >= m) return;
    const float z = (red[0][tok][col] + red[1][tok][col]) +
                    (red[2][tok][col] + red[3][tok][col]) +
                    (red[4][tok][col] + red[5][tok][col]) +
                    (red[6][tok][col] + red[7][tok][col]);
    const float sp = z > 20.f ? z : (z < -20.f ? __expf(z) : __logf(1.f + __expf(z)));
    const float score = sqrtf(fmaxf(sp, 0.f));
    pairs[size_t(tok) * kExperts + e0 + col] = make_float2(score, score + b_e);
  }
}

// Lanes [0,6) each return one winner. Break ties by minimum global expert
// ID, not by first lane: a lane spans twelve different bands of experts.
__device__ __forceinline__ int elect(const float2* pairs) {
  const int lane = threadIdx.x & 31;
  float v[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) v[i] = __ldg(pairs + 32 * i + lane).y;
  int mine = 0;
#pragma unroll 1
  for (int k = 0; k < kTop; ++k) {
    float b[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) b[i] = fmaxf(v[i], v[i + 6]);
    float best = fmaxf(fmaxf(b[0], b[1]), fmaxf(fmaxf(b[2], b[3]), fmaxf(b[4], b[5])));
    best = fmaxf(best, -CUDART_INF_F);
#pragma unroll
    for (int mask = 16; mask; mask >>= 1)
      best = fmaxf(best, __shfl_xor_sync(kAll, best, mask));
    int id = kExperts;
#pragma unroll
    for (int i = 11; i >= 0; --i) if (v[i] == best) id = i * 32 + lane;
    const unsigned peers = __ballot_sync(kAll, id < kExperts);
    if (__popc(peers) == 1) {
      id = __shfl_sync(kAll, id, __ffs(peers) - 1);
    } else {
#pragma unroll
      for (int mask = 16; mask; mask >>= 1) id = min(id, __shfl_xor_sync(kAll, id, mask));
    }
    if (id == kExperts) id = 0;
    if (lane == k) mine = id;
#pragma unroll
    for (int i = 0; i < 12; ++i) if (id == i * 32 + lane) v[i] = -CUDART_INF_F;
  }
  return mine;
}

// One leader per eight occurrences of the same expert. Only its wave owns
// these original slots, even if the next tile belongs to the same expert.
__device__ __forceinline__ void emit_tile(Plan p, int tile, int slot, uint4 rec,
    unsigned long long matches, int slots, int cut, int16_t* masks) {
  matches &= ~0ull << slot;
  const int n = min(__popcll(matches), 8);
  unsigned long long packed = 0;
#pragma unroll 1
  for (int i = 0; i < n; ++i) {
    const int s = __ffsll(matches) - 1;
    matches &= matches - 1;
    packed |= static_cast<unsigned long long>(s) << (i * 8);
    masks[s + (tile < cut ? 0 : slots)] = int16_t(rec.y);
  }
  p.tiles[tile] = make_uint4(rec.x, rec.z | (n << 8), unsigned(packed), unsigned(packed >> 32));
}

// One warp covers up to 36 slots. Match slots 0..31, then fold the four
// possible tail slots into both sets before computing leader prefixes.
__device__ __forceinline__ void ballot_plan(const Routes& r, Plan p, int cut, int16_t* masks) {
  const int lane = threadIdx.x & 31, tail = lane + 32;
  const uint4 a = lane < r.slots ? r.lookup(lane) : uint4{};
  const uint4 b = tail < r.slots ? r.lookup(tail) : uint4{};
  const int lo = a.z ? r.ids[lane] : kExperts, hi = b.z ? r.ids[tail] : kExperts;
  unsigned long long low = __match_any_sync(kAll, lo), high = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int id = __shfl_sync(kAll, hi, j);
    const unsigned members = __ballot_sync(kAll, lo == id);
    if (lo == id) low |= 1ull << (32 + j);
    if (hi == id) high |= 1ull << (32 + j);
    if (lane == j) high |= members;
  }
  const unsigned before = (1u << lane) - 1u;
  const bool first = a.z && (__popc(unsigned(low) & before) % 8 == 0);
  const bool last = b.z && (__popcll(high & ((1ull << tail) - 1)) % 8 == 0);
  const unsigned leaders = __ballot_sync(kAll, first);
  const unsigned extra = __ballot_sync(kAll, last);
  auto reset = [&](int s, uint4 rec) {
    if (s < r.slots) {
      p.scale_rows(r.slots)[s] = rec.z ? int(rec.y) : -1;
      p.tiles[s] = uint4{};
      masks[s] = masks[s + r.slots] = -1;
    }
  };
  reset(lane, a);
  reset(tail, b);
  __syncwarp(kAll);  // do not clear another lane's freshly published tile or mask
  if (first) emit_tile(p, __popc(leaders & before), lane, a, low, r.slots, cut, masks);
  if (last) emit_tile(p, __popc(leaders) + __popc(extra & before), tail, b, high,
                      r.slots, cut, masks);
}

// One whole warp per H128. Both schedules use the same FP32 transform and
// round to ZIP exactly once, after multiplying by the validated scale row.
__device__ __forceinline__ void prepare_pair(const half* x, const half* sc, half* a, int slots) {
  float v[4], g[4], u[4];
  read4(x, v);
  read4(sc, g);
  read4(sc + kHidden, u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    g[j] *= v[j];
    u[j] *= v[j];
  }
  had(g);
  had(u);
  zip4(a, g);
  zip4(a + slots * kHidden, u);
}

#if ONECAT_EXL3_ELECT_ONCE
// A separate launch on the origin stream sees all of ballot_plan's stores,
// including -1 for rejected routes on a dirty replay. No metadata re-lookup.
__global__ void __launch_bounds__(192, 4) prepare_chosen(RoutedScales r, const half* x, half* a) {
  const int tok = blockIdx.y, slot = tok * kTop + (threadIdx.x >> 5);
  const half* row = r.scale_row(slot);
  if (!row) return;
  const int col = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
  prepare_pair(x + tok * kHidden + col, row + col, a + slot * kHidden + col, r.slots);
}
#endif

// CTA zero publishes the routing outputs and plan. In the one-CTA build
// fold out the local elections entirely; in the control, other CTAs elect
// independently. Neither schedule waits for another CTA in the same grid.
__global__ void __launch_bounds__(192, 4) elect_prepare(
    Routes r, Plan p, const half* x, half* a, const float2* pairs,
    int* ids, float* weights, int cut, int16_t* masks) {
  __shared__ int chosen[6 * kTop];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int b = ONECAT_EXL3_ELECT_ONCE ? -1 : int(blockIdx.x) - 1;
  const int tok = b < 0 ? warp : b / (kHidden / 128);
  if (b < 0 ? warp * kTop < r.slots : warp == 0) {
    const int s = tok * kTop + lane;
    const float2* row = pairs + tok * kExperts;
    const int e = elect(row);
    if (lane < kTop) chosen[b < 0 ? s : lane] = e;
    if (b < 0) {
      const float w = lane < kTop ? __ldg(row + e).x : 0.f;
      float sum = 0.f;
#pragma unroll
      for (int j = 0; j < kTop; ++j) sum += __shfl_sync(kAll, w, j);
      if (lane < kTop) {
        ids[s] = e;
        weights[s] = w * (kScale / fmaxf(sum, 1e-20f));
      }
    }
  }
  __syncthreads();
  r.ids = chosen;
  r.top = kTop; r.h = kHidden; r.experts = kExperts;
  if (b < 0) {
    if (warp == 0) ballot_plan(r, p, cut, masks);
    return;
  }
  const uint4 rec = r.lookup(warp);
  if (!rec.z) return;  // whole warp; no invalid scale address or partial shuffle
  const int col = (b % (kHidden / 128)) * 128 + lane * 4;
  const int off = (tok * kTop + warp) * kHidden + col;
  prepare_pair(x + tok * kHidden + col, r.scale_row(rec) + col, a + off, r.slots);
}

template <int Width>
__global__ void __launch_bounds__(128) zip_activate(RoutedScales r, const float* y,
                                                   half* out, int split, float limit) {
  activate<Width>(r, y, out, split, limit, [](half* dst, const float (&v)[4]) { zip4(dst, v); });
}

}  // namespace onecat::exl3::zip

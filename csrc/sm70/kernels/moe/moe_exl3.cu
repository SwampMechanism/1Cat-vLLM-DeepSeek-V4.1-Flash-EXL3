// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SM70 routed EXL3. H128 and MUL1 arithmetic adapted from philbert440's
// Apache-2.0 exl3_moe_sm70.cu. V2 native routing, workspace and launch policy.
#include "onecat/ops_moe.h"
#include "runtime/internal.hpp"
#include "exl3_strip.cuh"
#ifndef ONECAT_TARGET12_EXL3
#define ONECAT_TARGET12_EXL3 0
#endif
#if ONECAT_TARGET12_EXL3
#include "exl3_target12.cuh"
#endif
#ifndef ONECAT_EXL3_FLOW_ZIP
#define ONECAT_EXL3_FLOW_ZIP 0
#endif
#ifndef ONECAT_EXL3_PANEL32
#define ONECAT_EXL3_PANEL32 0
#endif
#ifndef ONECAT_EXL3_ELECT_ONCE
#define ONECAT_EXL3_ELECT_ONCE 0
#endif
#ifndef ONECAT_EXL3_SHARED_A
#define ONECAT_EXL3_SHARED_A 0
#endif

#include <algorithm>
#include <cmath>

namespace onecat::exl3 {

constexpr int kChunkMax = 1024, kMaxTop = 8, kMaxExperts = 384;

__device__ __forceinline__ int scale_stride(int h, int i) { return 3 * (h + i); }

struct Routes {
  const uint4* meta;
  const half* scales;
  const int* ids;
  size_t words;
  int h, i, experts, local, top, slots;

  __device__ __forceinline__ uint4 lookup(int s) const {
    unsigned e = ids[s];
    if (e >= unsigned(experts)) return {};
    uint4 a = meta[e];
    // Bounds also protect graph padding, remote EP routes and corrupted
    // offsets. Never form a weight pointer from a skipped expert.
    if ((a.x & 3u) || a.y >= unsigned(local) || a.w || a.z < 4 || a.z > 10 || a.z == 7 || a.z == 9 ||
        size_t(a.x) + 3ull * (h * i / 64) * a.z > words) return {};
    return a;
  }
  __device__ __forceinline__ const half* scale_row(uint4 a) const {
    return scales + a.y * scale_stride(h, i);
  }
};

// Split the existing int per slot into two contiguous arrays: gathered row ->
// slot, then original slot -> validated local scale row (-1 for skipped slots).
// The count stays at the same aligned address even for an odd number of slots.
static_assert(sizeof(int) == 2 * sizeof(int16_t));
static_assert(kChunkMax * kMaxTop - 1 <= INT16_MAX && kMaxExperts - 1 <= INT16_MAX);
struct Plan {
  uint4* tiles;
  int16_t* rows;
  int* count;
  __host__ __device__ int16_t* scale_rows(int slots) const { return rows + slots; }
};

// Only subsequent kernels on this stream can consume the completed plan.
// Preparation's other CTAs still validate their own routes independently.
struct RoutedScales {
  const half* scales;
  const int16_t* rows;
  int h, i, top, slots;

  __device__ __forceinline__ const half* scale_row(int s) const {
    const int row = rows[s];
    return row < 0 ? nullptr : scales + row * scale_stride(h, i);
  }
};

// One CTA, concurrent with input preparation. No D2H counts, no sort,
// padded per-expert rows or separate bit buckets. Assignment order within
// one expert is immaterial: every row writes exactly its original slot.
__device__ __forceinline__ void plan(const Routes& r, Plan p, int mt) {
  __shared__ int counts[kMaxExperts], cursor[kMaxExperts], num_rows, num_tiles;
  int t = threadIdx.x;
  for (int e = t; e < r.experts; e += blockDim.x) counts[e] = 0;
  if (!t) num_rows = num_tiles = 0;
  __syncthreads();
  for (int s = t; s < r.slots; s += blockDim.x) {
    const uint4 a = r.lookup(s);
    p.scale_rows(r.slots)[s] = a.z ? int(a.y) : -1;
    if (a.z) atomicAdd(counts + r.ids[s], 1);
  }
  __syncthreads();
  for (int e = t; e < r.experts; e += blockDim.x) {
    int n = counts[e];
    if (n) {
      int base = atomicAdd(&num_rows, n);
      cursor[e] = base;
      int tile = atomicAdd(&num_tiles, (n + mt - 1) / mt);
      uint4 a = r.meta[e];
      for (int j = 0; j < n; j += mt)
        p.tiles[tile++] = make_uint4(a.x, a.z, base + j, min(n - j, mt));
    }
  }
  __syncthreads();
  if (!t) *p.count = num_tiles;
  for (int s = t; s < r.slots; s += blockDim.x) {
    // For an in-range ID, lookup checks only that expert's immutable record.
    // This very slot contributed to counts[e] iff the record was valid.
    const unsigned e = r.ids[s];
    if (e < unsigned(r.experts) && counts[e]) p.rows[atomicAdd(cursor + e, 1)] = s;
  }
}

// Experimental verify schedule. Each live route owns one thread, including
// duplicates in the same token. Store up to eight byte-sized input/output
// slots in the tile itself, avoiding count -> tile -> rows dependencies in
// every W13/W2 CTA. Fill the unused tail on *every* replay (even empty EP).
constexpr int kInlineSlots = 192;
static_assert(kInlineSlots <= 256);
__device__ __forceinline__ void plan_inline(const Routes& r, Plan p) {
  __shared__ int counts[kMaxExperts], first[kMaxExperts], ntiles;
  __shared__ uint4 tiles[kInlineSlots];
  const int s = threadIdx.x;
  for (int e = s; e < r.experts; e += kInlineSlots) counts[e] = 0;
  if (!s) ntiles = 0;
  __syncthreads();
  const uint4 a = s < r.slots ? r.lookup(s) : uint4{};
  if (s < r.slots) p.scale_rows(r.slots)[s] = a.z ? int(a.y) : -1;
  const int e = a.z ? r.ids[s] : 0;
  const int row = a.z ? atomicAdd(counts + e, 1) : -1;
  __syncthreads();
  if (row == 0) first[e] = atomicAdd(&ntiles, (counts[e] + 7) / 8);
  __syncthreads();
  const int id = a.z ? first[e] + row / 8 : 0;
  if (a.z && !(row & 7)) {
    unsigned active = min(counts[e] - row, 8);
    tiles[id] = make_uint4(a.x, a.z | (active << 8), 0, 0);
  }
  __syncthreads();
  if (a.z) reinterpret_cast<unsigned char*>(&tiles[id])[8 + (row & 7)] = s;
  __syncthreads();
  if (s < r.slots) p.tiles[s] = s < ntiles ? tiles[s] : uint4{};
}

__device__ __forceinline__ void had(float (&v)[4]) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float other = __shfl_xor_sync(0xffffffffu, v[j], bit);
      v[j] = (threadIdx.x & bit) ? other - v[j] : v[j] + other;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] *= 0.08838834764831845f;
}

__device__ __forceinline__ void read4(const half* x, float (&v)[4]) {
  uint2 w = *reinterpret_cast<const uint2*>(x);
  v[0] = __half2float(__ushort_as_half(w.x));
  v[1] = __half2float(__ushort_as_half(w.x >> 16));
  v[2] = __half2float(__ushort_as_half(w.y));
  v[3] = __half2float(__ushort_as_half(w.y >> 16));
}

__device__ __forceinline__ void write4(half* x, const float (&v)[4]) {
  auto* h = reinterpret_cast<half2*>(x);
  h[0] = __floats2half2_rn(v[0], v[1]);
  h[1] = __floats2half2_rn(v[2], v[3]);
}

// Gather once for both gate and up. Normally block zero builds the plan.
// For a single TP4 token, let each slot's first FHT lane publish its tile:
// no grouping, count, atomics, extra block or inter-CTA reads are needed.
template <bool Inline, bool Flash = false, bool Single = false>
__global__ void __launch_bounds__(Inline && !Single ? kInlineSlots : 128) exl3_prepare(
    Routes r, Plan p, int mt, const half* x, half* out) {
  // The 1214 TP4 dispatch fixes only the indexing divisors. Keep route
  // validation, H128 transforms and accumulation identical to the control.
  if constexpr (Flash) { r.h = 5120; r.top = 6; r.experts = 384; }
  static_assert(!Single || (Inline && Flash));
  if constexpr (!Single) {
    if (blockIdx.x == 0) {
      if constexpr (Inline) plan_inline(r, p);
      else plan(r, p, mt);
      return;
    }
  }
  constexpr int threads = Inline && !Single ? kInlineSlots : 128;
  int off = ((blockIdx.x - int(!Single)) * threads + threadIdx.x) * 4;
  if (off >= r.slots * r.h) return;
  int s = off / r.h, col = off - s * r.h;
  uint4 a = r.lookup(s);
  if constexpr (Single) {
    // Repeated IDs still own distinct original slots. Invalidate both fields
    // before returning so a bad route cannot reuse a previous graph replay.
    if (!col) {
      p.scale_rows(r.slots)[s] = a.z ? int(a.y) : -1;
      p.tiles[s] = a.z ? make_uint4(a.x, a.z | (1u << 8), s, 0) : uint4{};
    }
  }
  if (!a.z) return;
  float v[4], g[4], u[4];
  read4(x + (s / r.top) * r.h + col, v);
  auto* sc = r.scale_row(a) + col;
  read4(sc, g);
  read4(sc + r.h, u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    g[j] *= v[j];
    u[j] *= v[j];
  }
  had(g);
  had(u);
  write4(out + off, g);
  write4(out + off + r.slots * r.h, u);
}

// The two input layouts differ only in the final store, after the last H128.
template <int Width, class Store>
__device__ __forceinline__ void activate(RoutedScales r, const float* y, half* out,
                                          int split, float limit, Store store) {
  if constexpr (Width != 0) { r.i = Width; r.h = 5120; }
  int off = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  int stride = r.slots * r.i;
  if (off >= stride) return;
  int s = off / r.i;
  const half* sc = r.scale_row(s);
  if (!sc) return;
  sc += 2 * r.h + (off - s * r.i);
  float sg[4], su[4], sd[4], g[4]{}, u[4]{};
  read4(sc, sg);
  read4(sc + r.i, su);
  read4(sc + 2 * r.i, sd);
  for (int z = 0; z < split; ++z) {
    const auto* p = y + z * (2 * stride) + off;
    float4 b = *reinterpret_cast<const float4*>(p);
    float4 c = *reinterpret_cast<const float4*>(p + stride);
    g[0] += b.x; g[1] += b.y; g[2] += b.z; g[3] += b.w;
    u[0] += c.x; u[1] += c.y; u[2] += c.z; u[3] += c.w;
  }
  had(g);
  had(u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float gate = fminf(g[j] * sg[j], limit);
    float up = fminf(fmaxf(u[j] * su[j], -limit), limit);
    g[j] = (gate / (1.f + __expf(-gate))) * up * sd[j];
  }
  had(g);
  store(out + off, g);
}

template <int Width>
__global__ void __launch_bounds__(128) exl3_activate(RoutedScales r, const float* y,
                                                    half* out, int split, float limit) {
  activate<Width>(r, y, out, split, limit, [](half* dst, const float (&v)[4]) { write4(dst, v); });
}

// Deterministic route-order reduction, including the shared expert exactly
// once. No reduction atomics; the existing TP FP32 collective follows this.
template <int Top, bool Flash = false>
__global__ void __launch_bounds__(128) exl3_reduce(RoutedScales r, const float* y,
    const float* weights, const half* shared, float* output) {
  if constexpr (Flash) { r.h = 5120; r.top = 6; }
  int off = (blockIdx.x * 128 + threadIdx.x) * 4;
  if (off >= r.slots / r.top * r.h) return;
  int t = off / r.h, col = off - t * r.h;
  float sum[4]{};
  for (int j = 0; j < (Top ? Top : r.top); ++j) {
    int s = t * r.top + j;
    const half* row = r.scale_row(s);
    if (!row) continue;
    float4 z = *reinterpret_cast<const float4*>(y + s * r.h + col);
    float v[4]{z.x, z.y, z.z, z.w}, sc[4];
    read4(row + 2 * r.h + 3 * r.i + col, sc);
    had(v);
    float weight = weights[s];
#pragma unroll
    for (int q = 0; q < 4; ++q) sum[q] += weight * v[q] * sc[q];
  }
  if (shared) {
    float v[4];
    read4(shared + off, v);
#pragma unroll
    for (int q = 0; q < 4; ++q) sum[q] += v[q];
  }
  *reinterpret_cast<float4*>(output + off) = make_float4(sum[0], sum[1], sum[2], sum[3]);
}

// Top-6 decode/verify: six independent inverse transforms in parallel.
// Publish products and scales separately so warp 0 can reproduce the same
// FP32 FMA order as the serial epilogue. The shared branch is added once.
template <int Tokens>
__global__ void __launch_bounds__(192) exl3_reduce_six(RoutedScales r, const float* y,
    const float* weights, const half* shared, float* output, int split) {
  const int lane = threadIdx.x & 31, route = threadIdx.x >> 5;
  const int h = Tokens ? 5120 : r.h;
  const int slots = Tokens ? Tokens * 6 : r.slots;
  int t = blockIdx.y, col = blockIdx.x * 128 + lane * 4, s = t * 6 + route;
  const half* row = r.scale_row(s);
  float v[4]{}, sc[4]{};
  if (row) {
    read4(row + 2 * h + 3 * r.i + col, sc);
    for (int z = 0; z < split; ++z) {
      float4 b = *reinterpret_cast<const float4*>(y + (z * slots + s) * h + col);
      v[0] += b.x; v[1] += b.y; v[2] += b.z; v[3] += b.w;
    }
    had(v);
    float w = weights[s];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= w;
  }
  __shared__ float4 value[6][32], scale[6][32];
  value[route][lane] = make_float4(v[0], v[1], v[2], v[3]);
  scale[route][lane] = make_float4(sc[0], sc[1], sc[2], sc[3]);
  __syncthreads();
  if (route == 0) {
    float sum[4]{};
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      float4 u = value[j][lane], b = scale[j][lane];
      sum[0] += u.x * b.x; sum[1] += u.y * b.y;
      sum[2] += u.z * b.z; sum[3] += u.w * b.w;
    }
    int off = t * h + col;
    if (shared) {
      read4(shared + off, v);
#pragma unroll
      for (int j = 0; j < 4; ++j) sum[j] += v[j];
    }
    *reinterpret_cast<float4*>(output + off) = make_float4(sum[0], sum[1], sum[2], sum[3]);
  }
}

struct Policy {
  int mt, split;
  bool wide_down;
  int down_split = 1;
};

constexpr int kNarrowMax = 64;

// Keep all decisions host-side and independent of device values: graph
// replay can change every route without changing the launch topology.
static constexpr Policy choose(int m, int h, int i, bool ep, int tuning) {
  // Split small W13 once the routed CTA count falls below saturation.
  // Whole-expert ranks have a much longer W2 walk and fewer live rows.
  int split = m <= 2 || (m <= 6 && i <= 512) ? 4 : m <= 16 ? 2 : 1;
  Policy p{m > kNarrowMax ? 16 : 8, split, m >= 32, ep && m <= 2 ? 4 : 1};
  switch (tuning) {
    case 1: p = {1, 1, false}; break;  // ungrouped reference
    case 2: p = {8, 1, false}; break;
    case 3: p = {8, 4, false}; break;
    case 4: p = {16, 1, false}; break;
    case 5: p = {8, 2, false}; break;
    case 6: p = {8, split, true}; break;
    case 7: p = {8, 8, false}; break;
    case 8: p = {8, 4, false, 4}; break;
    case 9: p = {8, 2, false, 2}; break;
    case 10: p = {8, split, false}; break;  // serial epilogue control
    case 11: break;  // inline tile, otherwise identical to policy zero
    case 12: p = {8, 4, false}; break;  // inline tile vs policy three
    case 13: break;  // matched generic-index control for the 1214 TP4 path
    case 14: break;  // same policy as 0, only change SM70 strip reads
  }
  while ((h / 64) % p.split) p.split /= 2;
  while ((i / 64) % p.down_split) p.down_split /= 2;
  return p;
}

template <bool Gate, bool Coop, int Groups, bool Inline = false, bool Single = false>
static void project(Matrix a, int bound, int split, cudaStream_t stream, bool warp_read = false,
                    bool shared_a = false) {
  int nx = a.n / (Coop ? 32 : 128);
  int ny = bound * (Gate ? 2 : 1);
  // choose() enforces exact division. Avoid a device reciprocal + integer
  // correction in every CTA, including the small split-K decode grids.
  a.span = a.k / (16 * split * (Coop ? 4 : 1));
  dim3 grid(nx, ny, split);
  // Only one height can be staged in a build. Tuning 11 and small chunks
  // retain the direct MT16 specialization even when PANEL32 is enabled.
  if constexpr (ONECAT_EXL3_SHARED_A && !Coop && Groups == (ONECAT_EXL3_PANEL32 ? 4 : 2)) {
    static_assert(!Inline && !Single);
    if (shared_a) {
      exl3_mixed<Gate, false, Groups, 1, false, false, false, true><<<grid, 128, 0, stream>>>(a);
      return;
    }
  }
  if constexpr (!Inline && Groups != 4) {
    if (warp_read) {
      exl3_mixed<Gate, Coop, Groups, 1, false, true><<<grid, 128, 0, stream>>>(a);
      return;
    }
  }
  exl3_mixed<Gate, Coop, Groups, 1, Inline, false, Single><<<grid, 128, 0, stream>>>(a);
}

// Byte offsets per slot, scaled by the full slot count (not interleaved).
// Both FP16 inputs start at zero. W13 writes beyond both inputs, so activation
// can read its FP32 result while replacing the dead gate/up input with W2's
// input. Only after activation on the same stream may W2 reclaim everything
// past that shorter input, including W13's result. The plan outlives both.
struct Scratch {
  size_t gate, down, tiles;
  constexpr size_t slot_bytes() const { return tiles + sizeof(uint4) + sizeof(int); }
};

static constexpr Scratch scratch(int h, int i, Policy p, bool reuse) {
  const size_t gate = std::max(2 * h, i) * sizeof(half);
  const size_t down = reuse ? i * sizeof(half) : gate;
  return {gate, down, std::max(gate + 2 * p.split * i * sizeof(float),
                               down + p.down_split * h * sizeof(float))};
}

struct Chunk {
  int tokens;
  Policy policy;
  Scratch layout;
};

static constexpr Chunk next_chunk(int remaining, int h, int i, int top, bool ep, int tuning,
                                  size_t workspace_bytes) {
  const size_t bytes = workspace_bytes > sizeof(int) ? workspace_bytes - sizeof(int) : 0;
  int m = std::min(kChunkMax, remaining);
  Policy p = choose(m, h, i, ep, tuning);
  if (top != 6) p.down_split = 1;
  for (;;) {
    const Scratch base = scratch(h, i, p, false);
    if (base.slot_bytes() * top * m <= bytes) return {m, p, base};
    if (p.split > 1) { p.split /= 2; continue; }
    if (p.down_split > 1) { p.down_split /= 2; continue; }
    const int capacity = int(bytes / (base.slot_bytes() * top));  // < m <= 1024
    if (!capacity) return {};
    const int chunks = 1 + (remaining - 1) / capacity;
    // Coalesce only if even the shortest original balanced chunk uses the
    // wide, unsplit projections. Balance again across the entire remainder:
    // a greedy 1024 + tiny tail would change the tail's accumulation order.
    if (p.mt == 16 && remaining / chunks > kNarrowMax) {
      const Scratch packed = scratch(h, i, p, true);
      const int limit = std::min(kChunkMax, int(bytes / (packed.slot_bytes() * top)));
      const int merged = 1 + (remaining - 1) / limit;
      if (merged < chunks) return {1 + (remaining - 1) / merged, p, packed};
    }
    m = 1 + (remaining - 1) / chunks;
    p = choose(m, h, i, ep, tuning);
    if (top != 6) p.down_split = 1;
  }
}

// Both rotating TP4 widths must fit the existing allocation, including the
// plan count. One byte short must chunk, never place the count out of bounds.
static_assert([] {
  for (int i : {512, 640}) {
    constexpr size_t budget = 160u << 20;
    const auto c = next_chunk(1024, 5120, i, 6, false, 0, budget);
    const size_t need = c.layout.slot_bytes() * 6144 + sizeof(int);
    if (c.tokens != 1024 || c.policy.mt != 16 || c.policy.split != 1 || need > budget ||
        c.layout.gate != 20480 || c.layout.down != i * sizeof(half) ||
        c.layout.tiles != 20480 + 2 * i * sizeof(float) ||
        next_chunk(1024, 5120, i, 6, false, 14, need).tokens != 1024 ||
        next_chunk(1024, 5120, i, 6, false, 0, need - 1).tokens != 512 ||
        next_chunk(1025, 5120, i, 6, false, 0, budget).tokens != 513 ||
        next_chunk(2048, 5120, i, 6, false, 0, budget).tokens != 1024) return false;
  }
  return true;
}());

static OnecatStatus launch(const OnecatMoeExl3ForwardDesc& d, OnecatStream stream) {
  detail::ScopedDevice guard(detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  cudaStream_t cu = detail::unwrap_stream(stream);
  int h = d.hidden_size, i = d.intermediate_size, top = d.top_k;
  auto* x = static_cast<const half*>(d.hidden_states);
  auto* shared = static_cast<const half*>(d.shared_out_fp16);
  auto* codes = static_cast<const unsigned*>(d.codes);
  bool ep = d.local_experts < d.num_experts;
  const bool tp4 = !ep && top == 6 && d.num_experts == 384 && h == 5120 &&
                   (i == 512 || i == 640);
  // Only actual short calls, not prefill tails. A 4-byte-aligned client
  // remains legal under policy zero; vector packets require 16 here.
  const bool short_tp4 = ONECAT_TARGET12_EXL3 && tp4 && !(reinterpret_cast<uintptr_t>(codes) & 15) &&
                         (d.num_tokens == 1 || d.num_tokens == 5 || d.num_tokens == 6);
  // Same-binary control: reproduce the unmodified short-decode (11) and
  // verify (0) launches, including their respective planners and divisors.
  const int tuning = short_tp4 && d.tuning == 13 ? (d.num_tokens == 1 ? 11 : 0) : d.tuning;
  const bool flash = tp4 && tuning != 13;
  for (int t = 0; t < d.num_tokens;) {
    auto [m, p, layout] = next_chunk(d.num_tokens - t, h, i, top, ep, tuning,
                                     d.workspace_bytes);
    if (!m) {
      detail::set_last_error("EXL3: insufficient workspace for one token");
      return ONECAT_ERR_INVALID_ARG;
    }
    // Match the large prefill regime only AFTER balancing the chunk. The
    // existing planner pairs consecutive MT16 tiles within each expert;
    // scratch, slot strides, K splits and nonzero tuning controls stay put.
    // TP4 fixes both K dimensions to multiples of 128. The shared K32
    // walk needs whole pairs of K16 and four independent N32 strips.
    const bool panel = tp4 && tuning == 0 && m > 256 && p.mt == 16 &&
                       p.wide_down && p.split == 1 && p.down_split == 1;
    const bool shared_a = ONECAT_EXL3_SHARED_A && panel;
    if (ONECAT_EXL3_PANEL32 && panel) p.mt = 32;
    Routes r{reinterpret_cast<const uint4*>(d.meta), static_cast<const half*>(d.scales),
             d.expert_ids + size_t(t) * top, d.codes_bytes / 4, h, i, d.num_experts,
             d.local_experts, top, m * top};
    auto* ws = static_cast<unsigned char*>(d.workspace);
    auto* a = static_cast<half*>(d.workspace);
    auto* gate_out = reinterpret_cast<float*>(ws + r.slots * layout.gate);
    auto* tiles = reinterpret_cast<uint4*>(ws + r.slots * layout.tiles);
    auto* rows = reinterpret_cast<int16_t*>(tiles + r.slots);
    Plan plan{tiles, rows, reinterpret_cast<int*>(rows + 2 * r.slots)};
    const RoutedScales post{r.scales, plan.scale_rows(r.slots), h, i, top, r.slots};
    int bound = std::min(r.slots, d.local_experts + (r.slots - d.local_experts) / p.mt);
    const bool can_inline = p.mt == 8 && !p.wide_down && r.slots <= kInlineSlots;
    const bool target12 = short_tp4 && can_inline && m == d.num_tokens &&
#if ONECAT_TARGET12_VERIFY3
                          // Each verify warp consumes pairs of K16 packets. Reject
                          // odd or partial intervals before either projection launches.
                          (m == 1 || (h % (128 * p.split) == 0 && i % (128 * p.down_split) == 0)) &&
#endif
                          (d.tuning == 0 || (m == 1 && d.tuning == 11));
    const bool small = can_inline && (target12 || tuning == 11 || tuning == 12);
    // Do not specialize single-row tails of a chunked prefill or EP ranks.
    const bool single = small && flash && (target12 || tuning == 11) && d.num_tokens == 1;
    if (single) {
      exl3_prepare<true, true, true><<<6 * 10, 128, 0, cu>>>(r, plan, p.mt, x, a);
    } else if (small) {
      constexpr int cols = 4 * kInlineSlots;
      const int grid = 1 + (r.slots * h + cols - 1) / cols;
      if (flash) exl3_prepare<true, true><<<grid, kInlineSlots, 0, cu>>>(
          r, plan, p.mt, x + size_t(t) * h, a);
      else exl3_prepare<true><<<grid, kInlineSlots, 0, cu>>>(
          r, plan, p.mt, x + size_t(t) * h, a);
    } else if (flash) {
      exl3_prepare<false, true><<<1 + r.slots * 10, 128, 0, cu>>>(
          r, plan, p.mt, x + size_t(t) * h, a);
    } else {
      exl3_prepare<false><<<1 + (r.slots * h + 511) / 512, 128, 0, cu>>>(
          r, plan, p.mt, x + size_t(t) * h, a);
    }
    Matrix gate{codes, tiles, rows, plan.count, a, gate_out, h, i, r.slots};
    const bool warp_read = tuning == 14;
#if ONECAT_TARGET12_EXL3
    if (target12) project_target12<true>(gate, p.split, cu);
    else
#endif
    if (single) project<true, true, 1, true, true>(gate, 6, p.split, cu);
    else if (small) project<true, true, 1, true>(gate, bound, p.split, cu);
#if ONECAT_EXL3_PANEL32
    else if (p.mt == 32) project<true, false, 4>(gate, bound, 1, cu, false, shared_a);
#endif
    else if (p.mt == 16) project<true, false, 2>(gate, bound, 1, cu, warp_read, shared_a);
    else project<true, true, 1>(gate, bound, p.split, cu, warp_read);
    bool parallel = top == 6 && ((m <= 8 && tuning != 10) || p.down_split > 1);
    int nt = parallel && r.slots * i <= 32768 ? 32 : 128;
    const int act = (r.slots * i + 4 * nt - 1) / (4 * nt);
    if (flash && i == 512) exl3_activate<512><<<act, nt, 0, cu>>>(post, gate_out, a, p.split, d.swiglu_limit);
    else if (flash) exl3_activate<640><<<act, nt, 0, cu>>>(post, gate_out, a, p.split, d.swiglu_limit);
    else exl3_activate<0><<<act, nt, 0, cu>>>(post, gate_out, a, p.split, d.swiglu_limit);
    auto* b = reinterpret_cast<float*>(ws + r.slots * layout.down);
    Matrix down{codes, tiles, rows, plan.count, a, b, i, h, r.slots};
#if ONECAT_TARGET12_EXL3
    if (target12) project_target12<false>(down, p.down_split, cu);
    else
#endif
    if (single) project<false, true, 1, true, true>(down, 6, p.down_split, cu);
    else if (small) project<false, true, 1, true>(down, bound, p.down_split, cu);
#if ONECAT_EXL3_PANEL32
    else if (p.mt == 32) project<false, false, 4>(down, bound, 1, cu, false, shared_a);
#endif
    else if (p.mt == 16 || p.wide_down) project<false, false, 2>(down, bound, 1, cu, warp_read, shared_a);
    else project<false, true, 1>(down, bound, p.down_split, cu, warp_read);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    if (t == 0 && d.shared_done_event) {
      auto status = onecat_stream_wait_event(stream, d.shared_done_event);
      if (status != ONECAT_OK) return status;
    }
    auto* sh = shared ? shared + size_t(t) * h : nullptr;
    auto* weights = d.expert_weights + size_t(t) * top;
    auto* out = d.output_fp32 + size_t(t) * h;
    int blocks = (m * h + 511) / 512;
    if (parallel) {
      dim3 grid(h / 128, m);
      if (h == 5120 && m == 6)
        exl3_reduce_six<6><<<grid, 192, 0, cu>>>(post, b, weights, sh, out, p.down_split);
      else if (h == 5120 && m == 1)
        exl3_reduce_six<1><<<grid, 192, 0, cu>>>(post, b, weights, sh, out, p.down_split);
      else
        exl3_reduce_six<0><<<grid, 192, 0, cu>>>(post, b, weights, sh, out, p.down_split);
    } else if (flash) exl3_reduce<6, true><<<blocks, 128, 0, cu>>>(post, b, weights, sh, out);
    else if (top == 6) exl3_reduce<6><<<blocks, 128, 0, cu>>>(post, b, weights, sh, out);
    else exl3_reduce<0><<<blocks, 128, 0, cu>>>(post, b, weights, sh, out);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    t += m;
  }
  return ONECAT_OK;
}

static OnecatStatus validate(const OnecatMoeExl3ForwardDesc* d) {
  if (!d || !d->hidden_states || !d->codes || !d->scales || !d->meta ||
      !d->expert_ids || !d->expert_weights || !d->output_fp32 || !d->workspace ||
      d->num_tokens < 0 || d->num_experts < 1 || d->num_experts > onecat::exl3::kMaxExperts ||
      d->local_experts < 1 || d->local_experts > d->num_experts ||
      d->hidden_size <= 0 || d->hidden_size > 5120 || d->hidden_size % 128 ||
      d->intermediate_size <= 0 || d->intermediate_size > 2304 || d->intermediate_size % 128 ||
      d->top_k < 1 || d->top_k > onecat::exl3::kMaxTop || d->top_k > d->num_experts ||
      !std::isfinite(d->swiglu_limit) || d->swiglu_limit <= 0.f ||
      !d->codes_bytes || (d->codes_bytes & 3) || d->tuning < 0 || d->tuning > 14 ||
      (d->tuning == 14 && (reinterpret_cast<uintptr_t>(d->codes) & 15)) ||
      (reinterpret_cast<uintptr_t>(d->workspace) & 15) ||
      (reinterpret_cast<uintptr_t>(d->meta) & 15) ||
      ((reinterpret_cast<uintptr_t>(d->codes) | reinterpret_cast<uintptr_t>(d->expert_ids) |
        reinterpret_cast<uintptr_t>(d->expert_weights)) & 3) ||
      (reinterpret_cast<uintptr_t>(d->output_fp32) & 15) ||
      ((reinterpret_cast<uintptr_t>(d->scales) | reinterpret_cast<uintptr_t>(d->hidden_states) |
        reinterpret_cast<uintptr_t>(d->shared_out_fp16)) & 7)) {
    onecat::detail::set_last_error("EXL3: invalid routed descriptor, shape or alignment");
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

}  // namespace onecat::exl3

extern "C" OnecatStatus onecat_moe_exl3_forward_fp32(
    const OnecatMoeExl3ForwardDesc* d, OnecatStream stream) {
  if (d && !d->num_tokens) return ONECAT_OK;
  const auto status = onecat::exl3::validate(d);
  if (status != ONECAT_OK) return status;
  return onecat::exl3::launch(*d, stream);
}

#if ONECAT_EXL3_FLOW_ZIP
#include "exl3_flow.cuh"

namespace onecat::exl3::zip {

// Keep the entire original short layout, including the reserved plan count.
// The waves can overlap, so neither activation nor down may reuse W13 space.
struct WaveScratch {
  size_t act, down, masks, end;
  constexpr bool operator==(const WaveScratch&) const = default;
};

static constexpr WaveScratch append(Scratch base, size_t slots, int width) {
  const size_t bytes = base.slot_bytes() * slots + sizeof(int);
  const size_t act = (bytes + 15) & ~size_t(15);
  const size_t down = act + slots * width * sizeof(half);
  const size_t masks = down + slots * kHidden * sizeof(float);
  return {act, down, masks, masks + 2 * slots * sizeof(int16_t)};
}

static constexpr bool exact_layout(int m, int i, WaveScratch expected) {
  const auto c = next_chunk(m, kHidden, i, kTop, false, 0, expected.end);
  return c.tokens == m && c.layout.gate == 20480 && c.layout.tiles == 40960 &&
         append(c.layout, m * kTop, i) == expected;
}
static_assert(exact_layout(5, 512, {1229408, 1260128, 1874528, 1874648}));
static_assert(exact_layout(5, 640, {1229408, 1267808, 1882208, 1882328}));
static_assert(exact_layout(6, 512, {1475296, 1512160, 2249440, 2249584}));
static_assert(exact_layout(6, 640, {1475296, 1521376, 2258656, 2258800}));

// Keep the score/workspace disjointness contract for both election schedules.
// Compare distances, not pointer ends. Only the occupied prefix is reserved.
static constexpr bool scores_overlap(uintptr_t scores, uintptr_t ws, int m, size_t used) {
  return scores < ws ? ws - scores < size_t(m) * kExperts * sizeof(float2) : scores - ws < used;
}

static bool valid_edges(OnecatStream stream, OnecatStream tail, OnecatEvent fork,
                        OnecatEvent done, OnecatEvent shared) {
  if (!stream || !tail || !fork || !done) return false;
  const int device = detail::unwrap_stream_device(stream);
  const auto main_cu = detail::unwrap_stream(stream), tail_cu = detail::unwrap_stream(tail);
  if (device < 0 || detail::unwrap_stream_device(tail) != device || !main_cu || !tail_cu ||
      main_cu == tail_cu || main_cu == cudaStreamLegacy || tail_cu == cudaStreamLegacy ||
      main_cu == cudaStreamPerThread || tail_cu == cudaStreamPerThread) return false;
  const auto internal = [device](OnecatEvent e) {
    return e->event && e->device_id == device && !e->timing_enabled;
  };
  if (!internal(fork) || !internal(done) || fork->event == done->event) return false;
  return !shared || (internal(shared) && shared->event != fork->event && shared->event != done->event);
}

static OnecatStatus edge(OnecatStream from, OnecatStream to, OnecatEvent event) {
  const auto status = onecat_event_record(event, from);
  if (status != ONECAT_OK) return status;
  return onecat_stream_wait_event(to, event);
}

template <bool Gate>
static void wave_project(Matrix a, int first, int count, int split, cudaStream_t stream) {
  // Shift tiles alone. All data, split planes and masks use full slot strides.
  a.tiles += first;
  a.span = a.k / (64 * split);
  const dim3 grid(a.n / 32, count * (Gate ? 2 : 1), split);
  projection<Gate><<<grid, 128, 0, stream>>>(a);
}

static OnecatStatus submit(const OnecatMoeRouterSqrtSpDesc& router,
                           const OnecatMoeExl3ForwardDesc& d, const Chunk& c, WaveScratch extra,
                           OnecatStream stream, OnecatStream tail, OnecatEvent fork, OnecatEvent done) {
  detail::ScopedDevice guard(detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  const auto cu = detail::unwrap_stream(stream);
  const int m = c.tokens, slots = m * kTop, i = d.intermediate_size;
  const int split = c.policy.split, cut = m == 5 ? 11 : 13;
  const auto* x = static_cast<const half*>(d.hidden_states);
  const auto* codes = static_cast<const unsigned*>(d.codes);
  const Routes r{reinterpret_cast<const uint4*>(d.meta), static_cast<const half*>(d.scales),
                 d.expert_ids, d.codes_bytes / 4, kHidden, i, kExperts, kExperts, kTop, slots};
  auto* ws = static_cast<unsigned char*>(d.workspace);
  auto* a = static_cast<half*>(d.workspace);
  auto* gate = reinterpret_cast<float*>(ws + slots * c.layout.gate);
  auto* tiles = reinterpret_cast<uint4*>(ws + slots * c.layout.tiles);
  auto* rows = reinterpret_cast<int16_t*>(tiles + slots);
  const Plan p{tiles, rows, reinterpret_cast<int*>(rows + 2 * slots)};
  const RoutedScales post{r.scales, p.scale_rows(slots), kHidden, i, kTop, slots};
  auto* act = reinterpret_cast<half*>(ws + extra.act);
  auto* down = reinterpret_cast<float*>(ws + extra.down);
  auto* masks = reinterpret_cast<int16_t*>(ws + extra.masks);
  auto* pairs = reinterpret_cast<float2*>(router.ws_scores_fp32);
  direct_scores<<<kExperts / 8, 256, 0, cu>>>(x, static_cast<const half*>(router.w_fp16),
                                             router.bias_fp32, pairs, m);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  const int blocks = ONECAT_EXL3_ELECT_ONCE ? 1 : 1 + m * (kHidden / 128);
  elect_prepare<<<blocks, 192, 0, cu>>>(
      r, p, x, a, pairs, router.out_ids, router.out_weights, cut, masks);
  ONECAT_CUDA_CHECK(cudaGetLastError());
#if ONECAT_EXL3_ELECT_ONCE
  static_assert(kTop == 6 && kHidden % 128 == 0);
  prepare_chosen<<<dim3(kHidden / 128, m), kTop * 32, 0, cu>>>(post, x, a);
  ONECAT_CUDA_CHECK(cudaGetLastError());
#endif

  const Matrix w13{codes, tiles, rows, p.count, a, gate, kHidden, i, slots};
  const Matrix w2{codes, tiles, rows, p.count, act, down, i, kHidden, slots};
  auto status = edge(stream, tail, fork);
  if (status != ONECAT_OK) return status;
  for (int w = 0; w < 2; ++w) {
    const auto st = w ? detail::unwrap_stream(tail) : cu;
    const int first = w ? cut : 0, count = w ? slots - cut : cut;
    wave_project<true>(w13, first, count, split, st);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    auto mask = post;
    mask.rows = masks + w * slots;
    const int blocks = slots * i / 128;
    if (i == 512) zip_activate<512><<<blocks, 32, 0, st>>>(mask, gate, act, split, kLimit);
    else zip_activate<640><<<blocks, 32, 0, st>>>(mask, gate, act, split, kLimit);
    ONECAT_CUDA_CHECK(cudaGetLastError());
    wave_project<false>(w2, first, count, 1, st);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  status = edge(tail, stream, done);
  if (status != ONECAT_OK) return status;
  status = onecat_stream_wait_event(stream, d.shared_done_event);
  if (status != ONECAT_OK) return status;
  const auto* shared = static_cast<const half*>(d.shared_out_fp16);
  const dim3 grid(kHidden / 128, m);
  if (m == 6)
    exl3_reduce_six<6><<<grid, 192, 0, cu>>>(post, down, d.expert_weights, shared, d.output_fp32, 1);
  else
    exl3_reduce_six<0><<<grid, 192, 0, cu>>>(post, down, d.expert_weights, shared, d.output_fp32, 1);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace onecat::exl3::zip
#endif

extern "C" OnecatStatus onecat_moe_exl3_route_fp32(
    const OnecatMoeRouterSqrtSpDesc* router, const OnecatMoeExl3ForwardDesc* d,
    OnecatStream stream, OnecatStream tail, OnecatEvent fork, OnecatEvent done) {
  if (!router || !d || d->num_tokens < 0 || router->num_tokens != d->num_tokens) {
    onecat::detail::set_last_error("EXL3 route: null descriptor or invalid token counts");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!d->num_tokens) return ONECAT_OK;
#if ONECAT_EXL3_FLOW_ZIP
  using namespace onecat::exl3::zip;
  const auto valid = onecat::exl3::validate(d);
  if (valid != ONECAT_OK) return valid;
  if (!router->w_fp16 || !router->ws_scores_fp32 ||
      router->x_fp16 != d->hidden_states || router->out_ids != d->expert_ids ||
      router->out_weights != d->expert_weights || router->num_experts != d->num_experts ||
      router->hidden_size != d->hidden_size || router->top_k != d->top_k ||
      !std::isfinite(router->routed_scaling_factor) ||
      (reinterpret_cast<uintptr_t>(router->bias_fp32) & 3) ||
      (reinterpret_cast<uintptr_t>(router->ws_scores_fp32) & 7) ||
      (reinterpret_cast<uintptr_t>(router->w_fp16) & 1) ||
      !valid_edges(stream, tail, fork, done, d->shared_done_event)) {
    onecat::detail::set_last_error("EXL3 route: invalid router, descriptor pairing or stream edges");
    return ONECAT_ERR_INVALID_ARG;
  }
  // Bias and the asynchronous shared branch are optional for the standalone
  // operators, but required for this schedule. Their absence is a clean miss.
  const int m = d->num_tokens, i = d->intermediate_size;
  if (!router->bias_fp32 || !d->shared_out_fp16 || !d->shared_done_event ||
      (m != 5 && m != 6) || (i != 512 && i != 640) || d->hidden_size != kHidden ||
      d->num_experts != kExperts || d->local_experts != kExperts || d->top_k != kTop ||
      d->tuning != 0 || d->swiglu_limit != kLimit || router->logits_fp32 ||
      !router->norm_topk_prob || router->routed_scaling_factor != kScale ||
      ((reinterpret_cast<uintptr_t>(router->x_fp16) | reinterpret_cast<uintptr_t>(router->w_fp16) |
        reinterpret_cast<uintptr_t>(d->codes)) & 15)) return ONECAT_ERR_UNSUPPORTED;

  // All byte arithmetic is bounded by the four admitted shapes. Never use
  // ZIP for a chunked or reduced-split call, even when a tail looks eligible.
  const auto c = onecat::exl3::next_chunk(m, kHidden, i, kTop, false, 0, d->workspace_bytes);
  const auto p = c.policy;
  if (c.tokens != m || p.mt != 8 || p.wide_down || p.down_split != 1 ||
      p.split != (i == 512 ? 4 : 2) || kHidden % (128 * p.split) || i % 128)
    return ONECAT_ERR_UNSUPPORTED;
  const auto extra = append(c.layout, m * kTop, i);
  if (d->workspace_bytes < extra.end) return ONECAT_ERR_UNSUPPORTED;
  if (scores_overlap(reinterpret_cast<uintptr_t>(router->ws_scores_fp32),
                     reinterpret_cast<uintptr_t>(d->workspace), m, extra.end)) {
    onecat::detail::set_last_error("EXL3 route: score pairs overlap the active workspace");
    return ONECAT_ERR_INVALID_ARG;
  }

  // cudaErrorNotSupported also maps to UNSUPPORTED. After admission that
  // must be fatal, never an invitation to retry the router or either wave.
  const auto status = submit(*router, *d, c, extra, stream, tail, fork, done);
  return status == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_CUDA : status;
#else
  return ONECAT_ERR_UNSUPPORTED;
#endif
}

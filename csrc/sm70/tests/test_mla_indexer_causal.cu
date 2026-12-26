// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// nvcc: single-SM70 CTest against the public FP16 operator. Offline CPU model:
// c++ -std=c++20 -O2 -x c++ test_mla_indexer_causal.cu -o test_emit_cpu
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#ifdef __CUDACC__
  #include "onecat/ops_attention.h"
  #include "onecat/runtime.h"
#else
  #define ONECAT_INDEX_EMIT 1
  #include "../kernels/attention/mla_indexer_emit.cuh"
#endif

namespace {
constexpr int k = 512, kGuard = 32, kPoison = 0x55555555;
using Ids = std::vector<int32_t>;
using Keys = std::vector<uint32_t>;

// Independent total order on raw half encodings, including -0 < +0.
uint32_t order(uint16_t x) {
  if ((x > 0x7c00 && x < 0x8000) || x > 0xfc00) return 0;
  return x >= 0x8000 ? 0xffff - x : 0x8000 + x;
}

Ids reference(const Keys& keys, int top) {
  const int n = int(keys.size());
  Ids ids(top, -1);
  if (n <= top) {
    std::iota(ids.begin(), ids.begin() + n, 0);
    return ids;
  }
  Keys tmp = keys;
  std::nth_element(tmp.begin(), tmp.begin() + top - 1, tmp.end(),
                   std::greater<uint32_t>());
  const uint32_t pivot = tmp[top - 1];
  int dst = 0;
  for (int i = 0; i < n; ++i) {
    if (keys[i] > pivot) ids[dst++] = i;
  }
  for (int i = 0; i < n && dst < top; ++i) {
    if (keys[i] == pivot) ids[dst++] = i;
  }
  return ids;
}

// The first 9 rows also exercise the minimum admitted row count. Negative
// lengths denote a masked row; large lengths exercise both capacity clamps.
struct Row {
  int live;
  enum Pattern { Random, Equal, Nan, Zeros, Last, Mixed, Plateau } pattern;
};

uint16_t score(Row::Pattern pattern, int i, int n, std::mt19937& rng) {
  switch (pattern) {
    case Row::Equal:
      return 0xbc00;
    case Row::Nan:
      return i % 2 ? 0xffff : 0x7c01;
    case Row::Zeros:
      if (i == n - 1) return 0x7c00;
      return i % 2 ? 0x0000 : 0x8000;
    case Row::Last:
      // Exactly 511 winners including the final lane. Slot 511 must be the
      // first tie, even though it precedes all strict winners in the input.
      return (i + 1) * 511 / n != i * 511 / n ? (i % 2 ? 0x3c02 : 0x4200)
                                              : 0x3c01;
    case Row::Mixed: {
      // Crossing digit 0xbc: 127 / 128 / 129 candidates in adjacent warps.
      const int step = ((n + 511) / 512) * 32;
      const int j = i % step;
      if (j >= 127 + (i / step) % 3) return 0xfc00;
      if (j % 7 == 0) return j % 2 ? 0x3c81 : 0x4000;
      return j % 3 ? 0x3c32 : 0x3c80;
    }
    case Row::Plateau:
      return uint16_t(0xbc00 | (rng() & 255u));
    default:
      return uint16_t(rng());
  }
}

#ifndef __CUDACC__
using namespace index_emit;
static_assert(eligible(9, 16384, k) && eligible(17, 262144, k));
static_assert(!eligible(8, 16384, k) && !eligible(9, 16383, k) &&
              !eligible(9, 262145, k) && !eligible(9, 16384, k + 1));

// Scalar simulation of the segmented radix passes and ballot emission. Use
// the kernel's packing, segment bounds and range calculation, not std::sort.
void model(const uint16_t* p, int pos, int ratio, int cap, int32_t* out) {
  const int n = pos < 0 ? 0 : std::min(cap, (pos + 1) / ratio);
  if (n <= k) {
    for (int i = 0; i < k; ++i) out[i] = i < n ? i : -1;
    return;
  }
  const int step = span(n);
  int bins[kWarps][256]{}, counts[kWarps]{};
  uint32_t cache[kWarps][kCache]{};
  auto key = [&](int col) { return ordered_half_bits(p[col]); };
  int rank = k;
  auto choose = [&]() {
    for (int b = 255; b >= 0; --b) {
      int total = 0;
      for (auto& hist : bins) total += hist[b];
      if (rank <= total) return b;
      rank -= total;
    }
    std::abort();
  };
  for (int i = 0; i < n; ++i) ++bins[i / step][key(i) >> 8];
  const uint32_t high = uint32_t(choose());
  for (auto& hist : bins) std::fill_n(hist, 256, 0);
  for (int i = 0; i < n; ++i) {
    const int w = i / step;
    const uint32_t v = key(i);
    if ((v >> 8) < high) continue;
    if ((v >> 8) == high) ++bins[w][v & 255];
    const int slot = counts[w]++;
    if (slot < kCache) cache[w][slot] = pack(v, i % step);
  }
  const int low = choose();
  const uint32_t pivot = high * 256 + low;
  int ends[2 * kWarps]{};
  for (int w = 0; w < kWarps; ++w) {
    const int le = std::accumulate(bins[w], bins[w] + low + 1, 0);
    ends[w] = counts[w] - le + (w ? ends[w - 1] : 0);
    ends[kWarps + w] = bins[w][low] + (w ? ends[kWarps + w - 1] : 0);
  }
  for (int w = 0; w < kWarps; ++w) {
    Range dst = output_range(ends, w);
    const bool cached = counts[w] <= kCache;
    const int begin = w * step;
    const int limit = cached ? counts[w] : std::min(step, n - begin);
    for (int base = 0; base < limit && dst.pending(); base += 32) {
      unsigned gt = 0, eq = 0;
      for (int i = base; i < std::min(base + 32, limit); ++i) {
        const auto entry = cached ? cache[w][i] : pack(key(begin + i), i);
        const uint32_t v = entry >> 16;
        if (v < pivot) continue;
        unsigned& ballot = v > pivot ? gt : eq;
        const int slot = (v > pivot ? dst.gt : dst.eq) + std::popcount(ballot);
        if (slot < k) {
          if (out[slot] != kPoison) std::abort();
          out[slot] = begin + int(entry & 65535);
        }
        ballot |= 1u << (i - base);
      }
      dst.gt += std::popcount(gt);
      dst.eq += std::popcount(eq);
    }
    if (dst.pending()) std::abort();
  }
}
#else
void check(OnecatStatus status, int line) {
  if (status == ONECAT_OK) return;
  std::fprintf(stderr, "line %d: %d %s\n", line, int(status),
               onecat_last_error());
  std::exit(EXIT_FAILURE);
}
  #define OK(call) check((call), __LINE__)
OnecatSession session{};

template <typename T>
struct Buffer {
  T* p;
  explicit Buffer(size_t count) {
    void* ptr{};
    OK(onecat_vram_alloc(session, count * sizeof(T), &ptr));
    p = static_cast<T*>(ptr);
  }
  ~Buffer() { onecat_vram_free(session, p); }
};
#endif

void compare(const Ids& actual, const Ids& expected, const char* name,
             int width, int ratio, int top) {
  for (int i = 0; i < int(expected.size()); ++i) {
    if (actual[i] != expected[i]) {
      const int id = i - kGuard;
      std::fprintf(stderr,
                   "%s width=%d ratio=%d row=%d slot=%d got=%d want=%d\n", name,
                   width, ratio, id / top, id % top, actual[i], expected[i]);
      std::exit(EXIT_FAILURE);
    }
  }
}

void run(int width, int cap, int ratio, int rows = 17, int top = k) {
  const int extent = std::min(width, cap);
  const Row cases[] = {
      {extent, Row::Mixed},      {extent - 1, Row::Last}, {extent, Row::Equal},
      {extent + 7, Row::Random}, {extent, Row::Nan},      {extent, Row::Zeros},
      {extent, Row::Plateau},    {16384, Row::Last},      {16385, Row::Mixed},
      {16383, Row::Random},      {513, Row::Last},        {512, Row::Random},
      {511, Row::Random},        {1, Row::Random},        {-1, Row::Random},
      {0, Row::Random},          {extent, Row::Last}};
  // Poison invisible columns with +inf, including odd-stride suffixes.
  std::vector<uint16_t> scores(size_t(rows) * width, 0x7c00);
  Ids positions(rows), want(rows * top + 2 * kGuard, kPoison), got = want;
  std::mt19937 rng(911 + width);
#ifdef __CUDACC__
  Ids blocks(rows * 2048 + 2 * kGuard, kPoison), list = blocks;
#endif
  for (int r = 0; r < rows; ++r) {
    const auto [live, pattern] = cases[r];
    positions[r] = live * ratio - 1 + (ratio == 2 && r % 2);
    const int n = std::clamp(live, 0, extent);
    auto* p = scores.data() + r * width;
    Keys keys(n);
    for (int i = 0; i < n; ++i) {
      p[i] = score(pattern, i, n, rng);
      keys[i] = order(p[i]);
    }
    auto ref = reference(keys, top);
    std::copy(ref.begin(), ref.end(), want.begin() + kGuard + r * top);
#ifndef __CUDACC__
    if (!eligible(rows, extent, top)) std::abort();
    model(p, positions[r], ratio, extent, got.data() + kGuard + r * top);
#else
    if (ratio == 1 && n > 16384) {
      const int last = (n - 1) / 8;
      Keys maxima(last);
      for (int b = 0; b < last; ++b) {
        const auto it = keys.begin() + b * 8;
        maxima[b] = *std::max_element(it, it + 8);
      }
      auto ids = reference(maxima, 2047);
      ids.push_back(last);
      std::copy(ids.begin(), ids.end(), blocks.begin() + kGuard + r * 2048);
    }
#endif
  }
#ifdef __CUDACC__
  OnecatStream st = onecat_session_compute_stream(session);
  Buffer<uint16_t> input(scores.size());
  Buffer<int32_t> pos(rows), out(got.size()), ids(list.size());
  const size_t bytes = got.size() * sizeof(int32_t);
  OnecatMlaTopkCausalDesc d{input.p, pos.p, out.p + kGuard, rows, ratio, width,
                            cap,     top};
  OK(onecat_memcpy_h2d_async(input.p, scores.data(), scores.size() * 2, st));
  OK(onecat_memcpy_h2d_async(pos.p, positions.data(), rows * 4, st));
  OK(onecat_memset_async(out.p, 0x55, bytes, st));
  OK(onecat_attn_mla_index_topk_causal_fp16(&d, st));
  OK(onecat_memcpy_d2h_async(got.data(), out.p, bytes, st));
  OK(onecat_stream_sync(st));
#endif
  compare(got, want, "dense", width, ratio, top);
#ifdef __CUDACC__
  if (ratio != 1 || top != k || extent <= 16384) return;
  // Warm and capture the L20 source with no live keys, then replay at the
  // same addresses with mixed lengths. Its block list must remain independent.
  auto source = [&] {
    OK(onecat_attn_mla_index_topk_candidates(&d, ids.p + kGuard, true, true,
                                             st));
  };
  OnecatGraphCache graph{};
  OK(onecat_graph_cache_create(session, &graph));
  OK(onecat_memset_async(pos.p, 0xff, rows * 4, st));
  source();
  OK(onecat_stream_sync(st));
  OK(onecat_graph_begin_capture(graph, st));
  source();
  OK(onecat_graph_end_capture(graph, 1, st));
  OK(onecat_memset_async(out.p, 0x55, bytes, st));
  OK(onecat_memset_async(ids.p, 0x55, list.size() * 4, st));
  OK(onecat_memcpy_h2d_async(pos.p, positions.data(), rows * 4, st));
  OK(onecat_graph_launch(graph, 1, st));
  OK(onecat_memcpy_d2h_async(got.data(), out.p, bytes, st));
  OK(onecat_memcpy_d2h_async(list.data(), ids.p, list.size() * 4, st));
  OK(onecat_stream_sync(st));
  onecat_graph_cache_destroy(graph);
  compare(got, want, "source", width, ratio, top);
  compare(list, blocks, "blocks", width, ratio, 2048);
#endif
}
}  // namespace

int main() {
#ifdef __CUDACC__
  if (onecat_abi_version() != ONECAT_ABI_VERSION) return EXIT_FAILURE;
  int32_t devices = 0;
  OK(onecat_device_count(&devices));
  if (!devices) return 77;
  OnecatDeviceInfo device{};
  OK(onecat_device_query(0, &device));
  if (device.sm_major != 7 || device.sm_minor != 0) return 77;
  OK(onecat_session_create(0, &session));
  run(16383, 16383, 1);
  run(262145, 262145, 2);
  run(32768, 32768, 1, 8);
  run(32768, 32768, 2, 17, 513);
#else
  for (uint32_t x = 0; x <= 65535; ++x) {
    if (ordered_half_bits(x) != order(uint16_t(x))) return EXIT_FAILURE;
  }
#endif
  for (int ratio : {1, 2}) {
    run(16384, 65536, ratio, 9);
    run(16385, 16385, ratio);
    run(65539, 65531, ratio);
    run(131072, 262144, ratio);
    run(196609, 196608, ratio);
    run(262144, 262144, ratio);
  }
#ifdef __CUDACC__
  onecat_session_destroy(session);
  std::puts("[PASS] SM70 FP16 dense + L20 graph, ordered IDs and guards");
#else
  std::puts("[PASS] FP16 CPU segmented model vs nth_element + stable runs");
#endif
  return 0;
}

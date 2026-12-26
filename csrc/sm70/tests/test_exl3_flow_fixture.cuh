// SPDX-License-Identifier: Apache-2.0
// Synthetic TP4 shards and independent controls for test_exl3_flow only.
#pragma once

#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace flow_test {
using std::vector;
using Router = OnecatMoeRouterSqrtSpDesc;
using MoE = OnecatMoeExl3ForwardDesc;
constexpr int H = 5120, E = 384, Top = 6, MaxSlots = 36;
// First row count above the standalone split-K=5 dispatch. Only the
// unsplit score-pair reference sees these additional independent rows.
constexpr int PairRows = 25;

struct Shape {
  int m, i, cut, act, down, masks, end;  // byte offsets from scratch, not words
  int slots() const { return m * Top; }
  int split() const { return i == 512 ? 4 : 2; }
};
// Pin the external capacity boundary independently of the launcher's allocator.
constexpr Shape shapes[] = {
    {5, 512, 11, 1229408, 1260128, 1874528, 1874648},
    {6, 512, 13, 1475296, 1512160, 2249440, 2249584},
    {5, 640, 11, 1229408, 1267808, 1882208, 1882328},
    {6, 640, 13, 1475296, 1521376, 2258656, 2258800},
};

char context[128] = "setup";
[[noreturn]] void fail(int line, const char* what, const char* detail = "") {
  std::fprintf(stderr, "FAIL test_exl3_flow:%d [%s] %s %s\n", line, context, what, detail);
  std::exit(EXIT_FAILURE);
}
#define CHECK(x) do { if (!(x)) fail(__LINE__, #x); } while (0)
#define OC(x) do { if ((x) != ONECAT_OK) fail(__LINE__, #x, onecat_last_error()); } while (0)
#define CU(x) do { const auto err_ = (x); if (err_ != cudaSuccess) \
  fail(__LINE__, #x, cudaGetErrorString(err_)); } while (0)

void same(const char* name, const void* expected, const void* actual, size_t bytes) {
  if (!std::memcmp(expected, actual, bytes)) return;
  const auto* a = static_cast<const uint8_t*>(expected);
  const auto* b = static_cast<const uint8_t*>(actual);
  size_t n = 0;
  while (n < bytes && a[n] == b[n]) ++n;
  std::fprintf(stderr, "%s byte %zu: expected %02x got %02x\n", name, n, unsigned(a[n]), unsigned(b[n]));
  fail(__LINE__, "bit mismatch");
}

// All transfers and guard inspections are outside capture, on the origin stream.
struct Memory {
  static constexpr size_t Pad = 256;
  struct Region { uint8_t* data; size_t bytes, capacity; };
  OnecatSession session;
  OnecatStream stream;
  vector<Region> regions;
  explicit Memory(OnecatSession s) : session(s), stream(onecat_session_compute_stream(s)) {}
  Memory(const Memory&) = delete;
  ~Memory() { for (auto r : regions) onecat_vram_free(session, r.data - Pad); }

  template<class T> T* alloc(size_t n, size_t capacity = 0) {
    const size_t bytes = std::max(n, capacity) * sizeof(T);
    void* raw{};
    OC(onecat_vram_alloc(session, bytes + 2 * Pad, &raw));
    OC(onecat_memset_async(raw, 0xa5, bytes + 2 * Pad, stream));
    auto* p = static_cast<uint8_t*>(raw) + Pad;
    regions.push_back({p, n * sizeof(T), bytes});
    return reinterpret_cast<T*>(p);
  }
  template<class T> void put(T* p, const vector<T>& v) const {
    OC(onecat_memcpy_h2d_async(p, v.data(), v.size() * sizeof(T), stream));
    OC(onecat_stream_sync(stream));
  }
  template<class T> vector<T> get(const T* p, size_t n) const {
    vector<T> v(n);
    OC(onecat_memcpy_d2h_async(v.data(), p, n * sizeof(T), stream));
    OC(onecat_stream_sync(stream));
    return v;
  }
  void guards(bool untouched = false) const {
    for (size_t i = 0; i < regions.size(); ++i) {
      const auto r = regions[i];
      auto check = [&](const uint8_t* p, size_t n) {
        const auto bytes = get(p, n);
        for (size_t j = 0; j < n; ++j) {
          if (bytes[j] == 0xa5) continue;
          std::fprintf(stderr, "region=%zu used=%zu capacity=%zu offset=%td expected=a5 got=%02x\n",
                       i, r.bytes, r.capacity, (p + j) - r.data, unsigned(bytes[j]));
          fail(__LINE__, "guard mismatch");
        }
      };
      check(r.data - Pad, Pad);
      const size_t used = untouched ? 0 : r.bytes;
      check(r.data + used, r.capacity - used + Pad);
    }
  }
};

enum class Mode { Distinct, Broken, Ties, Holes, Muted, Edges, Changed };
constexpr int expert(int k) { return k == 35 ? 0 : E - 1 - 11 * k; }
constexpr int rates[] = {4, 6, 8, 5, 6, 10};  // twice the bit rate, including both rare readers
constexpr int tied[] = {35, 33, 32, 31, 15, 1, 0};  // IDs 0,20,31,42,218,372,383
constexpr float hot[] = {24.f, 20.f, 9.f, 3.f, 0.f, -4.f};
constexpr float cold[] = {-128.f, -21.f, -20.f, -19.f};

struct Bank {
  Memory mem;
  int width;
  uint32_t* codes;
  size_t words;
  uint4* meta;
  half *scale, *x, *w, *source;
  float* bias;
  vector<uint4> records, active;
  vector<half> shared;
  vector<float> biases;
  vector<int32_t> ids;
  vector<int> rows;
  Mode mode{};

  Bank(OnecatSession session, int i) : mem(session), width(i), records(E) {
    const int stride = 3 * (H + i), unit = 3 * H * i / 64;
    // A zero trellis prefix for the analytic control, then 36 independent
    // nonzero matrices. The last one ends exactly at the declared byte limit.
    words = 10 * unit;
    for (int s = 0; s < MaxSlots; ++s) {
      records[expert(s)] = make_uint4(unsigned(words), E - 1 - s, rates[s % Top], 0);
      words += unit * rates[s % Top];
    }
    std::mt19937 rng(1214 + i);
    vector<uint32_t> bank(words);
    for (size_t j = 10 * unit; j < words; ++j) bank[j] = rng();
    // Back the full declared span even for the legal base+4 alignment probe.
    codes = mem.alloc<uint32_t>(words, words + 1);
    mem.put(codes, bank);
    vector<half> sc(E * stride, __float2half_rn(0.f));
    for (int r = E - MaxSlots; r < E; ++r) for (int j = 0; j < stride; ++j) {
      const float sample = (int(rng() >> 16) - 32768) / 32768.f;
      sc[r * stride + j] = __float2half_rn(sample * (j < 2 * H ? 0.65f : 0.1f));
    }
    // Row zero: one impulse per projection, saturated gate/up and unit SU2.
    sc[128] = sc[H + 256] = sc[2 * H + 2 * i] = __float2half_rn(1.f);
    sc[2 * H] = sc[2 * H + i] = __float2half_rn(-1.f);
    std::fill_n(sc.begin() + 2 * H + 3 * i, H, __float2half_rn(1.f / 1024));
    scale = mem.alloc<half>(sc.size());
    mem.put(scale, sc);
    meta = mem.alloc<uint4>(E);
    bias = mem.alloc<float>(E);
    x = mem.alloc<half>(PairRows * H);
    w = mem.alloc<half>(E * H, E * H + 4);
    source = mem.alloc<half>(6 * H);
  }

  void set(Shape l, Mode test) {
    mode = test;
    active = records;
    ids.resize(l.slots());
    rows.resize(l.slots());
    biases.assign(E, 0.f);
    shared.resize(l.m * H);
    vector<half> a(l.m * H), weights(E * H, __float2half_rn(0.f));
    std::mt19937 rng(31 + int(mode) * 17 + l.m);
    auto sample = [&] { return (int(rng() >> 16) - 32768) / 32768.f; };
    for (auto& v : a) v = __float2half_rn(sample());
    for (auto& v : shared) v = __float2half_rn((int(rng() % 127) + 1) / 512.f);
    // Keep all K256 iterations live in dense cases. The first six columns
    // prescribe winners; even the worst-case perturbation cannot swap them.
    if (mode == Mode::Distinct || mode == Mode::Changed) {
      for (auto& v : weights) v = __float2half_rn(sample() / 8192.f);
      for (auto& v : biases) v = sample() / 1024.f;
    }
    if (mode == Mode::Ties) for (int k : tied) biases[expert(k)] = 1.f;
    for (int t = 0; t < l.m; ++t) {
      for (int j = 0; j < Top; ++j) a[t * H + j] = __float2half_rn(t == j ? 1.f : 0.f);
      a[t * H + 128] = __float2half_rn(t % 3 == 2 ? -1.f : 1.f);
      a[t * H + 256] = __float2half_rn(t % 3 == 1 ? -1.f : 1.f);
      for (int e = 0; e < E; ++e) {
        const float z = mode == Mode::Ties ? 36.f : mode == Mode::Muted ? -128.f : cold[e % 4];
        weights[e * H + t] = __float2half_rn(z);
      }
      for (int j = 0; j < Top; ++j) {
        const int s = t * Top + j;
        int k = s;
        if (mode == Mode::Changed) k = j < 3 ? j : (s + 12) % MaxSlots;
        if (mode == Mode::Ties) k = tied[j];
        if (mode == Mode::Muted) k = j;
        const int e = ids[s] = expert(k);
        auto& r = active[e];
        if (mode == Mode::Ties) r = make_uint4(0, 0, rates[j], 0);
        else if (mode == Mode::Muted) biases[e] = float(Top - j);
        else weights[e * H + t] = __float2half_rn(mode == Mode::Edges ? hot[j] : 12.f - 2.f * j);
        // Exactly one live tile beyond the cut, owned by the final slot.
        const bool hole = mode == Mode::Holes && s != l.slots() - 1 && (!(s & 1) || s >= 2 * l.cut);
        if (hole) r = {};
        if (mode == Mode::Broken) {
          switch (s % 10) {
            case 0: r.x |= 1; break;
            case 1: r.y = E; break;
            case 2: r.z = 7; break;
            case 3: r.w = 1; break;
            case 4: r.x = 0xfffffffcu; break;
            case 5: r.z = 9; break;
            case 6: r.z = 3; break;
            case 7: r.z = 11; break;
            case 8: r.x = unsigned(words) - (3 * H * width / 64) * r.z + 4; break;
            default: r = {};
          }
        }
        rows[s] = hole || mode == Mode::Broken ? -1 : int(r.y);
      }
    }
    // Resize after generating the live rows so the RNG stream and the first
    // M inputs of all three schedules stay identical to the original fixture.
    a.resize(PairRows * H, __float2half_rn(0.f));
    mem.put(x, a); mem.put(w, weights); mem.put(bias, biases);
    mem.put(meta, active); mem.put(source, shared);
  }
};

struct Result {
  vector<float> scores, weights, out;
  vector<int32_t> ids;
  vector<uint32_t> ws;
};

void analytic(const Bank& b, Shape l, const Result& r) {
  same("analytic IDs", b.ids.data(), r.ids.data(), l.slots() * sizeof(int32_t));
  for (int t = 0; t < l.m; ++t) {
    const float* pairs = r.scores.data() + 2 * t * E;
    for (int e = 0; e < E; ++e) {
      const float sc = pairs[e * 2];
      CHECK(std::isfinite(sc) && sc >= 0.f && pairs[e * 2 + 1] == sc + b.biases[e]);
      if (b.mode == Mode::Ties) CHECK(sc == 6.f);
      if (b.mode == Mode::Muted) CHECK(sc == 0.f);
      if (b.mode == Mode::Edges) {
        float z = cold[e % 4];
        for (int j = 0; j < Top; ++j) if (e == b.ids[t * Top + j]) z = hot[j];
        // At -20 the FP32 addition rounds to one; below -20 use exp directly.
        const float sp = z > 20 ? z : z < -20 ? std::exp(z) : std::log(1.f + std::exp(z));
        // Allow intrinsic log/exp error on the CPU oracle, never between GPU paths.
        CHECK(std::abs(sc - std::sqrt(sp)) <= 2e-5f * std::sqrt(sp));
      }
    }
    float sum = 0;
    bool live = false;
    for (int s = t * Top; s < (t + 1) * Top; ++s) {
      sum += pairs[2 * b.ids[s]];
      live |= b.rows[s] >= 0;
    }
    for (int s = t * Top; s < (t + 1) * Top; ++s) {
      const float w = pairs[2 * b.ids[s]] * (1.5f / std::max(sum, 1e-20f));
      CHECK(std::abs(r.weights[s] - w) <= 2e-7f);
      if (b.mode == Mode::Muted) CHECK(r.weights[s] == 0.f);
      if (b.mode == Mode::Ties) CHECK(r.weights[s] == 0.25f);
    }
    bool signal = false;
    for (int j = 0; j < H; ++j) {
      const float sh = __half2float(b.shared[t * H + j]), y = r.out[t * H + j];
      CHECK(std::isfinite(y));
      signal |= y != sh;
      if (b.mode == Mode::Ties) {
        // Zero trellis => MUL1(0) = -3.453125 everywhere. H128 maps a
        // constant to its DC bin. The very negative gate must NOT clip up.
        if (j % 128 || t % 3 == 2) CHECK(y == sh);
        else {
          const float a = 100.f / ((1.f + std::exp(-10.f)) * std::sqrt(128.f));
          const float dot = 128.f * -3.453125f * __half2float(__float2half_rn(a));
          const float dc = (t % 3 ? -1.5f : 1.5f) * dot * std::sqrt(128.f) / 1024.f;
          CHECK(std::abs(y - (sh + dc)) < 0.002f);  // HMMA rounding, analytic control only
        }
      }
    }
    CHECK(signal == (live && b.mode != Mode::Muted && !(b.mode == Mode::Ties && t % 3 == 2)));
  }
}
}  // namespace flow_test

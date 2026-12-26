// SPDX-License-Identifier: Apache-2.0
// EXL3 routed MoE: independent scalar trellis decoder and end-to-end oracle.
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"  // Inspect the captured prefill projections.

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kExperts = 8, kTopK = 6, kInter = 128, kMaxM = 65;
constexpr float kLimit = 10.0f;
constexpr size_t kWorkspace = 4u << 20;

void check(OnecatStatus status, const char* call, int line) {
  if (status == ONECAT_OK) return;
  std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d: %s\n", __FILE__, line, call,
               int(status), onecat_last_error());
  std::exit(EXIT_FAILURE);
}
#define CHECK_OK(call) check((call), #call, __LINE__)

float round_half(float x) { return __half2float(__float2half_rn(x)); }

float half_bits(uint16_t bits) {
  half h;
  std::memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

float mul1(uint16_t state) {
  const uint32_t x = state * 0x83dcd12du;
  const int sum = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
  // 0x6400 + sum encodes exactly 1024 + sum. One fused FP16 rounding.
  return round_half(std::fma(1024.0f + sum, half_bits(0x1eee),
                             half_bits(0xc931)));
}

// Consume [out/32, in/16, 2, 4*twice_bits] little-endian uint32 words in order.
// Start with the tile's last 16 bits, then shift in bits MSB first. This is
// deliberately independent of word-window extraction in the GPU decoder.
void decode(const uint32_t* tile, int twice_bits, int in, int out,
            float* dense) {
  const int tile_words = 4 * twice_bits;
  for (int strip = 0; strip < out; strip += 32) {
    for (int base = 0; base < in; base += 16) {
      for (int side = 0; side < 32; side += 16, tile += tile_words) {
        uint16_t state = static_cast<uint16_t>(tile[tile_words - 1]);
        int bit = 0;
        for (int p = 0; p < 256; ++p) {
          // K=2.5 alternates advances of 2 and 3 in a 20-word tile.
          const int end = (p + 1) * twice_bits / 2;
          for (; bit < end; ++bit) {
            const uint32_t next = (tile[bit / 32] >> (31 - bit % 32)) & 1u;
            state = static_cast<uint16_t>((state << 1) | next);
          }
          // SM80: each run of four visits rows 2u, 2u+1, 2u+8, 2u+9.
          const int u = (p / 8) % 4;
          const int row = 2 * u + (p & 1) + 8 * ((p / 2) % 2);
          const int col = p / 32 + 8 * ((p / 4) % 2);
          dense[(strip + side + col) * in + base + row] = mul1(state);
        }
      }
    }
  }
}

void had128(float* x, int width) {
  for (int base = 0; base < width; base += 128) {
    float* v = x + base;
    for (int stride = 1; stride < 128; stride *= 2) {
      for (int i = 0; i < 128; i += 2 * stride) {
        for (int j = i; j < i + stride; ++j) {
          const float a = v[j], b = v[j + stride];
          v[j] = a + b;
          v[j + stride] = a - b;
        }
      }
    }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;
  }
}

// Pre-scale and transform in FP32; only the operand entering GEMV is FP16.
void project(float* x, int in, const half* su, const float* w, int out,
             float* y) {
  for (int i = 0; i < in; ++i) x[i] *= __half2float(su[i]);
  had128(x, in);
  for (int i = 0; i < in; ++i) x[i] = round_half(x[i]);
  for (int j = 0; j < out; ++j) {
    float dot = 0.0f;
    for (int i = 0; i < in; ++i) dot += x[i] * w[j * in + i];
    y[j] = dot;
  }
  had128(y, out);
}

struct Fixture {
  int h, local;
  std::vector<uint32_t> codes, meta;
  std::vector<half> scales, hidden, shared;
  std::vector<int32_t> ids;
  std::vector<float> weights;

  Fixture(int width, int owned)
      : h(width), local(owned), meta(4 * kExperts),
        scales(local * 3 * (h + kInter)), hidden(kMaxM * h),
        shared(kMaxM * h), ids(kMaxM * kTopK), weights(kMaxM * kTopK) {
    std::mt19937 rng(0x3e170u + h);
    auto sample = [&] { return (int(rng() >> 16) - 32768) / 32768.0f; };
    // Non-contiguous ownership; global IDs are not local scale rows. Unowned
    // experts retain zero metadata, including a plausible offset and row.
    constexpr int order[] = {7, 6, 0, 5, 2, 1, 4, 3};
    constexpr int twice_bits[] = {4, 5, 6, 8, 10, 6, 8, 10};
    for (int r = 0; r < local; ++r) {
      const int e = order[r];
      meta[4 * e] = static_cast<uint32_t>(codes.size());
      meta[4 * e + 1] = r;
      meta[4 * e + 2] = twice_bits[r];
      for (int i = 0; i < 3 * h * kInter * twice_bits[r] / 64; ++i) {
        codes.push_back(rng());
      }
      half* s = scales.data() + r * 3 * (h + kInter);
      for (int i = 0; i < 3 * (h + kInter); ++i) {
        const float gain = i < 2 * h + 2 * kInter ? 1.75f
                         : i < 2 * h + 3 * kInter ? 0.075f
                                                  : 0.15f;
        s[i] = __float2half_rn(gain * sample());
      }
      if (e == 3) {
        // Isolate one saturated gate on a pair of opposite inputs. The very
        // negative side must vanish, not be clamped up to -10.
        half* sv1 = s + 2 * h;
        std::fill_n(sv1, kInter, __float2half_rn(0.0f));
        sv1[0] = __float2half_rn(64.0f);
        sv1[kInter] = __float2half_rn(64.0f);
      }
    }
    // Slot weights stay nonzero even on invalid/remote routes. Rows 1 and 2
    // have no owned routes under EP. Row 0 mixes all five widths; row 3
    // isolates expert 6 (K=2.5), including on the changed M=1 graph replay.
    constexpr int routes[8][kTopK] = {
        {7, 0, 5, 2, 6, 4},  {-1, 8, 3, 3, -1, 3}, {3, -1, 8, 3, 3, 8},
        {6, 6, -1, 6, 8, 6}, {0, 2, 6, 7, 0, 1},   {5, 0, 7, 8, 0, 5},
        {2, 1, 0, 0, 4, 7},  {0, 7, 5, 2, -1, 0}};
    for (int t = 0; t < kMaxM; ++t) {
      for (int i = 0; i < h; ++i) {
        const int n = t * h + i;
        const float x = t % 8 == 2 ? -__half2float(hidden[n - h]) : sample();
        hidden[n] = __float2half_rn(x);
        shared[n] = __float2half_rn(0.25f * sample());
      }
      for (int j = 0; j < kTopK; ++j) {
        ids[t * kTopK + j] = routes[t % 8][j];
        weights[t * kTopK + j] = 0.18f + 0.14f * sample();
      }
    }
  }
};

// Decode once per expert, then reuse the same reference rows for every batch
// prefix and replay. All three matrices have h * kInter entries, even at H=256.
std::vector<float> reference(const Fixture& f) {
  const int h = f.h, size = h * kInter;
  std::vector<float> dense[kExperts];
  for (int e = 0; e < kExperts; ++e) {
    const int twice_bits = f.meta[4 * e + 2];
    if (!twice_bits) continue;
    dense[e].resize(3 * size);
    const uint32_t* words = f.codes.data() + f.meta[4 * e];
    const int stride = size * twice_bits / 64;
    decode(words, twice_bits, h, kInter, dense[e].data());
    decode(words + stride, twice_bits, h, kInter, dense[e].data() + size);
    decode(words + 2 * stride, twice_bits, kInter, h,
           dense[e].data() + 2 * size);
  }

  std::vector<float> result(kMaxM * h), x(h), gate(kInter), up(kInter), down(h);
  for (int t = 0; t < kMaxM; ++t) {
    for (int j = 0; j < kTopK; ++j) {
      const int slot = t * kTopK + j, e = f.ids[slot];
      if (e < 0 || e >= kExperts || dense[e].empty()) continue;
      const half* su1 = f.scales.data() + f.meta[4 * e + 1] * 3 * (h + kInter);
      const half* su3 = su1 + h;
      const half* sv1 = su3 + h;
      const half* sv3 = sv1 + kInter;
      const half* su2 = sv3 + kInter;
      const half* sv2 = su2 + kInter;
      const float* w = dense[e].data();
      const half* input = f.hidden.data() + t * h;
      for (int i = 0; i < h; ++i) x[i] = __half2float(input[i]);
      project(x.data(), h, su1, w, kInter, gate.data());
      for (int i = 0; i < h; ++i) x[i] = __half2float(input[i]);
      project(x.data(), h, su3, w + size, kInter, up.data());
      for (int i = 0; i < kInter; ++i) {
        const float g = std::min(gate[i] * __half2float(sv1[i]), kLimit);
        const float u =
            std::clamp(up[i] * __half2float(sv3[i]), -kLimit, kLimit);
        gate[i] = (g / (1.0f + std::exp(-g))) * u;
      }
      project(gate.data(), kInter, su2, w + 2 * size, h, down.data());
      for (int i = 0; i < h; ++i) {
        result[t * h + i] += f.weights[slot] * down[i] * __half2float(sv2[i]);
      }
    }
  }
  return result;
}

struct Buffers {
  OnecatSession session;
  OnecatStream stream;
  std::vector<void*> allocations;

  explicit Buffers(OnecatSession s)
      : session(s), stream(onecat_session_compute_stream(s)) {}
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;
  ~Buffers() {
    for (void* p : allocations) onecat_vram_free(session, p);
  }
  template <typename T>
  T* alloc(size_t count) {
    void* p = nullptr;
    CHECK_OK(onecat_vram_alloc(session, count * sizeof(T), &p));
    allocations.push_back(p);
    return static_cast<T*>(p);
  }
  template <typename T>
  T* upload(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    CHECK_OK(
        onecat_memcpy_h2d_async(p, v.data(), v.size() * sizeof(T), stream));
    return p;
  }
};

// The last prompt-only layer must leave identical KV across a page boundary,
// including untouched rows. A missing Q pointer with live heads is still invalid.
void check_kv_only(OnecatSession session) {
  Buffers buf(session);
  constexpr int rows = 3, dim = 512, pages = 2, bs = 16;
  std::vector<half> kv(rows * dim), norm(dim, __float2half(1.f));
  for (int i = 0; i < rows * dim; ++i) kv[i] = __float2half(float(i % 29 - 14) / 16);
  std::vector<float> cs(18 * 64);
  for (int i = 0; i < 18; ++i) std::fill_n(cs.begin() + i * 64 + 32, 32, 1.f);
  const std::vector<int32_t> table{1, 0}, positions{15, 16, 17}, seq(rows, 0);
  OnecatMlaPrepDesc d{};
  d.kv_raw_fp16 = buf.upload(kv);
  d.kv_norm_w_fp16 = buf.upload(norm);
  d.cos_sin_cache = buf.upload(cs);
  d.block_table = buf.upload(table);
  d.token_to_seq = buf.upload(seq);
  d.positions = buf.upload(positions);
  d.num_tokens = rows;
  d.num_q_heads = 1;
  d.head_dim = dim;
  d.max_blocks_per_seq = pages;
  d.block_size = bs;
  d.max_position = 18;
  d.norm_eps = 1e-20f;
  std::vector<uint16_t> full(bs * pages * dim), only(full.size());
  d.win_cache_fp16 = buf.alloc<half>(full.size());
  if (onecat_attn_mla_prep_fp16(&d, buf.stream) != ONECAT_ERR_INVALID_ARG) std::exit(EXIT_FAILURE);
  onecat_clear_error();
  auto write = [&](std::vector<uint16_t>& dst) {
    const size_t bytes = dst.size() * sizeof(uint16_t);
    CHECK_OK(onecat_memset_async(d.win_cache_fp16, 0, bytes, buf.stream));
    CHECK_OK(onecat_attn_mla_prep_fp16(&d, buf.stream));
    CHECK_OK(onecat_memcpy_d2h_async(dst.data(), d.win_cache_fp16, bytes, buf.stream));
    CHECK_OK(onecat_stream_sync(buf.stream));
  };
  d.q_inout = buf.upload(kv);
  write(full);
  d.q_inout = nullptr;
  d.num_q_heads = 0;
  write(only);
  if (only != full || !only[0] || !only[dim] || !only[31 * dim] || only[2 * dim]) {
    std::fprintf(stderr, "[FAIL] prompt-only MLA window write\n");
    std::exit(EXIT_FAILURE);
  }
}

void check_rejections(OnecatMoeExl3ForwardDesc d, OnecatStream stream) {
  using Desc = OnecatMoeExl3ForwardDesc;
  auto reject = [&](const Desc* desc, const char* what) {
    const auto st = onecat_moe_exl3_forward_fp32(desc, stream);
    if (st != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] %s: expected rejection, got %d: %s\n", what,
                   int(st), onecat_last_error());
      std::exit(EXIT_FAILURE);
    }
    onecat_clear_error();
  };
  auto null_field = [&](auto field, const char* what) {
    Desc bad = d;
    bad.*field = nullptr;
    reject(&bad, what);
  };
  reject(nullptr, "null descriptor");
  null_field(&Desc::hidden_states, "null hidden states");
  null_field(&Desc::codes, "null codes");
  null_field(&Desc::scales, "null scales");
  null_field(&Desc::meta, "null meta");
  null_field(&Desc::expert_ids, "null expert ids");
  null_field(&Desc::expert_weights, "null expert weights");
  null_field(&Desc::output_fp32, "null output");
  null_field(&Desc::workspace, "null workspace");
  auto bad = d;
  bad.hidden_size += 16;
  reject(&bad, "unpaired W13 K16");
  bad = d;
  bad.intermediate_size += 32;
  reject(&bad, "incomplete W2 H128");
  bad = d;
  bad.local_experts = d.num_experts + 1;
  reject(&bad, "oversized expert bank");
  bad = d;
  bad.tuning = 14;
  bad.codes = static_cast<const uint32_t*>(d.codes) + 1;
  reject(&bad, "misaligned warp-vector base");
  bad = d;
  bad.tuning = 15;
  reject(&bad, "unknown EXL3 policy");
  d.workspace_bytes = 1;
  reject(&d, "short workspace");
}

void compare(const Fixture& f, const std::vector<float>& ref,
             const std::vector<float>& got, int m, int offset, bool shared,
             bool graph) {
  // HMMA reduction order can move a mid value across an FP16 rounding tie.
  // Bound isolated errors per row and systematic error over all routed data.
  // Shared-only and empty rows must be exact, not merely close to zero.
  double err2 = 0, ref2 = 0;
  float max_err = 0;
  for (int t = 0; t < m; ++t) {
    double row2 = 0;
    float peak = 0, expected = 0;
    int worst = 0;
    for (int i = 0; i < f.h; ++i) {
      const int n = t * f.h + i, r = n + offset * f.h;
      const float want = ref[r] + (shared ? __half2float(f.shared[r]) : 0.0f);
      const float diff = std::abs(got[n] - want);
      if (!std::isfinite(diff) || diff > peak) {
        peak = diff;
        worst = i;
        expected = want;
      }
      row2 += double(ref[r]) * ref[r];
      err2 += double(diff) * diff;
    }
    if (!(peak <= 0.003 * std::sqrt(row2 / f.h))) {
      std::fprintf(stderr,
                   "[FAIL] H=%d M=%d offset=%d graph=%d shared=%d [%d,%d] "
                   "got=%.9g ref=%.9g max_abs=%.6g\n",
                   f.h, m, offset, graph, shared, t, worst,
                   got[t * f.h + worst], expected, peak);
      std::exit(EXIT_FAILURE);
    }
    max_err = std::max(max_err, peak);
    ref2 += row2;
  }
  // Require a real routed signal even when the shared branch is enabled.
  const double rms = std::sqrt(ref2 / (m * f.h));
  const double rel = ref2 ? std::sqrt(err2 / ref2) : 0.0;
  const bool ok = rms > 0.01 && rel <= 1.5e-4;
  std::printf("[%s] EXL3 H=%d M=%d local=%d shared=%d graph=%d offset=%d "
              "routed_rms=%.6g max_abs=%.6g rel_l2=%.6g\n",
              ok ? "PASS" : "FAIL", f.h, m, f.local, shared, graph, offset,
              rms, max_err, rel);
  if (!ok) std::exit(EXIT_FAILURE);
}

// Quarter-width TP4 proportions, including invalid and remote routes. At
// exactly the packed peak 1024 rows fit; one byte less forces two wide 512s.
void check_prefill_workspace(OnecatSession session) {
  constexpr int h = 1280, m = 1024;
  constexpr size_t slot_bytes = 2 * h * sizeof(half) + 2 * kInter * sizeof(float) +
                                16 + sizeof(int);
  constexpr size_t peak = slot_bytes * m * kTopK + sizeof(int);
  Fixture f(h, 5);
  // Unowned ID 3 now looks like expert 7 (valid scale row zero) except for
  // its reserved word. The planner must cache the rejection, not the raw row.
  constexpr int rejected = 3;
  f.meta[4 * rejected + 2] = 4;
  f.meta[4 * rejected + 3] = 1;
  auto repeat = [](auto& v) {
    const size_t n = v.size();
    v.resize(n / kMaxM * m);
    for (size_t j = n; j < v.size(); ++j) v[j] = v[j % n];
  };
  repeat(f.hidden);
  repeat(f.shared);
  repeat(f.ids);
  repeat(f.weights);
  Buffers buf(session);
  OnecatMoeExl3ForwardDesc d{};
  d.hidden_states = buf.upload(f.hidden);
  d.codes = buf.upload(f.codes);
  d.codes_bytes = f.codes.size() * sizeof(uint32_t);
  d.meta = buf.upload(f.meta);
  d.scales = buf.upload(f.scales);
  auto* ids = buf.upload(f.ids);
  auto* weights = buf.upload(f.weights);
  d.expert_ids = ids;
  d.expert_weights = weights;
  d.shared_out_fp16 = buf.upload(f.shared);
  d.output_fp32 = buf.alloc<float>(m * h);
  auto* ws = buf.alloc<uint8_t>(peak + 16);
  d.workspace = ws;
  d.num_tokens = m;
  d.num_experts = kExperts;
  d.local_experts = f.local;
  d.top_k = kTopK;
  d.hidden_size = h;
  d.intermediate_size = kInter;
  d.swiglu_limit = kLimit;
  auto execute = [&](size_t bytes) {
    d.workspace_bytes = bytes;
    uint8_t guard[16];
    std::vector<float> out(m * h);
    CHECK_OK(onecat_memset_async(ws, 0xff, peak + sizeof(guard), buf.stream));
    CHECK_OK(onecat_memset_async(d.output_fp32, 0xff, out.size() * sizeof(float), buf.stream));
    CHECK_OK(onecat_moe_exl3_forward_fp32(&d, buf.stream));
    CHECK_OK(onecat_memcpy_d2h_async(out.data(), d.output_fp32, out.size() * sizeof(float), buf.stream));
    CHECK_OK(onecat_memcpy_d2h_async(guard, ws + bytes, sizeof(guard), buf.stream));
    CHECK_OK(onecat_stream_sync(buf.stream));
    for (auto b : guard) {
      if (b != 0xff) {
        std::fprintf(stderr, "[FAIL] EXL3 workspace overrun at budget %zu\n", bytes);
        std::exit(EXIT_FAILURE);
      }
    }
    return out;
  };
  const auto split = execute(peak - 1);
  if (execute(peak) != split) {
    std::fprintf(stderr, "[FAIL] coalesced EXL3 prefill changed output\n");
    std::exit(EXIT_FAILURE);
  }

  // Prepend one rejected route per token without changing live route order.
  // Reuse the same buffers: 877 * 7 slots put the second i16 array at 2 mod 4.
  constexpr int top = kTopK + 1, tokens = m * kTopK / top, slots = tokens * top;
  static_assert(slots % 2 == 1);
  std::vector<int32_t> padded_ids(slots, rejected);
  std::vector<float> padded_weights(slots, 1.0f);
  for (int t = 0; t < tokens; ++t) {
    std::copy_n(f.ids.data() + t * kTopK, kTopK, padded_ids.data() + t * top + 1);
    std::copy_n(f.weights.data() + t * kTopK, kTopK, padded_weights.data() + t * top + 1);
  }
  CHECK_OK(onecat_memcpy_h2d_async(ids, padded_ids.data(), slots * sizeof(int32_t), buf.stream));
  CHECK_OK(onecat_memcpy_h2d_async(weights, padded_weights.data(), slots * sizeof(float), buf.stream));
  d.num_tokens = tokens;
  d.top_k = top;
  const auto padded = execute(slot_bytes * slots + sizeof(int));
  if (std::memcmp(padded.data(), split.data(), tokens * h * sizeof(float)) != 0) {
    std::fprintf(stderr, "[FAIL] rejected slot changed EXL3 prefill prefix\n");
    std::exit(EXIT_FAILURE);
  }
}

#if ONECAT_EXL3_PANEL32
constexpr int kPanelRows = 32;
#else
constexpr int kPanelRows = 16;
#endif

// The library alone receives the shared-A definition. Check both projections
// of the live graph, including the control just below the admission threshold.
void check_panel_graph(OnecatStream stream, int m, int inter, int mt, int policy, bool require_shared) {
  auto cu = [](cudaError_t err) {
    if (err != cudaSuccess) {
      std::fprintf(stderr, "[FAIL] EXL3 capture: %s\n", cudaGetErrorString(err));
      std::exit(EXIT_FAILURE);
    }
  };
  cudaStreamCaptureStatus status{};
  cudaGraph_t graph{};
  cu(cudaStreamGetCaptureInfo(onecat::detail::unwrap_stream(stream), &status, nullptr, &graph));
  if (status != cudaStreamCaptureStatusActive || !graph) std::exit(EXIT_FAILURE);
  size_t count = 0;
  cu(cudaGraphGetNodes(graph, nullptr, &count));
  if (count != 5) {  // prepare, W13, activate, W2, reduce
    std::fprintf(stderr, "[FAIL] EXL3 I=%d M=%d expected five graph nodes, got %zu\n", inter, m, count);
    std::exit(EXIT_FAILURE);
  }
  cudaGraphNode_t nodes[5];
  cu(cudaGraphGetNodes(graph, nodes, &count));
  const int bound = 384 + (m * kTopK - 384) / mt;
  const size_t staged = 2 * 4 * (mt + 2) * sizeof(uint4);
  const bool eligible = policy == 0 && m > 256;
  int found = 0, shared = 0;
  for (auto node : nodes) {
    cudaKernelNodeParams p{};
    cu(cudaGraphKernelNodeGetParams(node, &p));
    if (p.gridDim.y == 1) continue;
    const bool gate = p.gridDim.x == unsigned(inter / 128);
    cudaFuncAttributes a{};
    cu(cudaFuncGetAttributes(&a, p.func));
    if ((!gate && p.gridDim.x != 40) || p.gridDim.y != unsigned(bound * (gate ? 2 : 1)) ||
        p.gridDim.z != 1 || p.blockDim.x != 128 || a.localSizeBytes || a.numRegs > 128 ||
        (a.sharedSizeBytes && a.sharedSizeBytes != staged)) {
      std::fprintf(stderr, "[FAIL] EXL3 I=%d M=%d grid=%u,%u,%u reg=%d local=%zu shared=%zu\n",
                   inter, m, p.gridDim.x, p.gridDim.y, p.gridDim.z, a.numRegs, a.localSizeBytes,
                   a.sharedSizeBytes);
      std::exit(EXIT_FAILURE);
    }
    found |= gate ? 1 : 2;
    if (a.sharedSizeBytes) shared |= gate ? 1 : 2;
  }
  if (found != 3 || (shared && (!eligible || shared != 3)) || (eligible && require_shared && !shared)) {
    std::fprintf(stderr, "[FAIL] EXL3 I=%d M=%d policy=%d projection mask=%d shared mask=%d\n",
                 inter, m, policy, found, shared);
    std::exit(EXIT_FAILURE);
  }
  std::printf("EXL3 I=%d M=%d policy=%d MT=%d shared A bytes=%zu\n",
              inter, m, policy, mt, shared ? staged : size_t{0});
}

// Reuse the mixed-rate TP4 bank. At large M, tuning 11 is the same unsplit
// TP4 path as 0 but retains direct MT16, including the specialized transforms.
void check_tp4_panels(Buffers& buf, OnecatMoeExl3ForwardDesc d, OnecatGraphCache graph,
                      const int (&expert)[kTopK], const int (&bad)[kTopK], bool require_shared) {
  constexpr int rows = 1024;
  constexpr size_t budget = 160u << 20;
  const int h = d.hidden_size, inter = d.intermediate_size;
  const auto stream = buf.stream;
  std::mt19937 rng(0x3232u + inter);
  auto sample = [&] { return (int(rng() >> 16) - 32768) / 32768.f; };
  std::vector<half> hidden(rows * h), shared(rows * h);
  std::vector<float> weights(rows * kTopK);
  for (auto& v : hidden) v = __float2half_rn(sample());
  for (auto& v : shared) v = __float2half_rn(0.1f * sample());
  for (auto& v : weights) v = 0.2f + 0.1f * sample();
  auto* ids = buf.alloc<int32_t>(weights.size());
  auto* ws = buf.alloc<uint8_t>(budget + 16);
  d.hidden_states = buf.upload(hidden);
  d.expert_ids = ids;
  d.expert_weights = buf.upload(weights);
  d.shared_out_fp16 = buf.upload(shared);
  d.output_fp32 = buf.alloc<float>((rows + 1) * h);
  d.workspace = ws;

  // Change the histogram under one M1024 graph. Cover 3/4-group pairs,
  // singletons, repeated panels plus tails, duplicate slots and an empty plan.
  struct Case { int m, hits[kTopK]; };
  constexpr Case cases[] = {
      {256, {17, 24, 25, 31, 32, 33}}, {257, {17, 24, 25, 31, 32, 33}},
      {1024, {1024, 1024, 1024, 1024, 1024, 1024}}, {1024, {}},
      {1024, {1, 8, 9, 15, 16, 0}}, {1024, {8, 7, 1, 3, 5, 6}},
      {1024, {9, 10, 11, 13, 15, 16}}, {1024, {17, 24, 25, 31, 32, 33}},
      {1024, {47, 48, 49, 63, 64, 65}}};
  for (const auto& c : cases) {
    const int m = c.m, slots = m * kTopK, n = m * h;
    std::vector<int32_t> routes(slots);
    int live = 0;
    for (int j = 0; j < kTopK; ++j) {
      std::fill_n(routes.begin() + live, c.hits[j], expert[j]);
      live += c.hits[j];
    }
    for (int s = live; s < slots; ++s) routes[s] = bad[s % kTopK];
    std::shuffle(routes.begin(), routes.end(), rng);
    CHECK_OK(onecat_memcpy_h2d_async(ids, routes.data(), slots * sizeof(int32_t), stream));
    d.num_tokens = m;
    // Force the same packed layout at the threshold. Check the device plan
    // count as well as bit parity, independently of shared A staging.
    const size_t slot_bytes = 4 * h + 2 * inter * sizeof(float) + 16 + sizeof(int);
    const size_t count_off = slots * slot_bytes;
    d.workspace_bytes = m == rows ? budget : count_off + sizeof(int);
    auto execute = [&](int policy, bool replay) {
      d.tuning = policy;
      uint8_t guard[16];
      int count = -1;
      std::vector<float> out(n + h);
      const size_t bytes = out.size() * sizeof(float);
      CHECK_OK(onecat_memset_async(ws, 0xff, d.workspace_bytes + sizeof(guard), stream));
      CHECK_OK(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
      const int mt = policy == 0 && m > 256 ? kPanelRows : 16;
      if (replay) {
        const int key = m + policy * rows;
        if (!onecat_graph_has(graph, key)) {
          CHECK_OK(onecat_graph_begin_capture(graph, stream));
          CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
          check_panel_graph(stream, m, inter, mt, policy, require_shared);
          CHECK_OK(onecat_graph_end_capture(graph, key, stream));
        }
        CHECK_OK(onecat_graph_launch(graph, key, stream));
      } else CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), d.output_fp32, bytes, stream));
      CHECK_OK(onecat_memcpy_d2h_async(&count, ws + count_off, sizeof(count), stream));
      CHECK_OK(onecat_memcpy_d2h_async(guard, ws + d.workspace_bytes, sizeof(guard), stream));
      CHECK_OK(onecat_stream_sync(stream));
      int expected = 0;
      for (int r : c.hits) expected += (r + mt - 1) / mt;
      bool ok = count == expected, signal = false;
      for (auto b : guard) ok &= b == 0xff;
      for (int i = 0; i < n; ++i) {
        ok &= std::isfinite(out[i]);
        signal |= out[i] != __half2float(shared[i]);
      }
      for (int i = n; i < n + h; ++i) ok &= std::isnan(out[i]);
      if (!ok || signal != (live != 0)) {
        std::fprintf(stderr, "[FAIL] EXL3 I=%d M=%d MT=%d live=%d replay=%d "
                     "tiles=%d/%d or guard/signal\n", inter, m, mt, live, replay, count, expected);
        std::exit(EXIT_FAILURE);
      }
      return out;
    };
    const auto control = execute(11, m == 257);
    for (bool replay : {false, true}) {
      const auto actual = execute(0, replay);
      if (std::memcmp(control.data(), actual.data(), n * sizeof(float))) {
        std::fprintf(stderr, "[FAIL] EXL3 panel parity I=%d M=%d live=%d replay=%d\n",
                     inter, m, live, replay);
        std::exit(EXIT_FAILURE);
      }
    }
    if (m == rows && live == slots) {
      // One call crosses the threshold in both directions relative to the
      // direct control: packed capacity 257 makes two chunks, 257 + 256.
      d.num_tokens = 513;
      d.workspace_bytes = 257 * kTopK * slot_bytes + sizeof(int);
      uint8_t guard[16];
      std::vector<float> out(d.num_tokens * h);
      const size_t bytes = out.size() * sizeof(float);
      CHECK_OK(onecat_memset_async(ws, 0xff, d.workspace_bytes + sizeof(guard), stream));
      CHECK_OK(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
      CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), d.output_fp32, bytes, stream));
      CHECK_OK(onecat_memcpy_d2h_async(guard, ws + d.workspace_bytes, sizeof(guard), stream));
      CHECK_OK(onecat_stream_sync(stream));
      if (std::memcmp(control.data(), out.data(), bytes) ||
          !std::all_of(guard, guard + sizeof(guard), [](uint8_t v) { return v == 0xff; })) {
        std::fprintf(stderr, "[FAIL] EXL3 I=%d mixed 257+256 chunk parity or guard\n", inter);
        std::exit(EXIT_FAILURE);
      }
    }
  }
  std::printf("[PASS] TP4 EXL3 I=%d M=256/257/1024 MT%d vs direct MT16 FP32 eager/replay\n",
              inter, kPanelRows);
}

// Real TP4 shard geometry (not the small scalar oracle above). Only the
// selected experts need backing codes. Reuse the very same graph and scratch
// through valid -> all rejected -> repeated -> rotated -> sparse transitions.
void check_tp4_inline(OnecatSession session, int inter, bool require_shared) {
  constexpr int h = 5120, experts = 384, rows = 7;
  const int stride = 3 * (h + inter);
  std::mt19937 rng(0x1214u + inter);
  std::vector<uint32_t> codes, meta(experts * 4);
  std::vector<half> hidden(h * rows), shared(h * rows), scales(experts * stride);
  std::vector<float> weights(rows * kTopK);
  constexpr int bits[] = {4, 5, 6, 8, 10, 4};
  constexpr int expert[] = {383, 1, 254, 0, 73, 112};
  auto sample = [&] { return (int(rng() >> 16) - 32768) / 32768.f; };
  for (int j = 0; j < kTopK; ++j) {
    uint32_t* record = meta.data() + 4 * expert[j];
    record[0] = static_cast<uint32_t>(codes.size());
    record[1] = experts - 1 - j;
    record[2] = bits[j];
    for (int i = 0; i < 3 * h * inter * bits[j] / 64; ++i) codes.push_back(rng());
    for (int i = 0; i < stride; ++i) {
      scales[stride * record[1] + i] = __float2half_rn((i < 2 * h ? 0.65f : 0.3f) * sample());
    }
  }
  // Valid-looking bit widths but reserved, out-of-bank or invalid local row.
  meta[4 * 3 + 2] = 4; meta[4 * 3 + 3] = 1;
  meta[4 * 4 + 2] = 4; meta[4 * 4] = static_cast<uint32_t>(codes.size());
  meta[4 * 5 + 2] = 4; meta[4 * 5 + 1] = experts;
  for (auto& v : hidden) v = __float2half_rn(sample());
  for (auto& v : shared) v = __float2half_rn(0.1f * sample());
  for (auto& v : weights) v = 0.2f + 0.1f * sample();
  Buffers buf(session);
  const auto stream = buf.stream;
  auto* ids = buf.alloc<int32_t>(weights.size());
  OnecatMoeExl3ForwardDesc d{};
  d.hidden_states = buf.upload(hidden);
  d.codes = buf.upload(codes);
  d.codes_bytes = codes.size() * sizeof(uint32_t);
  d.meta = buf.upload(meta);
  d.scales = buf.upload(scales);
  d.expert_ids = ids;
  d.expert_weights = buf.upload(weights);
  d.shared_out_fp16 = buf.upload(shared);
  d.output_fp32 = buf.alloc<float>((rows + 1) * h);
  d.workspace = buf.alloc<uint8_t>(kWorkspace);
  d.workspace_bytes = kWorkspace;
  d.num_experts = d.local_experts = experts;
  d.top_k = kTopK;
  d.hidden_size = h;
  d.intermediate_size = inter;
  d.swiglu_limit = kLimit;
  OnecatGraphCache graph = nullptr;
  CHECK_OK(onecat_graph_cache_create(session, &graph));
  const int bad[] = {-1, experts, 2, 3, 4, 5};
  std::vector<int32_t> routes(weights.size());
  // Include the immediate non-specialized neighbors of both buckets.
  for (int m : {1, 2, 4, 5, 6, 7}) {
    d.num_tokens = m;
    const size_t n = m * h;
    auto execute = [&](int policy, bool replay) {
      d.tuning = policy;
      std::vector<float> out(n + h);
      const size_t bytes = out.size() * sizeof(float);
      CHECK_OK(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
      CHECK_OK(onecat_memset_async(d.workspace, 0xff, kWorkspace, stream));
      if (replay) CHECK_OK(onecat_graph_launch(graph, 2 * m + (policy == 11), stream));
      else CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), d.output_fp32, bytes, stream));
      CHECK_OK(onecat_stream_sync(stream));
      for (size_t i = 0; i < out.size(); ++i) {
        if (i < n ? !std::isfinite(out[i]) : !std::isnan(out[i])) {
          std::fprintf(stderr, "[FAIL] TP4 EXL3 invalid output/guard at %zu\n", i);
          std::exit(EXIT_FAILURE);
        }
      }
      out.resize(n);
      return out;
    };
    const int passes = (m == 5 || m == 6) ? 6 : 5;
    for (int pass = 0; pass < passes; ++pass) {
      for (int s = 0; s < m * kTopK; ++s) {
        const int j = s % kTopK;
        if (pass == 1) routes[s] = bad[j];
        else if (pass == 2) routes[s] = j == 1 ? -1 : expert[1];
        else if (pass == 4) routes[s] = s == m * kTopK - 1 ? expert[2] : bad[j];
        else if (pass == 5) {
          // After sparse replay, each of K2/K3/K4 fills eight rows plus a 2/4-row tail.
          constexpr int repeated[] = {expert[0], expert[2], expert[3]};
          routes[s] = repeated[j % 3];
        } else routes[s] = expert[(j + s / kTopK + pass) % kTopK];
      }
      CHECK_OK(onecat_memcpy_h2d_async(ids, routes.data(), m * kTopK * sizeof(int32_t), stream));
      // 13 is the pre-change production schedule in a target12 build and
      // the generic-index control otherwise. Exercise both real call sites.
      const auto baseline = execute(13, false);
      for (int policy : {0, 11}) {
        const auto eager = execute(policy, false);
        if (pass == 0) {
          CHECK_OK(onecat_graph_begin_capture(graph, stream));
          CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
          CHECK_OK(onecat_graph_end_capture(graph, 2 * m + (policy == 11), stream));
        }
        const auto actual = execute(policy, true);
        bool signal = false;
        for (size_t i = 0; i < n; ++i) signal |= actual[i] != __half2float(shared[i]);
        if (signal != (pass != 1) || std::memcmp(baseline.data(), eager.data(), n * sizeof(float)) ||
            std::memcmp(baseline.data(), actual.data(), n * sizeof(float))) {
          std::fprintf(stderr, "[FAIL] TP4 EXL3 I=%d M=%d policy=%d pass=%d\n",
                       inter, m, policy, pass);
          std::exit(EXIT_FAILURE);
        }
      }
    }
  }
  check_tp4_panels(buf, d, graph, expert, bad, require_shared);
  onecat_graph_cache_destroy(graph);
  std::printf("[PASS] TP4 EXL3 I=%d M=1/2/4/5/6/7 policies 0/11 vs 13 FP32 eager/replay\n", inter);
}

void run(OnecatSession session, const Fixture& f) {
  const auto ref = reference(f);
  Buffers buf(session);
  const auto stream = buf.stream;
  const auto copy = onecat_session_copy_stream(session);
  OnecatEvent fork = nullptr, done = nullptr;
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_event_create(session, false, &fork));
  CHECK_OK(onecat_event_create(session, false, &done));
  CHECK_OK(onecat_graph_cache_create(session, &cache));

  half* hidden = buf.alloc<half>(f.hidden.size());
  half* shared = buf.alloc<half>(f.shared.size());
  half* shared_input = buf.alloc<half>(f.shared.size());
  int32_t* ids = buf.alloc<int32_t>(f.ids.size());
  float* weights = buf.alloc<float>(f.weights.size());
  OnecatMoeExl3ForwardDesc d{};
  d.hidden_states = hidden;
  d.codes = buf.upload(f.codes);
  d.codes_bytes = f.codes.size() * sizeof(uint32_t);
  d.meta = buf.upload(f.meta);
  d.scales = buf.upload(f.scales);
  d.expert_ids = ids;
  d.expert_weights = weights;
  d.output_fp32 = buf.alloc<float>((kMaxM + 1) * f.h);
  d.workspace = buf.alloc<uint8_t>(kWorkspace);
  d.num_experts = kExperts;
  d.local_experts = f.local;
  d.top_k = kTopK;
  d.hidden_size = f.h;
  d.intermediate_size = kInter;
  d.swiglu_limit = kLimit;
  d.tuning = 0;

  for (int m : {1, 6, 8, 9, 10, 12, 15, 16, 17, 20, 24, 31, 32, 33, 37, 48, kMaxM}) {
    d.num_tokens = m;
    // Force multiple workspace chunks and a short tail with shared output.
    d.workspace_bytes = m == 37 ? (96u << 10) : kWorkspace;
    const bool overlap = m == 6 || m == 37;
    d.shared_out_fp16 = (overlap || m == 9 || m == 33) ? shared : nullptr;
    d.shared_done_event = overlap ? done : nullptr;
    const int n = m * f.h, slots = m * kTopK;
    auto execute = [&](bool replay, int offset) {
      const int row = offset * f.h, slot = offset * kTopK;
      CHECK_OK(onecat_memcpy_h2d_async(hidden, f.hidden.data() + row,
                                       n * sizeof(half), stream));
      CHECK_OK(onecat_memcpy_h2d_async(ids, f.ids.data() + slot,
                                       slots * sizeof(int32_t), stream));
      CHECK_OK(onecat_memcpy_h2d_async(weights, f.weights.data() + slot,
                                       slots * sizeof(float), stream));
      if (replay && overlap) {
        CHECK_OK(onecat_memcpy_h2d_async(shared_input, f.shared.data() + row,
                                         n * sizeof(half), stream));
        CHECK_OK(onecat_memset_async(shared, 0xff, n * sizeof(half), stream));
      } else if (d.shared_out_fp16) {
        CHECK_OK(onecat_memcpy_h2d_async(shared, f.shared.data() + row,
                                         n * sizeof(half),
                                         d.shared_done_event ? copy : stream));
        if (d.shared_done_event) CHECK_OK(onecat_event_record(done, copy));
      }
      // Poison both the active output and a guard row after the logical tail.
      std::vector<float> got(n + f.h);
      const size_t bytes = got.size() * sizeof(float);
      CHECK_OK(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
      if (replay) {
        CHECK_OK(onecat_graph_launch(cache, m, stream));
      } else {
        CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
      }
      CHECK_OK(
          onecat_memcpy_d2h_async(got.data(), d.output_fp32, bytes, stream));
      CHECK_OK(onecat_stream_sync(stream));
      for (int i = n; i < n + f.h; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &got[i], sizeof(bits));
        if (bits != 0xffffffffu) {
          std::fprintf(stderr, "[FAIL] output overrun H=%d M=%d at %d\n", f.h,
                       m, i);
          std::exit(EXIT_FAILURE);
        }
      }
      got.resize(n);
      compare(f, ref, got, m, offset, d.shared_out_fp16 != nullptr, replay);
      return got;
    };

    const auto eager = execute(false, 0);
    if (m == 1) check_rejections(d, stream);
    // Neither the route schedule nor warp-vector reads may change arithmetic.
    // Includes remote EP, K2.5/K5 fallback, forced chunks and both dot shapes.
    for (int policy : {11, 14}) {
      d.tuning = policy;
      if (execute(false, 0) != eager) {
        std::fprintf(stderr, "[FAIL] policy %d changed H=%d M=%d\n", policy, f.h, m);
        std::exit(EXIT_FAILURE);
      }
    }
    d.tuning = 0;
    if (m != 1 && m != 6 && m != 9 && m != 12 && m != 24 && m != 33 && m != 48) continue;
    if (m == 6 || m == 24) d.tuning = 11;
    if (m == 12 || m == 48) d.tuning = 14;
    // Match run_moe_block: fork the producer from the capturing stream and
    // join it inside the operator. An earlier eager event is not a graph edge.
    CHECK_OK(onecat_graph_begin_capture(cache, stream));
    if (overlap) {
      CHECK_OK(onecat_event_record(fork, stream));
      CHECK_OK(onecat_stream_wait_event(copy, fork));
      CHECK_OK(onecat_memcpy_d2d_async(shared, shared_input, n * sizeof(half), copy));
      CHECK_OK(onecat_event_record(done, copy));
    }
    CHECK_OK(onecat_moe_exl3_forward_fp32(&d, stream));
    CHECK_OK(onecat_graph_end_capture(cache, m, stream));
    if (execute(true, 0) != eager) {
      std::fprintf(stderr, "[FAIL] nondeterministic replay H=%d M=%d\n", f.h,
                   m);
      std::exit(EXIT_FAILURE);
    }
    execute(true, 11);
    d.tuning = 0;
  }
  CHECK_OK(onecat_session_sync(session));
  onecat_graph_cache_destroy(cache);
  onecat_event_destroy(done);
  onecat_event_destroy(fork);
}

}  // namespace

int main(int argc, char** argv) {
  const bool require_shared = argc == 2 && !std::strcmp(argv[1], "--require-shared-a");
  if (argc != 1 && !require_shared) return EXIT_FAILURE;
  OnecatSession session = nullptr;
  CHECK_OK(onecat_session_create(0, &session));
  check_kv_only(session);
  check_prefill_workspace(session);
  run(session, Fixture(128, 8));
  run(session, Fixture(256, 5));
  for (int inter : {512, 640}) check_tp4_inline(session, inter, require_shared);
  onecat_session_destroy(session);
  return EXIT_SUCCESS;
}

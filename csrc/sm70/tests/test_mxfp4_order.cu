// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 test: isolate W2 route summation, not GEMM accuracy.
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int H = 5120, I = 576, E = 32, K = 3, MaxM = 20, Reps = 32;
using Floats = std::vector<float>;

void check(OnecatStatus status) {
  if (status != ONECAT_OK) {
    std::fprintf(stderr, "1cat_sm70 error %d: %s\n", int(status), onecat_last_error());
    std::exit(1);
  }
}

struct Device {
  OnecatSession session{};
  OnecatStream stream{};
  OnecatGraphCache graph{};
  std::vector<void*> buffers;

  explicit Device(int id) {
    check(onecat_session_create(id, &session));
    check(onecat_session_bind_thread(session));
    stream = onecat_session_compute_stream(session);
    check(onecat_graph_cache_create(session, &graph));
  }
  ~Device() {
    onecat_graph_cache_destroy(graph);
    for (void* p : buffers) onecat_vram_free(session, p);
    onecat_session_destroy(session);
  }
  template <class T> T* alloc(size_t n) {
    void* p = nullptr;
    check(onecat_vram_alloc(session, n * sizeof(T), &p));
    buffers.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T> T* upload(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    check(onecat_memcpy_h2d_async(p, v.data(), v.size() * sizeof(T), stream));
    check(onecat_stream_sync(stream));
    return p;
  }
};

float add(float a, float b) {
  volatile float rounded = a + b;  // Force one FP32 rounding per route.
  return rounded;
}
}  // namespace

int main() {
  int32_t count = 0;
  check(onecat_device_count(&count));
  int id = 0;
  for (; id < count; ++id) {
    OnecatDeviceInfo info{};
    check(onecat_device_query(id, &info));
    if (info.sm_major == 7 && info.sm_minor == 0) break;
  }
  if (id == count) return 77;
  if (onecat_abi_version() != ONECAT_ABI_VERSION) {
    std::fprintf(stderr, "1cat_sm70 ABI mismatch\n");
    return 1;
  }
  Device gpu(id);
  auto stream = gpu.stream;
  OnecatMoeMxfp4ForwardDesc d{};
  d.num_experts = E;
  d.hidden_size = H;
  d.intermediate_size = I;
  d.top_k = K;
  d.swiglu_limit = 10.0f;
  d.workspace_bytes = 2u << 20;  // Keep all 20 tokens in one fused dispatch.
  d.workspace = gpu.alloc<uint8_t>(d.workspace_bytes);
  d.output_fp32 = gpu.alloc<float>(MaxM * H);

  // Generate directly in QPN order: every E2M1 nibble is valid. Rebased
  // E8M0 [135,142] with fixed power-of-two global scales; no prepack.
  std::mt19937 rng(0x51a7e123u);
  auto codes = [&](size_t n) {
    std::vector<uint32_t> v(n / 8);
    for (auto& x : v) x = rng();
    return gpu.upload(v);
  };
  auto scales = [&](size_t n) {
    std::vector<uint8_t> v(n / 32);
    for (auto& x : v) x = 135 + (rng() & 7);
    return gpu.upload(v);
  };
  d.w13_qcodes = codes(E * 2 * I * H);
  d.w13_qscales = scales(E * 2 * I * H);
  d.w13_gscales = gpu.upload(Floats(E, 0x1p-21f));
  d.w2_qcodes = codes(E * H * I);
  d.w2_qscales = scales(E * H * I);
  d.w2_gscales = gpu.upload(Floats(E, 0x1p-19f));
  std::vector<half> hidden(MaxM * H), shared(MaxM * H);
  auto sample = [&] { return (int(rng() & 65535) - 32768) / 32768.0f; };
  for (auto& x : hidden) x = __float2half_rn(sample());
  for (auto& x : shared) x = __float2half_rn(0.25f * sample());
  d.hidden_states = gpu.upload(hidden);
  const auto* shared_dev = gpu.upload(shared);

  std::vector<int32_t> ids(MaxM * K);
  Floats weights(MaxM * K);
  for (int t = 0; t < MaxM; ++t) {
    float sum = 0;
    for (int r = 0; r < K; ++r) {
      const int j = (r + K - t % K) % K;
      // Rotate a hot expert through all slots, crossing the 8-row group tile.
      ids[t * K + r] = j ? (2 * t + j - 1) % (E - 1) : E - 1;
      weights[t * K + r] = 1.0f + 0.75f * sample();
      sum += weights[t * K + r];
    }
    for (int r = 0; r < K; ++r) weights[t * K + r] /= sum;
  }
  ids[3 * K + 1] = -1;
  ids[4 * K + 2] = E;
  for (int r = 0; r < K; ++r) ids[9 * K + r] = -1;  // Fully masked, nonzero weights.
  d.expert_ids = gpu.upload(ids);
  const auto* full = gpu.upload(weights);
  const float* single[K];
  for (int r = 0; r < K; ++r) {
    Floats w(MaxM * K, 0.0f);
    for (int i = r; i < MaxM * K; i += K) w[i] = weights[i];
    single[r] = gpu.upload(w);
  }

  bool failed = false;
  for (int m : {5, 10, 15, 20}) {
    d.num_tokens = m;
    const int n = m * H;
    const size_t bytes = n * sizeof(float);
    auto forward = [&] { check(onecat_moe_mxfp4_qpn_forward_fp32(gpu.session, &d, stream)); };
    auto run = [&](Floats& out, bool replay) {
      check(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
      check(onecat_memset_async(d.workspace, 0xff, d.workspace_bytes, stream));
      if (replay) check(onecat_graph_launch(gpu.graph, m, stream));
      else forward();
      check(onecat_memcpy_d2h_async(out.data(), d.output_fp32, bytes, stream));
      check(onecat_stream_sync(stream));
    };

    // Zero only weights, preserving shape, expert grouping and row placement.
    Floats route[K];
    d.shared_out_fp16 = nullptr;
    for (int r = 0; r < K; ++r) {
      d.expert_weights = single[r];
      route[r].resize(n);
      run(route[r], false);
      for (int t = 0; t < m; ++t) {
        const int e = ids[t * K + r];
        bool finite = true;
        int nonzero = 0;
        for (int h = 0; h < H; ++h) {
          const float x = route[r][t * H + h];
          finite &= std::isfinite(x);
          nonzero += x != 0;
        }
        if (!finite || ((e < 0 || e >= E) ? nonzero != 0 : nonzero < H / 2)) {
          std::fprintf(stderr, "Invalid isolated route M=%d token=%d route=%d expert=%d\n",
                       m, t, r, e);
          return 1;
        }
      }
    }
    d.expert_weights = full;
    for (int sh : {0, 1}) {
      d.shared_out_fp16 = sh ? shared_dev : nullptr;
      Floats base(n), out(n);
      run(base, false);  // Warm up before capture.
      int sensitive = 0, wrong = 0;
      for (int i = 0; i < n; ++i) {
        const float a = route[0][i], b = route[1][i], c = route[2][i];
        auto fold = [&](float x) { return sh ? add(x, __half2float(shared[i])) : x; };
        const float ref = fold(add(add(a, b), c));
        sensitive += ref != fold(add(a, add(b, c)));
        if (!std::isfinite(ref) || std::memcmp(&base[i], &ref, sizeof(float))) {
          if (++wrong == 1) std::fprintf(stderr, "M=%d shared=%d [%d,%d] got=%a ordered=%a\n",
                                         m, sh, i / H, i % H, base[i], ref);
        }
      }
      check(onecat_graph_begin_capture(gpu.graph, stream));
      forward();
      check(onecat_graph_end_capture(gpu.graph, m, stream));
      int changed[2]{};
      for (int mode : {0, 1}) {
        for (int rep = 0; rep < Reps; ++rep) {
          run(out, mode != 0);
          changed[mode] += std::memcmp(out.data(), base.data(), bytes) != 0;
        }
      }
      std::printf("M=%d shared=%d order-sensitive=%d wrong=%d/%d changed eager=%d/%d replay=%d/%d\n",
                  m, sh, sensitive, wrong, n, changed[0], Reps, changed[1], Reps);
      failed |= !sensitive || wrong || changed[0] || changed[1];
    }
  }
  return failed ? 1 : 0;
}

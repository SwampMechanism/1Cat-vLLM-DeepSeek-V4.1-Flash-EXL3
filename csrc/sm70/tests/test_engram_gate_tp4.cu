// SPDX-License-Identifier: Apache-2.0
// From the source root, against the candidate shared library:
// nvcc -std=c++20 -arch=sm_70 -Icsrc/core/include csrc/sm70/tests/test_engram_gate_tp4.cu -Lbuild/cpp -l1cat_sm70 -Xcompiler=-pthread -o test_engram_gate_tp4
// export LD_LIBRARY_PATH=build/cpp:${LD_LIBRARY_PATH:-}
// ./test_engram_gate_tp4  # 1 GPU, emulate rank-major AG
// Optional, four reserved NVLink peers: timeout 120 ./test_engram_gate_tp4 --tp4
// Inputs start AFTER WKV: no weights or model files. Check every hidden bit,
// non-finites, skipped border rows, raw V, gate range and initialized padding.
#include "onecat/comm.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int kTP = 4, kH = 5120, kV = 1280, kLocal = 6400, kMax = 1024;
constexpr int kHidden = kTP * kH, kWords = 644;
constexpr size_t kPacket = 4 * kWords;
static_assert(kPacket == kV * 2 + 16);

[[noreturn]] void fail(int line, const char* what) {
  std::fprintf(stderr, "FAIL line %d: %s (%s)\n", line, what, onecat_last_error());
  std::fflush(stderr);
  std::_Exit(1);  // Never tear down live buffers under a peer polling kernel.
}
#define REQUIRE(x) do { if (!(x)) fail(__LINE__, #x); } while (0)
#define OK(x) REQUIRE((x) == ONECAT_OK)

float as_float(uint32_t bits) {
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

struct Input {
  int m;
  std::vector<uint16_t> full, local;
  std::vector<float> h, q, k;
  Input(int rows, int seed) : m(rows), full(kTP * m * kLocal), local(full.size()),
      h((m + 2) * kHidden), q(kHidden), k(kHidden) {
    for (size_t i = 0; i < h.size(); ++i)
      h[i] = (int((i * 137 + seed * 43) % 1021) - 510) / 256.0f;
    for (int i = 0; i < kHidden; ++i) {
      q[i] = (i % 31 + 1) / 32.0f;
      k[i] = ((i * 11) % 61 - 30) / 16.0f;
    }
    // Cover the near-zero signed-square-root branch and a zero norm.
    if (m > 1) std::fill_n(h.begin() + kHidden, kH, 0.0f);
    for (int t = 0; t < m; ++t) {
      for (int d = 0; d < 5 * kH; ++d) {
        const unsigned x = d * 73u + t * 317u + 97u * seed;
        const uint16_t bits = (x % 7 < 3 ? 0xb000 : 0x3000) + x % 3979;
        // Atlas slices contiguous 6400-column bands; owner slices [K_r, V_r].
        full[(d / kLocal * m + t) * kLocal + d % kLocal] = bits;
        const bool value = d >= kHidden;
        const int rank = value ? (d - kHidden) / kV : d / kH;
        const int col = value ? kH + (d - kHidden) % kV : d % kH;
        local[(rank * m + t) * kLocal + col] = bits;
      }
    }
  }
};

struct Rank {
  OnecatSession session{};
  OnecatStream stream{};
  OnecatGraphCache graph{};
  OnecatComm comm{};
  int rank{};
  float *q{}, *k{}, *control{}, *trial{};
  uint16_t *full{}, *local{};
  uint32_t *send{}, *recv{};
  std::vector<void*> owned;

  template <class T> void alloc(T*& dst, size_t count) {
    void* p = nullptr;
    OK(onecat_vram_alloc(session, count * sizeof(T), &p));
    owned.push_back(p);
    dst = static_cast<T*>(p);
  }
  void init(int device) {
    rank = device;
    OK(onecat_session_create(device, &session));
    stream = onecat_session_compute_stream(session);
    REQUIRE(stream);
    OK(onecat_graph_cache_create(session, &graph));
    alloc(q, kHidden);
    alloc(k, kHidden);
    alloc(control, (kMax + 2) * kHidden);
    alloc(trial, (kMax + 2) * kHidden);
    alloc(full, kTP * kMax * kLocal);
    alloc(local, kTP * kMax * kLocal);
    alloc(send, kWords * kMax);
    alloc(recv, kTP * kWords * kMax);
  }
  ~Rank() {
    if (graph) onecat_graph_cache_destroy(graph);
    if (comm) onecat_comm_destroy(comm);
    for (auto* p : owned) onecat_vram_free(session, p);
    if (session) onecat_session_destroy(session);
  }
  template <class T> void upload(T* dst, const std::vector<T>& src) {
    OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), stream));
  }
  OnecatNgramGateDesc apply(int m) const {
    OnecatNgramGateDesc d{};
    d.value = recv;
    d.hidden_inout_fp32 = trial + kHidden;
    d.num_tokens = m;
    d.hc_count = kTP;
    d.hidden_size = kH;
    d.tp_size = kTP;
    d.local_cols = kPacket / 2;
    d.eps = 1e-20f;
    return d;
  }
  OnecatNgramGateDesc pack(int m, int r, uint32_t* dst) const {
    auto d = apply(m);
    d.value = local + r * m * kLocal;
    d.q_weight_fp32 = q + r * kH;
    d.k_weight_fp32 = k + r * kH;
    d.hidden_inout_fp32 += r * kH;
    d.out_gated = dst;
    d.local_cols = kLocal;
    return d;
  }
  void invalid() const {
    auto reject = [&](OnecatNgramGateDesc d) {
      REQUIRE(onecat_ngram_embed_gate_fp32(&d, stream) == ONECAT_ERR_INVALID_ARG);
    };
    auto d = pack(1, 0, send);
    d.out_gated = nullptr;
    reject(d);
    d = pack(1, 0, send + 1);
    reject(d);
    d = pack(1, 0, recv);
    d.out_gated = local;
    reject(d);
    d = apply(1);
    d.local_cols = kLocal;
    reject(d);
    d = apply(1);
    d.tp_size = 2;
    reject(d);
    reject(apply(kMax + 1));
  }
  void prepare(const Input& in) {
    OK(onecat_session_bind_thread(session));
    upload(full, in.full);
    upload(local, in.local);
    upload(q, in.q);
    upload(k, in.k);
    upload(control, in.h);
    upload(trial, in.h);
    OK(onecat_memset_async(recv, 0xff, kTP * in.m * kPacket, stream));
    OK(onecat_memset_async(send, 0xff, in.m * kPacket, stream));
    OnecatNgramGateDesc atlas{};
    atlas.key = full;
    atlas.hidden_inout_fp32 = control + kHidden;
    atlas.q_weight_fp32 = q;
    atlas.k_weight_fp32 = k;
    atlas.num_tokens = in.m;
    atlas.hidden_size = kH;
    atlas.tp_size = kTP;
    atlas.local_cols = kLocal;
    atlas.eps = 1e-20f;
    OK(onecat_ngram_embed_gate_fp32(&atlas, stream));
    OK(onecat_stream_sync(stream));
  }
  void run(int m) const {
    if (comm) {
      const auto d = pack(m, rank, send);
      OK(onecat_ngram_embed_gate_fp32(&d, stream));
      OK(onecat_comm_all_gather(comm, send, recv, m * kWords, ONECAT_DTYPE_INT32, stream));
    } else {
      for (int r = 0; r < kTP; ++r) {
        const auto d = pack(m, r, recv + r * m * kWords);
        OK(onecat_ngram_embed_gate_fp32(&d, stream));
      }
    }
    const auto d = apply(m);
    OK(onecat_ngram_embed_gate_fp32(&d, stream));
  }
  void verify(const Input& in) const {
    OK(onecat_session_bind_thread(session));
    std::vector<uint32_t> ref(in.h.size()), out(in.h.size()), wire(kTP * in.m * kWords);
    OK(onecat_memcpy_d2h_async(ref.data(), control, ref.size() * 4, stream));
    OK(onecat_memcpy_d2h_async(out.data(), trial, out.size() * 4, stream));
    OK(onecat_memcpy_d2h_async(wire.data(), recv, wire.size() * 4, stream));
    OK(onecat_stream_sync(stream));
    for (size_t i = 0; i < out.size(); ++i) {
      if (ref[i] != out[i] || !std::isfinite(as_float(out[i]))) {
        std::fprintf(stderr, "rank=%d M=%d index=%zu ref=%08x got=%08x\n", rank, in.m, i, ref[i], out[i]);
        fail(__LINE__, "hidden mismatch");
      }
    }
    REQUIRE(std::memcmp(out.data() + kHidden, in.h.data() + kHidden, kHidden * 4) != 0);
    for (int i : {0, (in.m + 1) * kHidden})
      REQUIRE(std::memcmp(out.data() + i, in.h.data() + i, kHidden * 4) == 0);
    for (int i = 0; i < kTP * in.m; ++i) {
      const auto* p = wire.data() + i * kWords;
      REQUIRE(std::memcmp(p, in.local.data() + i * kLocal + kH, kV * 2) == 0);
      const float g = as_float(p[kWords - 4]);
      REQUIRE(g >= 0 && g <= 1);
      REQUIRE((p[kWords - 1] | p[kWords - 2] | p[kWords - 3]) == 0);
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  REQUIRE(argc == 1 || (argc == 2 && std::strcmp(argv[1], "--tp4") == 0));
  const int count = argc == 2 ? kTP : 1;
  int32_t devices = 0;
  OK(onecat_device_count(&devices));
  if (devices < count) return 77;
  std::array<Rank, kTP> ranks;
  OnecatSession sessions[kTP]{};
  for (int r = 0; r < count; ++r) {
    ranks[r].init(r);
    ranks[r].invalid();
    sessions[r] = ranks[r].session;
  }
  if (count == kTP) {
    OnecatComm group[kTP]{};
    OK(onecat_comm_create_local_p2p(sessions, kTP, group));
    for (int r = 0; r < count; ++r) {
      ranks[r].comm = group[r];
      REQUIRE(onecat_comm_rank(group[r]) == r && onecat_comm_has_nvlink_p2p(group[r]));
    }
  }
  // 101/102 straddle the INT32 LL capacity; change every replay's payload.
  for (int m : {1, 5, 6, 10, 12, 101, 102, 256, 257, 1024}) {
    for (int pass = 0; pass < 3; ++pass) {
      const Input in(m, 19 + pass);
      for (int r = 0; r < count; ++r) ranks[r].prepare(in);
      if (pass == 1) {
        for (int r = 0; r < count; ++r) {
          auto& x = ranks[r];
          OK(onecat_session_bind_thread(x.session));
          OK(onecat_graph_begin_capture(x.graph, x.stream));
          x.run(m);
          OK(onecat_graph_end_capture(x.graph, m, x.stream));
        }
      }
      std::vector<std::thread> workers;
      for (int r = 0; r < count; ++r) {
        workers.emplace_back([&, r] {
          auto& x = ranks[r];
          OK(onecat_session_bind_thread(x.session));
          if (pass) OK(onecat_graph_launch(x.graph, m, x.stream));
          else x.run(m);
          OK(onecat_stream_sync(x.stream));
        });
      }
      for (auto& worker : workers) worker.join();
      for (int r = 0; r < count; ++r) ranks[r].verify(in);
    }
    std::printf("PASS %s M=%d: Atlas == gate+V (eager + 2 replays)\n", count == 4 ? "TP4" : "emulated", m);
  }
}

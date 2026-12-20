// SPDX-License-Identifier: Apache-2.0
// B1 standard decode (one row) and both verification widths. Replay the
// original and the bounded graph on the same distributed FP16 history.
#pragma once

namespace b1_check {
constexpr int kLimit = 262144, kTable = kLimit / kPage, kTop = 512, kCandidates = 2048;
struct alignas(16) Queries {
  half q[6][kIdxHeads][kIdxDim];
  float weights[6][kIdxHeads];
  int32_t seq[6], pos[6], table[kTable];
};
struct Rank {
  OnecatStream stream;
  OnecatGraphCache graph;
  Queries* in;
  float* scores;
  int32_t *top, *list;
};

template <class F> void together(F f) {
  std::thread threads[kTP];
  for (int r = 0; r < kTP; ++r) {
    threads[r] = std::thread([&, r] {
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      f(r);
    });
  }
  for (auto& thread : threads) thread.join();
}

void compare(const History& keys, int rows, int ratio, int horizon) {
  const int cap = kLimit / ratio;
  const int full = rows == 1 || horizon > 1024 ? cap : 32768 / ratio;
  const int columns = horizon / ratio;
  const int pad = rows == 5 ? 16384 : 12288;
  const int small = rows == 1 || columns <= kTop ? columns : std::max(columns, pad);
  if (small >= full || (rows > 1 && small > kTop && 4 * rows * small <= 256 * 1024)) {
    fail("bad B1 test stride %d", small);
  }
  Rank gpu[kTP]{};
  Queries host{};
  std::minstd_rand rng(1021 + ratio + rows);
  auto sample = [&] { return float(int(rng() % 2049) - 1024) / 901.f; };
  for (int p = 0; p < kTable; ++p) host.table[p] = (p * 37 + 3) % kTable;
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    g.stream = onecat_session_compute_stream(sessions[r]);
    CHECK_OK(onecat_graph_cache_create(sessions[r], &g.graph));
    g.in = static_cast<Queries*>(alloc(r, sizeof(host)));
    g.scores = static_cast<float*>(alloc(r, size_t(rows) * full * sizeof(float)));
    g.top = static_cast<int32_t*>(alloc(r, rows * kTop * sizeof(int32_t)));
    g.list = static_cast<int32_t*>(alloc(r, rows * kCandidates * sizeof(int32_t)));
    for (int i = 0; i < rows; ++i) {
      host.pos[i] = horizon - rows + i;
      for (auto& w : host.weights[i]) w = sample();
      for (auto& head : host.q[i]) for (auto& v : head) v = __float2half(sample());
    }
    CHECK_OK(onecat_memcpy_h2d_async(g.in, &host, sizeof(host), g.stream));
    CHECK_OK(onecat_stream_sync(g.stream));
  }
  together([&](int r) {
    auto& g = gpu[r];
    for (int width : {full, small}) {
      auto enqueue = [&] {
        if (width > kTop) {
          OnecatMlaIndexPartialDesc score{g.in->q, keys.local[r], g.in->weights[0],
              g.in->table, g.in->seq, g.in->pos, g.scores, rows, kIdxHeads, kPage / ratio,
              kTable, ratio, width, keys.at(r)};
          CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &score, g.stream));
          CHECK_OK(onecat_comm_all_reduce(comms[r], g.scores, g.scores, rows * width,
                                          ONECAT_DTYPE_FP32, g.stream));
        }
        OnecatMlaTopkCausalDesc sel{width > kTop ? g.scores : nullptr, g.in->pos,
                                     g.top, rows, ratio, width, cap, kTop};
        if (ratio == 1 && width > 16384) {
          CHECK_OK(onecat_attn_mla_index_topk_candidates(&sel, g.list, true, false, g.stream));
          CHECK_OK(onecat_attn_mla_index_topk_candidates(&sel, g.list, false, false, g.stream));
        } else {
          CHECK_OK(onecat_attn_mla_index_topk_causal(&sel, g.stream));
        }
      };
      enqueue();
      CHECK_OK(onecat_stream_sync(g.stream));
      CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
      enqueue();
      CHECK_OK(onecat_graph_end_capture(g.graph, width, g.stream));
    }
  });
  // A graph replay can have far fewer visible keys than the capture bound.
  for (int live : {std::min(333, horizon), std::min(513, horizon), horizon - 1, horizon}) {
    for (int t = 0; t < rows; ++t) host.pos[t] = live - rows + t;
    std::vector<int32_t> reference;
    std::vector<float> reduced;
    for (int width : {full, small}) {
      together([&](int r) {
        auto& g = gpu[r];
        CHECK_OK(onecat_memcpy_h2d_async(g.in->pos, host.pos, sizeof(host.pos), g.stream));
        CHECK_OK(onecat_memset_async(g.top, 0x66, rows * kTop * sizeof(int32_t), g.stream));
        CHECK_OK(onecat_memset_async(g.scores, 0xff, rows * full * sizeof(float), g.stream));
        CHECK_OK(onecat_graph_launch(g.graph, width, g.stream));
        CHECK_OK(onecat_stream_sync(g.stream));
      });
      for (int r = 0; r < kTP; ++r) {
        auto& g = gpu[r];
        std::vector<int32_t> top(rows * kTop);
        std::vector<float> scores(rows * width);
        CHECK_OK(onecat_memcpy_d2h_async(top.data(), g.top, top.size() * sizeof(int32_t), g.stream));
        CHECK_OK(onecat_memcpy_d2h_async(scores.data(), g.scores, scores.size() * sizeof(float), g.stream));
        CHECK_OK(onecat_stream_sync(g.stream));
        if (reference.empty()) { reference = top; reduced = scores; }
        if (reference != top) {
          fail("B1 top-k rank=%d rows=%d ratio=%d width=%d live=%d", r, rows, ratio, width, live);
        }
        for (int i = 0; i < rows; ++i) {
          const int visible = (host.pos[i] + 1) / ratio;
          std::vector<unsigned char> seen(visible);
          for (int j = 0; j < kTop; ++j) {
            const int id = top[i * kTop + j];
            if (visible <= kTop ? id != (j < visible ? j : -1)
                                : id < 0 || id >= visible || seen[id]++) {
              fail("B1 invalid ID rank=%d row=%d visible=%d ordinal=%d id=%d", r, i, visible, j, id);
            }
          }
          const auto* got = scores.data() + i * width;
          if (width <= kTop) {
            if (!std::all_of(got, got + width, [](float x) { return std::isnan(x); })) {
              fail("unexpected index scoring on all-visible path");
            }
          } else if (std::memcmp(got, reduced.data() + i * full, width * sizeof(float)) ||
                     !std::all_of(got, got + width, [](float x) { return std::isfinite(x); })) {
            fail("B1 score bits rank=%d rows=%d ratio=%d width=%d live=%d", r, rows, ratio, width, live);
          }
        }
      }
    }
  }
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    onecat_graph_cache_destroy(g.graph);
    for (void* p : {static_cast<void*>(g.in), static_cast<void*>(g.scores),
                    static_cast<void*>(g.top), static_cast<void*>(g.list)}) {
      onecat_vram_free(sessions[r], p);
    }
  }
}

void run() {
  for (int ratio : {1, 2}) {
    History keys(0, ratio, kIdxDim);
    std::minstd_rand rng(940 + ratio);
    std::vector<half> stripe(size_t(kLimit / ratio / kTP) * kIdxDim);
    for (int r = 0; r < kTP; ++r) {
      for (auto& v : stripe) v = __float2half(float(int(rng() % 2049) - 1024) / 913.f);
      auto stream = onecat_session_compute_stream(sessions[r]);
      CHECK_OK(onecat_memcpy_h2d_async(keys.local[r], stripe.data(), stripe.size() * sizeof(half), stream));
      CHECK_OK(onecat_stream_sync(stream));
    }
    for (int h : {512, 1024}) for (int m : {1, 5, 6}) compare(keys, m, ratio, h);
    for (int h : {32768, 65536, 67584, 98304, 131072, 163840, 196608, 229376}) {
      compare(keys, 1, ratio, h);
    }
    // Compare both new verify widths with full-stride FP32 scores and
    // ordered IDs, including the last partial block before each boundary.
    for (int h : {131072, 163840, 196608, 229376}) {
      for (int m : {5, 6}) compare(keys, m, ratio, h);
    }
  }
  std::puts("[PASS] B1 TP4 decode and K5/K6 graph scores and ordered index IDs");
}
}  // namespace b1_check

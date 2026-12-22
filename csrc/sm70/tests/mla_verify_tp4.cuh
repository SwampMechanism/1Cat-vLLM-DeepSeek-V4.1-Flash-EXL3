// SPDX-License-Identifier: Apache-2.0
// Included by test_mla_tp4.cu. K1 uses the original full-horizon control;
// K5/K6 retain their original matched-width differential.
#pragma once

namespace mla_verify {
constexpr int kIds = 2048, kLanes = 8, kCols = kIds * kLanes, kTop = 512;
constexpr int kEdge = 98304, kLimit = 262144, kMaxPages = kLimit / kPage, kRandomGen = 4;
enum Pass { Dense = 1, Compact = 2 };  // Graph bucket keys.

template <class F>
void all_ranks(F work) {
  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      work(r);
    });
  }
  for (auto& worker : workers) worker.join();
}

// Guard the allocation, not the compact prefix: the remaining dense capacity
// belongs to the operator. Keep both output pointers 256-byte aligned.
template <class T>
struct Guarded {
  static constexpr int pad = 64;
  std::vector<T> h;
  T* d;
  int fill;
  void init(int r, size_t count) {
    h.resize(count + 2 * pad);
    d = static_cast<T*>(alloc(r, h.size() * sizeof(T))) + pad;
  }
  void poison(OnecatStream stream, int byte) {
    fill = byte;
    CHECK_OK(onecat_memset_async(d - pad, byte, h.size() * sizeof(T), stream));
  }
  const T* read(int r, OnecatStream stream, bool untouched = false) {
    const size_t bytes = h.size() * sizeof(T), edge = pad * sizeof(T);
    CHECK_OK(onecat_memcpy_d2h_async(h.data(), d - pad, bytes, stream));
    CHECK_OK(onecat_stream_sync(stream));
    const auto* p = reinterpret_cast<const unsigned char*>(h.data());
    auto intact = [&](unsigned char b) { return b == fill; };
    if (!std::all_of(p, p + (untouched ? bytes : edge), intact) ||
        !std::all_of(p + bytes - edge, p + bytes, intact)) {
      fail("verify rank=%d %s modified (%zu bytes)", r,
           untouched ? "declined output" : "guard", bytes);
    }
    return h.data() + pad;
  }
  void release(int r) { onecat_vram_free(sessions[r], d - pad); }
};

struct alignas(16) Queries {
  half q[6][kIdxHeads][kIdxDim];
  float w[6][kIdxHeads];
  int32_t seq[6], pos[6], table[2 * (kMaxPages + 1)];
};
struct Rank {
  OnecatStream stream;
  OnecatGraphCache graph;
  Queries* in;
  int32_t* ids;
  Guarded<float> scores;
  Guarded<int32_t> top;
  OnecatMlaIndexPartialDesc score;
  OnecatMlaTopkCausalDesc select;

  void enqueue(int r, Pass pass) {
    if (pass == Dense) {
      auto d = score;
      auto s = select;
      if (d.num_rows == 1) s.max_comp_len = d.max_comp_len = kLimit;
      CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &d, stream));
      CHECK_OK(onecat_comm_all_reduce(comms[r], scores.d, scores.d,
                                      size_t(d.num_rows) * d.max_comp_len,
                                      ONECAT_DTYPE_FP32, stream));
      CHECK_OK(onecat_attn_mla_index_topk_candidates(&s, ids, false, false, stream));
    } else {
      CHECK_OK(onecat_attn_mla_index_verify_candidates_fp32(
          comms[r], &score, &select, ids, stream));
    }
  }

#if ONECAT_ORDINAL_VERIFY
  void reject_ordinal_storage(int r) {
    scores.poison(stream, 0x55);
    top.poison(stream, 0x66);
    auto reject = [&](const OnecatMlaIndexPartialDesc& a, const OnecatMlaTopkCausalDesc& b,
                      const int32_t* list) {
      const auto st = onecat_attn_mla_index_verify_candidates_fp32(comms[r], &a, &b, list, stream);
      if (st != ONECAT_ERR_INVALID_ARG) fail("verify rank=%d bad storage returned %d", r, int(st));
    };
    // These aliases miss the entire public prefix but collide with the pack.
    auto* tail = reinterpret_cast<int32_t*>(scores.d + score.num_rows * kCols);
    reject(score, select, tail);
    auto b = select;
    b.out_topk_i32 = tail;
    reject(score, b, ids);
#if ONECAT_ORBIT_SELECT
    // The full reservation, not just the old packet/stripe extent, must
    // remain disjoint. The selector must not write into its input list.
    auto* end = reinterpret_cast<int32_t*>(scores.d + size_t(score.num_rows) * score.max_comp_len);
    reject(score, select, tail + 2 * score.num_rows * kCols);  // Inside the new directory.
    reject(score, select, end - score.num_rows * kIds);
    b.out_topk_i32 = end - score.num_rows * kTop;
    reject(score, b, ids);
    b.out_topk_i32 = ids + kIds / 2;
    reject(score, b, ids);
#endif
    auto a = score;
    a.q_idx_fp16 = static_cast<const half*>(score.q_idx_fp16) + 1;
    reject(a, select, ids);
    a = score;
    b = select;
    b.scores = a.out_scores = scores.d + 1;
    reject(a, b, ids);
    scores.read(r, stream, true);
    top.read(r, stream, true);
  }
#endif

  void decline(int r, int rows, int width) {
    auto a = score;
    auto b = select;
    a.num_rows = b.num_rows = rows;
    a.max_comp_len = b.max_comp_len = b.max_pages_cap = width;
    a.max_blocks_per_seq = width / kPage;
    scores.poison(stream, 0x55);
    top.poison(stream, 0x66);
    const auto status = onecat_attn_mla_index_verify_candidates_fp32(
        comms[r], &a, &b, ids, stream);
    if (status != ONECAT_ERR_UNSUPPORTED) {
      fail("verify rank=%d rows=%d width=%d preflight returned %d", r, rows, width, int(status));
    }
    scores.read(r, stream, true);
    top.read(r, stream, true);
  }
};

#if ONECAT_ORBIT_SELECT
#include "mla_orbit_tp4.cuh"
#endif

float sample(std::minstd_rand& rng) {
  return float(int(rng() % 2049) - 1024) / 933.f;
}

// Make a real source list with a known answer: strict block winners in
// disjoint intervals, then low-ID ties, then the pinned newest block. On
// the negative-tie probe row the first 512 ordinals all precede block 0.
void make_source(int length, int strict, std::minstd_rand& rng, float* src, int32_t* ids) {
  if (length <= kCols) return;
  const int last = (length - 1) / kLanes, ties = kIds - 1 - strict;
  for (int j = 0; j < strict; ++j) {
    const int lo = ties + j * (last - ties) / strict;
    const int hi = ties + (j + 1) * (last - ties) / strict;
    ids[j] = lo + int(rng() % (hi - lo));
    src[ids[j] * kLanes] = 1.f;
  }
  for (int j = 0; j < ties; ++j) ids[strict + j] = j;
  ids[kIds - 1] = last;
}

// Gather the dense rank-0 result by candidate ordinal on the host. Other
// dense ranks and *every* compact rank must agree with this one reference.
struct Reference {
  std::vector<int32_t> ids, order;
  std::vector<float> packed;
  explicit Reference(int rows) : ids(rows * kIds), order(rows * kTop), packed(rows * kCols) {}

  void compare(int r, Rank& g, const Queries& x, int gen, Pass pass) {
    const auto* scores = g.scores.read(r, g.stream);
    const auto* top = g.top.read(r, g.stream);
    const bool baseline = pass == Dense && r == 0, probes = gen != kRandomGen;
    const int width = g.score.max_comp_len, pages = g.score.max_blocks_per_seq;
    const bool decode = g.score.num_rows == 1;
    if (decode && pass == Compact && !std::isnan(scores[kCols])) fail("compact overrun");
    std::vector<int> candidate(width, -1);
    for (int t = 0; t < g.score.num_rows; ++t) {
      const int length = x.pos[t] + 1;
      auto key = [&](int j) {
        if (length <= kCols) return j;
        return ids[t * kIds + j / kLanes] * kLanes + j % kLanes;
      };
      for (int j = 0; j < kCols; ++j) {
        const int col = key(j), q = t * kCols + j;
        if (col < length) candidate[col] = t;
        // Check even the invalid lanes of the last pinned block for +0 bits.
        const float got = pass == Compact ? scores[q] :
                          (col < length ? scores[t * width + col] : 0.f);
        if (baseline) {
          packed[q] = got;
          // Exact independent probes: negative ties and physical page/lane
          // tags. K1 cancellation is -1 with opposite pairing, -2 with LL.
          if (probes && t < 2 && col < length) {
            const int page = x.table[x.seq[t] * pages + col / kPage];
            const float tag = 10.f * (page * kPage + col % kPage + 1) / 512.f;
            const float want = decode ? -2.f : (t ? tag : -10.f);
            if (got != want) {
              fail("verify gen=%d row=%d key=%d probe got %a want %a",
                   gen, t, col, got, want);
            }
          }
        }
        if (!std::isfinite(got) || std::memcmp(&got, &packed[q], sizeof(float))) {
          fail("verify rank=%d gen=%d pass=%d row=%d L=%d ordinal=%d key=%d got %a want %a",
               r, gen, int(pass), t, length, j, col, got, packed[q]);
        }
      }
#if ONECAT_ORBIT_SELECT
      if (baseline && !decode) {
        orbit::check_order(t, length, ids.data() + t * kIds, packed.data() + t * kCols, top + t * kTop);
      }
#endif
      for (int j = 0; j < kTop; ++j) {
        const int p = t * kTop + j, id = top[p];
        if (baseline) order[p] = probes && t == 0 ? key(j) : id;
        if (id != order[p] ||
            (j < length ? id < 0 || id >= length || candidate[id] != t : id != -1)) {
          fail("verify rank=%d gen=%d pass=%d row=%d L=%d top[%d] got %d want %d",
               r, gen, int(pass), t, length, j, id, order[p]);
        }
        if (id >= 0) candidate[id] = -1;  // Reject duplicate winners too.
      }
      if (!gen && t == 1) {
        // This partial block occupies the highest physical page. All its
        // live lanes must win, while none of the zero padding may appear.
        for (int col = (length - 1) / kLanes * kLanes; col < length; ++col) {
          if (candidate[col] == t) fail("verify rank=%d omitted pinned key %d", r, col);
        }
      }
    }
  }
};

// Reuse the checked random replay in place. Only graph launches lie between events.
void time_edge(Rank* gpu, int rows, int live) {
  constexpr int pairs = 10, launches = 16;
  float dense[pairs][kTP]{}, compact[pairs][kTP]{};
  all_ranks([&](int r) {
    auto& g = gpu[r];
    OnecatEvent start{}, stop{};
    CHECK_OK(onecat_event_create(sessions[r], true, &start));
    CHECK_OK(onecat_event_create(sessions[r], true, &stop));
    auto batch = [&](Pass pass) {
      for (int n = 0; n < launches; ++n) {
        CHECK_OK(onecat_graph_launch(g.graph, pass, g.stream));
      }
    };
    batch(Dense);
    batch(Compact);
    CHECK_OK(onecat_stream_sync(g.stream));  // Drain warmup before the first TP4 barrier.
    for (int i = 0; i < pairs; ++i) {
      for (int j = 0; j < 2; ++j) {
        const Pass pass = (i + j) % 2 ? Compact : Dense;  // AB, BA, ... on every rank.
        CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
        CHECK_OK(onecat_event_record(start, g.stream));
        batch(pass);
        CHECK_OK(onecat_event_record(stop, g.stream));
        CHECK_OK(onecat_event_sync(stop));
        float& us = pass == Dense ? dense[i][r] : compact[i][r];
        CHECK_OK(onecat_event_elapsed_us(start, stop, &us));
        if (!std::isfinite(us) || us <= 0.f) fail("verify invalid time rank=%d pass=%d", r, int(pass));
      }
    }
    onecat_event_destroy(stop);
    onecat_event_destroy(start);
  });
  auto median = [](const float times[][kTP]) {
    float slowest[pairs];
    for (int i = 0; i < pairs; ++i) {
      slowest[i] = *std::max_element(times[i], times[i] + kTP);
    }
    std::sort(slowest, slowest + pairs);
    return (slowest[(pairs - 1) / 2] + slowest[pairs / 2]) / (2 * launches);
  };
  std::printf("VERIFY_EDGE K=%d H=%d live=%d pairs=%d launches=%d stat=median_max_rank_per_launch "
              "dense_us=%.3f compact_us=%.3f\n",
              rows, kEdge, live, pairs, launches, median(dense), median(compact));
}

void run_case(const History& keys, int rows, int width, int cap) {
  const int pages = cap / kPage, live = width >= 193509 ? 193509 : width - 3;
  const size_t count = size_t(rows) * width;
  Reference ref(rows);
  std::fprintf(stderr, "MLA verify TP4 rows=%d width=%d cap=%d live=%d\n", rows, width, cap, live);
  Rank gpu[kTP]{};
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    g.stream = onecat_session_compute_stream(sessions[r]);
    CHECK_OK(onecat_graph_cache_create(sessions[r], &g.graph));
    g.in = static_cast<Queries*>(alloc(r, sizeof(Queries)));
#if ONECAT_ORBIT_SELECT
    if (orbit::skew_list(r, rows, width)) {
      g.ids = orbit::guarded_list(r, ref.ids.size(), g.stream);
    } else
#endif
    {
      g.ids = static_cast<int32_t*>(alloc(r, ref.ids.size() * sizeof(int32_t)));
    }
    g.scores.init(r, rows == 1 ? size_t(kLimit) : count);
    g.top.init(r, rows * kTop);
    g.score = {g.in->q, keys.local[r], g.in->w[0], g.in->table, g.in->seq, g.in->pos,
               g.scores.d, rows, kIdxHeads, kPage, pages, 1, width, keys.at(r)};
    g.select = {g.scores.d, g.in->pos, g.top.d, rows, 1, width, cap, kTop};
  }

  Queries x{};
  std::minstd_rand rng(457 + rows);
  std::vector<float> source(count);
  // Eager mixed-row stress, then B1 replays at fixed addresses. Change the
  // page permutation, queries, visible lengths and row lists on every replay.
  const int mixed[] = {16385, live, 0, rows == 5 ? 511 : 512, 16384, 513};
  const int ends[] = {0, 16384, 16387, width, live};
  for (int gen = 0; gen <= kRandomGen; ++gen) {
    const bool probes = gen != kRandomGen;  // Last replay randomizes all heads/rows.
    for (int p = 0; p < pages; ++p) {
      x.table[p] = (37 * p + 199 * gen + 1) % kMaxPages;
      // Map row 1's newest page to the largest tag in the mixed case.
      const int delta = kMaxPages + p - (live - 1) / kPage;
      x.table[pages + p] = (37 * delta + kMaxPages - 1) % kMaxPages;
    }
    std::fill(source.begin(), source.end(), 0.f);
    std::fill(ref.ids.begin(), ref.ids.end(), -1);
    for (int t = 0; t < rows; ++t) {
      x.seq[t] = gen == 0 ? t % 2 : 0;
      x.pos[t] = gen == 0 ? mixed[t] - 1 : ends[gen] - rows + t;
      make_source(x.pos[t] + 1, probes && t == 0 ? 64 : kIds - 2 - t, rng,
                  source.data() + t * width, ref.ids.data() + t * kIds);
    }
    // Only the first two lists exist in the mixed case. Keep the rest truly
    // uninitialized through the first (all-short) replay, including for
    // initcheck: neither the test nor a kernel should read those ID rows.
    const int id_count = (gen < 2 ? std::min(2, rows) : rows) * kIds;
    auto check_lists = [&](int r) {
      auto& g = gpu[r];
      std::vector<int32_t> got(id_count);
      CHECK_OK(onecat_memcpy_d2h_async(got.data(), g.ids, id_count * sizeof(int32_t), g.stream));
      CHECK_OK(onecat_stream_sync(g.stream));
      if (!std::equal(got.begin(), got.end(), ref.ids.begin())) {
        fail("verify rank=%d gen=%d source IDs disagree or were modified", r, gen);
      }
    };
    for (int r = 0; r < kTP; ++r) {
      auto& g = gpu[r];
      for (int t = 0; t < rows; ++t) {
        const bool probe = probes && t < 2;
        for (auto& w : x.w[t]) w = probe ? 0.f : sample(rng);
        for (auto& head : x.q[t]) {
          for (auto& v : head) v = __float2half(probe ? 0.f : sample(rng));
        }
      }
      if (probes) {
        constexpr float cancellation[] = {0x1p24f, 1.f, -0x1p24f, -2.f};
        x.w[0][0] = rows == 1 ? cancellation[r] : -float(r + 1);
        x.q[0][0][0] = __float2half(1.f);
        x.w[1][0] = float(r + 1);
        x.q[1][0][0] = __float2half(1.f / 512);
        x.q[1][0][1] = __float2half(1.f);
        x.q[1][0][2] = __float2half(512.f);
      }
      if (gen == 3) {
        // All ranks produce -0 on a live row. The bitwise dense oracle
        // covers both LL (5 x 98304) and the +0-seeded RS+AG cases.
        for (auto& w : x.w[2]) w = -1.f;
        for (auto& head : x.q[2]) std::fill_n(head, kIdxDim, __float2half(0.f));
      }
      CHECK_OK(onecat_memcpy_h2d_async(g.in, &x, sizeof(x), g.stream));
      // Poison formerly live lists; short rows must leave the poison intact.
      if (gen) CHECK_OK(onecat_memset_async(g.ids, 0xff, id_count * sizeof(int32_t), g.stream));
      CHECK_OK(onecat_memcpy_h2d_async(g.scores.d, source.data(),
                                       count * sizeof(float), g.stream));
      CHECK_OK(onecat_attn_mla_index_topk_candidates(&g.select, g.ids, true, false, g.stream));
      check_lists(r);  // Also completes H2D before reusing x on the next rank.
    }
    if (width == 131072 && gen == 2) {
      all_ranks([&](int r) {
        gpu[r].decline(r, 4, width);
        if (rows == 1) {
          gpu[r].decline(r, 1, 32768 - kPage);
          gpu[r].decline(r, 1, 67584 + kPage);
        } else {
          gpu[r].decline(r, rows, 65536);
          gpu[r].decline(r, rows, 67584);
#if ONECAT_ORDINAL_VERIFY
          gpu[r].reject_ordinal_storage(r);
#endif
        }
        gpu[r].decline(r, rows, kEdge - kPage);
        gpu[r].decline(r, rows, kEdge + kPage);
        gpu[r].decline(r, rows, width - kPage);
        gpu[r].decline(r, rows, width + kPage);  // Aligned, but not a graph horizon.
      });
    }

    auto compare_passes = [&] {
      for (Pass pass : {Dense, Compact}) {
        all_ranks([&](int r) {
          auto& g = gpu[r];
          g.scores.poison(g.stream, 0xff);  // NaN, including compact padding.
          g.top.poison(g.stream, 0x55);
          if (!gen) g.enqueue(r, pass);
          else CHECK_OK(onecat_graph_launch(g.graph, pass, g.stream));
          CHECK_OK(onecat_stream_sync(g.stream));
        });
        for (int r = 0; r < kTP; ++r) {
          check_lists(r);
          ref.compare(r, gpu[r], x, gen, pass);
        }
      }
    };
    compare_passes();
#if ONECAT_ORDINAL_VERIFY
    // Extra untimed replay only. Keep the original per-rank Q/W and lists,
    // change sequence routing and invalidate both pinned physical pages.
    if (rows > 1 && width == 131072 && gen == kRandomGen) {
      x.seq[1] = x.seq[3] = 1;
      x.seq[2] = x.pos[2] = -1;
      x.table[x.pos[0] / kPage] = -1;
      x.table[pages + x.pos[1] / kPage] = kBlocks;
      for (auto& g : gpu) {
        CHECK_OK(onecat_memcpy_h2d_async(g.in->seq, x.seq, sizeof(x.seq), g.stream));
        CHECK_OK(onecat_memcpy_h2d_async(g.in->pos, x.pos, sizeof(x.pos), g.stream));
        CHECK_OK(onecat_memcpy_h2d_async(g.in->table, x.table, sizeof(x.table), g.stream));
      }
      compare_passes();
      for (int t : {0, 1}) {
        const float first = ref.packed[(t + 1) * kCols - kLanes];
        if (first != 0.f || std::signbit(first)) fail("verify invalid page not +0 row=%d", t);
      }
    }
#endif
#if ONECAT_ORBIT_SELECT
    // Reuse the untimed 196608 capture only after all original checks.
    if (rows > 1 && width == 196608 && gen == kRandomGen) {
      orbit::replay(gpu, rows, live, ref.ids, check_lists);
    }
#endif
    // All four eager launches have drained. Capture with one bound thread per
    // rank, no sync inside capture and no launch until *all* captures finish.
    if (!gen) {
      all_ranks([&](int r) {
        auto& g = gpu[r];
        for (Pass pass : {Dense, Compact}) {
          CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
          g.enqueue(r, pass);
#if ONECAT_ORBIT_SELECT && ONECAT_TARGET_FAST
          if (pass == Compact && rows > 1) orbit::check_capture(r, g);
#endif
          CHECK_OK(onecat_graph_end_capture(g.graph, pass, g.stream));
        }
      });
    }
  }
  if (width == kEdge) time_edge(gpu, rows, live);
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    onecat_graph_cache_destroy(g.graph);
#if ONECAT_ORBIT_SELECT
    if (orbit::skew_list(r, rows, width)) {
      orbit::check_guarded_list(r, g, ref.ids.size());
      --g.ids;  // Restore the allocation base for release.
    }
#endif
    onecat_vram_free(sessions[r], g.in);
    onecat_vram_free(sessions[r], g.ids);
    g.scores.release(r);
    g.top.release(r);
  }
}

void run() {
  History keys(0, 1, kIdxDim);
  std::minstd_rand rng(1151);
  std::vector<half> stripe(size_t(kLimit / kTP) * kIdxDim);
  for (int r = 0; r < kTP; ++r) {
    for (int i = 0; i < kLimit / kTP; ++i) {
      half* v = stripe.data() + i * kIdxDim;
      const int tag = i * kTP + r;
      v[0] = __float2half(1.f);
      v[1] = __float2half(float(tag % 512) / 512);
      v[2] = __float2half(float(tag / 512) / 512);
      for (int d = 3; d < kIdxDim; ++d) v[d] = __float2half(sample(rng));
    }
    auto stream = onecat_session_compute_stream(sessions[r]);
    CHECK_OK(onecat_memcpy_h2d_async(keys.local[r], stripe.data(),
                                     stripe.size() * sizeof(half), stream));
    CHECK_OK(onecat_stream_sync(stream));  // Publish all stripes before peer reads.
  }
  // As in the runner, the captured table stride includes the dummy page
  // even when replay uses a smaller graph and a shorter live prefix.
  for (int width : {32768, 65536, 67584, kEdge}) run_case(keys, 1, width, kLimit + kPage);
  for (int rows : {1, 5, 6}) {
    for (int width : {131072, 163840, 196608, 229376, 262144}) {
      run_case(keys, rows, width, kLimit + kPage);
    }
  }
  for (int rows : {5, 6}) run_case(keys, rows, kEdge, kLimit + kPage);
}
}  // namespace mla_verify

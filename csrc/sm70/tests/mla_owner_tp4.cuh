// SPDX-License-Identifier: Apache-2.0
// test_mla_tp4 --tp4-owner, with the ONECAT_TARGET_FAST library. Reuse the
// verify fixture, not its compact score layout or candidate-consumer path.
#pragma once

namespace mla_owner {
namespace v = mla_verify;
enum Path { Dense = 1, Owner = 2, Bounded = 5 };  // 3/4 reserved for stripe probes.
constexpr int kTable = v::kMaxPages + 1;  // Maximum stride including dummy.
constexpr int kProbePages = 2048;  // Disjoint from the random history, ending at 65535.

struct Rank {
  OnecatStream stream;
  OnecatGraphCache graph;
  v::Queries* in;
  OnecatMlaIndexPartialDesc score;
  v::Guarded<float> scores;
  v::Guarded<int32_t> top, blocks;
  v::Guarded<uint8_t> separate;
  uint8_t* scratch;
};

// Keep the ordered dense differential. Probe scores and winner sets also
// have a closed-form answer independent of either GPU path or scatter order.
struct Reference {
  std::vector<float> scores;
  std::vector<int32_t> top, blocks;

  void compare(int r, Rank& g, Path path, int live, const float* s,
               const int32_t* probe) {
    const int rows = g.score.num_rows, width = g.score.max_comp_len;
    const int page = g.score.page_size_comp, end = kBlocks * page;
    auto tag = [&](int col) {
      const int pb = probe[col / page];
      return unsigned(pb) < kBlocks ? pb * page + col % page + 1 : 0;
    };
    const auto* ids = g.top.read(r, g.stream);
    const auto* list = g.blocks.read(r, g.stream);
    if (path == Dense && !r) {
      scores.assign(s, s + rows * width);
      top.assign(ids, ids + rows * v::kTop);
      blocks.assign(list, list + rows * v::kIds);
    }
    for (int t = 0; t < rows; ++t) {
      const int n = (live - rows + t + 1) / g.score.ratio;
      const float scale = 15.f / (1 << (8 + t));  // Rank-ordered FP32 probe sum.
      for (int j = 0; j < width; ++j) {
        const int i = t * width + j;
        // Require +0 bits for both invalid physical pages and causal padding.
        const float want = j >= n ? 0.f : (probe ? scale * tag(j) : scores[i]);
        if (!std::isfinite(s[i]) || std::memcmp(s + i, &want, sizeof(float))) {
          fail("path=%d rank=%d live=%d score[%d,%d] got %a want %a",
               int(path), r, live, t, j, s[i], want);
        }
      }
      std::vector<uint8_t> seen(n);
      for (int j = 0; j < v::kTop; ++j) {
        const int i = t * v::kTop + j, id = ids[i];
        const int want = n <= v::kTop ? (j < n ? j : -1) : top[i];
        if (id != want || (j < n && (id < 0 || id >= n))) {
          fail("path=%d rank=%d live=%d top[%d,%d] got %d want %d",
               int(path), r, live, t, j, id, want);
        }
        if (j < n && (seen[id]++ || (probe && tag(id) <= end - v::kTop))) {
          fail("rank=%d row=%d duplicate or nonwinning key %d", r, t, id);
        }
      }
      const bool defined = g.score.ratio == 1 && n > v::kCols;
      const int newest = (n - 1) / v::kLanes;
      const int cutoff = end - (v::kIds - 1) * v::kLanes;
      if (defined) seen.assign(newest + 1, 0);
      for (int j = 0; j < v::kIds; ++j) {
        const int i = t * v::kIds + j, id = list[i];
        const int want = !defined ? 0x55555555
                                  : (j == v::kIds - 1 ? newest : blocks[i]);
        if (id != want || (defined && (id < 0 || id > newest))) {
          fail("path=%d rank=%d live=%d block[%d,%d] got %d want %d",
               int(path), r, live, t, j, id, want);
        }
        if (defined && (seen[id]++ ||
                        (probe && id != newest && tag(id * v::kLanes) <= cutoff))) {
          fail("rank=%d row=%d duplicate or nonwinning block %d", r, t, id);
        }
      }
    }
  }
};

#if defined(ONECAT_TARGET_FAST) && ONECAT_TARGET_FAST
// Reuse the last checked owner's gathered Q packets. Compare the raw planes
// before any TP reduction. No extra symbol, host flag or alternate production
// dispatch: these two single-kernel graphs live only in the test executable.
void time_stripes(Rank* gpu, int rows, int ratio, int horizon) {
  constexpr int pairs = 10, launches = 8;
  float times[2][pairs][kTP]{};
  v::all_ranks([&](int r) {
    auto& g = gpu[r];
    auto d = g.score;
    const auto* packet = g.scratch + rows * kVerifyPacketRowBytes;
    d.q_idx_fp16 = packet;
    d.q_weights_fp32 = reinterpret_cast<const float*>(packet + rows * kVerifyQRowBytes);
    const int count = rows * d.max_comp_len;
    const auto cu = onecat::detail::unwrap_stream(g.stream);
    const dim3 grid(kVerifyTiles / 4, 4);
    std::vector<float> ref;
    for (int path : {0, 1}) {
      CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
      if (path == 0) {
        v41_mla_index_score_verify_kernel<false><<<grid, kVerifyThreads, 0, cu>>>(d);
      } else {
        v41_mla_index_score_verify_kernel<true><<<grid, kVerifyThreads, 0, cu>>>(d);
      }
      if (cudaGetLastError() != cudaSuccess) fail("stripe capture rank=%d", r);
      CHECK_OK(onecat_graph_end_capture(g.graph, path + 3, g.stream));
      // Poison only the planes; for contiguous allocations scratch follows them.
      CHECK_OK(onecat_memset_async(d.out_scores, path ? 0xff : 0x55, count * sizeof(float), g.stream));
      CHECK_OK(onecat_graph_launch(g.graph, path + 3, g.stream));
      const float* scores = g.scores.read(r, g.stream);
      if (!path) ref.assign(scores, scores + count);
      else if (std::memcmp(scores, ref.data(), count * sizeof(float))) {
        fail("raw stripe mismatch K=%d ratio=%d H=%d rank=%d", rows, ratio, horizon, r);
      }
    }
    OnecatEvent start{}, stop{};
    CHECK_OK(onecat_event_create(sessions[r], true, &start));
    CHECK_OK(onecat_event_create(sessions[r], true, &stop));
    auto batch = [&](int path) {
      for (int n = 0; n < launches; ++n) CHECK_OK(onecat_graph_launch(g.graph, path + 3, g.stream));
    };
    batch(0);
    batch(1);
    CHECK_OK(onecat_stream_sync(g.stream));
    for (int i = 0; i < pairs; ++i) {
      for (int j = 0; j < 2; ++j) {
        const int path = (i + j) % 2;
        CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
        CHECK_OK(onecat_event_record(start, g.stream));
        batch(path);
        CHECK_OK(onecat_event_record(stop, g.stream));
        CHECK_OK(onecat_event_sync(stop));
        float& us = times[path][i][r];
        CHECK_OK(onecat_event_elapsed_us(start, stop, &us));
        if (!std::isfinite(us) || us <= 0.f) fail("invalid stripe time rank=%d", r);
      }
    }
    onecat_event_destroy(stop);
    onecat_event_destroy(start);
  });
  auto median = [&](int path) {
    float slow[pairs];
    for (int i = 0; i < pairs; ++i) {
      const auto* t = times[path][i];
      slow[i] = *std::max_element(t, t + kTP);
    }
    std::sort(slow, slow + pairs);
    return (slow[4] + slow[5]) / (2 * launches);
  };
  std::printf("OWNER_STRIPE K=%d ratio=%d H=%d pairs=%d launches=%d raw=exact "
              "generic_us=%.3f local_us=%.3f\n", rows, ratio, horizon, pairs, launches,
              median(0), median(1));
}
#endif

// Three complete, bit-checked B1 paths. Time scoring, exchange and selection
// together; include the unchanged block publication when ratio == 1. The
// six permutations rotate hot/cold position and eliminate a fixed A/B order.
void time_decode(Rank* gpu, int ratio, int horizon, int live) {
  constexpr int samples = 12, launches = 8;
  constexpr Path order[6][3] = {{Dense, Bounded, Owner}, {Owner, Bounded, Dense},
                                {Bounded, Owner, Dense}, {Dense, Owner, Bounded},
                                {Owner, Dense, Bounded}, {Bounded, Dense, Owner}};
  float times[6][samples][kTP]{};
  v::all_ranks([&](int r) {
    auto& g = gpu[r];
    OnecatEvent start{}, stop{};
    CHECK_OK(onecat_event_create(sessions[r], true, &start));
    CHECK_OK(onecat_event_create(sessions[r], true, &stop));
    for (int i = -1; i < samples; ++i) {
      for (auto path : order[(i + 6) % 6]) {
        CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
        CHECK_OK(onecat_event_record(start, g.stream));
        for (int j = 0; j < launches; ++j) CHECK_OK(onecat_graph_launch(g.graph, path, g.stream));
        CHECK_OK(onecat_event_record(stop, g.stream));
        CHECK_OK(onecat_event_sync(stop));
        float us{};
        CHECK_OK(onecat_event_elapsed_us(start, stop, &us));
        if (!std::isfinite(us) || us <= 0.f) fail("invalid B1 time rank=%d", r);
        if (i >= 0) times[path][i][r] = us / launches;
      }
    }
    onecat_event_destroy(stop);
    onecat_event_destroy(start);
  });
  for (int i = 0; i < samples; ++i) {
    auto slow = [&](Path p) {
      const auto* ranks = times[p][i];
      return *std::max_element(ranks, ranks + kTP);
    };
    std::printf("B1_INDEX ratio=%d H=%d live=%d sample=%d launches=%d "
                "full_us=%.3f bounded_us=%.3f owner_us=%.3f\n", ratio, horizon, live,
                i, launches, slow(Dense), slow(Bounded), slow(Owner));
  }
}

// Actual M5/M6 verify, including both collectives, layout transforms and the
// same selector on both paths. One sample is a quartet on one TP4 mesh. Do
// not average the ranks: the next layer must wait for the slowest one.
void time_medium(Rank* gpu, int rows, int ratio, int horizon, int live) {
  constexpr int samples = 16, launches = 12;
  float times[samples][4][kTP]{};
  v::all_ranks([&](int r) {
    auto& g = gpu[r];
    OnecatEvent a{}, b{};
    CHECK_OK(onecat_event_create(sessions[r], true, &a));
    CHECK_OK(onecat_event_create(sessions[r], true, &b));
    for (int i = -2; i < samples; ++i) {
      for (int j = 0; j < 4; ++j) {
        const bool first = j == 0 || j == 3;
        const Path path = (first == ((i % 2) == 0)) ? Dense : Owner;
        CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
        CHECK_OK(onecat_event_record(a, g.stream));
        for (int z = 0; z < launches; ++z) CHECK_OK(onecat_graph_launch(g.graph, path, g.stream));
        CHECK_OK(onecat_event_record(b, g.stream));
        CHECK_OK(onecat_event_sync(b));
        float us{};
        CHECK_OK(onecat_event_elapsed_us(a, b, &us));
        if (!std::isfinite(us) || us <= 0.f) fail("invalid medium time rank=%d", r);
        if (i >= 0) times[i][j][r] = us / launches;
      }
    }
    onecat_event_destroy(b);
    onecat_event_destroy(a);
  });
  for (int i = 0; i < samples; ++i) {
    std::printf("MEDIUM,%d,%d,%d,%d,%d,%d", rows, ratio, horizon, live, i, i % 2);
    for (auto& ranks : times[i]) std::printf(",%.6f", *std::max_element(ranks, ranks + kTP));
    std::putchar('\n');
  }
  std::fflush(stdout);
}

void run_case(const History& keys, int rows, int ratio, int horizon, bool medium = false) {
  const int width = horizon / ratio, page = kPage / ratio;
  const size_t count = size_t(rows) * width, bytes = 65536 + 5 * count;
  // K1 always compares against the original full-horizon bucket, never
  // against an LL reduction at the candidate's smaller score width.
  const int reference = rows == 1 ? v::kLimit / ratio : width;
  constexpr size_t radix_bytes = 512u << 10;
  const bool contiguous = medium || horizon == 131072;  // Production [FP32 scores][scratch].
  const bool parallel = medium && horizon >= 65536;
  std::fprintf(stderr, "MLA owner TP4 K=%d ratio=%d width=%d\n", rows, ratio,
               width);
  Rank gpu[kTP]{};
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    g.stream = onecat_session_compute_stream(sessions[r]);
    CHECK_OK(onecat_graph_cache_create(sessions[r], &g.graph));
    g.in = static_cast<v::Queries*>(alloc(r, sizeof(v::Queries)));
    const size_t tail = std::max(contiguous ? bytes : size_t(0),
                                 (rows == 1 || parallel) ? radix_bytes : size_t(0));
    g.scores.init(r, std::max(size_t(rows) * reference, count + tail / sizeof(float)));
    g.top.init(r, rows * v::kTop);
    g.blocks.init(r, rows * v::kIds);
    if (!contiguous) g.separate.init(r, bytes);
    g.scratch = contiguous ? reinterpret_cast<uint8_t*>(g.scores.d + count) : g.separate.d;
    g.score = {g.in->q, keys.local[r], g.in->w[0], g.in->table, g.in->seq,
               g.in->pos, g.scores.d, rows, kIdxHeads, page, kTable, ratio,
               width, keys.at(r)};
  }
  auto admission = [&](int r, bool check_only) {
    auto& g = gpu[r];
    g.scores.poison(g.stream, 0xff);
    if (!contiguous) g.separate.poison(g.stream, 0x55);
    if (check_only) {
      CHECK_OK(onecat_attn_mla_index_owner_check(comms[r], &g.score, g.scratch, bytes, g.stream));
    }
    auto decline = [&](const char* what, void* out, void* tmp, size_t size) {
      auto d = g.score;
      d.out_scores = out;
      auto call = check_only ? onecat_attn_mla_index_owner_check
                             : onecat_attn_mla_index_score_owner_fp32;
      if (call(comms[r], &d, tmp, size, g.stream) == ONECAT_OK) {
        fail("rank=%d %s accepted %s", r, check_only ? "check" : "launch", what);
      }
    };
    decline("short scratch", g.scores.d, g.scratch, bytes - 1);
    if (contiguous) {  // Even the shifted spans fit within the guarded allocation.
      decline("alias", g.scores.d, g.scores.d, bytes);
      decline("overlap", g.scores.d, g.scratch - 16, bytes);
      decline("unaligned scratch", g.scores.d, g.scratch + 1, bytes);
      decline("unaligned scores", g.scores.d - 1, g.scratch, bytes);
    }
    g.scores.read(r, g.stream, true);
    if (!contiguous) g.separate.read(r, g.stream, true);
  };
  auto enqueue = [&](int r, Path path) {
    auto& g = gpu[r];
    if (path != Owner) {
      auto dense = g.score;
      if (path == Dense) dense.max_comp_len = reference;
      CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &dense, g.stream));
      CHECK_OK(onecat_comm_all_reduce(comms[r], g.scores.d, g.scores.d,
                                      size_t(rows) * dense.max_comp_len,
                                      ONECAT_DTYPE_FP32, g.stream));
    } else {
      // UNSUPPORTED is a failure here. No retry and no second reduction.
      CHECK_OK(onecat_attn_mla_index_score_owner_fp32(
          comms[r], &g.score, g.scratch, bytes, g.stream));
    }
    OnecatMlaTopkCausalDesc sel{g.scores.d, g.in->pos, g.top.d, rows, ratio,
                                path == Dense ? reference : width, kTable * page, v::kTop};
    if (parallel || (rows == 1 && path != Dense)) {  // Reuse the retired exchange tail.
      CHECK_OK(onecat_attn_mla_index_topk_parallel_fp32(
          &sel, ratio == 1 ? g.blocks.d : nullptr, g.scores.d + count, radix_bytes, g.stream));
    } else if (ratio == 1) {  // L20 publishes blocks AND selects dense top-512.
      CHECK_OK(onecat_attn_mla_index_topk_candidates(
          &sel, g.blocks.d, true, false, g.stream));
    } else {
      CHECK_OK(onecat_attn_mla_index_topk_causal(&sel, g.stream));
    }
  };

  Reference ref;
  int gen = 0;
  auto exercise = [&](int live, int shift = 0, bool zero = false) {
    if (live < rows || live > horizon) fail("live=%d outside horizon %d", live, horizon);
    int32_t table[kTable];
    std::fill_n(table, kTable, -1);
    for (int p = 0; p * kPage < live; ++p) {
      table[p] = shift ? kBlocks - kProbePages + (37 * p + shift) % kProbePages
                       : (37 * p + 199 * gen + 1) % v::kMaxPages;
    }
    if (shift || zero) {  // Two visible holes; row_ptr rejects both physical IDs.
      table[0] = -1;
      table[1] = kBlocks;
    }
    v::all_ranks([&](int r) {
      auto& g = gpu[r];
      v::Queries x{};  // B1: every token maps to sequence zero.
      std::minstd_rand rng(457 + gen * kTP + r);
      std::copy_n(table, kTable, x.table);
      for (int t = 0; t < rows; ++t) {
        x.pos[t] = live - rows + t;
        if (shift) {
          for (auto& head : x.q[t]) std::fill_n(head, kIdxDim, __float2half(0.f));
          const int h = 2 * r + ((gen + t) & 1);  // Distinct Q and weight packets.
          x.q[t][h][0] = __float2half(1024.f);
          x.q[t][h][1] = __float2half(1.f);
          // The second probe distinguishes release LL/RS+AG order from
          // (0+2)+(1+3): rank 1 rounds away before cancellation, so both
          // probes yield 15*tag, whereas opposite-rank pairing gives 16*tag.
          constexpr float sensitive[] = {0x1p25f, 1.f, -0x1p25f, 15.f};
          const float weight = shift == 811 ? sensitive[r] : float(1 << r);
          x.w[t][h] = weight / (1 << (8 + t));
        } else if (zero) {
          // Every valid weighted head gives -0; holes and padding give +0.
          // Compare the sign bit to the real dense LL or RS+AG and tie order.
          std::fill_n(x.w[t], kIdxHeads, -1.f);
        } else {
          for (auto& w : x.w[t]) w = v::sample(rng);
          for (auto& h : x.q[t]) {
            for (auto& q : h) q = __float2half(v::sample(rng));
          }
        }
      }
      CHECK_OK(onecat_memcpy_h2d_async(g.in, &x, sizeof(x), g.stream));
      CHECK_OK(onecat_stream_sync(g.stream));
      if (!gen) admission(r, false);  // All peers decline the same launches.
    });
    if (!gen && contiguous) {  // Check alone on rank zero, with all peers idle.
      CHECK_OK(onecat_session_bind_thread(sessions[0]));
      admission(0, true);
    }
    for (Path path : {Dense, Bounded, Owner}) {
      if (path == Bounded && rows != 1) continue;
      v::all_ranks([&](int r) {
        auto& g = gpu[r];
        g.scores.poison(g.stream, 0xff);
        g.top.poison(g.stream, 0x55);
        g.blocks.poison(g.stream, 0x55);
        if (path == Owner && !contiguous) g.separate.poison(g.stream, 0xff);
        if (!gen) enqueue(r, path);
        else CHECK_OK(onecat_graph_launch(g.graph, path, g.stream));
        CHECK_OK(onecat_stream_sync(g.stream));
      });
      for (int r = 0; r < kTP; ++r) {
        auto& g = gpu[r];
        const auto* s = g.scores.read(r, g.stream);
        if (path == Owner) {
          const auto* p = contiguous ? reinterpret_cast<const uint8_t*>(s + count)
                                     : g.separate.read(r, g.stream);
          if (live == horizon && std::all_of(p, p + bytes,
                                             [](uint8_t b) { return b == 0xff; })) {
            fail("rank=%d unused owner scratch (dense fallback?)", r);
          }
        }
        ref.compare(r, g, path, live, s, shift ? table : nullptr);
      }
    }
    // Both eager paths have drained on all ranks before any capture.
    if (!gen) {
      v::all_ranks([&](int r) {
        auto& g = gpu[r];
        for (Path path : {Dense, Bounded, Owner}) {
          if (path == Bounded && rows != 1) continue;
          CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
          enqueue(r, path);
          CHECK_OK(onecat_graph_end_capture(g.graph, path, g.stream));
        }
      });
    }
    ++gen;
  };
  for (int live : {horizon - 3, rows, v::kTop * ratio + 2,
                   std::min(horizon, v::kCols * ratio + 3), horizon}) exercise(live);
  if (medium) {
    exercise(horizon - 7, 0, true);
    if (horizon >= kProbePages * kPage) {
      exercise(kProbePages * kPage - 3, 73);
      exercise(kProbePages * kPage, 811);
    }
    const int low = horizon == 8192 ? 1025 : horizon == 32768 ? 8193 :
                    horizon == 65536 ? 32769 : horizon == 67584 ? 65537 :
                    horizon == 98304 ? 67585 : 98305;
    for (int live : {low, (low + horizon) / 2 + 3, horizon}) {
      exercise(live);
      time_medium(gpu, rows, ratio, horizon, live);
    }
  }
#if defined(ONECAT_TARGET_FAST) && ONECAT_TARGET_FAST
  if (!medium && rows != 1) time_stripes(gpu, rows, ratio, horizon);
#endif
  if (rows == 1) {
    time_decode(gpu, ratio, horizon, horizon);
    if (horizon == 32768) {
      exercise(4096);
      time_decode(gpu, ratio, horizon, 4096);
    }
  }
  if (contiguous && !medium) {
    // Odd stride permutes all pages. Both shifts keep the holes and newest
    // page in the low half, moving every winning page (including 65535).
    exercise(kProbePages * kPage - 3, 73);
    exercise(kProbePages * kPage, 811);
  }
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    onecat_graph_cache_destroy(g.graph);
    onecat_vram_free(sessions[r], g.in);
    g.scores.release(r);
    g.top.release(r);
    g.blocks.release(r);
    if (!contiguous) g.separate.release(r);
  }
}

void run(bool medium) {
  for (int ratio : {1, 2}) {
    History keys(0, ratio, kIdxDim);
    v::all_ranks([&](int r) {
      std::minstd_rand rng(1151 + r);
      std::vector<half> stripe(size_t(v::kLimit / ratio / kTP) * kIdxDim);
      for (auto& x : stripe) x = __float2half(v::sample(rng));
      auto stream = onecat_session_compute_stream(sessions[r]);
      CHECK_OK(onecat_memcpy_h2d_async(keys.local[r], stripe.data(),
                                       stripe.size() * sizeof(half), stream));
      // Split the one-based physical key tag into exact half operands.
      // Even the largest reduced numerator, 15 * 2^20, fits in FP32.
      const int page = kPage / ratio, first = (kBlocks - kProbePages) * page / kTP;
      std::vector<half> bank(kProbePages * page / kTP * kIdxDim, __float2half(0.f));
      for (int i = 0; i < kProbePages * page / kTP; ++i) {
        const int col = (first + i) * kTP + r;
        bank[i * kIdxDim] = __float2half(float(col / 1024));
        bank[i * kIdxDim + 1] = __float2half(float(col % 1024 + 1));
      }
      CHECK_OK(onecat_memcpy_h2d_async(static_cast<half*>(keys.local[r]) + first * kIdxDim,
                                       bank.data(), bank.size() * sizeof(half), stream));
      CHECK_OK(onecat_stream_sync(stream));  // Publish before peer reads.
    });
    if (medium) {
      for (int horizon : {8192, 32768, 65536, 67584, 98304, 131072}) {
        if (horizon == 8192 && ratio != 1) continue;
        for (int rows : {5, 6}) run_case(keys, rows, ratio, horizon, true);
      }
      continue;
    }
    for (int horizon : {32768, 65536, 67584, 98304}) run_case(keys, 1, ratio, horizon);
    for (int rows : {1, 5, 6}) {
      for (int horizon : {131072, 163840, 196608, 229376, 262144}) {
        run_case(keys, rows, ratio, horizon);
      }
    }
  }
}
}  // namespace mla_owner

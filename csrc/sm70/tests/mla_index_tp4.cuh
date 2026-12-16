// SPDX-License-Identifier: Apache-2.0
// Included by test_mla_tp4.cu. Compare OFF/ON builds at the SAME row count.
// Only the partial scorer is timed, with all four readers active. Separate
// one-row launches are a correctness control, never the timing baseline.
#pragma once

void run_index(int rows, int ratio, int horizon, int live) {
  constexpr int samples = 7, repeats = 16;
  if ((ratio != 1 && ratio != 2) || rows < 1 || rows > 6 || horizon > 98304 ||
      horizon % kPage || live > horizon || live < rows) fail("invalid index case");
  const int width = horizon / ratio, pages = horizon / kPage;
  const size_t count = size_t(rows) * width, bytes = count * sizeof(float);
  struct alignas(16) Queries {
    half q[6][kIdxHeads][kIdxDim];
    float w[6][kIdxHeads];
    int32_t seq[6], pos[6], table[98304 / kPage];
  } host{};
  History keys(0, ratio, kIdxDim);
  struct Rank {
    OnecatStream stream;
    OnecatGraphCache graph;
    OnecatEvent start, stop;
    Queries* in;
    float* out;
    std::vector<float> expected;
    float us[samples];
  } gpu[kTP]{};
  std::minstd_rand rng(1151);
  auto sample = [&] { return float(int(rng() % 2049) - 1024) / 933.f; };
  std::vector<half> data(size_t(width) * kIdxDim / kTP);
  for (int p = 0; p < pages; ++p) host.table[p] = (37 * p + 1) % pages;
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    g.stream = onecat_session_compute_stream(sessions[r]);
    CHECK_OK(onecat_graph_cache_create(sessions[r], &g.graph));
    CHECK_OK(onecat_event_create(sessions[r], true, &g.start));
    CHECK_OK(onecat_event_create(sessions[r], true, &g.stop));
    g.in = static_cast<Queries*>(alloc(r, sizeof(Queries)));
    g.out = static_cast<float*>(alloc(r, bytes));
    g.expected.resize(count);
    for (auto& v : data) v = __float2half(sample());
    for (int t = 0; t < rows; ++t) {
      host.pos[t] = live - rows + t;
      for (auto& v : host.w[t]) v = sample();
      for (auto& head : host.q[t]) {
        for (auto& v : head) v = __float2half(sample());
      }
    }
    CHECK_OK(onecat_memcpy_h2d_async(keys.local[r], data.data(),
                                     data.size() * sizeof(half), g.stream));
    CHECK_OK(onecat_memcpy_h2d_async(g.in, &host, sizeof(host), g.stream));
    CHECK_OK(onecat_stream_sync(g.stream));  // Publish all stripes before reads.
  }
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    CHECK_OK(onecat_session_bind_thread(sessions[r]));
    OnecatMlaIndexPartialDesc d{
        g.in->q, keys.local[r], g.in->w[0], g.in->table, g.in->seq, g.in->pos,
        g.out, rows, kIdxHeads, kPage / ratio, pages, ratio, width, keys.at(r)};
    CHECK_OK(onecat_memset_async(g.out, 0xff, bytes, g.stream));
    for (int i = 0; i < rows; ++i) {
      auto one = d;
      one.num_rows = 1;
      one.q_idx_fp16 = g.in->q[i];
      one.q_weights_fp32 = g.in->w[i];
      one.token_to_seq += i;
      one.positions += i;
      one.out_scores = g.out + i * width;
      CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &one, g.stream));
    }
    CHECK_OK(onecat_memcpy_d2h_async(g.expected.data(), g.out, bytes, g.stream));
    CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &d, g.stream));
    CHECK_OK(onecat_stream_sync(g.stream));
    CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
    CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &d, g.stream));
    CHECK_OK(onecat_graph_end_capture(g.graph, 1, g.stream));
  }

  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      auto& g = gpu[r];
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      for (int i = -1; i < samples; ++i) {
        CHECK_OK(onecat_memset_async(g.out, 0xff, bytes, g.stream));
        CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
        CHECK_OK(onecat_event_record(g.start, g.stream));
        for (int j = 0; j < repeats; ++j) {
          CHECK_OK(onecat_graph_launch(g.graph, 1, g.stream));
        }
        CHECK_OK(onecat_event_record(g.stop, g.stream));
        CHECK_OK(onecat_event_sync(g.stop));
        if (i >= 0) {
          CHECK_OK(onecat_event_elapsed_us(g.start, g.stop, &g.us[i]));
          if (!std::isfinite(g.us[i]) || g.us[i] <= 0.f) fail("invalid time on rank %d", r);
        }
      }
    });
  }
  for (auto& worker : workers) worker.join();
  std::vector<float> got(count);
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), g.out, bytes, g.stream));
    CHECK_OK(onecat_stream_sync(g.stream));
    for (size_t i = 0; i < count; ++i) {
      if (!std::isfinite(got[i]) || std::memcmp(&got[i], &g.expected[i], sizeof(float))) {
        fail("rows=%d ratio=%d horizon=%d rank=%d score[%zu,%zu] got %a want %a",
             rows, ratio, horizon, r, i / width, i % width, got[i], g.expected[i]);
      }
    }
    onecat_graph_cache_destroy(g.graph);
    onecat_event_destroy(g.start);
    onecat_event_destroy(g.stop);
    onecat_vram_free(sessions[r], g.in);
    onecat_vram_free(sessions[r], g.out);
  }
  for (int i = 0; i < samples; ++i) {
    float slowest = 0.f;
    for (auto& g : gpu) slowest = std::max(slowest, g.us[i]);
    std::printf("index rows=%d ratio=%d horizon=%d live=%d sample=%d max_rank_us=%.3f\n",
                rows, ratio, horizon, live, i, slowest / repeats);
  }
}

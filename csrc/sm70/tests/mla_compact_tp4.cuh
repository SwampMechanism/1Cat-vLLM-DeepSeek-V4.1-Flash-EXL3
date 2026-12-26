// SPDX-License-Identifier: Apache-2.0
// Included by test_mla_tp4.cu. Use real LOCAL_P2P collectives, never a CPU
// approximation of the rank order. Both paths start with the same dense tile.
#pragma once

void run_compact(int rows, int width, int cap) {
  constexpr int blocks = 2048, window = blocks * 8, top = 512;
  const size_t count = size_t(rows) * width;
  const int tail = count % 8;
  const size_t packed = size_t(rows) * window + tail;
  std::fprintf(stderr, "MLA compact TP4 rows=%d width=%d cap=%d tail=%d\n",
               rows, width, cap, tail);
  std::vector<int32_t> positions(rows, width - 1);
  const int mixed[] = {-1, 510, 511, 512, 16382, 16383, 16384, 16385,
                       16386, 16387, 16388, 16389, 16390, 16391};
  for (int i = 0; i < rows - 1 && i < 14; ++i) positions[i] = mixed[i];

  // Already agreed source scores: strict winners in the middle, then ties
  // starting at block 0. Candidate ordinal order is NOT physical key order.
  std::vector<half> values(count);
  for (size_t i = 0; i < count; ++i) {
    const int b = (i % width) / 8;
    values[i] = __float2half(b >= 1024 && b < 1280 ? 1.f : 0.f);
  }
  OnecatStream streams[kTP];
  OnecatMlaTopkCausalDesc desc[kTP]{};
  int32_t *ids[kTP], *expected[kTP], *actual[kTP], *pos[kTP];
  half *dense[kTP], *compact[kTP];
  const size_t out_bytes = size_t(rows) * top * sizeof(int32_t);
  const size_t id_bytes = size_t(rows) * blocks * sizeof(int32_t);
  for (int r = 0; r < kTP; ++r) {
    auto s = streams[r] = onecat_session_compute_stream(sessions[r]);
    pos[r] = static_cast<int32_t*>(alloc(r, rows * sizeof(int32_t)));
    ids[r] = static_cast<int32_t*>(alloc(r, id_bytes));
    expected[r] = static_cast<int32_t*>(alloc(r, out_bytes));
    actual[r] = static_cast<int32_t*>(alloc(r, out_bytes));
    dense[r] = static_cast<half*>(alloc(r, count * sizeof(half)));
    compact[r] = static_cast<half*>(alloc(r, (packed + 1) * sizeof(half)));
    CHECK_OK(onecat_memcpy_h2d_async(pos[r], positions.data(), rows * sizeof(int32_t), s));
    CHECK_OK(onecat_memset_async(ids[r], 0xff, id_bytes, s));
    CHECK_OK(onecat_memset_async(compact[r], 0x55, (packed + 1) * sizeof(half), s));
    CHECK_OK(onecat_memcpy_h2d_async(dense[r], values.data(), count * sizeof(half), s));
    desc[r] = {dense[r], pos[r], actual[r], rows, 1, width, cap, top};
    CHECK_OK(onecat_attn_mla_index_topk_candidates(&desc[r], ids[r], true, true, s));
  }
  for (auto s : streams) CHECK_OK(onecat_stream_sync(s));

  std::vector<int32_t> agreed(rows * blocks), list(rows * blocks);
  for (int r = 0; r < kTP; ++r) {
    const auto s = streams[r];
    CHECK_OK(onecat_memcpy_d2h_async(list.data(), ids[r], id_bytes, s));
    CHECK_OK(onecat_stream_sync(s));
    if (r == 0) agreed = list;
    if (list != agreed) fail("source candidates disagree on rank %d", r);
    for (int i = 0; i < rows; ++i) {
      const int length = std::min(cap, positions[i] + 1);
      const int* row = list.data() + i * blocks;
      if (length > window && (row[0] != 1024 || row[256] != 0 ||
                              row[blocks - 1] != (length - 1) / 8)) {
        fail("bad source order or pinned block at row %d", i);
      }
      // Poison future columns; leave valid ties negative, so zero padding
      // would win. The final row distinguishes pairwise FP32 accumulation
      // (-1 + 2^-10) from serial rank order (-1), including the scalar
      // suffix. A selector reading the zero placeholders would rank them first.
      const float sensitive[] = {32768.f, 0x1p-10f, -32768.f, -1.f};
      for (int j = 0; j < width; ++j) {
        float v = -1.f;
        if (j >= length) v = 1024.f;
        else if (i == rows - 1) v = sensitive[r];
        else if (i % 3 != 0) v = -float(1 + ((j * (r + 1) + i) % 17));
        values[size_t(i) * width + j] = __float2half(v);
      }
    }
    CHECK_OK(onecat_memcpy_h2d_async(dense[r], values.data(), count * sizeof(half), s));
    CHECK_OK(onecat_memset_async(actual[r], 0xff, out_bytes, s));
    CHECK_OK(onecat_stream_sync(s));
    auto declined = [&](OnecatMlaTopkCausalDesc d, size_t bytes) {
      if (onecat_attn_mla_index_reduce_candidates_fp16(
              comms[r], &d, ids[r], compact[r], bytes, s) != ONECAT_ERR_UNSUPPORTED) {
        fail("compact preflight did not decline rank %d", r);
      }
    };
    declined(desc[r], packed * sizeof(half) - 1);
    auto small = desc[r];
    small.num_rows = 8;  // Last excluded one-shot-sized tile.
    declined(small, packed * sizeof(half));
    small = desc[r];
    small.max_pages_cap = window;
    declined(small, packed * sizeof(half));
  }

  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      const auto s = streams[r];
      CHECK_OK(onecat_attn_mla_index_reduce_candidates_fp16(
          comms[r], &desc[r], ids[r], compact[r], packed * sizeof(half), s));
      CHECK_OK(onecat_comm_all_reduce(comms[r], dense[r], dense[r], count,
                                      ONECAT_DTYPE_FP16, s));
      auto baseline = desc[r];
      baseline.out_topk_i32 = expected[r];
      CHECK_OK(onecat_attn_mla_index_topk_candidates(&baseline, ids[r], false, true, s));
      CHECK_OK(onecat_stream_sync(s));
    });
  }
  for (auto& worker : workers) worker.join();

  std::vector<half> reduced(packed + 1);
  std::vector<int32_t> want(rows * top), got(rows * top);
  for (int r = 0; r < kTP; ++r) {
    const auto s = streams[r];
    CHECK_OK(onecat_memcpy_d2h_async(values.data(), dense[r], count * sizeof(half), s));
    CHECK_OK(onecat_memcpy_d2h_async(reduced.data(), compact[r], (packed + 1) * sizeof(half), s));
    CHECK_OK(onecat_memcpy_d2h_async(want.data(), expected[r], out_bytes, s));
    CHECK_OK(onecat_memcpy_d2h_async(got.data(), actual[r], out_bytes, s));
    CHECK_OK(onecat_stream_sync(s));
    uint16_t guard;
    std::memcpy(&guard, &reduced[packed], sizeof(guard));
    if (guard != 0x5555) fail("compact scratch overrun on rank %d", r);
    for (int i = 0; i < rows; ++i) {
      const int length = std::min(cap, positions[i] + 1);
      for (int j = 0; j < top; ++j) {
        const int p = i * top + j;
        // Row 6 is an all-negative tie: consume the first strict source
        // blocks in ordinal order, not the lower key IDs in later slots.
        if (got[p] != want[p] || got[p] >= length ||
            (i == 6 && got[p] != 1024 * 8 + j) ||
            (j < length ? got[p] < 0 : got[p] != -1)) {
          fail("rank %d row %d top[%d] got %d want %d length %d",
               r, i, j, got[p], want[p], length);
        }
      }
      for (int j = 0; j < window; ++j) {
        const int key = length <= window ? j : agreed[i * blocks + j / 8] * 8 + j % 8;
        if (key < 0) fail("invalid candidate at row %d ordinal %d", i, j);
        if (key >= length) continue;
        const size_t p = size_t(i) * width + key;
        const size_t q = p >= count - tail ? packed - (count - p) : size_t(i) * window + j;
        // LL, RS+AG and scalar tails all use serial rank order in 1CatRT.
        constexpr float sensitive = -1.f;
        if (std::memcmp(&values[p], &reduced[q], sizeof(half)) != 0 ||
            (i == rows - 1 && __half2float(values[p]) != sensitive) ||
            !std::isfinite(__half2float(reduced[q]))) {
          fail("rank %d row %d ordinal %d key %d got %g want %g", r, i, j,
               key, __half2float(reduced[q]), __half2float(values[p]));
        }
      }
    }
    for (auto p : {pos[r], ids[r], actual[r], expected[r]}) onecat_vram_free(sessions[r], p);
    onecat_vram_free(sessions[r], dense[r]);
    onecat_vram_free(sessions[r], compact[r]);
  }
}

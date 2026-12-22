// SPDX-License-Identifier: Apache-2.0
// Included inside mla_verify. Only the public TP4 consumer produces test outputs.
#pragma once

namespace orbit {
// Exercise both legal list load widths in one TP4 group. Do not initialize
// the list itself: the original short-row initcheck probes must stay live.
bool skew_list(int r, int rows, int width) {
  return rows > 1 && width == 196608 && (r & 1);
}

int32_t* guarded_list(int r, size_t size, OnecatStream stream) {
  auto* p = static_cast<int32_t*>(alloc(r, (size + 2) * sizeof(int32_t))) + 1;
  if ((uintptr_t(p) & 7u) != 4u) fail("orbit rank=%d expected int32-only alignment", r);
  CHECK_OK(onecat_memset_async(p - 1, 0x55, sizeof(int32_t), stream));
  CHECK_OK(onecat_memset_async(p + size, 0x55, sizeof(int32_t), stream));
  return p;
}

void check_guarded_list(int r, const Rank& g, size_t size) {
  int32_t guard[2]{};
  CHECK_OK(onecat_memcpy_d2h_async(guard, g.ids - 1, sizeof(int32_t), g.stream));
  CHECK_OK(onecat_memcpy_d2h_async(guard + 1, g.ids + size, sizeof(int32_t), g.stream));
  CHECK_OK(onecat_stream_sync(g.stream));
  if (guard[0] != 0x55555555 || guard[1] != 0x55555555) fail("orbit rank=%d list overrun", r);
}

#if ONECAT_TARGET_FAST
// The registered TP4 CTest has the internal stream accessor. Inspect the
// production capture before the cache consumes it: bitwise parity alone would
// also pass with an old library that never dispatched the partition kernel.
void check_capture(int rank, const Rank& g) {
  auto check = [&](cudaError_t err) {
    if (err != cudaSuccess) fail("orbit rank=%d capture: %s", rank, cudaGetErrorString(err));
  };
  cudaStreamCaptureStatus status{};
  cudaGraph_t graph{};
  check(cudaStreamGetCaptureInfo(onecat::detail::unwrap_stream(g.stream), &status, nullptr, &graph));
  if (status != cudaStreamCaptureStatusActive || !graph) fail("orbit missing capture");
  cudaGraphNode_t nodes[16]{};
  size_t count = 0;
  check(cudaGraphGetNodes(graph, nullptr, &count));
  if (count > 16) fail("orbit unexpected capture size %zu", count);
  check(cudaGraphGetNodes(graph, nodes, &count));
  const unsigned rows = g.score.num_rows;
  int score = 0, partition = 0, emit = 0;
  for (size_t i = 0; i < count; ++i) {
    cudaGraphNodeType type{};
    check(cudaGraphNodeGetType(nodes[i], &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams p{};
    check(cudaGraphKernelNodeGetParams(nodes[i], &p));
    if (p.blockDim.x == 256 && p.gridDim.y == rows) {
      score += p.gridDim.x == kCols / 128;
      partition += p.gridDim.x == kCols / 1024;
    }
    emit += p.blockDim.x == kTop && p.gridDim.x == rows && p.gridDim.y == 1;
  }
  if (score != 1 || partition != 1 || emit != 1) {
    fail("orbit rank=%d M=%u H=%d captured score/partition/emit=%d/%d/%d",
         rank, rows, g.score.max_comp_len, score, partition, emit);
  }
}
#endif

// Independent finite-FP32 oracle. The cutoff is a value, not an ID. Emit
// strict winners, then the earliest ties, in two original-ordinal scans.
void check_order(int row, int length, const int32_t* list, const float* scores,
                 const int32_t* top) {
  int slot = 0;
  auto expect = [&](int id) {
    if (top[slot] != id) {
      fail("orbit row=%d L=%d top[%d] got %d want %d", row, length, slot, top[slot], id);
    }
    ++slot;
  };
  if (length <= kTop) {
    for (int i = 0; i < kTop; ++i) expect(i < length ? i : -1);
    return;
  }
  const int live = length <= kCols ? length : kCols - kLanes + 1 + (length - 1) % kLanes;
  std::vector<float> work(scores, scores + live);
  std::nth_element(work.begin(), work.begin() + kTop - 1, work.end(),
                   [](float a, float b) { return a > b; });
  const float pivot = work[kTop - 1];
  for (int pass = 0; pass < 2; ++pass) {
    for (int j = 0; j < live && slot < kTop; ++j) {
      if (pass ? scores[j] == pivot : scores[j] > pivot) {
        expect(length <= kCols ? j : list[j / kLanes] * kLanes + j % kLanes);
      }
    }
  }
  if (slot != kTop) fail("orbit row=%d only %d winners", row, slot);
}

// Unlike the real source lists, these intentionally repeat winning blocks.
// History components 0 and 1 are 1 and (physical_key % 512)/512. Four equal
// rank contributions produce exactly +/- (1 + residue/8192): 512 distinct
// values in ONE coarse band, so the cutoff run spans all 16 tiles (>256).
// One row instead has a single negative value; even zero padding would win.
void prepare(Queries& x, int rows, int pages, int live, int turn, int32_t* lists, float* packed) {
  for (int p = 0; p < pages; ++p) {
    x.table[p] = p % kMaxPages;
    x.table[pages + p] = (p + 13) % kMaxPages;
  }
  for (int t = 0; t < rows; ++t) {
    const int seq = (t + turn) & 1, length = live - t - 4 * turn;
    x.seq[t] = seq;
    x.pos[t] = length - 1;
    const bool flat = t == turn;
    const float sign = seq ? 1.f : -1.f;
    x.q[t][0][0] = __float2half(1.f);
    x.q[t][0][1] = __float2half(flat ? 0.f : 1.f / 16);
    x.w[t][0] = sign / 4;
    int32_t* ids = lists + t * kIds;
    const int base = (t + turn + 1) * kIds;
    for (int i = 0; i < kIds; ++i) ids[i] = base + (29 * i + 17) % kIds;
    // Sequence 1 shifts physical tags by 26 blocks. Repeat both adjacent
    // and distant ordinals; the last slot is still the real pinned block.
    ids[0] = ids[1] = ids[kIds - 2] = base + (seq ? 63 - 26 : 0);
    ids[kIds - 1] = (length - 1) / kLanes;
    for (int j = 0; j < kCols; ++j) {
      const int key = ids[j / kLanes] * kLanes + j % kLanes;
      const int page = x.table[seq * pages + key / kPage];
      const int tag = (page * kPage + key % kPage) % 512;
      packed[t * kCols + j] = key < length ? sign * (1.f + (flat ? 0.f : tag / 8192.f)) : 0.f;
    }
  }
}

template <class CheckLists>
void replay(Rank* gpu, int rows, int live, std::vector<int32_t>& lists, CheckLists check_lists) {
  Queries x{};
  std::vector<float> packed(rows * kCols);
  for (int turn : {0, 1}) {
    prepare(x, rows, gpu[0].score.max_blocks_per_seq, live, turn, lists.data(), packed.data());
    all_ranks([&](int r) {
      auto& g = gpu[r];
      CHECK_OK(onecat_memcpy_h2d_async(g.in, &x, sizeof(x), g.stream));
      CHECK_OK(onecat_memcpy_h2d_async(g.ids, lists.data(), lists.size() * sizeof(int32_t), g.stream));
      // Keep the previous directory dirty at the same address. Only poison
      // the public prefix; the entire dense allocation remains guarded.
      CHECK_OK(onecat_memset_async(g.scores.d, 0xff, packed.size() * sizeof(float), g.stream));
      g.top.poison(g.stream, 0x55);
      CHECK_OK(onecat_graph_launch(g.graph, Compact, g.stream));
      CHECK_OK(onecat_stream_sync(g.stream));
    });
    for (int r = 0; r < kTP; ++r) {
      auto& g = gpu[r];
      check_lists(r);
      const auto* scores = g.scores.read(r, g.stream);
      const auto* top = g.top.read(r, g.stream);
      for (int i = 0; i < rows * kCols; ++i) {
        if (std::memcmp(scores + i, &packed[i], sizeof(float))) {
          fail("orbit M=%d rank=%d turn=%d row=%d ordinal=%d got %a want %a",
               rows, r, turn, i / kCols, i % kCols, scores[i], packed[i]);
        }
      }
      for (int t = 0; t < rows; ++t) {
        check_order(t, x.pos[t] + 1, lists.data() + t * kIds, scores + t * kCols, top + t * kTop);
      }
    }
  }
}
}  // namespace orbit

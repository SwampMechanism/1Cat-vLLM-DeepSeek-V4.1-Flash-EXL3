// SPDX-License-Identifier: Apache-2.0
// Exercise the production entry point, not a test copy of the tiled scan.
// Single GPU, no peer exchange. --bench additionally times B1 graph replays.
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"
#if defined(ONECAT_MARKOV_PROPOSAL)
#include "runtime/internal.hpp"
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int kCtas = 80, kRank = 256, kSteps = 5;
constexpr int kShard = 32320;
#if defined(ONECAT_MARKOV_PROPOSAL)
constexpr bool kProposal = true;
#else
constexpr bool kProposal = false;
#endif
#if defined(ONECAT_PROPOSAL_STEP)
constexpr bool kPerStep = true;
#else
constexpr bool kPerStep = false;
#endif
constexpr int kStride = kProposal ? kCtas : 120;
int scan_ctas = kCtas;

int boundary(int cta, int n) {
  const int v = cta * n / scan_ctas;
  return kProposal || cta == scan_ctas ? v : (v & ~1);
}

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] Markov: ");
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::exit(EXIT_FAILURE);
}
#define OK(call)                                                              \
  do {                                                                        \
    if ((call) != ONECAT_OK) fail("%s: %s", #call, onecat_last_error());      \
  } while (0)

uint32_t bits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

float unpack(uint16_t h) {
  const uint32_t b = uint32_t(h) << 16;
  float x;
  std::memcpy(&x, &b, sizeof(x));
  return x;
}

// Last of four logical shards: a global ID is not a local row number.
struct Input {
  int n, steps, start, full;
  std::vector<half> base, emb;
  std::vector<uint16_t> head;
  explicit Input(int vocab, int k = kSteps)
      : n(vocab), steps(k), start(3 * n), full(4 * n),
        base(n * steps, __float2half(0.f)), emb(full * kRank, __float2half(0.f)),
        head(n * kRank, 0) {}

  void weight(int v, int j, float x) { head[v * kRank + j] = uint16_t(bits(x) >> 16); }
};

struct Peak {
  float score = -INFINITY;
  int32_t id = INT_MAX;
};
struct Expected {
  std::array<int32_t, kSteps> ids{};
  Peak last[kStride];
};

// Independent scalar CPU oracle. Keep only the lower member of each XOR pair.
// Increasing row order makes the first maximum the smaller global ID.
Expected reference(const Input& x, int prev) {
  Expected out;
  for (int s = 0; s < x.steps; ++s) {
    if (prev < 0 || prev >= x.full) prev = 0;
    const half* e = x.emb.data() + prev * kRank;
    Peak best;
    for (int c = 0; c < scan_ctas; ++c) {
      Peak local;
      for (int v = boundary(c, x.n); v < boundary(c + 1, x.n); ++v) {
        float d[32]{};
        for (int j = 0; j < kRank; ++j) {
          d[j / 8] = std::fma(unpack(x.head[v * kRank + j]), __half2float(e[j]),
                              d[j / 8]);
        }
        for (int stride = 16; stride; stride /= 2) {
          for (int i = 0; i < stride; ++i) d[i] += d[i + stride];
        }
        const float score = __half2float(x.base[s * x.n + v]) + d[0];
        if (!std::isnan(score) && (local.id == INT_MAX || score > local.score)) {
          local = {score, x.start + v};
        }
      }
      out.last[c] = local;
      if (best.id == INT_MAX || local.score > best.score) best = local;
    }
    prev = best.id == INT_MAX ? 0 : best.id;
    out.ids[s] = prev;
  }
  return out;
}

// Private layout of the minimum workspace, inspected after stream completion.
struct State {
  uint32_t arrivals, done;
  int32_t prev[16], padding[14];
  float scores[16][kStride];
  int32_t ids[16][kStride];
};
static_assert(sizeof(State) == (kProposal ? 10368 : 15488));

#if defined(ONECAT_MARKOV_PROPOSAL)
// ID parity alone cannot distinguish a stale persistent DSO. Inspect the
// public call's live graph before the cache consumes it, including K != 5.
void check_capture(OnecatStream stream, int steps) {
  auto check = [](cudaError_t err) {
    if (err != cudaSuccess) fail("capture: %s", cudaGetErrorString(err));
  };
  cudaStreamCaptureStatus status{};
  cudaGraph_t graph{};
  check(cudaStreamGetCaptureInfo(onecat::detail::unwrap_stream(stream), &status, nullptr, &graph));
  if (status != cudaStreamCaptureStatusActive || !graph) fail("missing Markov capture");
  size_t count = 0, edges = 0;
  check(cudaGraphGetNodes(graph, nullptr, &count));
  check(cudaGraphGetEdges(graph, nullptr, nullptr, &edges));
  const size_t expected = kPerStep ? steps : 1;
  if (count != expected || edges != expected - 1) {
    fail("K=%d expected %zu ordered nodes, got %zu nodes and %zu edges", steps, expected, count, edges);
  }
  std::vector<cudaGraphNode_t> nodes(count);
  check(cudaGraphGetNodes(graph, nodes.data(), &count));
  size_t roots = 0, tails = 0;
  for (const auto node : nodes) {
    cudaKernelNodeParams params{};
    check(cudaGraphKernelNodeGetParams(node, &params));
    size_t in = 0, out = 0;
    check(cudaGraphNodeGetDependencies(node, nullptr, &in));
    check(cudaGraphNodeGetDependentNodes(node, nullptr, &out));
    if (params.gridDim.x != kCtas || params.blockDim.x != 256 || in > 1 || out > 1) {
      fail("unexpected grid or forked proposal graph");
    }
    roots += in == 0;
    tails += out == 0;
  }
  if (roots != 1 || tails != 1) fail("proposal transitions not serialized");
}
#endif

int measure(OnecatSession session, OnecatStream stream, OnecatGraphCache graph) {
  OnecatEvent a{}, b{};
  OK(onecat_event_create(session, true, &a));
  OK(onecat_event_create(session, true, &b));
  constexpr int warm = 16, repeats = 64;
  std::array<float, 9> us{};
  for (int i = 0; i < warm; ++i) OK(onecat_graph_launch(graph, 1, stream));
  for (float& sample : us) {
    OK(onecat_event_record(a, stream));
    for (int i = 0; i < repeats; ++i) OK(onecat_graph_launch(graph, 1, stream));
    OK(onecat_event_record(b, stream));
    OK(onecat_event_sync(b));
    OK(onecat_event_elapsed_us(a, b, &sample));
    if (!std::isfinite(sample) || sample <= 0) fail("invalid event interval");
    sample /= repeats;
  }
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  std::sort(us.begin(), us.end());
  std::printf("B1 K5 local=32320 no peers, graph us/launch min/median/max %.3f/%.3f/%.3f\n",
              us.front(), us[us.size() / 2], us.back());
  return warm + repeats * int(us.size());
}

void run(OnecatSession session, const Input& x, int32_t a, int32_t b,
         bool bench = false, bool exact_hmma = false) {
  const Expected ref_a = reference(x, a), ref_b = reference(x, b);
  const auto stream = onecat_session_compute_stream(session);
  std::vector<void*> buffers;
  auto alloc = [&](size_t bytes, const void* src = nullptr) {
    void* p = nullptr;
    OK(onecat_vram_alloc(session, bytes, &p));
    buffers.push_back(p);
    if (src) OK(onecat_memcpy_h2d_async(p, src, bytes, stream));
    return p;
  };
  // Use two identical base tensors and different anchors for the untouched B2
  // control. Keep addresses and monotonic workspace live across all launches.
  std::vector<half> logits = x.base;
  logits.insert(logits.end(), x.base.begin(), x.base.end());
  const int32_t anchors[2] = {a, b};
  auto* anchor = static_cast<int32_t*>(alloc(sizeof(anchors), anchors));
  OnecatSpecMarkovDesc d{};
  d.base_logits_fp16 = alloc(logits.size() * sizeof(half), logits.data());
  d.markov_embed_fp16 = alloc(x.emb.size() * sizeof(half), x.emb.data());
  d.markov_head_bf16 = alloc(x.head.size() * sizeof(uint16_t), x.head.data());
  d.prev_or_anchor_tokens = anchor;
  int32_t result[2 * kSteps];
  d.draft_out = static_cast<int32_t*>(alloc(sizeof(result)));
  d.workspace_bytes = sizeof(State);
  d.workspace = alloc(d.workspace_bytes);
  OK(onecat_memset_async(d.workspace, 0, d.workspace_bytes, stream));
  // A diagnostic rollover must not change the selected IDs or progress.
  const uint32_t initial = kPerStep ? UINT32_MAX - 2u : 0u;
  if (kPerStep) {
    auto* done = static_cast<uint32_t*>(d.workspace) + 1;
    OK(onecat_memcpy_h2d_async(done, &initial, sizeof(initial), stream));
  }
  d.block_size = x.steps;
  d.local_vocab = x.n;
  d.full_vocab = x.full;
  d.vocab_start = x.start;
  // A missing store must not pass by reusing a preceding control's IDs.
  auto reset_output = [&] {
    OK(onecat_memset_async(d.draft_out, 0xff, sizeof(result), stream));
  };
  int launches = 0;
  auto check = [&](const Expected& first) {
    State state;
    OK(onecat_memcpy_d2h_async(result, d.draft_out, sizeof(result), stream));
    OK(onecat_memcpy_d2h_async(&state, d.workspace, sizeof(state), stream));
    OK(onecat_stream_sync(stream));
    if (state.arrivals != 0 || state.done != (kProposal ? initial + launches * x.steps : 0u)) {
      fail("n=%d launch=%d ctrl=(%u,%u)", x.n, launches, state.arrivals, state.done);
    }
    for (int i = d.num_seqs * x.steps; i < 2 * kSteps; ++i) {
      if (result[i] != -1) fail("write beyond draft output at index %d", i);
    }
    for (int r = 0; r < d.num_seqs; ++r) {
      const Expected& ref = r == 0 ? first : ref_b;
      for (int s = 0; s < x.steps; ++s) {
        const int got = result[r * x.steps + s];
        if (got != ref.ids[s]) {
          fail("n=%d launch=%d row=%d step=%d got %d expected %d", x.n, launches,
               r, s, got, ref.ids[s]);
        }
      }
      if (state.prev[r] != ref.ids[x.steps - 1]) fail("wrong final context");
      for (int c = 0; c < scan_ctas; ++c) {
        const Peak want = ref.last[c];
        if (state.ids[r][c] != want.id || bits(state.scores[r][c]) != bits(want.score)) {
          fail("n=%d launch=%d row=%d CTA=%d got (%08x,%d) expected (%08x,%d)",
               x.n, launches, r, c, bits(state.scores[r][c]), state.ids[r][c],
               bits(want.score), want.id);
        }
      }
    }
  };
  for (int rows : {2, 1}) {
    // Split B2 uses HMMA, not the scalar FMA/XOR order of this oracle.
    if (rows == 2 && !kProposal && !exact_hmma) continue;
    d.num_seqs = rows;
    reset_output();
    OK(onecat_spec_markov_multi_step_bf16(&d, stream));
    ++launches;
    check(ref_a);
  }
  OnecatGraphCache graph{};
  OK(onecat_graph_cache_create(session, &graph));
  OK(onecat_graph_begin_capture(graph, stream));
  OK(onecat_spec_markov_multi_step_bf16(&d, stream));
#if defined(ONECAT_MARKOV_PROPOSAL)
  check_capture(stream, x.steps);
#endif
  OK(onecat_graph_end_capture(graph, 1, stream));
  for (int i : {1, 0}) {
    reset_output();
    OK(onecat_memcpy_h2d_async(anchor, anchors + i, sizeof(int32_t), stream));
    OK(onecat_graph_launch(graph, 1, stream));
    ++launches;
    check(i ? ref_b : ref_a);
  }
  if (bench) {
    launches += measure(session, stream, graph);
    check(ref_a);
  }
  onecat_graph_cache_destroy(graph);
  for (void* p : buffers) onecat_vram_free(session, p);
}

void boundaries(OnecatSession session) {
  // A single nonzero product is exact for both B2 scans. Two anchors
  // alternate opposite ends of an odd-length shard on every transition.
  Input z(2561);
  z.emb[z.start * kRank] = __float2half(1.f);
  z.emb[(z.full - 1) * kRank] = __float2half(-1.f);
  z.weight(0, 0, -1.f);
  z.weight(z.n - 1, 0, 1.f);
  run(session, z, z.start, z.full - 1, false, true);

  // Persistent: 39 rows/CTA: warp 0 handles two tiles, then there are three scalar rows.
  Input x(39 * kCtas);
  const int path[] = {3, 38, 40, 80, x.n - 7};
  const int dim[] = {255, 0, 65, 2, 197};
  for (int i = 0; i < kSteps; ++i) {
    const int prev = i ? x.start + path[i - 1] : 7;
    x.emb[prev * kRank + dim[i]] = __float2half(1.f);
    x.weight(path[i], dim[i], 1.f);
  }
  for (int v : {32, 36, 39}) x.weight(v, dim[0], 1.f);  // ties across segments/tail/CTAs
  x.weight(0, dim[2], 1.f);
  x.base[2 * x.n + path[2]] = __float2half(0x1p-23f);  // wins by one FP32 ULP
  // Lanes 0,16 must cancel BEFORE adding lane 8. A serial sum loses the 1.
  for (int j : {66, 130}) x.emb[(x.start + path[2]) * kRank + j] = __float2half(1.f);
  x.weight(path[3], 2, 0x1p24f);
  x.weight(path[3], 130, -0x1p24f);
  x.weight(path[3], 66, 1.f);
  x.weight(x.n - 1, dim[4], 1.f);
  const auto ref = reference(x, 7);
  for (int i = 0; i < kSteps; ++i) {
    if (ref.ids[i] != x.start + path[i]) fail("broken path fixture at step %d", i);
  }
  run(session, x, 7, -1);

  Input y(7 * kCtas);
  std::fill_n(y.base.begin(), y.n, __float2half(-INFINITY));
  std::fill_n(y.base.begin() + y.n, y.n, __float2half(NAN));  // no winner -> ID 0
  y.emb[0] = __float2half(1.f);
  y.weight(y.n - 1, 0, 1.f);  // must read row 0 after the all-NaN step
  std::fill_n(y.base.begin() + 4 * y.n, y.n, __float2half(NAN));
  std::fill_n(y.base.begin() + 4 * y.n, 7, __float2half(-INFINITY));
  for (int v : {15, 20}) y.base[4 * y.n + v] = __float2half(INFINITY);
  run(session, y, y.full, 7);
}

void dense(OnecatSession session, int n, int steps, bool bench = false) {
  Input x(n, steps);
  for (uint32_t i = 0; i < x.head.size(); ++i) {
    const uint32_t w = (i + 1u) * 0x9e3779b9u;
    x.head[i] = uint16_t(((w >> 16) & 0x807fu) | ((119u + (w & 15u)) << 7));
  }
  for (uint32_t i = 0; i < x.emb.size(); ++i) {
    x.emb[i] = __float2half((int((i * 0x85ebca6bu) >> 20) - 2048) * 0x1p-10f);
  }
  for (uint32_t i = 0; i < x.base.size(); ++i) {
    x.base[i] = __float2half((int((i * 0xc2b2ae35u) >> 22) - 512) * 0.125f);
  }
  run(session, x, 0, x.full - 1, bench);
}
}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  if (argc != 1 && !bench) fail("usage: test_markov_tile4 [--bench]");
  OnecatDeviceInfo info{};
  OK(onecat_device_query(0, &info));
  if (info.sm_major != 7 || info.sm_minor != 0 || info.sm_count <= 0 ||
      (kProposal && !kPerStep && info.sm_count < kCtas)) {
    std::puts("[SKIP] Markov requires SM70 (>=80 SMs for persistent)");
    return 77;
  }
  if (!kProposal) scan_ctas = std::min<int>(info.sm_count, kStride);
  OnecatSession session{};
  OK(onecat_session_create(0, &session));
  OnecatSpecMarkovDesc preload{};
  OK(onecat_spec_markov_multi_step_bf16(&preload, onecat_session_compute_stream(session)));
  boundaries(session);
  for (int n : {1, 79, 319, 320, 321, 400, 480, 560, 2559, 2560, 2561, 2881}) {
    dense(session, n, kSteps);
  }
  dense(session, 2561, 1);  // single node, no recurrence
  dense(session, 2561, 4);  // non-DSpark length stays scalar
  dense(session, kShard, kSteps, bench);
  onecat_session_destroy(session);
  std::puts("[PASS] Markov B2/B1 eager, B1 graph, IDs and final CTA score bits");
  return EXIT_SUCCESS;
}

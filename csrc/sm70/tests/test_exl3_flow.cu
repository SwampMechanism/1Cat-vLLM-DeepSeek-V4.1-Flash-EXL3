// SPDX-License-Identifier: Apache-2.0
// Production-linked SM70 router -> rank-local FP32 sum. No extracted kernels,
// alternate tuning, model data, timing threshold, or TP collective.
#include "test_exl3_flow_fixture.cuh"
#include "runtime/internal.hpp"  // Native handles only for the test producer and graph inspection.
#include <limits>

namespace flow_test {

struct Streams {
  OnecatSession session{};
  OnecatStream main{}, tail{}, shared{};
  OnecatEvent start{}, ready{}, fork{}, done{}, timing{};
  Streams() {
    OC(onecat_session_create(0, &session));
    main = onecat_session_compute_stream(session);
    OC(onecat_stream_create(session, 0, &tail));
    OC(onecat_stream_create(session, 0, &shared));
    for (auto ev : {&start, &ready, &fork, &done}) OC(onecat_event_create(session, false, ev));
    OC(onecat_event_create(session, true, &timing));  // refusal tests only
  }
  Streams(const Streams&) = delete;
  ~Streams() {
    OC(onecat_session_sync(session));
    for (auto ev : {start, ready, fork, done, timing}) onecat_event_destroy(ev);
    onecat_stream_destroy(shared);
    onecat_stream_destroy(tail);
    onecat_session_destroy(session);
  }
};

// One warp leaves the other SMs free to finish routing against poisoned shared
// storage if the wait is missing. Correctness never depends on a timing ratio:
// we also inspect the actual reducer predecessors before ending capture.
__global__ void __launch_bounds__(32) delayed_shared(const half* src, half* dst, int n) {
  const auto begin = clock64();
  while (clock64() - begin < 1500000ull) {}
  for (int j = threadIdx.x; j < n; j += 32) dst[j] = src[j];
}

struct Call {
  Router r;
  MoE d;
  OnecatStream main, tail;
  OnecatEvent fork, done;
  OnecatStatus fused() const {
    return onecat_moe_exl3_route_fp32(&r, &d, main, tail, fork, done);
  }
};

// Keep the bit oracle and the current short standalone path separate. SK5
// publishes partial logits, not (score, score + bias), and sums K differently.
// Keys 3 and 4 are reserved for refusal and consecutive-call captures.
enum class Route { Pairs = 1, Flow = 2, Split5 = 5 };

struct Outputs {
  Memory mem;
  Shape l;
  Route route;
  half* shared;
  Call call;
  bool fused() const { return route == Route::Flow; }
  bool split5() const { return route == Route::Split5; }
  const char* name() const { return fused() ? "flow" : split5() ? "SK5" : "T31"; }
  Outputs(const Streams& st, const Bank& b, Shape shape, Route kind)
      : mem(st.session), l(shape), route(kind), shared(mem.alloc<half>(l.m * H, 17 * H)),
        call{{}, {}, st.main, st.tail, st.fork, st.done} {
    auto& r = call.r;
    auto& d = call.d;
    r.x_fp16 = d.hidden_states = b.x;
    r.w_fp16 = b.w;
    r.bias_fp32 = b.bias;
    // M25 uses the public unsplit HMMA + pair top-6 with the original K256
    // order. Only its first M results feed EXL3. Never pad Flow or SK5.
    r.num_tokens = route == Route::Pairs ? PairRows : l.m;
    d.num_tokens = l.m;
    const int words = (split5() ? 5 : 2) * r.num_tokens * E;
    const int capacity = fused() ? 17 : r.num_tokens;  // back all refusal probes
    r.ws_scores_fp32 = mem.alloc<float>(words, 2 * capacity * E);
    d.expert_ids = r.out_ids = mem.alloc<int32_t>(r.num_tokens * Top, capacity * Top);
    d.expert_weights = r.out_weights = mem.alloc<float>(r.num_tokens * Top, capacity * Top);
    r.num_experts = d.num_experts = d.local_experts = E;
    r.hidden_size = d.hidden_size = H;
    r.top_k = d.top_k = Top;
    r.routed_scaling_factor = 1.5f;
    r.norm_topk_prob = true;
    d.codes = b.codes;
    d.codes_bytes = b.words * sizeof(uint32_t);
    d.meta = reinterpret_cast<const uint32_t*>(b.meta);
    d.scales = b.scale;
    d.shared_out_fp16 = shared;
    d.shared_done_event = st.ready;
    d.output_fp32 = mem.alloc<float>(l.m * H, 17 * H);
    d.workspace = mem.alloc<uint32_t>(l.end / 4);
    d.workspace_bytes = l.end;
    d.intermediate_size = l.i;
    d.swiglu_limit = 10.f;
    d.tuning = 0;
  }

  void submit(const Streams& st, const Bank& b) const {
    OC(onecat_event_record(st.start, st.main));
    OC(onecat_stream_wait_event(st.shared, st.start));
    delayed_shared<<<1, 32, 0, onecat::detail::unwrap_stream(st.shared)>>>(b.source, shared, l.m * H);
    CU(cudaGetLastError());
    OC(onecat_event_record(st.ready, st.shared));
    if (fused()) {
      OC(call.fused());
    } else {
      OC(onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(&call.r, st.main));
      OC(onecat_moe_exl3_forward_fp32(&call.d, st.main));
    }
  }

  // Poison all published outputs and shared before every fork, including replay.
  void poison(bool fresh) const {
    for (auto region : mem.regions) {
      if (!fresh && region.data == call.d.workspace) continue;
      OC(onecat_memset_async(region.data, 0xff, region.bytes, mem.stream));
    }
  }

  Result read(const Bank& b) const {
    const auto& r = call.r;
    Result out;
    out.out = mem.get(call.d.output_fp32, l.m * H);
    out.scores = mem.get(r.ws_scores_fp32, (split5() ? 5 : 2) * l.m * E);
    out.ids = mem.get(r.out_ids, l.slots());
    out.weights = mem.get(r.out_weights, l.slots());
    out.ws = mem.get(static_cast<const uint32_t*>(call.d.workspace), l.end / 4);
    const auto observed = mem.get(shared, l.m * H);
    same("delayed shared", b.shared.data(), observed.data(), observed.size() * sizeof(half));
    mem.guards();
    return out;
  }

  Result run(const Streams& st, const Bank& b, OnecatGraphCache graph = nullptr) const {
    std::snprintf(context, sizeof(context), "M%d I%d input=%d %s %s", l.m, l.i, int(b.mode),
                  name(), graph ? "graph" : "eager");
    // Graph replays get their own dirty workspace across route changes.
    poison(!graph || b.mode == Mode::Distinct);
    if (graph) OC(onecat_graph_launch(graph, int(route), st.main));
    else submit(st, b);
    return read(b);
  }
};

// Inspect the graph owned by the production Relaxed cache while it is still
// available. Neither a same-output fallback nor two serialized waves qualify.
using Node = cudaGraphNode_t;
Node terminal(OnecatStream stream, size_t count, bool* split_prep = nullptr) {
  cudaStreamCaptureStatus status{};
  cudaGraph_t graph{};
  const Node* deps{};
  size_t n = 0;
  CU(cudaStreamGetCaptureInfo(onecat::detail::unwrap_stream(stream), &status, nullptr, &graph, &deps, &n));
  CHECK(status == cudaStreamCaptureStatusActive && n == 1);
  const Node last = deps[0];
  CU(cudaGraphGetNodes(graph, nullptr, &n));
  if (split_prep) *split_prep = n == count + 1;
  CHECK(n == count || (split_prep && *split_prep));
  return last;
}

vector<Node> parents(Node node, size_t expected) {
  size_t n = 0;
  CU(cudaGraphNodeGetDependencies(node, nullptr, &n));
  CHECK(n == expected);
  vector<Node> v(n);
  if (n) CU(cudaGraphNodeGetDependencies(node, v.data(), &n));
  return v;
}

cudaKernelNodeParams params(Node node) {
  cudaKernelNodeParams p{};
  CU(cudaGraphKernelNodeGetParams(node, &p));
  CHECK(p.func && p.blockDim.y == 1 && p.blockDim.z == 1);
  return p;
}

void* kernel(Node node, int threads, int x, int y = 1, int z = 1) {
  const auto p = params(node);
  CHECK(p.blockDim.x == unsigned(threads) && p.gridDim.x == unsigned(x) &&
        p.gridDim.y == unsigned(y) && p.gridDim.z == unsigned(z));
  return p.func;
}

struct Functions {
  void *scores, *plan, *gate, *act, *down, *reduce;
  bool once;
};
Functions capture(const Streams& st, const Bank& b, const Outputs& o, OnecatGraphCache graph) {
  const auto l = o.l;
  const bool fused = o.fused();
  std::snprintf(context, sizeof(context), "M%d I%d capture %s", l.m, l.i, o.name());
  OC(onecat_graph_begin_capture(graph, st.main));
  o.submit(st, b);
  Functions f{};
  // Source-only kernel definitions: recognize the loaded schedule by its
  // actual graph, not a test-side macro or the numerical result alone.
  const Node sum = terminal(st.main, fused ? 10 : 8, fused ? &f.once : nullptr);
  f.reduce = kernel(sum, 192, H / 128, l.m);
  Node prep = nullptr;
  int branches = 0;
  for (const Node node : parents(sum, fused ? 3 : 2)) {
    const auto p = params(node);
    if (p.gridDim.x == 1) {
      kernel(node, 32, 1);
      parents(node, 0);
      branches |= 1;
      continue;
    }
    const int tiles = int(p.gridDim.y);
    CHECK(fused ? (tiles == l.cut || tiles == l.slots() - l.cut) : tiles == l.slots());
    branches |= fused && tiles != l.cut ? 4 : 2;
    const Node act = parents(node, 1)[0], gate = parents(act, 1)[0];
    const Node root = parents(gate, 1)[0];
    const auto down_fn = kernel(node, 128, H / 32, tiles);
    const auto act_fn = kernel(act, 32, l.slots() * l.i / 128);
    const auto gate_fn = kernel(gate, 128, l.i / 32, 2 * tiles, l.split());
    if (prep) CHECK(root == prep && f.gate == gate_fn && f.act == act_fn && f.down == down_fn);
    prep = root;
    f.gate = gate_fn; f.act = act_fn; f.down = down_fn;
  }
  CHECK(branches == (fused ? 7 : 3));
  if (f.once) {
    // Both gate branches must depend on the same ZIP preparation, itself
    // dependent on exactly one CTA (one warp per token) after the scores.
    const auto zip = kernel(prep, Top * 32, H / 128, l.m);
    prep = parents(prep, 1)[0];
    f.plan = kernel(prep, 192, 1);
    CHECK(f.plan != zip);
    for (auto fn : {f.plan, zip}) {
      cudaFuncAttributes attr{};
      CU(cudaFuncGetAttributes(&attr, fn));
      CHECK(attr.localSizeBytes == 0 && attr.numRegs <= 128);
    }
  } else {
    f.plan = kernel(prep, 192, 1 + 40 * l.m);
  }
  Node scores = parents(prep, 1)[0];
  if (!fused) {
    if (o.split5()) kernel(scores, 256, 1);  // reduce five planes + top-6
    else kernel(scores, 32, PairRows);       // separate precomputed top-6
    scores = parents(scores, 1)[0];
  }
  f.scores = kernel(scores, 256, E / 8, fused ? 1 : o.split5() ? 5 : (PairRows + 15) / 16);
  parents(scores, 0);
  OC(onecat_graph_end_capture(graph, int(o.route), st.main));
  return f;
}

// Inline tiles are ordered by first occurrence on the fused path only. Top-k
// is without replacement, so no expert can occupy more than six of 36 slots.
void check_scratch(const Bank& b, Shape l, const Result& ref, const Result& got, bool fresh) {
  const int n = l.slots(), gate = n * H, plan = 2 * gate;  // uint32 indices
  const auto* a = ref.ws.data();
  const auto* p = got.ws.data();
  vector<int> tile(E, -1);
  vector<uint4> tiles(n);
  vector<int16_t> rows(n, -1), masks(2 * n, -1);
  int count = 0;
  auto untouched = [&](int start, int end) {
    for (int k = start; k < end; ++k) CHECK(p[k] == 0xffffffffu);
  };
  untouched(gate + 2 * l.split() * l.i * n, plan);
  untouched(plan + 4 * n, plan + 4 * n + n / 2);  // no gathered-row array
  untouched(plan + 5 * n, l.act / 4);             // reserved count and alignment gap
  for (int s = 0; s < n; ++s) {
    const int e = b.ids[s], slot = s * l.i / 2;
    if (b.rows[s] < 0) {
      if (fresh) {
        for (int j : {s, s + n}) untouched(j * H / 2, (j + 1) * H / 2);
        for (int j = s; j < 2 * l.split() * n; j += n) untouched(gate + j * l.i, gate + (j + 1) * l.i);
        untouched(l.act / 4 + slot, l.act / 4 + slot + l.i / 2);
        untouched(l.down / 4 + s * H, l.down / 4 + (s + 1) * H);
      }
      continue;
    }
    if (tile[e] < 0) {
      tile[e] = count++;
      tiles[tile[e]] = make_uint4(b.active[e].x, b.active[e].z, 0, 0);
    }
    auto& t = tiles[tile[e]];
    const int j = int(t.y >> 8);
    CHECK(j < Top);
    (j < 4 ? t.z : t.w) |= unsigned(s) << (8 * (j % 4));
    t.y += 256;
    rows[s] = masks[s + (tile[e] < l.cut ? 0 : n)] = int16_t(b.rows[s]);
    // T31 overwrites the activation prefix and W13. Compare all remaining
    // live operands in logical half2 order, and every live W2 float bit.
    constexpr int physical[] = {0, 2, 4, 6, 1, 3, 5, 7};
    auto zip = [&](int native, int packed, int length) {
      for (int k = 0; k < length; k += 8) for (int q = 0; q < 8; ++q)
        CHECK(a[native + k + q] == p[packed + k + physical[q]]);
    };
    zip(slot, l.act / 4 + slot, l.i / 2);
    for (int row : {s, s + n}) {
      const int first = std::max(row * H / 2, n * l.i / 2);
      const int end = (row + 1) * H / 2;
      if (first < end) zip(first, first, end - first);
    }
    same("W2", a + gate + s * H, p + l.down / 4 + s * H, H * sizeof(float));
  }
  same("inline tiles", tiles.data(), p + plan, n * sizeof(uint4));
  same("validated rows", rows.data(), p + plan + 4 * n + n / 2, n * sizeof(int16_t));
  same("wave masks", masks.data(), p + l.masks / 4, 2 * n * sizeof(int16_t));
}

void compare(const Bank& b, Shape l, const Result& ref, const Result& got, bool fused, bool fresh) {
  same("score pairs", ref.scores.data(), got.scores.data(), 2 * l.m * E * sizeof(float));
  same("expert IDs", ref.ids.data(), got.ids.data(), l.slots() * sizeof(int32_t));
  same("weights", ref.weights.data(), got.weights.data(), l.slots() * sizeof(float));
  same("local FP32", ref.out.data(), got.out.data(), l.m * H * sizeof(float));
  if (fused) check_scratch(b, l, ref, got, fresh);
}

void refusals(const Call& good, OnecatEvent timing, uint8_t* arena) {
  constexpr auto bad = ONECAT_ERR_INVALID_ARG, miss = ONECAT_ERR_UNSUPPORTED;
  auto expect = [](const char* what, OnecatStatus want, OnecatStatus got) {
    if (got != want) {
      std::fprintf(stderr, "expected status %d, got %d\n", int(want), int(got));
      fail(__LINE__, what, onecat_last_error());
    }
    onecat_clear_error();
  };
  for (bool router : {false, true}) {
    expect(router ? "null router" : "null MoE", bad,
           onecat_moe_exl3_route_fp32(router ? nullptr : &good.r, router ? &good.d : nullptr,
                                      good.main, good.tail, good.fork, good.done));
  }
#define PROBE(status, change) do { Call c = good; change; expect(#change, status, c.fused()); } while (0)
  PROBE(ONECAT_OK, c.r.num_tokens = c.d.num_tokens = 0);
  PROBE(bad, c.r.x_fp16 = nullptr);
  PROBE(bad, c.r.w_fp16 = nullptr);
  PROBE(bad, c.r.ws_scores_fp32 = nullptr);
  PROBE(bad, c.r.out_ids = nullptr);
  PROBE(bad, c.r.out_weights = nullptr);
  PROBE(bad, c.d.hidden_states = nullptr);
  PROBE(bad, c.d.codes = nullptr);
  PROBE(bad, c.d.scales = nullptr);
  PROBE(bad, c.d.meta = nullptr);
  PROBE(bad, c.d.expert_ids = nullptr);
  PROBE(bad, c.d.expert_weights = nullptr);
  PROBE(bad, c.d.output_fp32 = nullptr);
  PROBE(bad, c.d.workspace = nullptr);
  PROBE(bad, c.d.codes_bytes = 0);
  PROBE(bad, --c.d.codes_bytes);
  PROBE(bad, c.d.tuning = 15);
  PROBE(bad, c.d.local_experts = E + 1);
  PROBE(bad, c.d.intermediate_size = 513);
  PROBE(bad, c.d.swiglu_limit = 0.f);
  PROBE(bad, c.d.swiglu_limit = std::numeric_limits<float>::infinity());
  PROBE(bad, c.r.routed_scaling_factor = std::numeric_limits<float>::quiet_NaN());
  PROBE(bad, c.r.num_tokens = c.d.num_tokens = -1);
  PROBE(bad, c.r.top_k = c.d.top_k = 0);
  PROBE(bad, c.d.codes = static_cast<const uint8_t*>(c.d.codes) + 2);
  PROBE(bad, c.d.workspace = static_cast<uint8_t*>(c.d.workspace) + 4);
  PROBE(bad, ++c.r.ws_scores_fp32);
  // Fully backed and aligned, including a single float2 crossing either edge.
  auto* ws = arena + 2 * good.r.num_tokens * E * sizeof(float);
  auto overlap = [&](const char* label, uint8_t* scores) {
    Call c = good;
    c.d.workspace = ws;
    c.r.ws_scores_fp32 = reinterpret_cast<float*>(scores);
    expect(label, bad, c.fused());
  };
  overlap("same base", ws);
  overlap("scores inside workspace", ws + 8);
  overlap("last pair overlaps inputs", arena + 8);
  overlap("first pair overlaps masks", ws + good.d.workspace_bytes - 8);
  PROBE(bad, c.r.w_fp16 = static_cast<const uint8_t*>(c.r.w_fp16) + 1);
  PROBE(bad, c.d.scales = static_cast<const half*>(c.d.scales) + 1);
  PROBE(bad, ++c.d.meta);
  PROBE(bad, ++c.d.output_fp32);
  PROBE(bad, c.d.hidden_states = c.r.w_fp16);
  PROBE(bad, ++c.d.expert_ids);
  PROBE(bad, ++c.d.expert_weights);
  PROBE(bad, --c.r.num_tokens);
  PROBE(bad, --c.r.num_experts);
  PROBE(bad, --c.r.hidden_size);
  PROBE(bad, --c.r.top_k);
  PROBE(bad, c.main = nullptr);
  PROBE(bad, c.tail = nullptr);
  PROBE(bad, c.fork = nullptr);
  PROBE(bad, c.done = nullptr);
  PROBE(bad, c.tail = c.main);
  PROBE(bad, c.done = c.fork);
  PROBE(bad, c.d.shared_done_event = c.done);
  PROBE(bad, c.d.shared_done_event = c.fork);
  PROBE(bad, c.fork = timing);
  PROBE(bad, c.done = timing);
  PROBE(bad, c.d.shared_done_event = timing);
  // Optional on the original pair, mandatory only to enter this schedule.
  PROBE(miss, c.r.bias_fp32 = nullptr);
  PROBE(miss, c.d.shared_out_fp16 = nullptr);
  PROBE(miss, c.d.shared_done_event = nullptr);
  PROBE(miss, --c.d.workspace_bytes);
  PROBE(miss, c.d.workspace_bytes = 40980 * Top * c.d.num_tokens + 3);  // T31 would chunk
  PROBE(miss, c.d.codes = static_cast<const uint32_t*>(c.d.codes) + 1);
  PROBE(miss, c.r.logits_fp32 = c.r.ws_scores_fp32);
  PROBE(miss, c.r.x_fp16 = c.d.hidden_states = static_cast<const half*>(c.r.x_fp16) + 4);
  PROBE(miss, c.r.w_fp16 = static_cast<const half*>(c.r.w_fp16) + 4);
  PROBE(miss, c.r.norm_topk_prob = false);
  PROBE(miss, c.r.routed_scaling_factor = 1.f);
  PROBE(miss, c.d.swiglu_limit = 9.f);
  PROBE(miss, --c.d.local_experts);
  PROBE(miss, c.r.num_experts = c.d.num_experts = c.d.local_experts = E - 1);
  PROBE(miss, c.r.top_k = c.d.top_k = 5);
  PROBE(miss, c.r.hidden_size = c.d.hidden_size = H - 128);
  PROBE(miss, c.d.intermediate_size = 384);
  for (int m : {1, 2, 4, 7, 10, 12, 17}) PROBE(miss, c.r.num_tokens = c.d.num_tokens = m);
  for (int t : {1, 3, 10, 11, 12, 13, 14}) PROBE(miss, c.d.tuning = t);
#undef PROBE
}

// Inject an illegal merge *after* both projections have been submitted: the
// shared event belongs to an independent capture. No kernel executes and no
// failed graph is published. A retryable preflight miss here would be unsafe.
void capture_conflict(const Streams& st, const Outputs& o) {
  const auto shared = onecat::detail::unwrap_stream(st.shared);
  const auto main = onecat::detail::unwrap_stream(st.main);
  CU(cudaStreamBeginCapture(shared, cudaStreamCaptureModeRelaxed));
  OC(onecat_memset_async(o.shared, 0, o.l.m * H * sizeof(half), st.shared));
  OC(onecat_event_record(st.ready, st.shared));
  CU(cudaStreamBeginCapture(main, cudaStreamCaptureModeRelaxed));
  const auto status = o.call.fused();
  for (auto stream : {main, shared}) {
    cudaGraph_t discard{};
    const auto end = cudaStreamEndCapture(stream, &discard);
    CHECK(end == cudaSuccess || end == cudaErrorStreamCaptureInvalidated);
    if (discard) CU(cudaGraphDestroy(discard));
  }
  CHECK(status == ONECAT_ERR_CUDA);
  const auto err = cudaGetLastError();
  CHECK(err == cudaSuccess || err == cudaErrorStreamCaptureMerge || err == cudaErrorStreamCaptureInvalidated);
  onecat_clear_error();
}

void run(const Streams& st, Bank& b, Shape l, bool require_once) {
  std::snprintf(context, sizeof(context), "M%d I%d admission", l.m, l.i);
  Outputs control(st, b, l, Route::Pairs), eager(st, b, l, Route::Flow);
  Outputs old_graph(st, b, l, Route::Pairs), flow_graph(st, b, l, Route::Flow);
  Outputs standalone(st, b, l, Route::Split5);
  OnecatGraphCache graph{};
  OC(onecat_graph_cache_create(st.session, &graph));
  b.set(l, Mode::Distinct);
  // One guarded allocation: [pairs][exact ZIP footprint][pairs].
  const size_t score_bytes = 2 * l.m * E * sizeof(float);
  auto* arena = eager.mem.alloc<uint8_t>(score_bytes + l.end + score_bytes);
  OC(onecat_event_record(st.ready, st.shared));
  refusals(eager.call, st.timing, arena);
  OC(onecat_session_sync(st.session));
  eager.mem.guards(true);
  // A miss must not even capture a router launch. The only allowed node is
  // this marker; replay must preserve every byte of every writable buffer.
  OC(onecat_graph_begin_capture(graph, st.main));
  OC(onecat_memset_async(eager.call.d.workspace, 0xa5, 4, st.main));
  refusals(eager.call, st.timing, arena);
  terminal(st.main, 1);
  OC(onecat_graph_end_capture(graph, 3, st.main));
  OC(onecat_graph_launch(graph, 3, st.main));
  OC(onecat_session_sync(st.session));
  eager.mem.guards(true);

  // A second graph key re-records all four events without an intervening
  // host wait. Keep both sets of outputs observable rather than overwriting one.
  auto consecutive = [&] {
    eager.submit(st, b);
    flow_graph.submit(st, b);
  };
  for (Mode mode : {Mode::Distinct, Mode::Broken, Mode::Ties, Mode::Holes, Mode::Muted,
                    Mode::Edges, Mode::Changed}) {
    if (mode != Mode::Distinct) b.set(l, mode);
    const auto ref = control.run(st, b);
    analytic(b, l, ref);
    const auto actual = eager.run(st, b);
    compare(b, l, ref, actual, true, true);
    const auto split = standalone.run(st, b);
    for (float v : split.scores) CHECK(std::isfinite(v));
    for (float v : split.weights) CHECK(std::isfinite(v));
    for (float v : split.out) CHECK(std::isfinite(v));
    same("SK5 IDs", b.ids.data(), split.ids.data(), l.slots() * sizeof(int32_t));
    // All live W13/activation/W2 operands are independent of the final
    // routing weights. Check even dense inputs against the short SK5 call.
    check_scratch(b, l, split, actual, true);
    if (mode != Mode::Distinct && mode != Mode::Changed) {
      // These inputs have support only in the first split: no reassociation.
      same("SK5 weights", ref.weights.data(), split.weights.data(), l.slots() * sizeof(float));
      same("SK5 local FP32", ref.out.data(), split.out.data(), l.m * H * sizeof(float));
    }
    if (mode == Mode::Distinct) {
      // Exact adjacency on both sides is legal, even in unused capacity.
      // Each capture replaces the fused key before the next layout is tested.
      const Call saved = eager.call;
      auto* ws = arena + score_bytes;
      eager.call.d.workspace = ws;
      eager.call.d.workspace_bytes = l.end + score_bytes;
      for (auto* scores : {arena, ws + l.end}) {
        eager.call.r.ws_scores_fp32 = reinterpret_cast<float*>(scores);
        compare(b, l, ref, eager.run(st, b), true, true);
        capture(st, b, eager, graph);
        compare(b, l, ref, eager.run(st, b, graph), true, true);
      }
      eager.call = saved;
      const auto a = capture(st, b, old_graph, graph);
      const auto s = capture(st, b, standalone, graph);
      CHECK(s.scores != a.scores && s.plan == a.plan && s.gate == a.gate &&
            s.act == a.act && s.down == a.down && s.reduce == a.reduce);
      const auto p = capture(st, b, flow_graph, graph);
      CHECK(!require_once || p.once);
      std::printf("Flow M%d I%d elections/token=%d\n", l.m, l.i, p.once ? 1 : 41);
      CHECK(a.scores != p.scores && a.plan != p.plan && a.gate != p.gate &&
            a.act != p.act && a.down != p.down && a.reduce == p.reduce);
      OC(onecat_graph_begin_capture(graph, st.main));
      consecutive();
      OC(onecat_graph_end_capture(graph, 4, st.main));
    }
    compare(b, l, ref, old_graph.run(st, b, graph), false, false);
    compare(b, l, ref, flow_graph.run(st, b, graph), true, mode == Mode::Distinct);
    const auto replayed = standalone.run(st, b, graph);
    same("SK5 partials", split.scores.data(), replayed.scores.data(), 5 * l.m * E * sizeof(float));
    same("SK5 IDs", split.ids.data(), replayed.ids.data(), l.slots() * sizeof(int32_t));
    same("SK5 weights", split.weights.data(), replayed.weights.data(), l.slots() * sizeof(float));
    same("SK5 local FP32", split.out.data(), replayed.out.data(), l.m * H * sizeof(float));
    if (mode == Mode::Changed) {
      for (bool replay : {false, true}) {
        std::snprintf(context, sizeof(context), "M%d I%d consecutive replay=%d", l.m, l.i, int(replay));
        eager.poison(true);
        flow_graph.poison(true);
        if (replay) OC(onecat_graph_launch(graph, 4, st.main));
        else consecutive();
        compare(b, l, ref, eager.read(b), true, true);
        compare(b, l, ref, flow_graph.read(b), true, true);
      }
    }
    b.mem.guards();
  }
  OC(onecat_session_sync(st.session));
  onecat_graph_cache_destroy(graph);
  if (l.m == 6 && l.i == 640) {
    std::snprintf(context, sizeof(context), "post-admission capture conflict");
    capture_conflict(st, eager);
  }
  std::printf("PASS EXL3 flow M%d I%d cut=%d scratch=%d T31 vs two waves: eager + replay\n",
              l.m, l.i, l.cut, l.end);
}
}  // namespace flow_test

int main(int argc, char** argv) {
  using namespace flow_test;
  const bool require_once = argc == 2 && !std::strcmp(argv[1], "--require-elect-once");
  CHECK(argc == 1 || require_once);
  CHECK(onecat_abi_version() == ONECAT_ABI_VERSION);
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return 77;
  CU(status);
  CU(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CU(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 7 || prop.minor != 0) return 77;
  Streams st;
  for (int width : {512, 640}) {
    Bank b(st.session, width);
    for (auto l : shapes) if (l.i == width) run(st, b, l, require_once);
  }
  return EXIT_SUCCESS;
}

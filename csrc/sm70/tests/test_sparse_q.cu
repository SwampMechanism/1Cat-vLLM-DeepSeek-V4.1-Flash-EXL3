// SPDX-License-Identifier: Apache-2.0
// One SM70, four logical TP packets. Exercise the production C entry points.
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr uint32_t M = 1u << 23;
constexpr int K = 64, stride = 2 * K + 2, shard = 32768;
constexpr int A = 3 * shard + 7, B = 19, C = 2 * shard + 77, D = shard + 4;
constexpr uint64_t seed0 = 0x1daa77192edd7310ULL, step = 0x2468acde76543210ULL;
constexpr int poison = 0x55555555;
using Desc = OnecatSpecRejectionTopkDesc;

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] test_sparse_q: ");
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::exit(EXIT_FAILURE);
}
#define OK(call)                                                        \
  do {                                                                  \
    if ((call) != ONECAT_OK) fail("%s: %s", #call, onecat_last_error()); \
  } while (0)

// Independent host Philox using 64-bit products. Domain 1 samples Q on PP0.
struct Words { uint32_t x, y; };
constexpr Words philox(uint64_t seed, uint64_t offset, uint32_t row, uint32_t domain) {
  uint32_t x = uint32_t(offset), y = uint32_t(offset >> 32);
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
  for (int i = 0; i < 10; ++i) {
    const uint64_t a = 0xd2511f53ULL * x, b = 0xcd9e8d57ULL * row;
    x = uint32_t(b >> 32) ^ y ^ k0;
    y = uint32_t(b);
    row = uint32_t(a >> 32) ^ domain ^ k1;
    domain = uint32_t(a);
    k0 += 0x9e3779b9u;
    k1 += 0xbb67ae85u;
  }
  return {x, y};
}
static_assert(philox(0, 0, 0, 0).x == 0x6627e8d5u && philox(0, 0, 0, 0).y == 0xe169c58du);

uint32_t bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

template <int Slots>
struct TestInput {
  int vk;
  float temperature = 1, top_p = 1, min_p = 0;
  int32_t top_k = K, draft[6]{};
  uint64_t seed = seed0, offset = step;
  uint32_t proposal[5][Slots][2]{};
  uint32_t packed[4 * 6 * stride]{};
  float vals[4 * 6 * K]{};
  int32_t ids[4 * 6 * K]{};

  void set(int r, int j, int i, int id, float value) {
    const int row = r * vk + j;
    packed[row * stride + i] = bits(value);
    packed[row * stride + K + i] = uint32_t(id);
    vals[row * K + i] = value;
    ids[row * K + i] = id;
  }
  void clear_target(int j) {
    for (int r = 0; r < 4; ++r) {
      for (int i = 0; i < K; ++i) set(r, j, i, -1, -INFINITY);
      packed[(r * vk + j) * stride + 2 * K] = bits(-INFINITY);
      packed[(r * vk + j) * stride + 2 * K + 1] = bits(-INFINITY);
    }
  }
  void reset_q(int j, int token) {
    draft[j + 1] = token;
    std::memset(proposal[j], 0, sizeof(proposal[j]));
  }
  void offer(int j, int i, uint32_t id, uint32_t mass) {
    proposal[j][i][0] = id;
    proposal[j][i][1] = mass;
  }

  // Default: P = Q = (1/2, 1/4, 1/4). B precedes C on a cross-shard tie.
  explicit TestInput(int n) : vk(n) {
    draft[0] = D;  // anchor, never a proposal
    for (int j = 0; j < vk; ++j) {
      clear_target(j);
      set(3, j, 0, A, 0.0f);
      set(0, j, 0, B, -0x1.62e43p-1f);
      set(2, j, 0, C, -0x1.62e43p-1f);
      if (j == vk - 1) break;
      reset_q(j, j % 3 == 0 ? A : (j % 3 == 1 ? B : C));
      offer(j, 0, C, M / 4);
      offer(j, 1, UINT32_MAX, 0);
      offer(j, 4, B, M / 4);
      offer(j, 8, A, 0);  // zero mass never participates in duplicate checks
      offer(j, Slots - 1, A, M / 2);
    }
    if (vk == 5) offer(4, Slots - 1, D, M);  // packet present, no draft to verify
  }
  int bonus() const {
    const uint32_t t = philox(seed, offset, vk - 1, 0).x >> 9;
    return t < M / 2 ? A : (t < 3 * M / 4 ? B : C);
  }
};

struct Output {
  int32_t count, guard, tokens[7];
  template <int Slots>
  void expect(const TestInput<Slots>& in, int n, int last, int line) const {
    const auto trial = static_cast<unsigned long long>(in.seed - seed0);
    if (count != n) {
      fail("line %d vk=%d seed+%llu count=%d want=%d", line, in.vk, trial, count, n);
    }
    for (int j = 0; j < in.vk; ++j) {
      const int want = j >= n ? -1 : (j + 1 == n ? last : in.draft[j + 1]);
      if (tokens[j] != want) {
        fail("line %d vk=%d seed+%llu slot=%d got=%d want=%d", line, in.vk,
             trial, j, tokens[j], want);
      }
    }
  }
};

enum class Mode { Packed, Split, Stock };
template <int Slots>
struct Fixture {
  using Input = TestInput<Slots>;
  struct Storage { Input in; Output out; };
  OnecatSession session{};
  OnecatStream stream{};
  Storage* dev;
  Fixture() {
    OK(onecat_session_create(0, &session));
    stream = onecat_session_compute_stream(session);
    void* ptr = nullptr;
    OK(onecat_vram_alloc(session, sizeof(Storage), &ptr));
    dev = static_cast<Storage*>(ptr);
  }
  ~Fixture() {
    onecat_vram_free(session, dev);
    onecat_session_destroy(session);
  }
  const uint32_t* proposal() const { return dev->in.proposal[0][0]; }
  OnecatStatus sample(const Desc* d, const uint32_t* q) const {
    static_assert(Slots == 16 || Slots == 32);
    if constexpr (Slots == 32) {
      return onecat_spec_rejection_sample_sparse_wide(d, q, stream);
    }
    return onecat_spec_rejection_sample_sparse(d, q, stream);
  }
  Desc desc(const Input& in, Mode mode = Mode::Packed) const {
    Desc d{};
    if (mode == Mode::Split) {
      d.gathered_vals = dev->in.vals;
      d.gathered_ids = dev->in.ids;
    } else {
      d.gathered_packed = dev->in.packed;
    }
    d.draft_tokens = dev->in.draft;
    d.temperatures = &dev->in.temperature;
    d.top_ps = &dev->in.top_p;
    d.top_ks = &dev->in.top_k;
    d.min_ps = &dev->in.min_p;
    d.seeds = &dev->in.seed;
    d.step_offset = in.offset;
    d.num_seqs = 1;
    d.tp_size = 4;
    d.k = K;
    d.draft_row_stride = d.verify_k = in.vk;
    d.draft_col_offset = 1;
    d.out_accepted_counts = &dev->out.count;
    d.out_accepted_tokens = dev->out.tokens;
    return d;
  }
  Output run(const Input& in, Mode mode = Mode::Packed, OnecatGraphCache graph = nullptr) {
    OK(onecat_memcpy_h2d_async(&dev->in, &in, sizeof(in), stream));
    OK(onecat_memset_async(&dev->out, 0x55, sizeof(Output), stream));
    const auto d = desc(in, mode);
    if (graph) {
      OK(onecat_graph_launch(graph, 1, stream));
    } else if (mode == Mode::Stock) {
      OK(onecat_spec_rejection_sample_topk(&d, stream));
    } else {
      OK(sample(&d, proposal()));
    }
    Output out;
    OK(onecat_memcpy_d2h_async(&out, &dev->out, sizeof(out), stream));
    OK(onecat_stream_sync(stream));
    if (out.guard != poison) fail("count overrun");
    for (int j = in.vk; j < 7; ++j) if (out.tokens[j] != poison) fail("token overrun");
    return out;
  }
};

void distribution(Fixture<16>& f) {
  // Q = (1/4, 1/2, 1/4). Only B can reject, and only A has positive P-Q.
  // Check every conditional outcome, not just the resulting marginal.
  int na = 0, nb = 0, nc = 0, accepted = 0;
  for (int vk : {5, 6}) {
    TestInput<16> in(vk);
    if (vk == 5) in.offset = 0;
    in.reset_q(0, B);
    in.offer(0, 0, A, M / 4);
    in.offer(0, 1, B, M / 2);
    in.offer(0, 15, C, M / 4);
    for (int i = 0; i < 2048; ++i) {
      in.seed = seed0 + i + (vk - 5) * 2048;
      const uint32_t q = philox(in.seed, in.offset, 0, 1).x >> 9;
      in.draft[1] = q < M / 4 ? A : (q < 3 * M / 4 ? B : C);
      const bool keep = in.draft[1] != B ||
                        philox(in.seed, in.offset, 0, 0).x < 0x80000000u;
      const Output out = f.run(in, vk == 5 ? Mode::Split : Mode::Packed);
      out.expect(in, keep ? vk : 1, keep ? in.bonus() : A, __LINE__);
      na += out.tokens[0] == A;
      nb += out.tokens[0] == B;
      nc += out.tokens[0] == C;
      accepted += out.count == vk;
    }
  }
  std::printf("sparse Q: A/B/C=%d/%d/%d accepted=%d of 4096\n", na, nb, nc, accepted);
  if (std::abs(na - 2048) > 128 || std::abs(nb - 1024) > 128 ||
      std::abs(nc - 1024) > 128 || std::abs(accepted - 3072) > 128) fail("bad marginal");
}

void distribution(Fixture<32>& f) {
  // At the last draft, P is uniform over 64 IDs spanning all four ranks.
  // Q is uniform over the 32 even bins. Accept with probability 1/2; the
  // residual must cover exactly the odd bins, not just exclude the draft.
  auto id = [](int bin) { return (bin / 16) * shard + bin; };
  int bins[K]{}, accepted = 0;
  for (int vk : {5, 6}) {
    TestInput<32> in(vk);
    if (vk == 5) {
      in.offset = 0;
      in.draft[5] = -1;  // Q[4] is valid but the bonus has no draft
    }
    const int j = vk - 2;
    in.clear_target(j);
    for (int i = 0; i < K; ++i) in.set(i / 16, j, i % 16, id(i), 0.f);
    for (int i = 0; i < 32; ++i) in.offer(j, i, id(2 * i), M / 32);
    for (int i = 0; i < 2048; ++i) {
      in.seed = seed0 + i + (vk - 5) * 2048;
      const uint32_t ticket = philox(in.seed, in.offset, j, 1).x >> 9;
      in.draft[j + 1] = id(2 * (ticket / (M / 32)));
      const Words w = philox(in.seed, in.offset, j, 0);
      const bool keep = w.x < 0x80000000u;
      const int correction = id(2 * (w.y >> 27) + 1);
      const Output out = f.run(in, vk == 5 ? Mode::Split : Mode::Packed);
      out.expect(in, keep ? vk : j + 1, keep ? in.bonus() : correction, __LINE__);
      ++bins[out.tokens[j] % shard];
      accepted += out.count == vk;
    }
  }
  std::printf("wide Q: accepted=%d of 4096\n", accepted);
  if (std::abs(accepted - 2048) > 128) fail("bad wide acceptance");
  for (int i = 0; i < K; ++i) {
    if (std::abs(bins[i] - 64) > 48) fail("wide bin %d: %d", i, bins[i]);
  }
}

template <int Slots>
void integer_edges(Fixture<Slots>& f) {
  TestInput<Slots> in(6);
  constexpr int base = Slots - 16;  // repeat the retry vectors in the high half
  // Conditional draft outside support: subtract Q(A) and Q(C) even though
  // neither was drafted. The correction is uniform on A and B, driven by y.
  in.reset_q(2, D);
  in.offer(2, base, D, M / 2);
  in.offer(2, base + 3, A, M / 4);
  in.offer(2, base + 9, C, M / 4);
  for (int i = 0; i < 64; ++i) {
    in.seed = seed0 + i;
    const int correction = philox(in.seed, step, 2, 0).y < 0x80000000u ? A : B;
    f.run(in).expect(in, 3, correction, __LINE__);
  }

  // x=2303145376. For these adjacent bounds the accepted multiply-high
  // integer is exactly P(B)-1, then P(B). The comparison must be strict.
  in.seed = seed0;
  for (uint32_t b : {3910825u, 3910826u}) {
    in.reset_q(2, B);
    in.offer(2, base, B, b);
    in.offer(2, base + 1, D, M - b);
    const bool keep = b == 3910825u;
    f.run(in).expect(in, keep ? 6 : 3, keep ? in.bonus() : A, __LINE__);
  }

  // Non-power-of-two bounds. These vectors force a discarded x and a
  // discarded y, respectively. Using the biased initial high product OR
  // retrying with PP0's domain 1 instead of domain 2 flips each outcome.
  in.reset_q(2, B);
  in.offer(2, base, A, 123457);
  in.offer(2, base + 1, B, 6300123);
  in.offer(2, base + 2, D, M - 123457 - 6300123);
  in.seed = seed0 + 2628;  // x: 4773953 -> 164888; accept
  f.run(in).expect(in, 6, in.bonus(), __LINE__);
  in.seed = seed0 + 23625;  // y: 359825 -> 5025441; correct to C
  f.run(in).expect(in, 3, C, __LINE__);
}

template <int Slots>
void cdf_edges(Fixture<Slots>& f) {
  using Input = TestInput<Slots>;
  // Equal logits avoid any host/device exp approximation. At n=3, the
  // second prefix hits a midpoint exactly. At 10 and 12, the prefix before
  // a tiny positive final bin overshoots/undershoots by one ticket.
  for (int n : {3, 10, 12, 14}) {
    Input in(5);
    in.clear_target(0);
    float prefix = 0;
    uint32_t prev = 0, p[15]{};
    for (int i = 0; i <= n; ++i) {
      in.set(0, 0, i, i, i == n ? -80.f : 0.f);
      if (i < n) prefix += 1.f / float(n);
      const uint32_t end = i == n ? M : std::min(
          M, uint32_t(std::floor(double(prefix) * M + 0.5)));
      p[i] = end - prev;
      prev = end;
    }
    // Move exactly one ticket from each positive P bin to an outside draft.
    // Any error in that bin's discrete mass changes its deterministic repair.
    for (int take = 0; take <= n; ++take) {
      if (!p[take]) continue;
      in.reset_q(0, D);
      for (int i = 0; i <= n; ++i) in.offer(0, i, i, p[i] - (i == take));
      in.offer(0, Slots - 1, D, 1);
      f.run(in).expect(in, 1, take, __LINE__);
    }
    if (n == 12) {
      // The same one-ticket tail now belongs to ID 11: the tiny weight
      // underflows to zero during normalization, not a categorical bin.
      in.set(0, 0, n, n, -103.f);
      in.reset_q(0, D);
      for (int i = 0; i < n; ++i) in.offer(0, i, i, p[i]);
      in.offer(0, Slots - 1, D, 1);
      f.run(in).expect(in, 1, n - 1, __LINE__);
    }
  }

  // All 256 local candidates tie. Only global IDs 0..63 survive; the
  // proposal covers 0..14 and rank 1's first ID. The y draw selects ID 63.
  Input in(6);
  in.seed += 168;
  for (int r = 0; r < 4; ++r) {
    for (int i = 0; i < K; ++i) in.set(r, 0, i, shard * r + i, 0.f);
  }
  in.reset_q(0, shard);
  for (int i = 0; i < 15; ++i) in.offer(0, i, i, M / K);
  in.offer(0, Slots - 1, shard, 49 * M / K);
  f.run(in).expect(in, 1, 63, __LINE__);

  if constexpr (Slots == 32) {
    // The only residual ticket belongs to a different upper-half slot each
    // time, including the very last (ID, mass) pair in the five-row packet.
    Input tail(6);
    tail.clear_target(4);
    tail.reset_q(4, D);
    tail.offer(4, 0, D, 1);
    for (int i = 0; i < 16; ++i) tail.set(0, 4, i, i, 0.f);
    for (int take = 0; take < 16; ++take) {
      for (int i = 0; i < 16; ++i) tail.offer(4, 16 + i, i, M / 16 - (i == take));
      f.run(tail).expect(tail, 5, take, __LINE__);
    }
  }
}

template <int Slots>
void delta_parity(Fixture<Slots>& f) {
  using Input = TestInput<Slots>;
  for (int vk : {5, 6}) {
    Input in(vk);
    for (int i = 0; i < 128; ++i) {
      in.seed = seed0 + i;
      for (int j = 0; j < vk - 1; ++j) {
        const int draft = (i % 4 == 0 && j == 1) ? D : A;
        in.reset_q(j, draft);
        in.offer(j, Slots - 1, draft, M);
      }
      const Output old = f.run(in, Mode::Stock);
      if (old.count < 1 || old.count > vk) fail("bad stock count");
      const Output got = f.run(in);
      if (old.count != got.count || !std::equal(old.tokens, old.tokens + vk, got.tokens)) {
        fail("delta parity vk=%d trial=%d", vk, i);
      }
    }
  }

  // Non-delta prefix, delta last draft. The stock y selects ID 1; taking
  // the integer retry path on this one-hot row would select ID 3 instead.
  Input mixed(6);
  mixed.seed += 2021;
  mixed.clear_target(4);
  for (int i = 0; i < 4; ++i) mixed.set(0, 4, i, i, 0.f);
  mixed.reset_q(4, 0);
  mixed.offer(4, 0, 0, M);
  f.run(mixed).expect(mixed, 5, 1, __LINE__);
}

template <int Slots>
void invalid(Fixture<Slots>& f) {
  using Input = TestInput<Slots>;
  const Desc d = f.desc(Input(6));
  auto reject = [&](const Desc* p, const uint32_t* q) {
    if (f.sample(p, q) != ONECAT_ERR_INVALID_ARG) fail("invalid host descriptor admitted");
  };
  reject(nullptr, f.proposal());
  reject(&d, nullptr);
  auto field = [&](auto member, auto value) {
    Desc bad = d;
    bad.*member = value;
    reject(&bad, f.proposal());
  };
  field(&Desc::num_seqs, 2);
  field(&Desc::tp_size, 1);
  field(&Desc::k, 63);
  for (int vk : {4, 7}) {
    Desc bad = d;
    bad.verify_k = bad.draft_row_stride = vk;
    reject(&bad, f.proposal());
  }
  field(&Desc::draft_row_stride, 0);
  field(&Desc::draft_col_offset, 0);
  field(&Desc::draft_probs, d.temperatures);
  field(&Desc::out_accepted_logprobs, &f.dev->in.temperature);
  field(&Desc::gathered_packed, nullptr);
  field(&Desc::draft_tokens, nullptr);
  field(&Desc::seeds, nullptr);
  field(&Desc::temperatures, nullptr);
  field(&Desc::top_ks, nullptr);
  field(&Desc::top_ps, nullptr);
  field(&Desc::min_ps, nullptr);
  field(&Desc::out_accepted_counts, nullptr);
  field(&Desc::out_accepted_tokens, nullptr);

  auto bad = [&](auto change, int line) {
    Input in(6);
    change(in);
    f.run(in).expect(in, -1, -1, line);
  };
  bad([](Input& x) { x.temperature = NAN; }, __LINE__);
  bad([](Input& x) { x.top_p = 0x1.fffffep-1f; }, __LINE__);
  bad([](Input& x) { x.top_k = 0; }, __LINE__);
  bad([](Input& x) { x.min_p = 0.01f; }, __LINE__);
  bad([](Input& x) { x.offer(0, 0, C, M / 4 - 1); }, __LINE__);
  bad([](Input& x) { x.offer(0, 0, C, M / 4 + 1); }, __LINE__);
  bad([](Input& x) { x.offer(0, 2, 1, UINT32_MAX); x.offer(0, 3, 2, 1); }, __LINE__);
  bad([](Input& x) { x.offer(0, 0, UINT32_MAX, M / 4); }, __LINE__);
  bad([](Input& x) { x.offer(0, 0, B, M / 4); }, __LINE__);
  bad([](Input& x) { x.draft[1] = -1; }, __LINE__);
  bad([](Input& x) { x.draft[1] = D; x.offer(0, 5, D, 0); }, __LINE__);
  bad([](Input& x) { x.reset_q(2, A); x.offer(2, 4, B, M); }, __LINE__);
  bad([](Input& x) { x.clear_target(5); }, __LINE__);
  bad([](Input& x) { x.set(0, 2, 1, B, -3.f); }, __LINE__);
  bad([](Input& x) { x.set(1, 0, 0, D, NAN); }, __LINE__);
  bad([](Input& x) { x.set(1, 0, 0, -2, 0.f); }, __LINE__);
  if constexpr (Slots == 32) {
    // Row 4 drafts B. Keep its mass valid while corrupting the final pair.
    bad([](Input& x) { x.offer(4, 31, C, M / 2); }, __LINE__);  // duplicates slot 0
    bad([](Input& x) { x.offer(4, 16, A, 1); x.offer(4, 31, A, M / 2 - 1); }, __LINE__);
    bad([](Input& x) { x.offer(4, 31, 0x80000000u, M / 2); }, __LINE__);
    bad([](Input& x) { x.offer(4, 31, A, M / 2 + 1); }, __LINE__);
    // A 32-bit sum alone would wrap to exactly M.
    bad([](Input& x) { x.offer(4, 30, D, M / 2 + 1); x.offer(4, 31, A, UINT32_MAX); }, __LINE__);
    bad([](Input& x) { x.draft[5] = D; x.offer(4, 30, D, 0); }, __LINE__);
  }
  Input short_verify(5);
  short_verify.offer(4, Slots - 1, D, M - 1);
  f.run(short_verify).expect(short_verify, -1, -1, __LINE__);
}

template <int Slots>
void replay(Fixture<Slots>& f) {
  using Input = TestInput<Slots>;
  Input in(6);
  const auto d = f.desc(in);
  OnecatGraphCache graph{};
  OK(onecat_graph_cache_create(f.session, &graph));
  OK(onecat_graph_begin_capture(graph, f.stream));
  OK(f.sample(&d, f.proposal()));
  OK(onecat_graph_end_capture(graph, 1, f.stream));
  f.run(in, Mode::Packed, graph).expect(in, 6, in.bonus(), __LINE__);
  in.reset_q(0, D);
  in.offer(0, 0, D, M / 2);
  in.offer(0, 1, B, M / 4);
  in.offer(0, 2, C, M / 4);
  f.run(in, Mode::Packed, graph).expect(in, 1, A, __LINE__);
  in.reset_q(4, B);  // invalid even behind the first rejection
  f.run(in, Mode::Packed, graph).expect(in, -1, -1, __LINE__);
  in = Input(6);
  in.seed += 2;  // changes the expected bonus from B to C
  f.run(in, Mode::Packed, graph).expect(in, 6, in.bonus(), __LINE__);
  onecat_graph_cache_destroy(graph);
}

template <int Slots>
void run_suite() {
  Fixture<Slots> f;
  distribution(f);
  integer_edges(f);
  cdf_edges(f);
  delta_parity(f);
  invalid(f);
  replay(f);
}
}  // namespace

int main() {
  int32_t count = 0;
  OK(onecat_device_count(&count));
  OnecatDeviceInfo info{};
  if (count) OK(onecat_device_query(0, &info));
  if (info.sm_major != 7 || info.sm_minor != 0) {
    std::puts("[SKIP] test_sparse_q requires an SM70 GPU");
    return 77;
  }
  run_suite<16>();
  run_suite<32>();
  std::puts("[PASS] test_sparse_q: TP4 verify 5/6, exact 16/32-slot sparse rejection, "
            "delta and graph replay");
  return EXIT_SUCCESS;
}

// SPDX-License-Identifier: Apache-2.0
// Public MLA ABI: paged FP16 vs slot windows and four FP16 stripes on device 0.
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr int kHeads = 16, kDim = 512, kIdxHeads = 8, kIdxDim = 128;
constexpr int kPage = 16, kPages = 84, kMaxPos = kPages * kPage;
constexpr int kBlocks = 2 * kPages + 2;  // Leave both end pages untouched.
constexpr int kWindow = 128, kStride = kWindow + 515, kSlots = 5, kTop = 37;
constexpr int kSlot[] = {3, 1, kSlots - 1, -1};
OnecatSession session;
OnecatStream stream;

void check(OnecatStatus status, const char* call, int line) {
  if (status == ONECAT_OK) return;
  std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", line, call,
               onecat_last_error());
  std::exit(EXIT_FAILURE);
}
#define CHECK_OK(call) check((call), #call, __LINE__)
#define REQUIRE(expr)                                               \
  do {                                                              \
    if (!(expr)) {                                                  \
      std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #expr); \
      std::exit(EXIT_FAILURE);                                      \
    }                                                               \
  } while (0)

template <typename T>
struct Buffer {
  std::vector<T> h;
  T* d;
  explicit Buffer(size_t n, T value = T(0)) : h(n, value) {
    void* p = nullptr;
    CHECK_OK(onecat_vram_alloc(session, bytes(), &p));
    d = static_cast<T*>(p);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { onecat_vram_free(session, d); }
  size_t bytes() const { return h.size() * sizeof(T); }
  void upload() const {
    CHECK_OK(onecat_memcpy_h2d_async(d, h.data(), bytes(), stream));
  }
  void poison() const { CHECK_OK(onecat_memset_async(d, 0xff, bytes(), stream)); }
  std::vector<T> read() const {
    std::vector<T> v(h.size());
    CHECK_OK(onecat_memcpy_d2h_async(v.data(), d, bytes(), stream));
    CHECK_OK(onecat_stream_sync(stream));
    return v;
  }
  void expect(const char* name, const std::vector<T>& want) const {
    const auto got = read();
    REQUIRE(got.size() == want.size());
    // Only addresses change, not the arithmetic or reduction order.
    for (size_t i = 0; i < got.size(); ++i) {
      if (std::isfinite(float(got[i])) &&
          std::memcmp(&got[i], &want[i], sizeof(T)) == 0) continue;
      std::fprintf(stderr, "[FAIL] %s[%zu]: got %a want %a\n", name, i,
                   float(got[i]), float(want[i]));
      std::exit(EXIT_FAILURE);
    }
  }
};

// The host mirrors start and stay poisoned wherever no write is expected.
struct Cache : Buffer<half> {
  Cache(int n) : Buffer<half>(n, __float2half(-17.f)) { upload(); }
  void store(int row, const half* src, int dim, const float* cs) {
    half* dst = h.data() + row * dim;
    std::copy_n(src, dim - 64, dst);
    // All input tails are +/-1, so both products are exact even without FMA.
    for (int i = 0; i < 32; ++i) {
      const int d = dim - 64 + 2 * i;
      const float a = __half2float(src[d]), b = __half2float(src[d + 1]);
      dst[d] = __float2half(a * cs[i] - b * cs[i + 32]);
      dst[d + 1] = __float2half(a * cs[i + 32] + b * cs[i]);
    }
  }
};

struct History {
  Cache paged, peer[4];
  OnecatMlaHistory layout{};
  History(int n, int reader) : paged(n), peer{n / 4, n / 4, n / 4, n / 4} {
    layout.shards = 4;
    layout.rank = reader;
    layout.blocks = kBlocks;
    for (int r = 0; r < 4; ++r) {
      layout.peers[r] = reinterpret_cast<uintptr_t>(peer[r].d);
    }
  }
  const half* local(bool striped) const {
    return striped ? peer[layout.rank].d : paged.d;
  }
  void store(int row, const half* src, int dim, const float* cs) {
    paged.store(row, src, dim, cs);
    peer[row % 4].store(row / 4, src, dim, cs);
  }
  void write(OnecatPagedLatentWriteDesc w, bool striped) const {
    if (striped) w.history = layout;
    for (int r = 0; r < (striped ? 4 : 1); ++r) {
      w.history.rank = r;
      w.kv_cache_fp16 = striped ? peer[r].d : paged.d;
      CHECK_OK(onecat_attn_paged_latent_write_fp16(&w, stream));
    }
  }
  void verify(const char* label) const {
    paged.expect(label, paged.h);
    for (const auto& p : peer) p.expect(label, p.h);
  }
};

int page(int request, int logical) {
  // 37 is coprime to 2*kPages. Neither sequence owns contiguous pages.
  return 1 + (37 * (2 * logical + request) + 11) % (2 * kPages);
}

// Strict scores select the newest keys for A and the oldest for B.
float tag(int request, int pos) {
  return float(request ? 2000 - pos : pos + 1) / 1024;
}

struct Result {
  Buffer<half> q, out, inverse, scores;
  Buffer<float> scores32;
  Buffer<int32_t> top;
  Result(int n, int cols)
      : q(n * kHeads * kDim), out(q.h.size()), inverse(q.h.size()),
        scores(n * cols), scores32(n * cols), top(n * kTop) {}
  void reset() const {
    q.upload();
    out.poison();
    inverse.poison();
    scores.poison();
    scores32.poison();
    top.poison();
  }
};

void check_results(const Result& ref, const Result& test, int ratio,
                   bool reversed, const std::vector<int32_t>& seq,
                   const std::vector<int32_t>& pos) {
  const int n = int(pos.size()), cols = int(ref.scores.h.size()) / n;
  const auto q = ref.q.read();
  const auto scores = ref.scores.read();
  const auto scores32 = ref.scores32.read();
  const auto top = ref.top.read();
  const auto out = ref.out.read();
  const auto inverse = ref.inverse.read();
  test.q.expect("prepared Q", q);
  test.scores.expect("index FP16", scores);
  test.scores32.expect("index FP32", scores32);
  test.top.expect("top-k", top);
  test.out.expect("attention", out);
  test.inverse.expect("inverse RoPE attention", inverse);

  for (int i = 0; i < n; ++i) {
    const bool live = seq[i] < 2;
    const int id = seq[i] ^ int(reversed), len = pos[i] + 1;
    const int visible = live ? len / ratio : 0;
    REQUIRE(std::fabs(__half2float(q[(i * kHeads + 1) * kDim])) == .25f);
    for (int j = 0; j < cols; ++j) {
      const float want = j < visible ? tag(id, (j + 1) * ratio - 1) : 0.f;
      REQUIRE(scores32[i * cols + j] == want);
      REQUIRE(__half2float(scores[i * cols + j]) == want);
    }
    const int used = std::min(visible, kTop), first = id ? 0 : visible - used;
    bool seen[kTop]{};
    int counts[5] = {0, 0, 0, 0, live ? std::min(len, kWindow) : 0};
    for (int j = 0; live && j < kTop; ++j) {
      const int col = top[i * kTop + j];
      if (j >= used) {
        REQUIRE(col == -1);
      } else {
        REQUIRE(col >= first && col < first + used && !seen[col - first]);
        seen[col - first] = true;
        ++counts[col % 4];
      }
    }
    // Head 0 and sink have zero logits. These five value lanes count the
    // four stripes and the window even if BOTH paths drop the same peer.
    for (int h = 0; h < kHeads; ++h) {
      const half* y = out.data() + (i * kHeads + h) * kDim;
      // Fused inverse emits [2, tokens, 8, 512], with the same non-RoPE prefix.
      const half* z = inverse.data() + ((h / 8 * n + i) * 8 + h % 8) * kDim;
      REQUIRE(std::memcmp(y, z, (kDim - 64) * sizeof(half)) == 0);
      REQUIRE((__half2float(y[4]) > 0.f) == live);
      if (!live) {
        for (int d = 0; d < kDim; ++d) {
          REQUIRE(__half2float(y[d]) == 0.f && __half2float(z[d]) == 0.f);
        }
      } else if (h == 0) {
        for (int d = 0; d < 5; ++d) {
          const float want = float(counts[d]) / (1 + counts[4] + used);
          REQUIRE(std::fabs(__half2float(y[d]) - want) < 5e-4f);
        }
      }
    }
  }
}

void run(int ratio) {
  const int cols = kMaxPos / ratio + 3;  // Non-tile-aligned score tail.
  Cache paged(kBlocks * kPage * kDim), ring(kSlots * kStride * kDim);
  History latent(kBlocks * kPage / ratio * kDim, ratio - 1);
  History index(kBlocks * kPage / ratio * kIdxDim, ratio + 1);
  Buffer<half> norm(kDim, __float2half(1.f));
  std::fill_n(norm.h.begin(), 4, __float2half(0.f));
  norm.upload();
  Buffer<float> rope(kMaxPos * 64), yarn(kMaxPos * 64), sink(kHeads);
  CHECK_OK(onecat_rope_init_cache(rope.d, kMaxPos, false, stream));
  CHECK_OK(onecat_rope_init_cache(yarn.d, kMaxPos, true, stream));
  rope.h = rope.read();
  yarn.h = yarn.read();
  // At position one the first sine is sin(1), but the next frequencies differ.
  REQUIRE(rope.h[0] == 1.f && rope.h[96] > .8f && rope.h[97] != yarn.h[97]);
  sink.upload();
  // At most 16 tokens x ceil((128+37)/32) chunks of [16,512] FP16 + m,l.
  Buffer<uint8_t> workspace(2u << 20);
  std::minstd_rand rng(42);
  auto sign = [&] { return (rng() & 1) ? 1.f : -1.f; };
  int next[2]{};

  auto step = [&](int a, int b, bool reversed, int rounds = 1) {
    const int n = a + b + 2;
    REQUIRE(kWindow + n <= kStride);
    Buffer<int32_t> table(4 * kPages, -1), slots(4), seq(n), pos(n);
    Buffer<half> raw(n * kDim), comp(n * kDim), key(n * kIdxDim);
    Buffer<float> step_win(n * 64), step_comp(2 * n * 64);
    Buffer<half> qi(n * kIdxHeads * kIdxDim);
    Buffer<float> weights(n * kIdxHeads, 1.f / 256);
    // Score the unrotated half of each index key; check its tail separately
    // in the physical cache oracle. Four positive heads survive the ReLU.
    for (size_t i = 0; i < qi.h.size(); ++i) {
      if (i % kIdxDim < 64) qi.h[i] = __float2half(i / kIdxDim % 2 ? -1.f : 1.f);
    }
    qi.upload();
    weights.upload();
    Result ref(n, cols), test(n, cols);
    OnecatGraphCache graph = nullptr;
    if (rounds > 1) CHECK_OK(onecat_graph_cache_create(session, &graph));

    auto launch = [&](Result& y, bool striped) {
      if (striped) {
        CHECK_OK(onecat_rope_init_step(step_win.d, step_comp.d, pos.d, n, stream));
      }
      const int limit = striped ? ONECAT_MLA_ROPE_STEP : kMaxPos;
      const OnecatMlaWindow window = striped
          ? OnecatMlaWindow{slots.d, kStride, kSlots} : OnecatMlaWindow{};
      half* win = striped ? ring.d : paged.d;
      OnecatMlaPrepDesc prep{y.q.d, raw.d, norm.d, win,
                             striped ? step_win.d : rope.d,
                             striped ? nullptr : table.d, seq.d, pos.d, n,
                             kHeads, kDim, kPages, kPage, limit, 1e-6f, window};
      CHECK_OK(onecat_attn_mla_prep_fp16(&prep, stream));
      OnecatRopeTailDesc tail{comp.d, striped ? step_comp.d : yarn.d, pos.d,
                             n, 1, kDim, limit, 1 - ratio, false};
      CHECK_OK(onecat_rope_apply_tail64_fp16(&tail, stream));
      tail.x_inout = key.d;
      tail.head_dim = kIdxDim;
      CHECK_OK(onecat_rope_apply_tail64_fp16(&tail, stream));
      OnecatPagedLatentWriteDesc w{comp.d, nullptr, table.d, seq.d, pos.d,
                                   n, kPages, kPage, ratio, kDim, {}};
      latent.write(w, striped);
      w.src_fp16 = key.d;
      w.dim = kIdxDim;
      index.write(w, striped);

      OnecatMlaIndexPartialDesc idx{
          qi.d, index.local(striped), weights.d, table.d, seq.d, pos.d,
          y.scores32.d, n, kIdxHeads, kPage / ratio,
          kPages, ratio, cols, striped ? index.layout : OnecatMlaHistory{}};
      CHECK_OK(onecat_attn_mla_index_score_partial(session, &idx, stream));
      idx.out_scores = y.scores.d;
      CHECK_OK(onecat_attn_mla_index_score_partial_fp16(session, &idx, stream));
      OnecatMlaTopkCausalDesc top{y.scores.d, pos.d, y.top.d, n, ratio,
                                 cols, kMaxPos / ratio, kTop};
      CHECK_OK(onecat_attn_mla_index_topk_causal_fp16(&top, stream));

      if (n <= 16) workspace.poison();  // Never reuse the other path's splits.
      OnecatMlaAttnDesc attn{};
      attn.q_fp16 = y.q.d;
      attn.win_cache_fp16 = win;
      attn.comp_cache_fp16 = latent.local(striped);
      attn.block_table = table.d;
      attn.token_to_seq = seq.d;
      attn.positions = pos.d;
      attn.topk_indices = y.top.d;
      attn.attn_sink_fp32 = sink.d;
      attn.cos_sin_cache = prep.cos_sin_cache;
      attn.max_position = limit;
      attn.out_fp16 = y.out.d;
      attn.workspace = workspace.d;
      attn.workspace_bytes = workspace.bytes();
      attn.num_tokens = n;
      attn.num_q_heads = kHeads;
      attn.head_dim = kDim;
      attn.max_blocks_per_seq = kPages;
      attn.block_size = kPage;
      attn.ratio = ratio;
      attn.window_size = kWindow;
      attn.topk = kTop;
      attn.softmax_scale = 1.f / std::sqrt(float(kDim));
      if (striped) attn.history = latent.layout;
      attn.window = window;
      CHECK_OK(onecat_attn_mla_fp16(session, &attn, stream));
      if (n <= 16) workspace.poison();
      attn.out_fp16 = y.inverse.d;
      CHECK_OK(onecat_attn_mla_invrope_fp16(session, &attn, stream));
    };

    for (int round = 0; round < rounds; ++round, reversed = !reversed) {
      std::printf("MLA ratio=%d A=%d+%d B=%d+%d reversed=%d replay=%d\n",
                  ratio, next[0], a, next[1], b, int(reversed), round);
      int t = 0;
      for (int s = 0; s < 4; ++s) {
        const int id = s < 2 ? s ^ int(reversed) : s;
        slots.h[s] = kSlot[id];
        // Positive-position padding with the reserved slot and the target's
        // negative sentinel. Both page tables contain holes, even for writes.
        if (s < 2) {
          for (int j = 0; j < kPages; ++j) table.h[s * kPages + j] = page(id, j);
        }
        const int count = s < 2 ? (id ? b : a) : 1;
        for (int j = 0; j < count; ++j, ++t) {
          seq.h[t] = s;
          const int p = pos.h[t] = s < 2 ? next[id]++ : 2 * s + 1;
          REQUIRE(p < kMaxPos);
          const float* cs = rope.h.data() + p * 64;
          std::copy_n(cs, 64, step_win.h.data() + t * 64);
          for (int plane = 0; plane < 2; ++plane) {
            std::copy_n(yarn.h.data() + std::max(0, p - plane) * 64, 64,
                        step_comp.h.data() + (plane * n + t) * 64);
          }
          half* x = raw.h.data() + t * kDim;
          half* v = comp.h.data() + t * kDim;
          half* k = key.h.data() + t * kIdxDim;
          for (int d = 0; d < kDim; ++d) {
            x[d] = __float2half(d < 5 ? 1.f : sign());
            v[d] = __float2half(d < 5 ? float(d == p / ratio % 4) : sign());
          }
          // Each +/- pair in the scored prefix averages to the exact tag.
          for (int d = 0; d < kIdxDim; ++d) {
            const float delta = (d % 2 ? 1.f : -1.f) / 1024;
            k[d] = __float2half(d < 64 ? tag(id, p) + delta : sign());
          }
          if (s >= 2) continue;
          const int row = page(id, p / kPage) * kPage + p % kPage;
          // Unit RMS rounds back to +/-1, except the four zero norm weights.
          half win[kDim];
          std::copy_n(x, kDim, win);
          std::fill_n(win, 4, __float2half(0.f));
          paged.store(row, win, kDim, cs);
          ring.store(kSlot[id] * kStride + p % kStride, win, kDim, cs);
          if ((p + 1) % ratio == 0) {
            const float* compressed = yarn.h.data() + (p + 1 - ratio) * 64;
            latent.store(row / ratio, v, kDim, compressed);
            index.store(row / ratio, k, kIdxDim, compressed);
          }
        }
      }
      for (size_t i = 0; i < ref.q.h.size(); ++i) {
        ref.q.h[i] = __float2half(i / kDim % kHeads ? sign() * .25f : 0.f);
      }
      test.q.h = ref.q.h;
      table.upload();
      slots.upload();
      seq.upload();
      pos.upload();
      raw.upload();
      ref.reset();
      test.reset();
      comp.upload();
      key.upload();
      launch(ref, false);
      // Restore both in-place tail inputs before the striped run or replay.
      comp.upload();
      key.upload();
      step_win.poison();
      step_comp.poison();
      if (round == 0) launch(test, true);
      else CHECK_OK(onecat_graph_launch(graph, 1, stream));

      step_win.expect("step window RoPE", step_win.h);
      step_comp.expect("step compressed RoPE", step_comp.h);
      paged.expect("paged window", paged.h);
      ring.expect("slot window", ring.h);
      latent.verify("latent cache");
      index.verify("index cache");
      check_results(ref, test, ratio, reversed, seq.h, pos.h);
      if (graph && round == 0) {
        // Warmed up and synchronized. Only capture the new path; refresh
        // positions, slots, tables and inputs in place before each replay.
        CHECK_OK(onecat_graph_begin_capture(graph, stream));
        launch(test, true);
        CHECK_OK(onecat_graph_end_capture(graph, 1, stream));
      }
    }
    if (graph) onecat_graph_cache_destroy(graph);
  };

  step(513, 0, false);
  step(0, 513, true);
  step(120, 136, false);  // B wraps in prefill.
  step(1, 1, true);       // Split-K HMMA decode, SIMT FP32 indexer.
  step(5, 5, false, 3);   // Verify; A crosses 643 on the first shuffled replay.
  step(421, 0, true);
  step(241, 53, false);   // A crosses 2*643 in a long chunk.
}

// One-row launches always use the original FP32 SIMT scorer. Compare every
// bit (including padding), not just the winning keys or a rounded FP16 score.
void verify_index(int rows, int ratio, int width, int live, int page_delta) {
  constexpr int blocks = 97, guard = 16;
  REQUIRE(rows >= 4 && rows <= 7 && (ratio == 1 || ratio == 2));
  const int page_rows = kPage / ratio, stripe = blocks * page_rows / 4 * kIdxDim;
  const int pages = (width + page_rows - 1) / page_rows + page_delta;
  const int cap = std::min(width, pages * page_rows);
  std::printf("MLA SIMT rows=%d ratio=%d width=%d cap=%d live=%d\n",
              rows, ratio, width, cap, live);
  Buffer<half> cache(4 * stripe), q(rows * kIdxHeads * kIdxDim);
  Buffer<float> w(rows * kIdxHeads), scores(rows * width + 2 * guard, -12345.f);
  Buffer<int32_t> table(2 * pages), seq(rows), pos(rows);
  std::fill(scores.h.begin() + guard, scores.h.end() - guard, NAN);
  OnecatMlaHistory h{};
  h.blocks = blocks;
  h.shards = 4;
  h.rank = (rows + ratio) % 4;
  for (int r = 0; r < 4; ++r) {
    h.peers[r] = reinterpret_cast<uintptr_t>(cache.d + r * stripe);
  }
  std::minstd_rand rng(179);
  auto sample = [&] { return float(int(rng() % 2049) - 1024) / 771.f; };
  for (auto& v : cache.h) v = __float2half(sample());
  for (auto& v : q.h) v = __float2half(sample());
  for (auto& v : w.h) v = sample();
  // A CPU-checkable first row tags the physical page and stripe. Remaining
  // queries use nontrivial dot products, signed weights and ReLU cancellation.
  std::fill_n(q.h.begin(), kIdxHeads * kIdxDim, __float2half(0.f));
  q.h[0] = __float2half(1.f);
  w.h[0] = 1.f;
  for (int i = 0; i < blocks * page_rows; ++i) {
    cache.h[i % 4 * stripe + i / 4 * kIdxDim] =
        __float2half(float(i / page_rows + 1) + float(i % page_rows) / 16);
  }
  cache.upload();
  q.upload();
  w.upload();
  OnecatMlaIndexPartialDesc idx{
      q.d, cache.d + h.rank * stripe, w.d, table.d, seq.d, pos.d,
      scores.d + guard, rows, kIdxHeads, page_rows, pages, ratio, width, h};
  OnecatGraphCache graph{};
  CHECK_OK(onecat_graph_cache_create(session, &graph));
  for (int gen = 0; gen < 5; ++gen) {
    for (int i = 0; i < 2 * pages; ++i) {
      const int pb = (i * 19 + (i / pages) * 7 + gen) % blocks;
      table.h[i] = i % 29 == 17 ? -1 : (i % 31 == 8 ? blocks : pb);
    }
    for (int i = 0; i < rows; ++i) {
      seq.h[i] = gen % 2;
      pos.h[i] = gen == 0 ? i : live - rows + i;
      if (gen == 2) {
        // Disjoint runs of seq 0, a negative sequence and decreasing lengths.
        const int ids[] = {0, 0, 1, 1, 0, -1, 0};
        const int lengths[] = {width + 13, 31, 513, 0, 5121, width, 32};
        seq.h[i] = ids[i];
        pos.h[i] = lengths[i] * ratio - 1;
      } else if (gen == 3) {
        const int lengths[] = {33, 0, 32, 31, 5120, 5121, 1};
        pos.h[i] = lengths[i] * ratio - 1;
      } else if (gen == 4) {
        seq.h[i] = -1;
      }
    }
    table.upload();
    seq.upload();
    pos.upload();
    scores.upload();
    for (int i = 0; i < rows; ++i) {
      auto one = idx;
      one.num_rows = 1;
      one.q_idx_fp16 = q.d + i * kIdxHeads * kIdxDim;
      one.q_weights_fp32 += i * kIdxHeads;
      one.token_to_seq += i;
      one.positions += i;
      one.out_scores = scores.d + guard + i * width;
      CHECK_OK(onecat_attn_mla_index_score_partial(session, &one, stream));
    }
    const auto expected = scores.read();
    for (int col = 0; col < width; ++col) {
      float tag = 0.f;
      if (seq.h[0] >= 0 && col < std::min(cap, (pos.h[0] + 1) / ratio)) {
        const int pb = table.h[seq.h[0] * pages + col / page_rows];
        if (pb >= 0 && pb < blocks) tag = float(pb + 1) + float(col % page_rows) / 16;
      }
      REQUIRE(expected[guard + col] == tag);
    }
    for (int i = 0; i < guard; ++i) {
      REQUIRE(expected[i] == -12345.f && expected[guard + rows * width + i] == -12345.f);
    }
    scores.upload();  // A missing write cannot inherit a correct reference value.
    if (gen == 0) {
      CHECK_OK(onecat_attn_mla_index_score_partial(session, &idx, stream));
      scores.expect("SIMT eager", expected);
      CHECK_OK(onecat_graph_begin_capture(graph, stream));
      CHECK_OK(onecat_attn_mla_index_score_partial(session, &idx, stream));
      CHECK_OK(onecat_graph_end_capture(graph, 1, stream));
    } else {
      CHECK_OK(onecat_graph_launch(graph, 1, stream));
      scores.expect("SIMT replay", expected);
    }
  }
  onecat_graph_cache_destroy(graph);
}
}  // namespace

int main() {
  REQUIRE(onecat_abi_version() == ONECAT_ABI_VERSION);
  CHECK_OK(onecat_session_create(0, &session));
  stream = onecat_session_compute_stream(session);
  REQUIRE(stream);
  for (int ratio : {1, 2}) {
    run(ratio);
    for (int rows : {4, 5, 6, 7}) verify_index(rows, ratio, 8192, 8192 * ratio, 0);
    verify_index(5, ratio, 8191, 8191 * ratio, 1);
    verify_index(6, ratio, 8193, 8193 * ratio, -1);
    verify_index(5, ratio, 65536 / ratio, 65216, 0);
    verify_index(6, ratio, 98304 / ratio, 65539, 0);
  }
  verify_index(5, 1, 1 << 20, (1 << 20) - 3, 0);
  onecat_session_destroy(session);
  std::puts("[PASS] MLA FP16 paged/striped layout and graph replay");
  return EXIT_SUCCESS;
}

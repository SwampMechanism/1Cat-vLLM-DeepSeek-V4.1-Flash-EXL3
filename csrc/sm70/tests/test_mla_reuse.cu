// SPDX-License-Identifier: Apache-2.0
// Single V100, public operators. Four local stripes and a persistent row/mask
// oracle for MLA. Two independent projections plus concat for grouped QPN8.
// No model, P2P, private kernels, or timing. Run without arguments for all cases.
#include "onecat/ops_attention.h"
#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#ifdef ONECAT_MLA_HIT2
#include "runtime/internal.hpp"  // Native stream for graph inspection only.
#endif

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
using Words = std::vector<uint16_t>;
using Ints = std::vector<int32_t>;
constexpr int H = 16, D = 512, W = 128, K = 512, Chunks = (W + K) / 32;
constexpr int Slots = 5, Stride = 1152, Cap = 262144, Pitch = Cap / 16 + 1;
constexpr size_t OutBytes = 16u << 20, Rows = 12u << 20;
constexpr size_t Masks = Rows + 6 * K * D * sizeof(uint16_t) + 256;
constexpr size_t Scratch = Chunks * H * (2 * sizeof(float) + D * sizeof(uint16_t));
static_assert(sizeof(OnecatMlaAttnDesc) == 208 && sizeof(OnecatGemmFp8Desc) == 80);
static_assert(6 * H * D * 2 <= Rows && Masks + 6 * Chunks * 4 <= OutBytes);
static_assert(Masks == 15728896 && 6 * Scratch == 1981440 && Chunks == 20);

char current_case[128] = "preflight";
[[noreturn]] void fail(int line, const char* what, const char* detail = "") {
  std::fprintf(stderr, "FAIL test_mla_reuse:%d [%s] %s %s\n", line, current_case, what, detail);
  std::exit(1);
}
#define CHECK(x) do { if (!(x)) fail(__LINE__, #x); } while (0)
#define OC(x) do { if ((x) != ONECAT_OK) fail(__LINE__, #x, onecat_last_error()); } while (0)
#define CU(x) do { const auto err_ = (x); if (err_ != cudaSuccess) \
    fail(__LINE__, #x, cudaGetErrorString(err_)); } while (0)

void same(const char* name, const void* ref, const void* got, size_t bytes) {
  if (std::memcmp(ref, got, bytes) == 0) return;
  const auto* a = static_cast<const uint8_t*>(ref);
  const auto* b = static_cast<const uint8_t*>(got);
  size_t i = 0;
  while (i < bytes && a[i] == b[i]) ++i;
  std::fprintf(stderr, "%s byte=%zu ref=%02x got=%02x\n", name, i, unsigned(a[i]), unsigned(b[i]));
  fail(__LINE__, "bitwise mismatch");
}

void finite_output(const Words& y, bool active = true) {
  bool nonzero = false;
  for (uint16_t v : y) {
    CHECK((v & 0x7c00u) != 0x7c00u);  // includes unwritten 0xffff
    nonzero |= (v & 0x7fffu) != 0;
  }
  CHECK(nonzero == active);
}

// Keep all transfers on the actual session stream. Host vectors may be
// temporary, so put/read finish before returning. Neither runs in capture.
template <class T> struct Buffer {
  static constexpr size_t Pad = 256 / sizeof(T);
  OnecatStream s;
  size_t n;
  T *base{}, *p{};
  Buffer(OnecatStream stream, size_t count) : s(stream), n(count) {
    CU(cudaMalloc(reinterpret_cast<void**>(&base), n * sizeof(T) + 512));
    p = base + Pad;
    OC(onecat_memset_async(base, 0xa5, n * sizeof(T) + 512, s));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { CU(cudaFree(base)); }
  void put(const std::vector<T>& v, size_t offset = 0) const {
    CHECK(offset <= n && v.size() <= n - offset);
    OC(onecat_memcpy_h2d_async(p + offset, v.data(), v.size() * sizeof(T), s));
    OC(onecat_stream_sync(s));
  }
  void set(int byte) const { OC(onecat_memset_async(p, byte, n * sizeof(T), s)); }
  std::vector<T> read() const {
    std::vector<T> v(n);
    uint8_t guards[512];
    OC(onecat_memcpy_d2h_async(guards, base, 256, s));
    OC(onecat_memcpy_d2h_async(v.data(), p, n * sizeof(T), s));
    OC(onecat_memcpy_d2h_async(guards + 256, p + n, 256, s));
    OC(onecat_stream_sync(s));
    for (uint8_t b : guards) CHECK(b == 0xa5);
    return v;
  }
};

struct Graph {
  OnecatGraphCache cache{};
  OnecatStream s;
  explicit Graph(OnecatSession session) : s(onecat_session_compute_stream(session)) {
    OC(onecat_graph_cache_create(session, &cache));
  }
  Graph(const Graph&) = delete;
  ~Graph() { onecat_graph_cache_destroy(cache); }
  template <class F> void record(F launch) {
    OC(onecat_graph_begin_capture(cache, s));
    launch();
    OC(onecat_graph_end_capture(cache, 1, s));
    CHECK(onecat_graph_has(cache, 1));
  }
  void replay() const { OC(onecat_graph_launch(cache, 1, s)); }
};

uint32_t mix(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
Words samples(size_t n, uint32_t seed) {
  Words v(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t x = mix(seed + uint32_t(i));
    v[i] = uint16_t((x & 0x8000u) | (0x3000u + ((x >> 16) & 0xfffu)));
  }
  return v;
}

// Independent E4M3FN oracle for the one-hot pass, before QPN8 packing.
uint16_t scaled_half(uint8_t b, float scale) {
  const int e = (b >> 3) & 15, mant = (b & 7) + (e ? 8 : 0);
  const float w = std::ldexp(float(b & 128 ? -mant : mant), e ? e - 10 : -9);
  const __half h = __float2half_rn(w * scale);
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

void c16(OnecatSession session, int m) {
  std::snprintf(current_case, sizeof(current_case), "C16 M=%d setup/guards", m);
  const auto s = onecat_session_compute_stream(session);
  constexpr int N = 2048, B = N / 2, L = 4096, Scales = N * L / 1024;
  Buffer<uint8_t> raw(s, N * L), codes(s, N * L);
  Buffer<float> scales(s, Scales);
  Buffer<uint16_t> x(s, 2 * m * L), halves(s, m * N), ref(s, m * N), y(s, m * N);
  std::vector<uint8_t> w(raw.n);
  for (size_t i = 0; i < w.size(); ++i) {
    uint8_t b = uint8_t(mix(1214u + uint32_t(i)) >> 24);
    if ((b & 127) == 127) --b;  // exclude NaNs
    if ((b & 127) == 0) ++b;    // unambiguous sign in the one-hot check
    w[i] = b;
  }
  std::vector<float> sc(Scales);
  for (int i = 0; i < Scales; ++i) sc[i] = float(16385 + (mix(i) & 65535)) * 0x1p-27f;
  raw.put(w);
  scales.put(sc);
  OC(onecat_moe_fp8_qpn8_prepack(raw.p, codes.p, 2, B, L, s));
  OnecatGemmFp8Desc d{};
  d.input = x.p; d.weight_codes = codes.p; d.weight_scales = scales.p; d.output = y.p;
  d.m = m; d.n = N; d.k = L; d.block_n = d.block_k = 32; d.layout = ONECAT_LAYOUT_FP8_QPN8;
  auto reject = [&](OnecatGemmFp8Desc a) {
    CHECK(onecat_attn_mla_grouped_qpn8(&a, s) == ONECAT_ERR_INVALID_ARG);
  };
  auto bad = d;
  for (int rows : {1, 4, 7}) { bad.m = rows; reject(bad); }
  bad = d; bad.n = B; reject(bad);
  bad = d; bad.block_k = 128; reject(bad);
  bad = d; bad.layout = ONECAT_LAYOUT_FP8_BLOCK32; reject(bad);
  bad = d; bad.bias = x.p; reject(bad);
  bad = d; bad.input = x.p + 1; reject(bad);
  bad = d; bad.output = x.p + m * L; reject(bad);  // second bank overlap
  CHECK(onecat_attn_mla_grouped_qpn8(&d, nullptr) == ONECAT_ERR_INVALID_ARG);
  OnecatGemmFp8Desc empty{};
  OC(onecat_attn_mla_grouped_qpn8(&empty, s));

  Graph graph(session);
  auto launch = [&] { OC(onecat_attn_mla_grouped_qpn8(&d, s)); };
  constexpr int pos[] = {0, 15, 16, 31, 32, L - 1};
  for (int pass = 0; pass < 4; ++pass) {
    std::snprintf(current_case, sizeof(current_case), "C16 M=%d %s pass=%d",
                  m, pass ? "graph" : "eager", pass);
    const bool probe = pass == 1;
    Words input = samples(x.n, pass == 2 ? 0x29000000u : 0x18000000u);
    if (probe) {
      std::fill(input.begin(), input.end(), 0);
      for (int g = 0; g < 2; ++g) for (int r = 0; r < m; ++r)
        input[(g * m + r) * L + pos[(r + g) % 6]] = 0x3c00;
    }
    x.put(input);
    halves.set(0xff); ref.set(0xff); y.set(0xff);
    for (int g = 0; g < 2; ++g) {
      auto a = d;
      a.n = B; a.input = x.p + g * m * L; a.output = halves.p + g * m * B;
      a.weight_codes = codes.p + g * B * L;
      a.weight_scales = scales.p + g * (Scales / 2);
      OC(onecat_gemm_fp8(session, &a, s));
    }
    OC(onecat_tensor_concat2_fp16(halves.p, halves.p + m * B, ref.p, m, B, s));
    if (pass) graph.replay(); else launch();
    const auto gold = ref.read(), actual = y.read();
    same("C16 FP16", gold.data(), actual.data(), y.n * 2);
    finite_output(actual);
    if (probe) {
      Words expected(y.n);
      for (int r = 0; r < m; ++r) for (int c = 0; c < N; ++c) {
        const int j = pos[(r + c / B) % 6];
        expected[r * N + c] = scaled_half(w[c * L + j], sc[(c / 32) * (L / 32) + j / 32]);
      }
      same("C16 host one-hot", expected.data(), actual.data(), y.n * 2);
      std::printf("C16 M=%d one-hot [0,1024] FP16 bits CPU=%04x ref=%04x graph=%04x\n",
                  m, unsigned(expected[B]), unsigned(gold[B]), unsigned(actual[B]));
    }
    if (!pass) graph.record(launch);
  }
  std::printf("PASS C16 M=%d exact two-GEMM+concat, CPU one-hot, guards, 3 replays\n", m);
}

void attention_guards(const OnecatMlaAttnDesc& d, OnecatStream s) {
  auto reject = [&](OnecatMlaAttnDesc a, size_t bytes = OutBytes) {
    CHECK(onecat_attn_mla_reuse_invrope_fp16(&a, bytes, true, s) == ONECAT_ERR_INVALID_ARG);
    CHECK(onecat_attn_mla_reuse_invrope_fp16(&a, bytes, false, s) == ONECAT_ERR_INVALID_ARG);
  };
  reject(d, OutBytes - 1); reject(d, OutBytes + 1);
  auto bad = d;
  for (int m : {2, 4, 7}) { bad.num_tokens = m; reject(bad); }
  bad = d; --bad.workspace_bytes; reject(bad);
  bad = d; bad.workspace = static_cast<uint8_t*>(d.out_fp16) + Rows; reject(bad);
  bad = d; bad.window.stride = Stride - 1; reject(bad);
  bad = d; bad.max_blocks_per_seq = Pitch + 1; reject(bad);
  bad = d; bad.max_position = d.ratio == 1 ? ONECAT_MLA_ROPE_STEP : Cap; reject(bad);
  bad = d; bad.history.packed = 1; reject(bad);
  bad = d; bad.history.peers[0] = reinterpret_cast<uintptr_t>(d.workspace); reject(bad);
  bad = d; bad.comp_cache_fp16 = d.win_cache_fp16; reject(bad);
  bad = d; bad.q_fp16 = static_cast<const uint16_t*>(d.q_fp16) + 1; reject(bad);
  CHECK(onecat_attn_mla_reuse_invrope_fp16(&d, OutBytes, false, nullptr) == ONECAT_ERR_INVALID_ARG);
  OnecatMlaAttnDesc empty{};
  OC(onecat_attn_mla_reuse_invrope_fp16(&empty, OutBytes, true, s));
}

#ifdef ONECAT_MLA_HIT2
#include "mla_pair_graph.cuh"

void check_hit_schedule(OnecatStream s, OnecatMlaAttnDesc d) {
  const unsigned m = d.num_tokens;
  auto check = [&](bool fill, unsigned bytes) {
    check_mla_pair(s->stream, [&] {
      if (fill) {
        bool available = true;
        CHECK(onecat_attn_mla_reuse_preload(d.out_fp16, OutBytes, 0, false, &available, s)
              == ONECAT_ERR_INVALID_ARG && !available);
      }
      OC(onecat_attn_mla_reuse_invrope_fp16(&d, OutBytes, fill, s));
    }, {m, Chunks, 256, bytes}, {m, H, 128, 0});
  };
  check(true, 64512);
  check(false, m == 1 ? 64512 : 48128);
  --d.max_blocks_per_seq;
  check(false, 64512);
  ++d.max_blocks_per_seq;
  d.softmax_scale *= 0.5f;
  check(false, 64512);
}
#endif

struct Frame {
  int length, shift = 0, slot = 0;
  bool holes = false, replace_history = false;
};

void s11(OnecatSession session, Buffer<uint16_t>& out, int m, int ratio) {
  std::snprintf(current_case, sizeof(current_case), "S11 M=%d ratio=%d setup/guards", m, ratio);
  const auto s = onecat_session_compute_stream(session);
  constexpr int Blocks = 256, Ring = Slots * Stride * D;
  const int rows = 16 / ratio, stripe = Blocks * rows / 4 * D, elems = m * H * D;
  const size_t ws = m * Scratch;
  Buffer<uint16_t> q(s, 2 * elems), win(s, 2 * Ring), history(s, 4 * stripe);
  Buffer<int32_t> pages(s, Pitch), seq(s, m), positions(s, m), ids(s, m * K), slot(s, 1);
  Buffer<float> sink(s, 2 * H), rope(s, (ratio == 2 ? m : Cap) * 64);
  Buffer<uint16_t> ref(s, 2 * elems), filled(s, elems);
  Buffer<uint8_t> ref_ws(s, 2 * ws), work(s, ws), filled_ws(s, ws);
  auto queries = samples(q.n, 0x38000000u), windows = samples(win.n, 0x50000000u);
  std::fill_n(queries.begin(), D, 0);  // head 0, token 0, fill: zero logits
  windows[0] = 0x3800;                 // +0.5 for the single-key probe
  q.put(queries); win.put(windows);
  std::vector<float> sinks(sink.n);
  for (int i = 0; i < 2 * H; ++i) sinks[i] = (i % H) * 0.25f - (i / H);
  sink.put(sinks);
  auto kv = samples(history.n, 0x01982734u);
  history.put(kv);
  OnecatMlaAttnDesc d{};
  d.q_fp16 = q.p; d.win_cache_fp16 = win.p; d.attn_sink_fp32 = sink.p;
  d.window = {slot.p, Stride, Slots}; d.positions = positions.p; d.token_to_seq = seq.p;
  d.block_table = pages.p; d.topk_indices = ids.p; d.cos_sin_cache = rope.p;
  d.max_position = ratio == 2 ? ONECAT_MLA_ROPE_STEP : Cap;
  d.out_fp16 = out.p; d.workspace = work.p; d.workspace_bytes = ws;
  d.num_tokens = m; d.num_q_heads = H; d.head_dim = D; d.max_blocks_per_seq = Pitch;
  d.block_size = 16; d.ratio = ratio; d.window_size = W; d.topk = K;
  d.softmax_scale = 1.0f / std::sqrt(float(D));
  d.history.shards = 4; d.history.rank = 2; d.history.blocks = Blocks;
  for (int r = 0; r < 4; ++r)
    d.history.peers[r] = reinterpret_cast<uintptr_t>(history.p + r * stripe);
  d.comp_cache_fp16 = history.p + d.history.rank * stripe;
  attention_guards(d, s);

  // The hit gets a different query, sink and ring. Reuse the actual output and
  // scratch, saving the fill result before the next layer overwrites them.
  Graph graph(session);
  auto run = [&](bool candidate) {
    for (int layer = 0; layer < 2; ++layer) {
      auto a = d;
      a.q_fp16 = q.p + layer * elems; a.win_cache_fp16 = win.p + layer * Ring;
      a.attn_sink_fp32 = sink.p + layer * H;
      if (!candidate) {
        a.out_fp16 = ref.p + layer * elems;
        a.workspace = ref_ws.p + layer * ws;
      }
      OC(onecat_memset_async(a.out_fp16, 0xff, elems * 2, s));
      OC(onecat_memset_async(a.workspace, 0xff, ws, s));
      if (!candidate) {
        OC(onecat_attn_mla_invrope_fp16(session, &a, s));
      } else {
        OC(onecat_attn_mla_reuse_invrope_fp16(&a, OutBytes, layer == 0, s));
        if (!layer) {
          OC(onecat_memcpy_d2d_async(filled.p, out.p, elems * 2, s));
          OC(onecat_memcpy_d2d_async(filled_ws.p, work.p, ws, s));
        }
      }
    }
  };
  auto launch = [&] { run(true); };
  // Never clear the row cache between replays: holes retain old bytes, but
  // all 20 validity words per token must be overwritten, including padding.
  out.set(0xa5);
  Words mirror(out.n, 0xa5a5);
  const Frame frames[] = {{1171}, {1171, 17}, {1171, 17, 3}, {1171, 17, 3, true},
                          {1171, 0, 4}, {m}, {33}, {129}, {K * ratio - 1}, {K * ratio},
                          {K * ratio + 1}, {Cap}, {Cap, 0, 0, false, true}};
  int pass = 0;
  for (const auto f : frames) {
    std::snprintf(current_case, sizeof(current_case), "S11 M=%d ratio=%d %s pass=%d length=%d slot=%d",
                  m, ratio, pass ? "graph" : "eager", pass, f.length, f.slot);
    if (f.replace_history) {
      kv = samples(history.n, 0x83bd0071u);
      history.put(kv);
    }
    Ints table(Pitch, -1), list(m * K, -1), pos(m), tokens(m, 0);
    // Sparse logical table at Cap: only the last 256 pages are resident.
    const int end = (f.length + 15) / 16;
    for (int b = std::max(0, end - Blocks); b < end; ++b) table[b] = (13 * b + f.slot) % Blocks;
    if (f.holes) {
      table[1] = -1; table[2] = Blocks;
      if (m > 1) tokens.back() = -1;
    }
    std::vector<uint32_t> masks(m * Chunks, 0);
    std::vector<float> cs(m * 64);
    for (int t = 0; t < m; ++t) {
      pos[t] = f.length - m + t;
      for (int j = 0; j < 32; ++j) {
        const double angle = pos[t] * std::pow(160000.0, -j / 32.0);
        cs[t * 64 + j] = float(std::cos(angle));
        cs[t * 64 + j + 32] = float(std::sin(angle));
      }
      const int visible = (pos[t] + 1) / ratio, count = std::min(K, visible);
      auto* a = list.data() + t * K;
      for (int j = 0; j < count; ++j) a[j] = visible - 1 - (j + f.shift) % visible;
      if (count < K) a[count] = 0;  // clipped even when the ID itself is valid
      if (f.holes) {
        a[0] = -1; a[1] = visible; a[2] = rows; a[3] = 2 * rows; a[4] = a[5] = 7;
        std::fill_n(a + 64, 32, -1);
      }
      if (tokens[t] < 0 || f.slot == Slots - 1) continue;
      const int window = std::min(W, pos[t] + 1);
      for (int j = 0; j < count; ++j) {
        const int key = a[j];
        if (key < 0 || key >= visible) continue;
        const int block = table[key / rows];
        if (block < 0 || block >= Blocks) continue;
        const int physical = block * rows + key % rows;
        const int src = (physical % 4) * stripe + (physical / 4) * D;
        std::memcpy(mirror.data() + Rows / 2 + (t * K + j) * D, kv.data() + src, D * 2);
        masks[t * Chunks + (window + j) / 32] |= 1u << ((window + j) % 32);
      }
    }
    std::memcpy(mirror.data() + Masks / 2, masks.data(), masks.size() * sizeof(uint32_t));
    pages.put(table); seq.put(tokens); positions.put(pos); ids.put(list); slot.put(Ints{f.slot});
    rope.put(cs, ratio == 2 ? 0 : size_t(pos.front()) * 64);
    run(false);
    filled.set(0xff); filled_ws.set(0xff);
    if (pass) graph.replay(); else launch();
    const auto gold = ref.read();
    const auto partials = ref_ws.read();
    const auto actual = out.read();
    finite_output(gold, f.slot != Slots - 1);
    // Inverse RoPE writes group-major [2,M,8,512], not [M,16,512].
    if (tokens.back() < 0) {
      for (int g = 0; g < 4; ++g) for (int j = 0; j < 8 * D; ++j)
        CHECK((gold[((g + 1) * m - 1) * 8 * D + j] & 0x7fffu) == 0);
    }
    same("S11 fill FP16", gold.data(), filled.read().data(), elems * 2);
    same("S11 fill M/L/O", partials.data(), filled_ws.read().data(), ws);
    same("S11 hit M/L/O", partials.data() + ws, work.read().data(), ws);
    std::copy_n(gold.data() + elems, elems, mirror.data());
    same("S11 hit FP16 + rows/masks/gaps", mirror.data(), actual.data(), OutBytes);
    // At position zero, ratio 2 has no compressed key. Both the only logit
    // and the sink are zero: first non-RoPE component must be 0.5 / 2.
    if (ratio == 2 && f.length == m) CHECK(gold[0] == 0x3400);
    if (!pass) {
#ifdef ONECAT_MLA_HIT2
      check_hit_schedule(s, d);
#endif
      graph.record(launch);
    }
    ++pass;
  }
  std::printf("PASS S11 M=%d ratio=%d exact fill+hit, scratch, cache, guards, %d replays\n",
              m, ratio, pass - 1);
}
}  // namespace

int main(int argc, char** argv) {
  constexpr const char* usage = "usage: test_mla_reuse [--c16] [--s11] [--m 1|5|6]";
  bool projection = false, attention = false;
  int only = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--help") { std::puts(usage); return 0; }
    if (arg == "--" && i + 1 == argc) break;
    if (arg == "--c16") projection = true;
    else if (arg == "--s11") attention = true;
    else if (arg == "--m" && i + 1 < argc && !only) {
      const std::string_view value(argv[++i]);
      if (value != "1" && value != "5" && value != "6") { std::puts(usage); return 2; }
      only = value[0] - '0';
    } else { std::puts(usage); return 2; }
  }
  if (!attention && !projection) attention = projection = true;
  if (only == 1 && !attention) { std::fprintf(stderr, "C16 requires M=5 or 6\n"); return 2; }
  if (only == 1) projection = false;
  CHECK(onecat_abi_version() == ONECAT_ABI_VERSION);
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && !count)) {
    std::puts("SKIP no CUDA device"); return 77;
  }
  CU(status);
  CU(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CU(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 7 || prop.minor != 0 || prop.multiProcessorCount != 80) {
    std::puts("SKIP requires SM70 with 80 SMs on visible device 0"); return 77;
  }
  std::fprintf(stderr, "GPU 0: %s, ABI %u, four local stripes\n", prop.name, onecat_abi_version());
  OnecatSession session{};
  OC(onecat_session_create(0, &session));
  {
    const auto s = onecat_session_compute_stream(session);
    CHECK(s != nullptr);
    Buffer<uint16_t> out(s, OutBytes / 2);
    bool available = true;
    OC(onecat_attn_mla_reuse_preload(out.p, OutBytes - 1, 0, projection, &available, s));
    CHECK(!available);
    CHECK(onecat_attn_mla_reuse_preload(out.p, OutBytes, 0, projection, nullptr, s) == ONECAT_ERR_INVALID_ARG);
    OC(onecat_attn_mla_reuse_preload(out.p, OutBytes, 0, projection, &available, s));
    CHECK(available);
    if (projection) for (int m : {5, 6}) if (!only || only == m) c16(session, m);
    if (attention) for (int m : {5, 6, 1}) if (!only || only == m)
      for (int ratio : {2, 1}) s11(session, out, m, ratio);
    OC(onecat_stream_sync(s));
  }
  onecat_session_destroy(session);
  return 0;
}

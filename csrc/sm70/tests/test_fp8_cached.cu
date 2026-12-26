// SPDX-License-Identifier: Apache-2.0
// Single-device, eager QPN8 prefill. Compare both the entire KN image and
// every FP16 result bit with a full-workspace onecat_gemm_fp8 call.
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"  // Inspect the captured graph for stray nodes.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using Words = std::vector<uint16_t>;
constexpr int kRows = 1024;

[[noreturn]] void fail(int line, const char* what, const char* detail = "") {
  std::fprintf(stderr, "FAIL test_fp8_cached:%d: %s %s\n", line, what, detail);
  std::exit(1);
}
#define CHECK(x) do { if (!(x)) fail(__LINE__, #x); } while (0)
#define OC(x) do { if ((x) != ONECAT_OK) fail(__LINE__, #x, onecat_last_error()); } while (0)
#define CU(x) do { const auto e_ = (x); if (e_ != cudaSuccess) \
    fail(__LINE__, #x, cudaGetErrorString(e_)); } while (0)

template <class T>
struct Guarded {
  static constexpr size_t kPad = 256 / sizeof(T);
  OnecatSession sess;
  OnecatStream stream;
  size_t count;
  T* data;

  Guarded(OnecatSession session, size_t n)
      : sess(session), stream(onecat_session_compute_stream(sess)), count(n) {
    void* base = nullptr;
    OC(onecat_vram_alloc(sess, bytes() + 512, &base));
    data = static_cast<T*>(base) + kPad;
    OC(onecat_memset_async(base, 0xa5, bytes() + 512, stream));
  }
  Guarded(const Guarded&) = delete;
  Guarded& operator=(const Guarded&) = delete;
  ~Guarded() { onecat_vram_free(sess, data - kPad); }
  size_t bytes() const { return count * sizeof(T); }
  void fill(int byte) const { OC(onecat_memset_async(data, byte, bytes(), stream)); }
  void put(const std::vector<T>& values) const {
    CHECK(values.size() == count);
    OC(onecat_memcpy_h2d_async(data, values.data(), bytes(), stream));
    OC(onecat_stream_sync(stream));
  }
  std::vector<T> read() const {
    std::vector<T> values(count);
    uint8_t guards[512];
    OC(onecat_memcpy_d2h_async(guards, data - kPad, 256, stream));
    OC(onecat_memcpy_d2h_async(values.data(), data, bytes(), stream));
    OC(onecat_memcpy_d2h_async(guards + 256, data + count, 256, stream));
    OC(onecat_stream_sync(stream));
    for (uint8_t byte : guards) CHECK(byte == 0xa5);
    return values;
  }
};

void same(const char* name, const Words& expected, const Words& got) {
  CHECK(expected.size() == got.size());
  for (size_t i = 0; i < got.size(); ++i) {
    if (expected[i] != got[i]) {
      std::fprintf(stderr, "%s[%zu] general=%04x cached=%04x\n", name, i,
                   unsigned(expected[i]), unsigned(got[i]));
      fail(__LINE__, "bitwise mismatch");
    }
    CHECK((got[i] & 0x7c00u) != 0x7c00u);  // Also catches unwritten 0xffff.
  }
  CHECK(std::any_of(got.begin(), got.end(), [](uint16_t x) { return x & 0x7fffu; }));
}

void invalid_cases(OnecatSession sess, OnecatStream s, const OnecatGemmFp8Desc& d) {
  constexpr auto invalid = ONECAT_ERR_INVALID_ARG;
  for (int reuse : {-1, 2}) CHECK(onecat_gemm_fp8_cached(sess, &d, reuse, s) == invalid);
  for (int reuse : {0, 1}) {
    CHECK(onecat_gemm_fp8_cached(nullptr, &d, reuse, s) == invalid);
    CHECK(onecat_gemm_fp8_cached(sess, nullptr, reuse, s) == invalid);
    CHECK(onecat_gemm_fp8_cached(sess, &d, reuse, nullptr) == invalid);
    auto swapped = d;  // Same page size, wrong KN interpretation.
    swapped.n = d.k;
    swapped.k = d.n;
    CHECK(onecat_gemm_fp8_cached(sess, &swapped, reuse, s) == invalid);
#define REJECT(field, value) do { auto bad = d; bad.field = (value); \
    CHECK(onecat_gemm_fp8_cached(sess, &bad, reuse, s) == invalid); } while (0)
    for (int m : {0, 16, 256, 1023, 1025}) REJECT(m, m);
    REJECT(n, d.n - 32);
    REJECT(k, d.k - 32);
    REJECT(k, d.k == 1280 ? 2048 : 1280);
    REJECT(layout, ONECAT_LAYOUT_FP8_BLOCK32);
    REJECT(layout, ONECAT_LAYOUT_ROW_MAJOR);
    REJECT(block_n, 1);
    REJECT(block_k, 0);
    REJECT(block_k, 128);
    REJECT(bias, d.input);
    REJECT(workspace_bytes, 0);
    REJECT(workspace_bytes, d.workspace_bytes - 1);
    REJECT(workspace_bytes, d.workspace_bytes + 1);
    REJECT(workspace, nullptr);
    REJECT(output, nullptr);
    REJECT(input, nullptr);
    REJECT(weight_codes, nullptr);
    REJECT(weight_scales, nullptr);
    auto* page = static_cast<uint8_t*>(d.workspace);
    REJECT(workspace, page + 2);
    REJECT(output, static_cast<uint8_t*>(d.output) + 2);
    REJECT(input, static_cast<const uint8_t*>(d.input) + 2);
    REJECT(weight_codes, static_cast<const uint8_t*>(d.weight_codes) + 1);
    REJECT(weight_scales, static_cast<const uint8_t*>(d.weight_scales) + 4);
    REJECT(output, page + 16);
    REJECT(input, page + d.workspace_bytes - 16);
    REJECT(weight_codes, page);
    REJECT(weight_scales, page + 256);
    REJECT(input, d.output);
    REJECT(workspace, reinterpret_cast<void*>(UINTPTR_MAX - 15));
#undef REJECT
  }

  CU(cudaStreamBeginCapture(s->stream, cudaStreamCaptureModeRelaxed));
  for (int reuse : {0, 1}) CHECK(onecat_gemm_fp8_cached(sess, &d, reuse, s) == invalid);
  cudaGraph_t graph = nullptr;
  CU(cudaStreamEndCapture(s->stream, &graph));
  size_t nodes = 0;
  CU(cudaGraphGetNodes(graph, nullptr, &nodes));
  CHECK(nodes == 0);
  CU(cudaGraphDestroy(graph));
}

void run(OnecatSession sess, int n, int k) {
  const auto s = onecat_session_compute_stream(sess);
  const size_t nk = size_t(n) * k;
  Guarded<uint8_t> codes(sess, nk);
  Guarded<float> scales(sess, nk / (32 * 32));
  Guarded<uint16_t> x(sess, kRows * k), y(sess, kRows * n);
  Guarded<uint16_t> page(sess, nk), other(sess, nk);
  OnecatGemmFp8Desc d{};
  d.input = x.data;
  d.weight_codes = codes.data;
  d.weight_scales = scales.data;
  d.output = y.data;
  d.workspace = page.data;
  d.workspace_bytes = page.bytes();
  d.m = kRows;
  d.n = n;
  d.k = k;
  d.block_n = d.block_k = 32;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  auto general = d;
  general.workspace = other.data;

  // Generate finite E4M3 bytes directly in packed order. Exercise both
  // scaling branches; all dequantized weights are normal, nonzero halves.
  std::mt19937 rng(18);
  std::vector<uint8_t> w(nk);
  for (auto& v : w) v = uint8_t(0x40u | (rng() & 0x9fu));
  std::vector<float> sc(scales.count);
  for (auto& v : sc) v = (rng() & 1) ? 0x1p-15f : float(1 + rng() % 31) * 0x1p-12f;
  codes.put(w);
  scales.put(sc);
  page.fill(0xff);
  y.fill(0xff);
  invalid_cases(sess, s, d);
  CHECK(page.read() == Words(page.count, 0xffff));
  CHECK(y.read() == Words(y.count, 0xffff));

  for (int reuse : {0, 1}) {
    std::printf("M=%d N=%d K=%d reuse=%d\n", kRows, n, k, reuse);
    Words input(x.count);
    for (auto& v : input) v = uint16_t(0x3000u | (rng() & 0x87ffu));
    // A one-hot row must reproduce one whole row of the KN page.
    const int probe = reuse ? 0 : k - 1;
    std::fill_n(input.begin(), k, 0);
    input[probe] = 0x3c00;
    x.put(input);
    y.fill(0xff);
    other.fill(0xff);
    OC(onecat_gemm_fp8(sess, &general, s));
    const auto reference = y.read();
    const auto image = other.read();
    CHECK(std::equal(reference.begin(), reference.begin() + n, image.begin() + probe * n));

    if (reuse) {
      // Adversarial probe: destroy the packed sources and fill another page
      // from them. Re-dequantizing, direct dispatch or using the last filled
      // page would all give zeros. Only the original page is valid for x.
      codes.fill(0);
      scales.fill(0);
      OC(onecat_gemm_fp8_cached(sess, &general, 0, s));
      CHECK(other.read() == Words(nk, 0));
    }
    y.fill(0xff);
    OC(onecat_gemm_fp8_cached(sess, &d, reuse, s));
    same("output", reference, y.read());
    same("KN", image, page.read());
    CHECK(x.read() == input);
    CHECK(codes.read() == (reuse ? std::vector<uint8_t>(nk, 0) : w));
    CHECK(scales.read() == (reuse ? std::vector<float>(sc.size(), 0) : sc));
  }
}
}  // namespace

int main() {
  OnecatSession sess = nullptr;
  OC(onecat_session_create(0, &sess));
  OC(onecat_session_bind_thread(sess));
  run(sess, 8192, 1280);
  run(sess, 5120, 2048);
  onecat_session_destroy(sess);
  std::puts("PASS test_fp8_cached");
  return 0;
}

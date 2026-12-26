// SPDX-License-Identifier: Apache-2.0
// One SM70, no P2P. A cold capture on each fresh stream supplies the original
// 256-thread reference at exactly the same M, addresses and projection dtype.
#include "onecat/ops_norm_quant.h"
#include "runtime/internal.hpp"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL mHC:%d %s\n", __LINE__, #x); \
  std::exit(1); } } while (0)
#define CU(x) CHECK((x) == cudaSuccess)
#define OC(x) CHECK((x) == ONECAT_OK)
#include "mla_pair_graph.cuh"

constexpr int M = 7, H = 5120;
struct Buffers {
  float hidden[M * 4 * H], block[M * H], cbuf[M * H];
  __half block16[M * H], fn[24 * 4 * H];
  alignas(16) __half norm[4 + H];
  alignas(16) __half out[4 + M * H];
  float pre[M * 4], next[M * 4], post[M * 4], comb[M * 16];
  alignas(16) float scale[3];
  float base[24];  // only 4-byte aligned, as in the frozen input
  alignas(16) float ws[1025 + M * 26 * 80];
};

void run(OnecatSession session, int m, bool fp32) {
  OnecatStream s{};
  OC(onecat_stream_create(session, 0, &s));
  auto input = std::make_unique<Buffers>();
  auto gold = std::make_unique<Buffers>();
  auto got = std::make_unique<Buffers>();
  unsigned seed = 1214;
  auto rnd = [&] {
    seed = seed * 1664525u + 1013904223u;
    return float(seed >> 8) * 0x1p-24f - 0.5f;
  };
  for (auto& v : input->hidden) v = rnd();
  for (auto& v : input->block) v = rnd();
  for (auto& v : input->block16) v = __float2half_rn(rnd());
  for (auto& v : input->fn) v = __float2half_rn(rnd() * 0.125f);
  for (auto& v : input->norm) v = __float2half_rn(1.f + rnd());
  for (auto& v : input->scale) v = rnd();
  for (auto& v : input->base) v = rnd();
  for (auto& v : input->pre) v = rnd();
  for (auto& v : input->post) v = rnd();
  for (auto& v : input->comb) v = rnd();
  std::memset(input->out, 0xff, sizeof(input->out));
  std::memset(input->next, 0xff, sizeof(input->next));
  std::memset(input->ws, 0xa5, sizeof(input->ws));

  Buffers* b{};
  CU(cudaMalloc(&b, sizeof(*b)));
  OnecatHcTransitionDesc d{};
  d.prev_block_out = fp32 ? static_cast<void*>(b->block) : static_cast<void*>(b->block16);
  d.prev_block_out_fp32 = fp32;
  d.hidden_inout_fp32 = b->hidden;
  d.prev_post_fp32 = d.out_post_fp32 = b->post;
  d.prev_comb_fp32 = d.out_comb_fp32 = b->comb;
  d.collapse_pre_fp32 = b->pre;
  d.collapse_norm_w_fp16 = b->norm + 4;  // uint2, not uint4
  d.collapse_out_fp16 = b->out + 4;
  d.collapse_cbuf_fp32 = b->cbuf;
  d.collapse_inv_rms_fp32 = b->ws;
  d.next_fn_weight_fp16 = b->fn;
  d.next_scale_fp32 = b->scale;
  d.next_base_fp32 = b->base;
  d.out_pre_fp32 = b->next;
  d.ws_mixes_fp32 = b->ws + (fp32 ? 1024 : 1025);
  d.hidden_size = H;
  d.norm_eps = 1.e-20f;
  d.hc_eps = 1.e-6f;
  d.sinkhorn_iters = 20;
  auto launch = [&] { OC(onecat_hc_transition_fp32(&d, s)); };
  auto execute = [&](unsigned threads, Buffers& result) {
    OC(onecat_memcpy_h2d_async(b, input.get(), sizeof(*b), s));
    OC(onecat_stream_sync(s));
    if (threads) {
      // 1CatRT splits the control's 1280 output vectors into four
      // 320-vector slices. Wave26 still launches one block per token.
      const unsigned slices = threads == 256 ? 4u : 1u;
      check_mla_pair(s->stream, launch, {80, 1, 256, 0},
                     {unsigned(d.num_tokens), slices, threads, 0}, true);
    } else {
      launch();
      OC(onecat_stream_sync(s));
    }
    OC(onecat_memcpy_d2h_async(&result, b, sizeof(*b), s));
    OC(onecat_stream_sync(s));
  };
  d.num_tokens = 4;
  execute(0, *got);  // load the baseline before cold capture
  d.num_tokens = m;
  execute(256, *gold);
  for (int i = 0; i < m * H; ++i) CHECK(std::isfinite(__half2float(gold->out[4 + i])));
  for (int i = 0; i < m * 4; ++i)
    CHECK(std::isfinite(gold->next[i]) && std::isfinite(gold->post[i]));
  for (int i = 0; i < m * 16; ++i) CHECK(std::isfinite(gold->comb[i]));
  CHECK(!std::memcmp(gold->out + 4 + m * H, input->out + 4 + m * H, (M - m) * H * 2));
  // Compare every byte, including in-place post/comb, partials and inactive rows.
  for (unsigned threads : {0u, 832u}) {
    execute(threads, *got);
    CHECK(!std::memcmp(gold.get(), got.get(), sizeof(*b)));
  }
  auto bad = d;
  bad.collapse_norm_w_fp16 = b->norm + 1;
  CHECK(onecat_hc_transition_fp32(&bad, s) == ONECAT_ERR_INVALID_ARG);
  bad = d;
  bad.collapse_cbuf_fp32++;
  CHECK(onecat_hc_transition_fp32(&bad, s) == ONECAT_ERR_INVALID_ARG);
  d.sinkhorn_iters = 19; execute(256, *got);
  d.sinkhorn_iters = 20; d.norm_eps = 1.e-6f; execute(256, *got);
  d.norm_eps = 1.e-20f; d.hc_eps = 1.e-5f; execute(256, *got);
  d.hc_eps = 1.e-6f;
  for (int other : {1, 4, 7}) { d.num_tokens = other; execute(256, *got); }
  // Absent or shared partials must both take the existing 25-row path.
  d.num_tokens = m;
  d.ws_mixes_fp32 = d.collapse_inv_rms_fp32;
  execute(0, *gold);
  d.ws_mixes_fp32 = nullptr;
  execute(0, *got);
  CHECK(!std::memcmp(gold.get(), got.get(), sizeof(*b)));
  CU(cudaFree(b));
  onecat_stream_destroy(s);
  std::printf("PASS mHC M=%d FP%d eager/replay bits, geometry and guards\n", m, fp32 ? 32 : 16);
}
}  // namespace

int main() {
  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return 77;
  CU(status);
  CU(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CU(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 7 || prop.minor != 0) return 77;
  OnecatSession session{};
  OC(onecat_session_create(0, &session));
  for (int m : {5, 6}) for (bool fp32 : {false, true}) run(session, m, fp32);
  onecat_session_destroy(session);
}

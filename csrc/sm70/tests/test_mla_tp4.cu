// SPDX-License-Identifier: Apache-2.0
// Manual MLA TP4 modes require four NVLink-connected SM70s.
#include "onecat/comm.h"
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>

#if defined(ONECAT_TARGET_FAST) && ONECAT_TARGET_FAST
#include "../runtime/internal.hpp"
#include "../kernels/attention/mla_indexer_simt.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
constexpr int kTP = 4, kPage = 16, kBlocks = 65536;
constexpr int kWindow = 128, kPages = kWindow / kPage, kStride = kWindow + kPage;
constexpr int kHeads = 16, kDim = 512, kIdxHeads = 8, kIdxDim = 128;
constexpr float kPeak[] = {3.f, 6.f, 12.f};  // Warmup, then FP4 scales 1 and 2.
OnecatSession sessions[kTP];
OnecatComm comms[kTP];

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] MLA TP4: ");
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::fflush(stderr);
  // A failed launch can strand peers in a device barrier. Don't drain on exit.
  std::_Exit(EXIT_FAILURE);
}

void check(OnecatStatus status, const char* call, int line) {
  if (status != ONECAT_OK) {
    fail("line %d: %s (%d): %s", line, call, int(status), onecat_last_error());
  }
}
#define CHECK_OK(call) check((call), #call, __LINE__)

void* alloc(int rank, size_t bytes) {
  void* ptr = nullptr;
  CHECK_OK(onecat_vram_alloc(sessions[rank], bytes, &ptr));
  return ptr;
}

struct History {
  void* local[kTP];
  OnecatMlaHistory layout{};
  History(int packed, int ratio, int dim) {
    layout.shards = kTP;
    layout.packed = packed;
    layout.blocks = kBlocks;
    const size_t row_bytes =
        packed ? (dim == kIdxDim ? 68 : 288) : dim * sizeof(half);
    for (int r = 0; r < kTP; ++r) {
      local[r] = alloc(r, kBlocks * (kPage / ratio / kTP) * row_bytes);
      layout.peers[r] = reinterpret_cast<uintptr_t>(local[r]);
    }
  }
  OnecatMlaHistory at(int rank) const {
    auto h = layout;
    h.rank = rank;
    return h;
  }
  ~History() {
    for (int r = 0; r < kTP; ++r) onecat_vram_free(sessions[r], local[r]);
  }
};

struct alignas(16) Input {
  half key[kPage][kIdxDim], latent[kPage][kDim], qi[kIdxHeads][kIdxDim];
  float weights[kIdxHeads];
  int32_t table[kPages], seq[kPage], pos[kPage], top[kTP], score_pos;
};
struct Output {
  float scores[kPage];
  half y[kHeads][kDim];
};
struct Device {
  // Graph addresses stay fixed at slot 0. Slots 1 and 2 stage both replays.
  Input in[3];
  Output out[3];
  half q[kHeads][kDim], window[2 * kStride][kDim];
  float sink[kHeads];
  alignas(256) unsigned char workspace[1 << 20];
};

void prepare(Input& x, int rank, int ratio, float peak) {
  std::fill_n(x.table, kPages, -1);
  x.table[kPages - 1] = kBlocks - 1;
  x.score_pos = kPage - 1;
  for (int i = 0; i < kTP; ++i) x.top[i] = kWindow / ratio - kTP + i;
  for (int h = 0; h < kIdxHeads; ++h) {
    x.weights[h] = 1.f / kIdxHeads;
    for (int d = 0; d < kIdxDim; ++d) x.qi[h][d] = __float2half(d + 1.f);
  }
  for (int t = 0; t < kPage; ++t) {
    x.pos[t] = kWindow - kPage + t;
    const int row = t / ratio;
    const bool owned = (t + 1) % ratio == 0 && row % kTP == rank;
    const half fill = __float2half(owned ? 0.f : -6.f);
    std::fill_n(x.key[t], kIdxDim, fill);
    std::fill_n(x.latent[t], kDim, fill);
    if (!owned) continue;
    // One distinct 32-lane index group per owner; tag the local row within it.
    x.key[t][32 * rank + row / kTP] = __float2half(peak);
    // Only the last stripe contributes to attention, one lane per shard.
    if (row >= kPage / ratio - kTP) x.latent[t][rank] = __float2half(peak);
  }
}

void verify(const Output& out, int reader, int ratio, int gen) {
  const int cols = kPage / ratio;
  for (int j = 0; j < cols; ++j) {
    const int owner = j % kTP;
    const float want = kPeak[gen] * (1 + 32 * owner + j / kTP);
    if (out.scores[j] != want) {
      fail("reader=%d gen=%d score[%d] owner=%d: got %g want %g", reader, gen,
           j, owner, out.scores[j], want);
    }
  }
  // Zero logits, including the sink. Normalize the four scaled one-hot values
  // back to unit mass; the FP16 output rounding error is below 1e-5 here.
  for (int h = 0; h < kHeads; ++h) {
    for (int d = 0; d < kDim; ++d) {
      const float got = __half2float(out.y[h][d]) / kPeak[gen];
      const float want = d < kTP ? 1.f / (kWindow + kTP + 1) : 0.f;
      if (!std::isfinite(got) || std::fabs(got - want) > 1e-5f) {
        fail("reader=%d gen=%d attention[%d,%d]/peak: got %g want %g", reader,
             gen, h, d, got, want);
      }
    }
  }
}

void run(int packed, int ratio) {
  std::fprintf(stderr, "MLA TP4 %s ratio=%d page=%d\n", packed ? "FP4" : "FP16",
               ratio, kBlocks - 1);
  History index(packed, ratio, kIdxDim), latent(packed, ratio, kDim);
  struct Rank {
    OnecatStream stream;
    OnecatGraphCache graph;
    Device* d;
    Input inputs[3];
    Output results[2];
  } gpu[kTP]{};
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    g.stream = onecat_session_compute_stream(sessions[r]);
    if (!g.stream) fail("rank %d: missing compute stream", r);
    CHECK_OK(onecat_graph_cache_create(sessions[r], &g.graph));
    g.d = static_cast<Device*>(alloc(r, sizeof(Device)));
    CHECK_OK(onecat_memset_async(g.d, 0, sizeof(Device), g.stream));
    for (int i = 0; i < 3; ++i) prepare(g.inputs[i], r, ratio, kPeak[i]);
    CHECK_OK(onecat_memcpy_h2d_async(g.d->in, g.inputs, sizeof(g.inputs), g.stream));
  }
  auto writers = [&](int r) {
    auto& g = gpu[r];
    const Input* x = g.d->in;
    OnecatPagedLatentWriteDesc w{x->key, index.local[r], x->table, x->seq,
                                 x->pos, kPage, kPages, kPage, ratio, kIdxDim,
                                 index.at(r)};
    CHECK_OK(onecat_attn_paged_latent_write_fp16(&w, g.stream));
    w.src_fp16 = x->latent;
    w.kv_cache_fp16 = latent.local[r];
    w.dim = kDim;
    w.history = latent.at(r);
    CHECK_OK(onecat_attn_paged_latent_write_fp16(&w, g.stream));
  };
  auto readers = [&](int r) {
    auto& g = gpu[r];
    Device* d = g.d;
    const Input* x = d->in;
    CHECK_OK(onecat_memset_async(d->out, 0xff, sizeof(Output), g.stream));
    // Rebase just the indexer's view to the final logical page (16 or 8 keys).
    OnecatMlaIndexPartialDesc idx{
        x->qi, index.local[r], x->weights, x->table + kPages - 1, x->seq,
        &x->score_pos, d->out->scores, 1, kIdxHeads, kPage / ratio, 1, ratio,
        kPage / ratio, index.at(r)};
    CHECK_OK(onecat_attn_mla_index_score_partial(sessions[r], &idx, g.stream));
    OnecatMlaAttnDesc a{};
    a.q_fp16 = d->q;
    a.win_cache_fp16 = d->window;
    a.comp_cache_fp16 = latent.local[r];
    a.block_table = x->table;
    a.token_to_seq = x->seq;
    a.positions = x->pos + kPage - 1;
    a.topk_indices = x->top;
    a.attn_sink_fp32 = d->sink;
    a.max_position = kWindow;
    a.out_fp16 = d->out->y;
    a.workspace = d->workspace;
    a.workspace_bytes = sizeof(d->workspace);
    a.num_tokens = 1;
    a.num_q_heads = kHeads;
    a.head_dim = kDim;
    a.max_blocks_per_seq = kPages;
    a.block_size = kPage;
    a.ratio = ratio;
    a.window_size = kWindow;
    a.topk = kTP;
    a.softmax_scale = 1.f / std::sqrt(float(kDim));
    a.history = latent.at(r);
    a.window = {x->seq, kStride, 2};  // Slot 0 is live; slot 1 is the dummy.
    CHECK_OK(onecat_attn_mla_fp16(sessions[r], &a, g.stream));
  };
  auto sync_all = [&] {
    for (auto& g : gpu) CHECK_OK(onecat_stream_sync(g.stream));
  };

  // Finish lazy loading on every GPU without any spinning device barriers.
  for (int r = 0; r < kTP; ++r) writers(r);
  sync_all();
  for (int r = 0; r < kTP; ++r) readers(r);
  sync_all();
  for (int r = 0; r < kTP; ++r) {
    auto& g = gpu[r];
    CHECK_OK(onecat_session_bind_thread(sessions[r]));
    CHECK_OK(onecat_graph_begin_capture(g.graph, g.stream));
    writers(r);
    CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
    readers(r);
    CHECK_OK(onecat_comm_barrier(comms[r], g.stream));
    CHECK_OK(onecat_graph_end_capture(g.graph, 1, g.stream));
  }

  // Queue both generations back-to-back. Only the second GPU barrier protects
  // the previous generation's peer reads from the next generation's writers.
  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      auto& g = gpu[r];
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      for (int i = 1; i <= 2; ++i) {
        CHECK_OK(onecat_memcpy_d2d_async(g.d->in, g.d->in + i, sizeof(Input),
                                         g.stream));
        CHECK_OK(onecat_graph_launch(g.graph, 1, g.stream));
        CHECK_OK(onecat_memcpy_d2d_async(g.d->out + i, g.d->out, sizeof(Output),
                                         g.stream));
      }
    });
  }
  for (auto& t : workers) t.join();
  for (auto& g : gpu) {
    CHECK_OK(onecat_memcpy_d2h_async(g.results, g.d->out + 1, sizeof(g.results),
                                     g.stream));
  }
  sync_all();
  for (auto& g : gpu) onecat_graph_cache_destroy(g.graph);
  for (int r = 0; r < kTP; ++r) {
    onecat_vram_free(sessions[r], gpu[r].d);
    for (int i = 1; i <= 2; ++i) verify(gpu[r].results[i - 1], r, ratio, i);
  }
}

// Exercise the actual verify AllGather: 650 u32 for K5 (8-byte tail), 780
// for K6. Unique payloads and receiving addresses expose stale generations.
void verify_gathers() {
  constexpr int rounds = 128, stride = 6 * 130;
  constexpr size_t words = rounds * stride;
  auto tag = [](int r, int i) { return uint32_t((r + 1) * 1000000 + i); };
  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      CHECK_OK(onecat_session_bind_thread(sessions[r]));
      auto stream = onecat_session_compute_stream(sessions[r]);
      std::vector<uint32_t> src(words), dst(kTP * words);
      for (int i = 0; i < int(words); ++i) src[i] = tag(r, i);
      auto* in = static_cast<uint32_t*>(alloc(r, words * 4));
      auto* out = static_cast<uint32_t*>(alloc(r, kTP * words * 4));
      CHECK_OK(onecat_memcpy_h2d_async(in, src.data(), words * 4, stream));
      CHECK_OK(onecat_memset_async(out, 0xff, kTP * words * 4, stream));
      CHECK_OK(onecat_stream_sync(stream));
      for (int n = 0; n < rounds; ++n) {
        const int len = 130 * (5 + (n & 1));
        CHECK_OK(onecat_comm_all_gather(comms[r], in + n * stride,
                                        out + n * kTP * stride, len,
                                        ONECAT_DTYPE_INT32, stream));
      }
      CHECK_OK(onecat_memcpy_d2h_async(dst.data(), out, kTP * words * 4, stream));
      CHECK_OK(onecat_stream_sync(stream));
      for (int n = 0; n < rounds; ++n) {
        const int len = 130 * (5 + (n & 1));
        for (int j = 0; j < kTP * stride; ++j) {
          const uint32_t want = j < kTP * len ? tag(j / len, n * stride + j % len) : 0xffffffffu;
          if (dst[n * kTP * stride + j] != want) fail("AllGather rank=%d n=%d j=%d", r, n, j);
        }
      }
      onecat_vram_free(sessions[r], out);
      onecat_vram_free(sessions[r], in);
    });
  }
  for (auto& worker : workers) worker.join();
  std::puts("[PASS] TP4 verify AllGather 128 alternating K5/K6 packets");
}

#include "mla_compact_tp4.cuh"
#include "mla_index_tp4.cuh"
#include "mla_b1_tp4.cuh"
#include "mla_verify_tp4.cuh"
#include "mla_owner_tp4.cuh"
}  // namespace

int main(int argc, char** argv) {
  const bool compact = argc == 2 && std::strcmp(argv[1], "--tp4-compact") == 0;
  const bool index = argc == 2 && std::strcmp(argv[1], "--tp4-index") == 0;
  const bool verify = argc == 2 && std::strcmp(argv[1], "--tp4-verify") == 0;
  const bool owner = argc == 2 && std::strcmp(argv[1], "--tp4-owner") == 0;
  const bool medium = argc == 2 && std::strcmp(argv[1], "--tp4-medium") == 0;
  if (!compact && !index && !verify && !owner && !medium &&
      (argc != 2 || std::strcmp(argv[1], "--tp4") != 0)) {
    fail("usage: test_mla_tp4 --tp4 | --tp4-compact | --tp4-index | "
         "--tp4-verify | --tp4-owner | --tp4-medium");
  }
  if (onecat_abi_version() != ONECAT_ABI_VERSION) fail("ABI version mismatch");
  int32_t count = 0;
  CHECK_OK(onecat_device_count(&count));
  if (count != kTP) fail("need exactly four visible devices, got %d", count);
  uint8_t uuid[kTP][16];
  for (int r = 0; r < kTP; ++r) {
    OnecatDeviceInfo info{};
    CHECK_OK(onecat_device_query(r, &info));
    const unsigned peers = ((1u << kTP) - 1) ^ (1u << r);
    if (info.sm_major != 7 || info.sm_minor != 0 ||
        (info.nvlink_peers_mask & peers) != peers) {
      fail("rank %d: need SM70 and full NVLink mesh, got SM%d%d mask=%#x", r,
           info.sm_major, info.sm_minor, info.nvlink_peers_mask);
    }
    CHECK_OK(onecat_device_uuid(r, uuid[r]));
    for (int p = 0; p < r; ++p) {
      if (std::memcmp(uuid[p], uuid[r], 16) == 0) {
        fail("ranks %d and %d share a GPU", p, r);
      }
    }
    CHECK_OK(onecat_session_create(r, &sessions[r]));
  }
  CHECK_OK(onecat_comm_create_local_p2p(sessions, kTP, comms));
  for (int r = 0; r < kTP; ++r) {
    if (!onecat_comm_has_nvlink_p2p(comms[r])) fail("rank %d: no NVLink P2P", r);
  }
  if (owner || medium) {
    mla_owner::run(medium);
  } else if (verify) {
    mla_verify::run();
  } else if (index) {
    b1_check::run();
    for (int rows : {5, 6}) {
      for (int ratio : {1, 2}) {
        run_index(rows, ratio, 32768, 79);
        run_index(rows, ratio, 65536, 65216);
        run_index(rows, ratio, 98304, 65539);
      }
    }
  } else if (compact) {
    run_compact(9, 16385, 16385);       // First long row above one-shot size.
    run_compact(17, 155007, 155007);    // All partial lengths, 7 scalar lanes.
    run_compact(55, 155003, 155001);    // Multi-chunk, clipped scalar suffix.
    run_compact(60, 32768, 32768);      // Compact exactly 1920 KiB LL; dense RS+AG.
    run_compact(61, 32768, 32768);      // First aligned compact size above LL.
    run_compact(216, 155000, 155000);   // Multi-chunk, no scalar tail.
  } else {
    verify_gathers();
    for (int packed : {0, 1}) {
      for (int ratio : {1, 2}) run(packed, ratio);
    }
  }
  for (auto comm : comms) onecat_comm_destroy(comm);
  for (auto session : sessions) onecat_session_destroy(session);
  if (medium) std::puts("[PASS] MLA TP4 medium owner vs dense scores, ordered IDs and replay");
  else if (owner) std::puts("[PASS] MLA TP4 owner vs dense FP32 scores, ordered top-512 and L20 blocks");
  else if (verify) std::puts("[PASS] MLA TP4 FP32 compact vs dense verify graph scores and ordered IDs");
  else if (index) std::puts("[PASS] MLA TP4 verify graph scores vs one-row FP32");
  else std::puts(compact ? "[PASS] MLA TP4 dense vs compact scores and ordered top-k"
                         : "[PASS] MLA TP4 FP16/FP4 index and attention graph replay");
  return EXIT_SUCCESS;
}

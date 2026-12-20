// SPDX-License-Identifier: Apache-2.0
// test_markov_groups: four reserved NVLink SM70s, GROUPS (optional SHADOW/TILE4).
// Only the public Markov entry point touches the P2P-LL mailboxes.
#include "onecat/comm.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr int kTP = 4, kGroups = 4, kSlots = kTP * kGroups;
constexpr int kCtas = 80, kDim = 256, kSteps = 5, kBatch = 4;
constexpr int kShard = 38 * kCtas + 37;  // 38/39 rows: whole tiles and tails.
constexpr int kVocab = kTP * kShard;
constexpr int kShort = (32 + 2 * 16 * kCtas) * 4, kLarge = 16 * 1024;  // bytes
constexpr int kShadow = 12 * 1024 / 4, kGrouped = 13 * 1024 / 4;  // u32 offsets
constexpr int kShadowWords = 2 + 2 * kSteps * kTP;
constexpr int kGroupWords = 2 + 2 * kSteps * kSlots;
static_assert(kShadowWords == 42 && kGroupWords == 162);
constexpr int kGuard = 16, kFill = 0xa5;
constexpr uint32_t kCanary = 0xa5a5a5a5u;

struct Shape {
  int rows;
  int bytes[kTP];
};
// Odd cycle: alternating eager/graph visits each shape twice in each mode.
// B4 reuses LL rows 1..3. At 16 KiB minus one only the shadow is eligible.
constexpr Shape kShapes[] = {
    {1, {kLarge, kLarge, kLarge, kLarge}},
    {4, {kLarge, kLarge, kLarge, kLarge}},
    {1, {kLarge, kShort, kShort, kShort}},
    {1, {kShort, kLarge, kLarge, kLarge}},
    {1, {kLarge - 1, kShort, kLarge, kShort}},
};
constexpr int kCycle = sizeof(kShapes) / sizeof(kShapes[0]);
constexpr int kRuns = 4 * kCycle;

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] test_markov_groups: ");
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::fflush(stderr);
  // A launch failure may leave peers polling. Do not drain them on exit.
  std::_Exit(EXIT_FAILURE);
}

void check(OnecatStatus status, const char* call, int line) {
  if (status != ONECAT_OK) {
    fail("line %d: %s (%d): %s", line, call, int(status), onecat_last_error());
  }
}
#define OK(call) check((call), #call, __LINE__)

struct Input {
  int32_t anchors[kBatch];
  half logits[kBatch][kSteps][kShard];
};
struct alignas(16) Output {
  // Keep the workspace 8-byte aligned for both optional records.
  uint32_t scratch[kGuard + kLarge / 4 + kGuard];
  int32_t draft[kBatch * kSteps + kGuard];
};
struct Device {
  alignas(16) uint16_t head[kShard][kDim];
  half embed[kVocab][kDim];
  Input live, staged[kRuns];
  Output out, saved[kRuns];
};
struct Rank {
  OnecatStream stream{};
  OnecatGraphCache graph{};
  void* ll{};
  Device* dev{};
  Input inputs[kRuns];
  Output results[kRuns];
};

// A single BF16 unit weight per row adds an exact, context-dependent FP32
// fraction. Ties survive, but using a stale anchor or local winner is visible.
float bias(int token) { return (1 + token % 31) * 0x1p-10f; }

void generate(Input& x, int rank, int n) {
  for (int b = 0; b < kBatch; ++b) {
    x.anchors[b] = (503 * n + 71 * b + 93) % kVocab;
    for (int s = 0; s < kSteps; ++s) {
      half* row = x.logits[b][s];
      std::fill_n(row, kShard, __float2half(-1024.f));
      const int base = kSlots * (n * kSteps + s - 32) + b;
      const int rank_order = (rank + n + b + s) % kTP;
      for (int g = 0; g < kGroups; ++g) {
        const int slot = rank * kGroups + g;
        const int stripe = (3 * slot + 7 * n + b + 5 * s) % (kCtas / kGroups);
        const int c = stripe * kGroups + g;
        const int begin = c * kShard / kCtas;
        const int end = (c + 1) * kShard / kCtas;
        // Rotate through all four winning ranks, then tie all 16 groups.
        const int group_order = (g + 2 * n + b + 3 * s) % kGroups;
        const int order = kGroups * rank_order + group_order;
        const half score = __float2half(float(s == 4 ? base : base + order));
        row[s < 2 ? end - 1 : begin + (n + 7 * slot + b) % 36] = score;
        if (s == 1) row[begin + 31] = score;  // Tile vs. scalar tail.
        if (s == 2) {  // Different CTAs in the same group.
          row[((c + kGroups) % kCtas) * kShard / kCtas] = score;
        }
      }
    }
  }
}

struct Peak {
  float score = -INFINITY;
  int32_t id = -1;
  void consider(float value, int token) {
    if (value > score) {
      score = value;
      id = token;
    }
  }
};
struct Expected {
  Peak groups[kSteps][kSlots], shadow[kSteps][kTP];
  int32_t draft[kBatch * kSteps];
};

// Scan actual inputs in increasing global ID order (first maximum wins).
// Compute the global and old rank maxima directly, not from the group record.
Expected reference(const std::vector<Rank>& gpu, int n, int rows) {
  Expected ref{};
  for (int b = 0; b < rows; ++b) {
    int prev = gpu[0].inputs[n].anchors[b];
    for (int s = 0; s < kSteps; ++s) {
      Peak best;
      const float dot = bias(prev);
      for (int r = 0; r < kTP; ++r) {
        const half* row = gpu[r].inputs[n].logits[b][s];
        for (int v = 0; v < kShard; ++v) {
          const int id = r * kShard + v;
          const float score = __half2float(row[v]) + dot;
          best.consider(score, id);
          if (rows == 1) {
            // Invert the floor-partitioned CTA boundaries for this row.
            const int cta = ((v + 1) * kCtas - 1) / kShard;
            ref.groups[s][r * kGroups + cta % kGroups].consider(score, id);
            ref.shadow[s][r].consider(score, id);
          }
        }
      }
      prev = best.id;
      ref.draft[b * kSteps + s] = prev;
    }
  }
  return ref;
}

template <int Width>
void check_record(int n, const char* name, const uint32_t* data, uint32_t magic,
                  uint32_t anchor, const Peak (&peaks)[kSteps][Width]) {
  if (data[0] != magic || data[1] != anchor) {
    fail("run=%d %s header/anchor (%08x,%u), want (%08x,%u)", n, name,
         data[0], data[1], magic, anchor);
  }
  for (int s = 0; s < kSteps; ++s) {
    for (int i = 0; i < Width; ++i) {
      const uint32_t* pair = data + 2 + 2 * (s * Width + i);
      const Peak& want = peaks[s][i];
      uint32_t bits;
      std::memcpy(&bits, &want.score, sizeof(bits));
      if (pair[0] != bits || pair[1] != uint32_t(want.id)) {
        fail("run=%d %s step=%d slot=%d got (%08x,%u) want (%08x,%d)",
             n, name, s, i, pair[0], pair[1], bits, want.id);
      }
    }
  }
}

void verify(const std::vector<Rank>& gpu, int n) {
  const Shape& shape = kShapes[n % kCycle];
  const Expected ref = reference(gpu, n, shape.rows);
  const uint32_t anchor = gpu[0].inputs[n].anchors[0];
  for (int r = 0; r < kTP; ++r) {
    const Output& out = gpu[r].results[n];
    const uint32_t* ws = out.scratch + kGuard;
    const bool observe = r == 0 && shape.rows == 1;
    const bool groups = observe && shape.bytes[r] >= kLarge;
#if defined(ONECAT_PROPOSAL_SHADOW)
    const bool shadow =
        observe && shape.bytes[r] >= 4 * (kShadow + kShadowWords);
#else
    constexpr bool shadow = false;
#endif
    if (groups) {
      check_record(n, "groups", ws + kGrouped, 0x57473136u, anchor, ref.groups);
    }
    if (shadow) {
      check_record(n, "shadow", ws + kShadow, 0x57423401u, anchor, ref.shadow);
    }
    // Include gaps, disabled records, bytes beyond the advertised capacity,
    // both workspace guards and the unused draft rows on every rank.
    for (int i = -kGuard; i < kLarge / 4 + kGuard; ++i) {
      if (i >= 0 && i < kShort / 4) continue;
      if (groups && i >= kGrouped && i < kGrouped + kGroupWords) continue;
      if (shadow && i >= kShadow && i < kShadow + kShadowWords) continue;
      if (ws[i] != kCanary) {
        fail("run=%d rank=%d workspace byte=%d canary got %08x", n, r, 4 * i,
             ws[i]);
      }
    }
    for (int i = 0; i < kBatch * kSteps + kGuard; ++i) {
      if (i < shape.rows * kSteps) {
        if (out.draft[i] != ref.draft[i]) {
          fail("run=%d rank=%d row=%d step=%d draft=%d want %d", n, r,
               i / kSteps, i % kSteps, out.draft[i], ref.draft[i]);
        }
      } else if (uint32_t(out.draft[i]) != kCanary) {
        fail("run=%d rank=%d draft canary index=%d", n, r, i);
      }
    }
  }
}

OnecatSpecMarkovDesc descriptor(const Rank& g, int rank, int key) {
  Device* d = g.dev;
  OnecatSpecMarkovDesc desc{};
  desc.base_logits_fp16 = d->live.logits;
  desc.markov_embed_fp16 = d->embed;
  desc.markov_head_bf16 = d->head;
  desc.prev_or_anchor_tokens = d->live.anchors;
  desc.draft_out = d->out.draft;
  desc.workspace = d->out.scratch + kGuard;
  desc.workspace_bytes = kShapes[key].bytes[rank];
  desc.p2p_ll_handle = g.ll;
  desc.num_seqs = kShapes[key].rows;
  desc.tp_size = kTP;
  desc.block_size = kSteps;
  desc.local_vocab = kShard;
  desc.full_vocab = kVocab;
  desc.vocab_start = rank * kShard;
  desc.rank_dim = kDim;
  return desc;
}

void prepare(Rank& g, int r, OnecatSession session, OnecatComm comm) {
  g.stream = onecat_session_compute_stream(session);
  if (!g.stream) fail("rank %d: missing compute stream", r);
  OK(onecat_p2p_ll_init(comm, &g.ll));
  if (!g.ll) fail("rank %d: missing P2P-LL handle", r);
  // num_seqs=0 preloads every persistent specialization before peers poll.
  OnecatSpecMarkovDesc preload{};
  OK(onecat_spec_markov_multi_step_bf16(&preload, g.stream));
  void* ptr = nullptr;
  OK(onecat_vram_alloc(session, sizeof(Device), &ptr));
  g.dev = static_cast<Device*>(ptr);
  Device* d = g.dev;
  std::vector<half> embed(kVocab * kDim, __float2half(0.f));
  std::vector<uint16_t> head(kShard * kDim, 0);
  for (int i = 0; i < kVocab; ++i) embed[i * kDim] = __float2half(bias(i));
  for (int v = 0; v < kShard; ++v) head[v * kDim] = 0x3f80;  // BF16 +1
  for (int n = 0; n < kRuns; ++n) generate(g.inputs[n], r, n);
  OK(onecat_memcpy_h2d_async(d->embed, embed.data(), sizeof(d->embed),
                             g.stream));
  OK(onecat_memcpy_h2d_async(d->head, head.data(), sizeof(d->head), g.stream));
  OK(onecat_memcpy_h2d_async(d->staged, g.inputs, sizeof(g.inputs), g.stream));
  OK(onecat_memset_async(&d->out, kFill, sizeof(Output), g.stream));
  OK(onecat_memset_async(d->out.scratch + kGuard, 0, kShort, g.stream));
  OK(onecat_stream_sync(g.stream));

  OK(onecat_graph_cache_create(session, &g.graph));
  for (int key = 0; key < kCycle; ++key) {
    const auto desc = descriptor(g, r, key);
    OK(onecat_graph_begin_capture(g.graph, g.stream));
    OK(onecat_spec_markov_multi_step_bf16(&desc, g.stream));
    OK(onecat_graph_end_capture(g.graph, key, g.stream));
  }
}

void enqueue(Rank& g, int r) {
  Device* d = g.dev;
  for (int n = 0; n < kRuns; ++n) {
    const int key = n % kCycle;
    OK(onecat_memcpy_d2d_async(&d->live, d->staged + n, sizeof(Input),
                               g.stream));
    // Keep the monotonic Markov state and LL handle live. Poison both records
    // and drafts each time, then snapshot before the next launch can reuse them.
    OK(onecat_memset_async(d->out.scratch + kGuard + kShort / 4, kFill,
                           kLarge - kShort, g.stream));
    OK(onecat_memset_async(d->out.draft, kFill, sizeof(d->out.draft), g.stream));
    if (n % 2) {
      OK(onecat_graph_launch(g.graph, key, g.stream));
    } else {
      const auto desc = descriptor(g, r, key);
      OK(onecat_spec_markov_multi_step_bf16(&desc, g.stream));
    }
    OK(onecat_memcpy_d2d_async(d->saved + n, &d->out, sizeof(Output),
                               g.stream));
  }
}

template <class F>
void on_ranks(const OnecatSession* sessions, F fn) {
  std::thread workers[kTP];
  for (int r = 0; r < kTP; ++r) {
    workers[r] = std::thread([&, r] {
      OK(onecat_session_bind_thread(sessions[r]));
      fn(r);
    });
  }
  for (auto& worker : workers) worker.join();
}
}  // namespace

int main() {
  if (onecat_abi_version() != ONECAT_ABI_VERSION) fail("ABI version mismatch");
  int32_t count = 0;
  OK(onecat_device_count(&count));
  if (count != kTP) fail("need exactly four visible GPUs, got %d", count);
  OnecatSession sessions[kTP]{};
  OnecatComm comms[kTP]{};
  uint8_t uuid[kTP][16];
  for (int r = 0; r < kTP; ++r) {
    OnecatDeviceInfo info{};
    OK(onecat_device_query(r, &info));
    const unsigned peers = ((1u << kTP) - 1) ^ (1u << r);
    if (info.sm_major != 7 || info.sm_minor != 0 || info.sm_count < kCtas ||
        (info.nvlink_peers_mask & peers) != peers) {
      fail("rank %d: need full SM70 and TP4 mesh, got SM%d%d SMs=%d mask=%#x",
           r, info.sm_major, info.sm_minor, info.sm_count,
           info.nvlink_peers_mask);
    }
    OK(onecat_device_uuid(r, uuid[r]));
    for (int p = 0; p < r; ++p) {
      if (std::memcmp(uuid[p], uuid[r], 16) == 0) {
        fail("ranks %d,%d share GPU", p, r);
      }
    }
    OK(onecat_session_create(r, &sessions[r]));
  }
  OK(onecat_comm_create_local_p2p(sessions, kTP, comms));
  for (int r = 0; r < kTP; ++r) {
    if (!onecat_comm_has_nvlink_p2p(comms[r]) ||
        onecat_comm_rank(comms[r]) != r || onecat_comm_world_size(comms[r]) != kTP) {
      fail("rank %d: missing TP4 NVLink communicator", r);
    }
  }

  std::vector<Rank> gpu(kTP);
  // LL initialization is collective. Join after preload/capture on all GPUs,
  // then queue the entire mixed sequence without intervening host barriers.
  on_ranks(sessions, [&](int r) { prepare(gpu[r], r, sessions[r], comms[r]); });
  on_ranks(sessions, [&](int r) { enqueue(gpu[r], r); });
  for (auto& g : gpu) {
    OK(onecat_memcpy_d2h_async(g.results, g.dev->saved, sizeof(g.results),
                               g.stream));
    OK(onecat_stream_sync(g.stream));
  }
  for (int n = 0; n < kRuns; ++n) verify(gpu, n);
  for (auto& g : gpu) onecat_graph_cache_destroy(g.graph);
  for (int r = 0; r < kTP; ++r) {
    onecat_vram_free(sessions[r], gpu[r].dev);
    onecat_p2p_ll_release(gpu[r].ll);
  }
  for (auto comm : comms) onecat_comm_destroy(comm);
  for (auto session : sessions) onecat_session_destroy(session);
  std::puts("[PASS] test_markov_groups");
  return EXIT_SUCCESS;
}

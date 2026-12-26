// SPDX-License-Identifier: Apache-2.0
// test_markov_groups: four reserved NVLink SM70s, GROUPS (optional SHADOW/TILE4).
// Only the public Markov entry point touches the P2P-LL mailboxes.
#include "onecat/comm.h"
#include "onecat/ops_spec_decode.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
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
constexpr int kWideGroups = 8, kWideSlots = kTP * kWideGroups;
constexpr int kCtas = 80, kDim = 256, kSteps = 5, kBatch = 4;
constexpr int kShard = 38 * kCtas + 37;  // 38/39 rows: whole tiles and tails.
constexpr int kVocab = kTP * kShard;
constexpr int kShort = (32 + 2 * 16 * kCtas) * 4, kLarge = 16 * 1024;  // bytes
constexpr int kShadow = 12 * 1024 / 4, kGrouped = 13 * 1024 / 4;  // u32 offsets
constexpr int kShadowWords = 2 + 2 * kSteps * kTP;
constexpr int kGroupWords = 2 + 2 * kSteps * kSlots;
constexpr int kWideWords = 2 + 2 * kSteps * kWideSlots;
static_assert(kShadowWords == 42 && kGroupWords == 162 && kWideWords == 322);
constexpr int kBranchBytes = kLarge + 32, kWideBytes = kLarge + 64;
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
    // Live magic and exact capacity must not enable other shapes.
    {1, {kBranchBytes, kBranchBytes, kBranchBytes, kBranchBytes}},
    {4, {kBranchBytes, kBranchBytes, kBranchBytes, kBranchBytes}},
    {1, {kWideBytes, kWideBytes, kWideBytes, kWideBytes}},
    {4, {kWideBytes, kWideBytes, kWideBytes, kWideBytes}},
};
constexpr int kCycle = sizeof(kShapes) / sizeof(kShapes[0]);
constexpr int kNarrowKey = kCycle, kWideKey = kCycle + 1;
constexpr int kSmallRuns = 4 * kCycle;

constexpr int kFullShard = 32320, kFullVocab = kTP * kFullShard;
constexpr int kCtaRows = kFullShard / kCtas;
constexpr int kStripeRows = kWideGroups * kCtaRows;
static_assert(kStripeRows == 3232 && kFullShard % kStripeRows == 0);
static_assert(kWideSlots * kWideGroups <= kCtaRows);
// staged[5].anchors[0] = 2608: slot 0 under Y1, keeping step 0 uniform.
constexpr int kWideAnchorInput = 5;
constexpr int kNanStep = 2, kNanRank = 1;
constexpr uint32_t kEnable = 0x51424e31u, kWideEnable = 0x51424e33u;
constexpr uint32_t kUnit = 1u << 23, kLane31 = kUnit - kUnit / kWideSlots;
using Control = uint32_t[8];
static_assert(kLarge + sizeof(Control) == kBranchBytes);
constexpr int kFaultRank = kTP - 1;
enum class PeerFault { None, BadTicket, NoMagic };
struct BranchCase {
  int bytes;
  bool graph;
  Control control;
  bool inject_nan = false;
  PeerFault fault = PeerFault::None;
  bool enabled(int rank = 0) const {
    if (rank == kFaultRank && fault == PeerFault::NoMagic) return false;
    return (bytes == kWideBytes && control[0] == kWideEnable) ||
           (bytes == kBranchBytes && control[0] == kEnable);
  }
  bool wide(int rank = 0) const { return bytes == kWideBytes && enabled(rank); }
  int nan_rank() const { return wide() ? kTP - 1 : kNanRank; }
};
// Same LL handle and workspace; one graph and input fixture per capacity.
// Even the size controls have live magic just beyond the ordinary workspace.
constexpr BranchCase kCases[] = {
    {kLarge, false, {kEnable}},
    {kBranchBytes - 1, false, {kEnable}},
    {kBranchBytes + 1, false, {kEnable}},
    {kBranchBytes, false, {0}},
    {kBranchBytes, false, {kEnable, 0, kUnit - 1, 0, 12345}},
    {kBranchBytes, true, {kEnable, 0, kUnit - 1, 0, 12345}},
    {kBranchBytes, true, {kEnable, kUnit - 1, 0, kUnit - 1, kUnit - 1}},
    {kBranchBytes, true, {0, 11, 22, 33, 44}},
    {kBranchBytes, true, {kEnable, kUnit / 16 - 1, 7654321, 3456789, 0}},
    {kBranchBytes, true, {kEnable, kUnit / 16, 7654321, 3456789, 0}},
    {kBranchBytes, true, {kEnable, 1234567, kUnit, 3456789, 123}},  // bad ticket
    {kBranchBytes, true, {kEnable, 1234567, 543210, 3456789, 123}, true},
    {kBranchBytes, true, {kEnable, 1234567, 543210, 3456789, 123}},
    // Neither a neighboring capacity nor the other version's magic opts in.
    {kWideBytes - 1, false, {kWideEnable}},
    {kWideBytes + 1, false, {kWideEnable}},
    {kBranchBytes, true, {kWideEnable}},
    {kWideBytes, true, {kEnable}},
    {kWideBytes, false, {0}},
    {kWideBytes, false, {kWideEnable, kUnit - 1, 0, kUnit - 1, 0}},
    {kWideBytes, true, {kWideEnable, kUnit - 1, 0, kUnit - 1, 0}},
    // Same graph, capacity and valid tickets; pre-Y1 magic must go greedy.
    {kWideBytes, true, {0x51424e32u, kUnit - 1, 0, kUnit - 1, 0}},
    // Uniform first row: cross 15/16 and 30/31 on the SAME graph.
    {kWideBytes, true, {kWideEnable, kUnit / 2 - 1, 456, 123, 789}},
    {kWideBytes, true, {kWideEnable, kUnit / 2, 456, 123, 789}},
    {kWideBytes, true, {0, 11, 22, 33, 44}},
    {kWideBytes, true, {kWideEnable, kLane31 - 1, 7654321, 3456789, 0}},
    {kWideBytes, true, {kWideEnable, kLane31, 7654321, 3456789, 0}},
    {kWideBytes, true, {kWideEnable, 0, kUnit - 1, 0, kUnit - 1}},
    {kWideBytes, true, {kWideEnable, 0, kUnit, 0, 0}},
    {kWideBytes, true, {kWideEnable, 0, 123, 456, 789}, true},
    // Rank 3 alone falls back to ID zero at j=3 or goes greedy throughout.
    // All ranks must drain the same LL rows and complete the next replay.
    {kWideBytes, true, {kWideEnable, 0, 123, 456, kUnit - 1}, false,
     PeerFault::BadTicket},
    {kWideBytes, true, {kWideEnable, 0, 123, 456, kUnit - 1}, false,
     PeerFault::NoMagic},
    {kWideBytes, true, {kWideEnable, 0, 123, 456, kUnit - 1}},
    {kBranchBytes, true, {kEnable, 0, kUnit - 1, 0, 12345}},
};
constexpr int kFullRuns = sizeof(kCases) / sizeof(kCases[0]);
constexpr int kRuns = kSmallRuns + kFullRuns;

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
  uint32_t scratch[kGuard + kWideBytes / 4 + kGuard];
  int32_t draft[kBatch * kSteps + kGuard];
};
struct Device {
  alignas(16) uint16_t head[kFullShard][kDim];
  half embed[kFullVocab][kDim];
  Input live, staged[kSmallRuns];
  half full_logits[2][kSteps][kFullShard], saved_row[kFullShard];
  Control controls[kRuns];
  Output out, saved[kRuns];
};
struct Rank {
  OnecatStream stream{};
  OnecatGraphCache graph{};
  void* ll{};
  Device* dev{};
  Input inputs[kSmallRuns];
  Control controls[kRuns]{};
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

// One-hot embedding of the previous token's slot. In each new slot, only
// candidate `from` gets a positive dot, so EVERY ID in the next packet row
// reveals the actual embedding used. Reverse CTA order to test min-ID ties.
int slot_of(int id, int groups) {
  // The embedding is fixed even when this rank's control is disabled.
  const int g = groups == kWideGroups ? id % groups : (id / kCtaRows) % groups;
  return (id / kFullShard) * groups + g;
}
int candidate(int slot, int from, int groups) {
  const int r = slot / groups, g = slot % groups;
  const int base = r * kFullShard;
  if (groups == kGroups) return base + (20 - 3 * g) * kCtaRows + from;

  // Step 0 tickets selecting slots 31 and 16 force step 1 to check both
  // shard ends and the adjacent IDs across the first Y1 stripe boundary.
  // Only a rank-3 token activates the row-0 weight, so the small scan's
  // column-0 bias and this weight can never contribute together.
  if (from == kWideSlots - 1) {
    if (g == 0) return base;
    if (g == kWideGroups - 1) return base + kFullShard - 1;
  }
  if (from == kWideSlots / 2) {
    if (g == 0) return base + kStripeRows;
    if (g == kWideGroups - 1) return base + kStripeRows - 1;
  }

  // Preserve legacy CTA % 4 on every rank and CTA % 8 on the NoMagic
  // peer. On ranks 0..2 the contiguous CTA would exchange in slot g ^ 4.
  const int cta = (r == kFaultRank ? 72 : 76) - 7 * g;
  const int begin = cta * kCtaRows;
  return base + begin + kWideGroups * from + ((g - begin) & (kWideGroups - 1));
}
float gain(int slot, int from) {
  return 1.f + 0.25f * ((from * (1 + slot % 3)) % 4);
}
float logit(int s, int slot, int groups) {
  if (s == 0) return 0.f;  // Uniform: exact ticket boundaries.
  if (s == 1) return 1024.f + float(slot % 5);
  if (s == 2 && (slot == 0 || slot == 5 || slot >= 12)) return -1024.f;
  // Tie at from=0: slot 31 has the smaller token, despite coming last.
  if (s == 4 && groups == kWideGroups) return slot >= 30 ? 4.f : 0.f;
  if (s == 4) return slot % 3 == 0 ? 0.f : -4.f;
  return -0.25f * ((7 * slot + s) % 13);
}

struct Peak {
  float score = -INFINITY;
  int32_t id = INT_MAX;
  void consider(float value, int token) {
    if (value > score || (value == score && token < id)) {
      score = value;
      id = token;
    }
  }
};
struct Expected {
  Peak groups[kSteps][kSlots], shadow[kSteps][kTP];
  int32_t draft[kBatch * kSteps], peer_draft[kSteps];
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

// Independent sequential FP64 reference. Decode the ticket from the actual
// packet, then condition the next expected IDs and scores on that selection.
Expected full_reference(int n, const BranchCase& c, uint32_t anchor,
                        const uint32_t* data) {
  const int groups = c.bytes == kWideBytes ? kWideGroups : kGroups;
  const int slots = kTP * groups;
  const uint32_t magic = c.wide() ? 0x57473139u : 0x57473137u;
  if (c.enabled() && (data[0] != magic || data[1] != anchor)) {
    fail("run=%d branch header/anchor (%08x,%u)", n, data[0], data[1]);
  }
  Expected ref{};
  int prev = anchor, peer_prev = anchor;
  for (int s = 0; s < kSteps; ++s) {
    const bool corrupt = c.inject_nan && s == kNanStep;
    Peak best, candidates[kWideSlots];
    for (int i = 0; i < slots; ++i) {
      const int r = i / groups;
      // A local control fault changes only this shard's next embedding.
      const int from = slot_of(r == kFaultRank ? peer_prev : prev, groups);
      const int token = candidate(i, from, groups);
      const int legacy_cta = (token % kFullShard) / kCtaRows;
      // Wide LL always exchanges CTA % 8. Only a locally enabled Y1 scan
      // stripes the CTAs, making that residue equal to the token's low bits.
      const int group = c.wide(r) ? token % kWideGroups : legacy_cta % groups;
      const bool missing = corrupt && r == c.nan_rank();
      const int id = missing ? INT_MAX : token;
      const float score =
          missing ? -INFINITY : logit(s, i, groups) + gain(i, from);
      candidates[r * groups + group].consider(score, id);
      // Greedy must emit CTA % 4 even on the 32-candidate fixture.
      ref.groups[s][r * kGroups + legacy_cta % kGroups].consider(score, id);
      ref.shadow[s][r].consider(score, id);
      best.consider(score, id);
    }
    prev = best.id;
    if (c.enabled()) {
      const uint32_t ticket = s < 4 ? c.control[1 + s] : 0u;
      const bool bad = corrupt || ticket >= kUnit;
      double total = 0, prefix = 0;
      for (int i = 0; i < slots; ++i) {
        total += std::exp(double(candidates[i].score) - best.score);
      }
      uint32_t sum = 0;
      prev = bad ? 0 : -1;
      for (int i = 0; i < slots; ++i) {
        const Peak& p = candidates[i];
        const uint32_t* pair = data + 2 + 2 * (s * slots + i);
        prefix += std::exp(double(p.score) - best.score);
        const uint32_t end = uint32_t(std::lround(prefix * kUnit / total));
        uint32_t mass = 0;
        if (!bad) {
          mass = s < 4 ? end - sum : (p.id == best.id ? kUnit : 0u);
        }
        if (pair[0] != uint32_t(p.id) || pair[1] != mass) {
          fail("run=%d branch step=%d slot=%d got (%u,%u) want (%d,%u)",
               n, s, i, pair[0], pair[1], p.id, mass);
        }
        if (sum <= ticket && ticket < sum + pair[1]) prev = int(pair[0]);
        sum += pair[1];
      }
      if (sum != (bad ? 0u : kUnit) || prev < 0) {
        fail("run=%d step=%d ticket=%u sum=%u selected=%d", n, s, ticket,
             sum, prev);
      }
      if (c.wide() && s == 0 && !bad &&
          slot_of(prev, groups) != int(ticket / (kUnit / kWideSlots))) {
        fail("run=%d uniform wide ticket=%u selected=%d", n, ticket, prev);
      }
    }
    peer_prev = c.enabled(kFaultRank) ? prev : best.id;
    if (c.fault == PeerFault::BadTicket && s == 3) peer_prev = 0;
    ref.peer_draft[s] = peer_prev;
    ref.draft[s] = prev;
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
  const BranchCase* c = n < kSmallRuns ? nullptr : &kCases[n - kSmallRuns];
  const Shape& shape = kShapes[n % kCycle];
  const int rows = c ? 1 : shape.rows;
  const int packet_words = c && c->wide() ? kWideWords : kGroupWords;
  const int input = c ? (c->bytes == kWideBytes ? kWideAnchorInput : 0) : n;
  const uint32_t anchor = gpu[0].inputs[input].anchors[0];
  const uint32_t* packet = gpu[0].results[n].scratch + kGuard + kGrouped;
  const Expected ref = c ? full_reference(n, *c, anchor, packet)
                         : reference(gpu, n, rows);
  for (int r = 0; r < kTP; ++r) {
    const Output& out = gpu[r].results[n];
    const uint32_t* ws = out.scratch + kGuard;
    const bool observe = r == 0 && rows == 1;
    const int bytes = c ? c->bytes : shape.bytes[r];
    const bool groups = observe && bytes >= kLarge;
#if defined(ONECAT_PROPOSAL_SHADOW)
    const bool shadow = observe && bytes >= 4 * (kShadow + kShadowWords);
#else
    constexpr bool shadow = false;
#endif
    const int32_t* draft = c && r == kFaultRank ? ref.peer_draft : ref.draft;
    if (ws[0] != 0 || ws[1] != uint32_t((n + 1) * kSteps) ||
        ws[2] != uint32_t(draft[kSteps - 1])) {
      fail("run=%d rank=%d arrivals=%u done=%u prev=%u", n, r, ws[0], ws[1],
           ws[2]);
    }
    if (std::memcmp(ws + kLarge / 4, gpu[r].controls[n], sizeof(Control))) {
      fail("run=%d rank=%d control modified", n, r);
    }
    if (groups && !(c && c->enabled())) {
      check_record(n, "groups", ws + kGrouped, 0x57473136u, anchor, ref.groups);
    }
    if (shadow) {
      check_record(n, "shadow", ws + kShadow, 0x57423401u, anchor, ref.shadow);
    }
    // Include gaps, disabled records, bytes beyond the advertised capacity,
    // both workspace guards and the unused draft rows on every rank.
    for (int i = -kGuard; i < kWideBytes / 4 + kGuard; ++i) {
      if (i >= 0 && i < kShort / 4) continue;
      if (i >= kLarge / 4 && i < kBranchBytes / 4) continue;  // Only 8 words.
      if (groups && i >= kGrouped && i < kGrouped + packet_words) continue;
      if (shadow && i >= kShadow && i < kShadow + kShadowWords) continue;
      if (ws[i] != kCanary) {
        fail("run=%d rank=%d workspace byte=%d canary got %08x", n, r, 4 * i,
             ws[i]);
      }
    }
    for (int i = 0; i < kBatch * kSteps + kGuard; ++i) {
      if (i < rows * kSteps) {
        if (out.draft[i] != draft[i]) {
          fail("run=%d rank=%d row=%d step=%d draft=%d want %d", n, r,
               i / kSteps, i % kSteps, out.draft[i], draft[i]);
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
  const bool full = key >= kNarrowKey, wide = key == kWideKey;
  desc.base_logits_fp16 =
      full ? &d->full_logits[wide][0][0] : &d->live.logits[0][0][0];
  desc.markov_embed_fp16 = d->embed;
  desc.markov_head_bf16 = d->head;
  desc.prev_or_anchor_tokens =
      full ? d->staged[wide ? kWideAnchorInput : 0].anchors : d->live.anchors;
  desc.draft_out = d->out.draft;
  desc.workspace = d->out.scratch + kGuard;
  desc.workspace_bytes = full ? (wide ? kWideBytes : kBranchBytes)
                              : kShapes[key].bytes[rank];
  desc.p2p_ll_handle = g.ll;
  desc.num_seqs = full ? 1 : kShapes[key].rows;
  desc.tp_size = kTP;
  desc.block_size = kSteps;
  desc.local_vocab = full ? kFullShard : kShard;
  desc.full_vocab = kTP * desc.local_vocab;
  desc.vocab_start = rank * desc.local_vocab;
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
  std::vector<half> embed(kFullVocab * kDim, __float2half(0.f));
  std::vector<uint16_t> head(kFullShard * kDim, 0);
  for (int i = 0; i < kVocab; ++i) embed[i * kDim] = __float2half(bias(i));
  for (int v = 0; v < kShard; ++v) head[v * kDim] = 0x3f80;  // BF16 +1
  for (int n = 0; n < kSmallRuns; ++n) {
    generate(g.inputs[n], r, n);
    const int bytes = kShapes[n % kCycle].bytes[r];
    g.controls[n][0] = bytes == kWideBytes ? kWideEnable : kEnable;
  }
  for (int i = 0; i < kFullRuns; ++i) {
    const BranchCase& c = kCases[i];
    auto& control = g.controls[kSmallRuns + i];
    std::copy_n(c.control, 8, control);
    if (r == kFaultRank) {
      if (c.fault == PeerFault::BadTicket) control[4] = UINT32_MAX;
      if (c.fault == PeerFault::NoMagic) control[0] = 0;
    }
  }

  // Small scans use column 0. The full fixtures share weights and embeddings,
  // but use disjoint candidate CTAs, columns (1..16 / 17..48) and logits.
  std::vector<half> logits(2 * kSteps * kFullShard, __float2half(-2048.f));
  for (int wide = 0; wide < 2; ++wide) {
    const int groups = wide ? kWideGroups : kGroups;
    const int col = wide ? 1 + kSlots : 1;
    for (int i = 0; i < kFullVocab; ++i) {
      embed[i * kDim + col + slot_of(i, groups)] = __float2half(1.f);
    }
    for (int gidx = 0; gidx < groups; ++gidx) {
      const int slot = r * groups + gidx;
      for (int from = 0; from < kTP * groups; ++from) {
        const int v = candidate(slot, from, groups) - r * kFullShard;
        const float weight = gain(slot, from);
        uint32_t bits;
        std::memcpy(&bits, &weight, sizeof(bits));
        head[v * kDim + col + from] = uint16_t(bits >> 16);
        for (int s = 0; s < kSteps; ++s) {
          logits[(wide * kSteps + s) * kFullShard + v] =
              __float2half(logit(s, slot, groups));
        }
      }
    }
  }
  OK(onecat_memcpy_h2d_async(d->full_logits, logits.data(),
                             sizeof(d->full_logits), g.stream));
  OK(onecat_memcpy_h2d_async(d->controls, g.controls, sizeof(g.controls),
                             g.stream));
  OK(onecat_memcpy_h2d_async(d->embed, embed.data(), sizeof(d->embed),
                             g.stream));
  OK(onecat_memcpy_h2d_async(d->head, head.data(), sizeof(d->head), g.stream));
  OK(onecat_memcpy_h2d_async(d->staged, g.inputs, sizeof(g.inputs), g.stream));
  OK(onecat_memset_async(&d->out, kFill, sizeof(Output), g.stream));
  OK(onecat_memset_async(d->out.scratch + kGuard, 0, kShort, g.stream));
  OK(onecat_stream_sync(g.stream));

  OK(onecat_graph_cache_create(session, &g.graph));
  for (int key = 0; key <= kWideKey; ++key) {
    const auto desc = descriptor(g, r, key);
    OK(onecat_graph_begin_capture(g.graph, g.stream));
    OK(onecat_spec_markov_multi_step_bf16(&desc, g.stream));
    OK(onecat_graph_end_capture(g.graph, key, g.stream));
  }
}

void enqueue(Rank& g, int r) {
  Device* d = g.dev;
  for (int n = 0; n < kRuns; ++n) {
    const BranchCase* c = n < kSmallRuns ? nullptr : &kCases[n - kSmallRuns];
    const int key = c ? (c->bytes == kWideBytes ? kWideKey : kNarrowKey)
                      : n % kCycle;
    OK(onecat_memcpy_d2d_async(d->out.scratch + kGuard + kLarge / 4,
                               d->controls[n], sizeof(Control), g.stream));
    if (!c) {
      OK(onecat_memcpy_d2d_async(&d->live, d->staged + n, sizeof(Input),
                                 g.stream));
    }
    // All-NaN on one shard produces (-inf, INT_MAX) for all its groups.
    // Require a rejected row, successful completion and a clean replay.
    const bool poison = c && c->inject_nan && r == c->nan_rank();
    half* nan_row = d->full_logits[key == kWideKey][kNanStep];
    if (poison) {
      OK(onecat_memcpy_d2d_async(d->saved_row, nan_row, sizeof(d->saved_row),
                                 g.stream));
      OK(onecat_memset_async(nan_row, 0xff, sizeof(d->saved_row), g.stream));
    }
    // Keep the monotonic Markov state and LL handle live. Poison both records
    // and drafts each time, then snapshot before the next launch can reuse them.
    OK(onecat_memset_async(d->out.scratch + kGuard + kShort / 4, kFill,
                           kLarge - kShort, g.stream));
    OK(onecat_memset_async(d->out.draft, kFill, sizeof(d->out.draft), g.stream));
    if (c ? c->graph : n % 2 != 0) {
      OK(onecat_graph_launch(g.graph, key, g.stream));
    } else {
      auto desc = descriptor(g, r, key);
      if (c) desc.workspace_bytes = c->bytes;
      OK(onecat_spec_markov_multi_step_bf16(&desc, g.stream));
    }
    OK(onecat_memcpy_d2d_async(d->saved + n, &d->out, sizeof(Output),
                               g.stream));
    if (poison) {
      OK(onecat_memcpy_d2d_async(nan_row, d->saved_row, sizeof(d->saved_row),
                                 g.stream));
    }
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

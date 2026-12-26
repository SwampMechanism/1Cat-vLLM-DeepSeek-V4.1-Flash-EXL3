// SPDX-License-Identifier: Apache-2.0
// #16: AG -> broadcast -> AG on one LOCAL_P2P group, eager and captured.
// Reserve four full-mesh SM70 peers as visible devices 0..3. CTest skip: 77.
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>

namespace {
using Word = uint32_t;
constexpr int kTP = 4;
constexpr int kSkip = 77;
constexpr size_t kLL = 1024 * 1024;
constexpr size_t kGuard = 64;  // words on each side, preserving alignment
constexpr size_t kHidden = 4 * 5120;
constexpr size_t kPre = 4;

// deepseek_v41/pp_io.rs, pack_pp_egress at split 20 (no mirrors):
// hidden_fp32[M,4,5120] followed by pre_a[M,4], NOT interleaved rows.
constexpr size_t pp_bytes(size_t m) {
  return m * (kHidden + kPre) * sizeof(float);
}
static_assert(sizeof(float) == sizeof(Word));
static_assert(pp_bytes(12) == 983232 && pp_bytes(13) == 1065168);

struct Shape {
  int m;  // zero for synthetic broadcast sizes
  size_t bytes;
  size_t slice_bytes;  // per AG sender
};

// INT32, not floating AG: use the very same per-CTA LL generations and
// double-buffered slots as broadcast. Include idle CTAs and full 256 KiB
// channels. Each burst advances LL by 12 + 3 turns and push by 3, so the
// next replay sees the opposite slot in BOTH protocols.
constexpr Shape kShapes[] = {
    {12, pp_bytes(12), 12 * 129 * 8},
    {13, pp_bytes(13), 13 * 129 * 8},
    {0, kLL, kLL / kTP},
    {0, kLL + 8, kLL / kTP},
    {0, 8, 8},
    {0, kLL + 16, kLL / kTP},
};
constexpr int kTurns = sizeof(kShapes) / sizeof(kShapes[0]);
constexpr int kPasses = 4;  // checked eager warmup, two replays, eager again

// Separate results for both gathers and every turn; no copies, waits or
// buffer recycling between collectives. Unused capacity is also a guard.
template <size_t N>
using Guarded = Word[kGuard + N + kGuard];
struct Gather {
  Guarded<kLL / kTP / sizeof(Word)> send;
  Guarded<kLL / sizeof(Word)> recv;
};
struct Turn {
  Gather ag[2];
  Guarded<pp_bytes(13) / sizeof(Word)> broadcast;
};
constexpr size_t kArenaBytes = kTurns * sizeof(Turn);

struct Rank {
  OnecatSession session{};
  OnecatStream stream{};
  OnecatComm comm{};
  OnecatGraphCache graph{};
  OnecatEvent done{};
  Turn *device{}, *host{};
};

OnecatComm abort_group = nullptr;

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] TP4 broadcast turns: ");
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  if (abort_group && onecat_comm_abort(abort_group) != ONECAT_OK)
    std::fprintf(stderr, "abort failed: %s\n", onecat_last_error());
  std::fflush(stderr);
  std::_Exit(1);  // Never free a peer's staging under a polling kernel.
}

void check(OnecatStatus status, const char* expr, int line) {
  if (status != ONECAT_OK)
    fail("line %d: %s: %d (%s)", line, expr, int(status), onecat_last_error());
}
void check(cudaError_t status, const char* expr, int line) {
  if (status != cudaSuccess)
    fail("line %d: %s: %s", line, expr, cudaGetErrorString(status));
}
#define CHECK(call) check((call), #call, __LINE__)

bool have_mesh() {
  int32_t count = 0;
  CHECK(onecat_device_count(&count));
  if (count < kTP) {
    std::printf("[SKIP] need four SM70 GPUs, found %d\n", count);
    return false;
  }
  for (int r = 0; r < kTP; ++r) {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, r));
    if (prop.major != 7 || prop.minor != 0 || prop.multiProcessorCount < 8) {
      std::printf("[SKIP] device %d: sm_%d%d, %d SMs; need SM70 with >=8 SMs\n",
                  r, prop.major, prop.minor, prop.multiProcessorCount);
      return false;
    }
    for (int p = 0; p < kTP; ++p) {
      if (p == r) continue;
      int peer = 0, atomics = 0;
      CHECK(cudaDeviceCanAccessPeer(&peer, r, p));
      if (peer) {
        CHECK(cudaDeviceGetP2PAttribute(
            &atomics, cudaDevP2PAttrNativeAtomicSupported, r, p));
      }
      if (!peer || !atomics) {
        std::printf("[SKIP] no full NVLink mesh: %d -> %d peer=%d atomics=%d\n",
                    r, p, peer, atomics);
        return false;
      }
    }
  }
  return true;
}

// Permute (turn, source, field, index) into opaque bits. Do not round-trip
// the PP words through floating point, even for NaNs and signed zero.
void fill(Word* dst, size_t n, int turn, int src, int field) {
  static_assert(kTP * kPasses * kTurns * kTP * 4 <= (1 << 13));
  static_assert(pp_bytes(13) / sizeof(Word) < (1 << 19));
  const Word tag = Word((turn * kTP + src) * 4 + field) << 19;
  for (size_t i = 0; i < n; ++i) {
    Word x = (tag | Word(i)) ^ 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    dst[i] = x ^ (x >> 16);
  }
}

void image(Turn& t, const Shape& s, int turn, int rank, int root,
           bool expected) {
  std::memset(&t, 0x80 + (turn * kTP + rank) % 128, sizeof(t));
  const size_t slice = s.slice_bytes / sizeof(Word);
  for (int a = 0; a < 2; ++a) {
    fill(t.ag[a].send + kGuard, slice, turn, rank, a);
    if (expected) {
      for (int p = 0; p < kTP; ++p)
        fill(t.ag[a].recv + kGuard + p * slice, slice, turn, p, a);
    }
  }
  const int src = expected ? root : rank;
  Word* buf = t.broadcast + kGuard;
  if (s.m) {
    fill(buf, s.m * kHidden, turn, src, 2);
    fill(buf + s.m * kHidden, s.m * kPre, turn, src, 3);
  } else {
    fill(buf, s.bytes / sizeof(Word), turn, src, 2);
  }
}

void enqueue(Rank& r, int rotation) {
  for (int i = 0; i < kTurns; ++i) {
    const Shape& s = kShapes[i];
    Turn& t = r.device[i];
    auto gather = [&](Gather& g) {
      CHECK(onecat_comm_all_gather(r.comm, g.send + kGuard, g.recv + kGuard,
                                   s.slice_bytes / sizeof(Word),
                                   ONECAT_DTYPE_INT32, r.stream));
    };
    gather(t.ag[0]);
    CHECK(onecat_comm_broadcast(r.comm, t.broadcast + kGuard, s.bytes,
                                (rotation + i) % kTP, r.stream));
    gather(t.ag[1]);
  }
}

void verify(const Turn& got, const Turn& want, const Shape& s, int turn,
            int rank, int root, bool graph) {
  auto compare = [&](const auto& a, const auto& b, size_t bytes,
                     const char* op) {
    if (std::memcmp(a, b, sizeof(a)) == 0) return;
    const size_t i =
        std::mismatch(a, a + sizeof(a) / sizeof(Word), b).first - a;
    const bool guard = i < kGuard || i >= kGuard + bytes / sizeof(Word);
    fail(
        "%s turn=%d rank=%d root=%d M=%d bytes=%zu %s%s word=%d "
        "got=%08x expected=%08x",
        graph ? "graph" : "eager", turn, rank, root, s.m, s.bytes, op,
        guard ? " guard" : "", int(i) - int(kGuard), a[i], b[i]);
  };
  compare(got.broadcast, want.broadcast, s.bytes, "broadcast");
  for (int a = 0; a < 2; ++a) {
    compare(got.ag[a].send, want.ag[a].send, s.slice_bytes,
            a ? "AG-after send" : "AG-before send");
    compare(got.ag[a].recv, want.ag[a].recv, kTP * s.slice_bytes,
            a ? "AG-after recv" : "AG-before recv");
  }
}

// Poll every outstanding rank: a peer stuck waiting for a failed rank must
// not turn the original asynchronous error into a generic timeout.
void wait_all(const Rank (&ranks)[kTP], int rotation, int pass) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(20);
  unsigned pending = (1u << kTP) - 1;
  while (pending) {
    for (int p = 0; p < kTP; ++p) {
      if (!(pending & (1u << p))) continue;
      bool ready = false;
      if (onecat_event_query(ranks[p].done, &ready) != ONECAT_OK)
        fail("rotation=%d pass=%d rank=%d: %s", rotation, pass, p,
             onecat_last_error());
      if (ready) pending &= ~(1u << p);
    }
    if (!pending) return;
    if (std::chrono::steady_clock::now() >= deadline)
      fail("timeout: rotation=%d pass=%d pending=0x%x", rotation, pass,
           pending);
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void run(Rank (&ranks)[kTP]) {
  auto want = std::make_unique<Turn>();
  for (int rotation = 0; rotation < kTP; ++rotation) {
    const uint64_t key = rotation + 1;
    for (int pass = 0; pass < kPasses; ++pass) {
      const bool graph = pass == 1 || pass == 2;
      const int base = (rotation * kPasses + pass) * kTurns;
      if (pass == 1) {
        for (Rank& r : ranks) {
          CHECK(onecat_session_bind_thread(r.session));
          CHECK(onecat_graph_begin_capture(r.graph, r.stream));
          enqueue(r, rotation);
          CHECK(onecat_graph_end_capture(r.graph, key, r.stream));
        }
      }
      for (int p = 0; p < kTP; ++p) {
        Rank& r = ranks[p];
        for (int i = 0; i < kTurns; ++i)
          image(r.host[i], kShapes[i], base + i, p, (rotation + i) % kTP,
                false);
        CHECK(onecat_memcpy_h2d_async(r.device, r.host, kArenaBytes, r.stream));
      }
      // No host rendezvous on this verified device mesh. Submit all four
      // complete bursts before readback; vary which peer gets a head start.
      for (int p = 0; p < kTP; ++p) {
        Rank& r = ranks[(p + pass) % kTP];
        CHECK(onecat_session_bind_thread(r.session));
        if (graph) {
          CHECK(onecat_graph_launch(r.graph, key, r.stream));
        } else {
          enqueue(r, rotation);
        }
      }
      for (Rank& r : ranks) {
        // Reuse pinned storage in stream order, after its H2D has completed.
        CHECK(onecat_memcpy_d2h_async(r.host, r.device, kArenaBytes, r.stream));
        CHECK(onecat_event_record(r.done, r.stream));
      }
      wait_all(ranks, rotation, pass);
      for (int p = 0; p < kTP; ++p) {
        for (int i = 0; i < kTurns; ++i) {
          const int root = (rotation + i) % kTP;
          image(*want, kShapes[i], base + i, p, root, true);
          verify(ranks[p].host[i], *want, kShapes[i], base + i, p, root, graph);
        }
      }
    }
  }
}
}  // namespace

int main() {
  if (onecat_abi_version() != ONECAT_ABI_VERSION) fail("ABI mismatch");
  if (!have_mesh()) return kSkip;
  const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
  if (blocking && blocking[0] == '1')
    fail("CUDA_LAUNCH_BLOCKING=1 prevents asynchronous TP4 submission");

  Rank ranks[kTP]{};
  OnecatSession sessions[kTP]{};
  OnecatComm comms[kTP]{};
  for (int p = 0; p < kTP; ++p) {
    CHECK(onecat_session_create(p, &sessions[p]));
    ranks[p].session = sessions[p];
  }
  CHECK(onecat_comm_create_local_p2p(sessions, kTP, comms));
  for (int p = 0; p < kTP; ++p) {
    Rank& r = ranks[p];
    r.comm = comms[p];
    if (!r.comm || onecat_comm_rank(r.comm) != p ||
        onecat_comm_world_size(r.comm) != kTP ||
        !onecat_comm_has_nvlink_p2p(r.comm))
      fail("rank %d: runtime did not verify the advertised TP4 NVLink mesh", p);
    CHECK(onecat_session_bind_thread(r.session));
    r.stream = onecat_session_compute_stream(r.session);
    if (!r.stream) fail("rank %d: missing compute stream", p);
    CHECK(onecat_graph_cache_create(r.session, &r.graph));
    CHECK(onecat_event_create(r.session, false, &r.done));
    CHECK(cudaMalloc(&r.device, kArenaBytes));
    CHECK(cudaMallocHost(&r.host, kArenaBytes));
  }
  abort_group = comms[0];
  run(ranks);
  abort_group = nullptr;
  for (Rank& r : ranks) {
    CHECK(onecat_session_bind_thread(r.session));
    onecat_graph_cache_destroy(r.graph);
    onecat_event_destroy(r.done);
    CHECK(cudaFree(r.device));
    CHECK(cudaFreeHost(r.host));
    onecat_comm_destroy(r.comm);
  }
  for (OnecatSession s : sessions) onecat_session_destroy(s);
  std::puts(
      "[PASS] SM70 TP4 AG/broadcast/AG: all roots, M=12/13, LL boundary, "
      "eager + graph replays, bitwise data and guards");
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Single-GPU FP32 selector replay. No scoring, collective or model weights.
// ONECAT_RADIX_FAST takes 5/6 rows, topk=512 and width > 16384. By default
// compare against seven rows with -1 positions appended. Manual --parallel
// compares the parallel selector against ONECAT_RADIX_FAST at identical K.
#include "onecat/ops_attention.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>

namespace {
constexpr int kRef = 7, kTop = 512, kBlocks = 2048, kBlock = 8;
constexpr int kWindow = kBlocks * kBlock, kMaxHorizon = 98304;
constexpr int kGuard = 64, kFill = 0x55, kPoison = 0x55555555;
constexpr int kSamples = 9, kRepeats = 4;
enum Op { Dense, Source, Filtered };
enum Pattern { Edge, Ties, Zeros, Filled };
constexpr const char* kOps[] = {"dense", "L20", "filtered"};
constexpr const char* kPatterns[] = {"edge", "ties", "signed-zero", "filled"};
char context[128] = "setup";

[[noreturn]] void fail(const char* fmt, ...) {
  std::fprintf(stderr, "[FAIL] test_radix_b1 %s: ", context);
  va_list args;
  va_start(args, fmt);
  std::vfprintf(stderr, fmt, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::exit(EXIT_FAILURE);
}

void check(OnecatStatus status, int line) {
  if (status != ONECAT_OK) {
    fail("line %d status=%d: %s", line, int(status), onecat_last_error());
  }
}
#define CHECK_OK(call) check((call), __LINE__)

struct Shape {
  int rows, horizon, ratio;  // Horizon and live are tokens, not score columns.
  int width() const { return horizon / ratio; }
  int visible(int pos) const { return std::min(width(), (pos + 1) / ratio); }
};

struct Input {
  int32_t pos[kGuard];
  float scores[2][kRef * kMaxHorizon + kGuard];

  void fill(Shape s, int live, Pattern pattern) {
    for (int r = 0; r < kRef; ++r) {
      pos[r] = r < s.rows ? live - s.rows + r : -1;
    }
    // L20 and a later indexer have different scores at the same positions.
    // Timed inputs have zero padding as in production. For guard tests a
    // masked score would beat every visible key if admitted to the histogram.
    for (int layer = 0; layer < (s.ratio == 1 ? 2 : 1); ++layer) {
      std::fill_n(scores[layer], kRef * s.width() + kGuard,
                  pattern == Filled ? 0.f : 1.e6f);
      for (int r = 0; r < s.rows; ++r) {
        float* row = scores[layer] + r * s.width();
        const int n = s.visible(pos[r]);
        std::mt19937 rng(1729 + 97 * layer + r);
        auto unit = [&] { return float(rng() >> 8) * 0x1p-24f; };
        for (int j = 0; j < n; ++j) {
          switch (pattern) {
            case Filled:
              row[j] = 4.f * (unit() + unit() + unit() - 1.5f) + 0.1f * r;
              break;
            case Ties:
              row[j] = r == 0 ? -3.f : float(int(rng() % 97) - 60);
              break;
            case Zeros:
              // Whole blocks of each sign, including ties at both pivots.
              row[j] = ((j / kBlock + r + layer) & 1) ? -0.f : 0.f;
              if ((j + r) % 251 == 0) row[j] = 1.f;
              break;
            case Edge:
              row[j] = j == 0 ? -4096.f : -1.f - float(rng() % 257);
              // Force pinning of a losing source block, then make every
              // visible lane in that block a winner for the consumer.
              if (n > kWindow && j / kBlock == (n - 1) / kBlock) {
                row[j] = layer ? 100.f : -1024.f;
              }
              break;
          }
        }
      }
    }
  }
};

void untouched(const int32_t* p, int count, const char* name) {
  for (int i = 0; i < count; ++i) {
    if (p[i] != kPoison) fail("%s clobbered at %d: %d", name, i, p[i]);
  }
}

template <int Width>
struct Guarded {
  int32_t before[kGuard], data[kRef * Width], after[kGuard];
  const int32_t* row(int r) const { return data + r * Width; }

  void compare(const Guarded& ref, int rows, int ref_rows,
               const char* name) const {
    untouched(before, kGuard, name);
    untouched(after, kGuard, name);
    untouched(ref.before, kGuard, name);
    untouched(ref.after, kGuard, name);
    untouched(row(rows), (kRef - rows) * Width, name);
    untouched(ref.row(ref_rows), (kRef - ref_rows) * Width, name);
    if (std::memcmp(data, ref.data, rows * Width * sizeof(int32_t))) {
      for (int i = 0; i < rows * Width; ++i) {
        if (data[i] != ref.data[i]) {
          fail("%s row=%d slot=%d got=%d old=%d", name, i / Width, i % Width,
               data[i], ref.data[i]);
        }
      }
    }
  }
};

struct Output {
  Guarded<kTop> ids;
  Guarded<kBlocks> blocks;
};
struct Device {
  Input in;
  Output out[2];  // K and seven-row control, never aliasing.
};

// Also reject two identical but invalid outputs. After NaN normalization the
// last selected score is the pivot: first all greater IDs, then equal IDs,
// each in traversal order. For filtered selection that is *list* order.
template <class Id, class Score>
void check_order(int row, const int32_t* ids, int k, int columns, int limit,
                 Id id, Score score) {
  const int last = ids[k - 1];
  if (last < 0 || last >= limit) fail("row=%d invalid pivot ID %d", row, last);
  const float pivot = score(last);
  int slot = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < columns; ++i) {
      const int key = id(i);
      const float v = score(key);
      if (pass == 0 ? v > pivot : v == pivot) {
        if (ids[slot] != key) {
          fail("row=%d k=%d slot=%d got=%d expected=%d", row, k, slot,
               ids[slot], key);
        }
        if (++slot == k) return;
      }
    }
  }
  fail("row=%d only %d of %d IDs", row, slot, k);
}

void verify(Shape s, Op op, const Output out[2], int ref_rows,
            const int32_t* pos, const float* source,
            const float* consumer = nullptr) {
  const auto& ref = out[1];
  out[0].ids.compare(ref.ids, s.rows, ref_rows, "IDs");
  out[0].blocks.compare(ref.blocks, s.rows, ref_rows, "blocks");
  for (int r = 0; r < ref_rows; ++r) {
    const int n = s.visible(pos[r]);
    const auto* ids = ref.ids.row(r);
    const auto* blocks = ref.blocks.row(r);
    const auto* src = source + r * s.width();
    if (op == Dense || n <= kWindow) {
      untouched(blocks, kBlocks, "inactive block list");
    } else {
      const int newest = (n - 1) / kBlock;
      if (blocks[kBlocks - 1] != newest) fail("row=%d unpinned tail", r);
      check_order(r, blocks, kBlocks - 1, newest, newest,
                  [](int b) { return b; }, [&](int b) {
                    const float* p = src + b * kBlock;
                    return *std::max_element(p, p + kBlock);
                  });
    }
    if (n <= kTop) {
      for (int j = 0; j < kTop; ++j) {
        if (ids[j] != (j < n ? j : -1)) {
          fail("row=%d visible=%d slot=%d got=%d", r, n, j, ids[j]);
        }
      }
      continue;
    }
    const bool use_list = op == Filtered && n > kWindow;
    const int columns = use_list ? kWindow - kBlock + 1 + (n - 1) % kBlock : n;
    const auto* scores = op == Filtered ? consumer + r * s.width() : src;
    auto id = [&](int i) {
      return use_list ? blocks[i / kBlock] * kBlock + i % kBlock : i;
    };
    check_order(r, ids, kTop, columns, n, id, [&](int i) { return scores[i]; });
  }
}

struct Timing {
  float us[2]{};
};
struct Times {
  Timing op[3];
};

// Each graph pair is keyed by 2 * op + ref (0 = candidate, 1 = control).
// Only the manual fixture needs the full horizon and selector scratch.
template <class Storage>
struct GraphFixture {
  OnecatSession session{};
  OnecatStream stream{};
  OnecatGraphCache graph{};
  OnecatEvent start{}, stop{};
  Storage* gpu{};
  int cases = 0;

  GraphFixture() {
    if (onecat_abi_version() != ONECAT_ABI_VERSION) fail("ABI mismatch");
    CHECK_OK(onecat_session_create(0, &session));
    stream = onecat_session_compute_stream(session);
    CHECK_OK(onecat_graph_cache_create(session, &graph));
    CHECK_OK(onecat_event_create(session, true, &start));
    CHECK_OK(onecat_event_create(session, true, &stop));
    void* ptr{};
    CHECK_OK(onecat_vram_alloc(session, sizeof(Storage), &ptr));
    gpu = static_cast<Storage*>(ptr);
  }
  ~GraphFixture() {
    onecat_graph_cache_destroy(graph);
    onecat_event_destroy(start);
    onecat_event_destroy(stop);
    onecat_vram_free(session, gpu);
    onecat_session_destroy(session);
  }

  template <class Enqueue>
  void capture_pair(Op op, Enqueue enqueue) {
    for (int ref : {0, 1}) {
      enqueue(ref);
      CHECK_OK(onecat_stream_sync(stream));
      CHECK_OK(onecat_graph_begin_capture(graph, stream));
      enqueue(ref);
      CHECK_OK(onecat_graph_end_capture(graph, 2 * op + ref, stream));
    }
  }

  Timing measure(Op op) {
    float samples[2][kSamples];
    // Alternate order, discard one warm batch, and keep events outside capture.
    for (int i = 0; i <= kSamples; ++i) {
      for (int j : {0, 1}) {
        const int ref = (i + j) & 1;
        CHECK_OK(onecat_event_record(start, stream));
        for (int t = 0; t < kRepeats; ++t) {
          CHECK_OK(onecat_graph_launch(graph, 2 * op + ref, stream));
        }
        CHECK_OK(onecat_event_record(stop, stream));
        CHECK_OK(onecat_event_sync(stop));
        float us{};
        CHECK_OK(onecat_event_elapsed_us(start, stop, &us));
        if (!(us > 0.f && std::isfinite(us))) fail("invalid event timing");
        if (i) samples[ref][i - 1] = us / kRepeats;
      }
    }
    Timing result;
    for (int ref : {0, 1}) {
      std::sort(samples[ref], samples[ref] + kSamples);
      result.us[ref] = samples[ref][kSamples / 2];
    }
    return result;
  }
};

struct Fixture : GraphFixture<Device> {
  std::unique_ptr<Input> input = std::make_unique<Input>();
  std::unique_ptr<Input> readback = std::make_unique<Input>();
  Output output[2];

  void capture(Shape s) {
    std::snprintf(context, sizeof(context), "K%d H=%d R%d capture", s.rows,
                  s.horizon, s.ratio);
    // Warm lazy modules with no list access. These same graph addresses will
    // subsequently see positions on both sides of the two replay guards.
    CHECK_OK(onecat_memset_async(gpu, 0, sizeof(Device), stream));
    for (Op op : {Dense, Source, Filtered}) {
      if (s.ratio != 1 && op != Dense) continue;
      capture_pair(op, [&](int ref) {
        auto& out = gpu->out[ref];
        OnecatMlaTopkCausalDesc d{gpu->in.scores[op == Filtered], gpu->in.pos,
                                  out.ids.data, ref ? kRef : s.rows, s.ratio,
                                  s.width(), 262144 / s.ratio, kTop};
        if (op == Dense) {
          CHECK_OK(onecat_attn_mla_index_topk_causal(&d, stream));
        } else {
          CHECK_OK(onecat_attn_mla_index_topk_candidates(
              &d, out.blocks.data, op == Source, false, stream));
        }
      });
    }
  }

  Times replay(Shape s, int live, Pattern pattern) {
    Times times{};
    input->fill(s, live, pattern);
    CHECK_OK(onecat_memcpy_h2d_async(&gpu->in, input.get(), sizeof(Input),
                                     stream));
    for (Op op : {Dense, Source, Filtered}) {
      if (s.ratio != 1 && op != Dense) continue;
      std::snprintf(context, sizeof(context), "K%d H=%d R%d live=%d %s %s",
                    s.rows, s.horizon, s.ratio, live, kPatterns[pattern],
                    kOps[op]);
      // Preserve only the checked L20 lists for the consumer, never its IDs.
      if (op == Filtered) {
        for (auto& out : gpu->out) {
          CHECK_OK(onecat_memset_async(&out.ids, kFill, sizeof(out.ids), stream));
        }
      } else {
        CHECK_OK(onecat_memset_async(gpu->out, kFill, sizeof(output), stream));
      }
      for (int ref : {0, 1}) {
        CHECK_OK(onecat_graph_launch(graph, 2 * op + ref, stream));
      }
      auto validate = [&] {
        CHECK_OK(onecat_memcpy_d2h_async(output, gpu->out, sizeof(output),
                                         stream));
        CHECK_OK(onecat_stream_sync(stream));
        verify(s, op, output, kRef, input->pos, input->scores[0],
               input->scores[1]);
      };
      validate();
      if (pattern == Filled) {
        times.op[op] = measure(op);
        validate();
      }
    }
    CHECK_OK(onecat_memcpy_d2h_async(readback.get(), &gpu->in, sizeof(Input),
                                     stream));
    CHECK_OK(onecat_stream_sync(stream));
    if (std::memcmp(input.get(), readback.get(), sizeof(Input))) {
      fail("selector mutated input");
    }
    ++cases;
    return times;
  }
};

#include "radix_b1_parallel.cuh"
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--parallel") == 0) {
    return run_parallel();
  }
  if (argc != 1) {
    std::fprintf(stderr, "usage: test_radix_b1 [--parallel]\n");
    return EXIT_FAILURE;
  }
  Fixture fixture;
  std::printf("FP32 topk=512 median us/op (%dx%d replays, K/7pad); "
              "H,live=tokens, R2 stride=H/2, L20=block-max+dense\n",
              kSamples, kRepeats);
  constexpr int lives[] = {65216, 66500};
  for (int rows : {5, 6}) {
    for (int horizon : {65536, 67584, kMaxHorizon}) {
      Times times[2][2]{};
      for (int ratio : {1, 2}) {
        const Shape s{rows, horizon, ratio};
        fixture.capture(s);
        fixture.replay(s, horizon, Edge);
        // Shrink a long replay to 511/512/513 visible *compressed* keys.
        for (int n : {511, 512, 513}) fixture.replay(s, n * ratio, Edge);
        if (ratio == 1) {
          // Mixed dense/filtered rows, then every newest-block occupancy 1..8.
          for (int n : {kWindow + 3, kWindow + 8, 65216, 65220}) {
            fixture.replay(s, n, Edge);
          }
        }
        fixture.replay(s, 65216, Ties);
        fixture.replay(s, std::min(66500, horizon), Zeros);
        for (int i : {0, 1}) {
          if (lives[i] <= horizon) {
            times[ratio - 1][i] = fixture.replay(s, lives[i], Filled);
          }
        }
      }
      for (int i : {0, 1}) {
        if (lives[i] > horizon) continue;
        std::printf("K%d H=%d live=%d", rows, horizon, lives[i]);
        for (Op op : {Dense, Source, Filtered}) {
          const auto& t = times[0][i].op[op];
          std::printf(" %s=%.2f/%.2f", kOps[op], t.us[0], t.us[1]);
        }
        const auto& t = times[1][i].op[Dense];
        std::printf(" denseR2=%.2f/%.2f\n", t.us[0], t.us[1]);
      }
    }
  }
  std::printf("%d replay cases: ordered IDs, L20 lists and guards exact\n",
              fixture.cases);
  std::puts("[PASS] test_radix_b1");
  return 0;
}

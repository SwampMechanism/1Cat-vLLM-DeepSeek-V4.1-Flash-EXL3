// SPDX-License-Identifier: Apache-2.0
// Manual single-GPU mode of test_radix_b1.cu. Both graphs use K real rows.
#pragma once

constexpr int kParallelHorizon = 262144;
constexpr size_t kScratchBytes = 524288;
constexpr float kInf = std::numeric_limits<float>::infinity();

enum Trial {
  FullTies,
  ShortRows,
  WindowRows,
  Negative,
  ZeroTies,
  NaNs,
  Random,
};
constexpr const char* kTrials[] = {"full-ties", "short", "window", "negative",
                                   "signed-zero", "nan", "random"};

struct ParallelInput {
  int32_t pos[kGuard];
  float scores[kRef * kParallelHorizon + kGuard];

  static size_t bytes(Shape s) {
    return offsetof(ParallelInput, scores) +
           (s.rows * s.width() + kGuard) * sizeof(float);
  }

  void fill(Shape s, Trial trial) {
    // Non-monotone rows straddle both fast exits. For R2 also exercise odd
    // token counts whose final token does not produce a compressed key.
    const int small[] = {0, kTop + 1, kTop - 1, s.width() - 7, kTop, 1};
    const int window[] = {kWindow + 1, kWindow - 1, kWindow + 2,
                          kWindow, kWindow + 3, kWindow + 7};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(scores + s.rows * s.width(), kGuard, 1.e20f);
    for (int r = 0; r < s.rows; ++r) {
      int live = s.horizon;
      if (trial == ShortRows || trial == WindowRows) {
        const int n = trial == ShortRows ? small[r] : window[r];
        live = n * s.ratio + (s.ratio == 2 && (r & 1));
      } else if (trial == Negative) {
        // Together with WindowRows, pin all eight newest-block occupancies.
        live -= r * 4097 * s.ratio;
      } else if (trial == Random) {
        live -= s.rows - 1 - r;
      }
      pos[r] = live - 1;
      const int n = s.visible(pos[r]);
      float* row = scores + r * s.width();
      std::mt19937 rng(1729 + r);
      for (int j = 0; j < n; ++j) {
        const int block = j / kBlock;
        switch (trial) {
          case FullTies:
            row[j] = -3.f;
            break;
          case ShortRows:
          case WindowRows:
          case Negative:
            row[j] = block == (n - 1) / kBlock ? -1024.f
                                               : -1.f - float(rng() % 257);
            break;
          case ZeroTies:
            row[j] = ((block + r) & 1) ? -0.f : 0.f;
            if ((j + r) % 1021 == 0) row[j] = 1.f;
            break;
          case NaNs:
            // Whole blocks of each sign tie with -inf. Fewer than 512
            // winners force both token and block pivots into this tie.
            row[j] = block % 3 == 0 ? nan : (block % 3 == 1 ? -nan : -kInf);
            if (r && (j + r) % 1021 == 0) row[j] = (j & 1) ? kInf : -1.f;
            break;
          case Random:
            row[j] = float(rng() >> 8) * 0x1p-21f - 4.f;
            break;
        }
      }
      // Force the final visible key to win at 513 and in a one-lane tail.
      // A winning pinned block must not also appear among the first 2047.
      if (trial == ShortRows && n > kTop) row[n - 1] = 1024.f;
      // Only the timed tile has production-style zero padding.
      std::fill(row + n, row + s.width(), trial == Random ? 0.f : 1.e20f);
    }
  }
};

struct ParallelBuffers {
  Output out[2];  // 0 = parallel, 1 = existing ONECAT_RADIX_FAST.
  // Exercise exactly 16-byte scratch alignment without shifting scores.
  int32_t before[kGuard + 4];
  alignas(16) int32_t scratch[kScratchBytes / sizeof(int32_t)];
  int32_t after[kGuard - 4];
  ParallelInput in;
};

struct ParallelFixture : GraphFixture<ParallelBuffers> {
  std::unique_ptr<ParallelBuffers> seed = std::make_unique<ParallelBuffers>();
  std::unique_ptr<ParallelBuffers> got = std::make_unique<ParallelBuffers>();

  OnecatMlaTopkCausalDesc desc(Shape s, int ref) const {
    return {gpu->in.scores, gpu->in.pos, gpu->out[ref].ids.data, s.rows,
            s.ratio, s.width(), kParallelHorizon / s.ratio, kTop};
  }

  OnecatStatus parallel(const OnecatMlaTopkCausalDesc& d, size_t bytes) {
    int32_t* blocks = d.ratio == 1 ? gpu->out[0].blocks.data : nullptr;
    return onecat_attn_mla_index_topk_parallel_fp32(
        &d, blocks, gpu->scratch, bytes, stream);
  }

  void download(size_t bytes) {
    CHECK_OK(onecat_memcpy_d2h_async(got.get(), gpu, bytes, stream));
    CHECK_OK(onecat_stream_sync(stream));
  }

  void preflight(Shape s) {
    auto reject = [&](const char* name, OnecatMlaTopkCausalDesc d,
                      size_t bytes) {
      const auto status = parallel(d, bytes);
      if (status != ONECAT_ERR_UNSUPPORTED) {
        fail("%s expected UNSUPPORTED, got %d", name, int(status));
      }
      // Even asynchronously enqueued stores to scratch would be observable.
      download(sizeof(*got));
      if (std::memcmp(seed.get(), got.get(), sizeof(*got))) {
        fail("%s wrote device memory on rejection", name);
      }
    };
    const auto valid = desc(s, 0);
    reject("short scratch", valid, kScratchBytes - 1);
    auto bad = valid;
    bad.num_rows = s.rows == 5 ? 4 : 7;
    reject("rows", bad, kScratchBytes);
    bad = valid;
    bad.max_comp_len = 66560 / s.ratio;  // Between H=65536 and H=67584.
    reject("width", bad, kScratchBytes);
    bad = valid;
    bad.max_pages_cap = s.width() - 1;
    reject("cap", bad, kScratchBytes);
    bad = valid;
    bad.topk = kTop - 1;
    reject("topk", bad, kScratchBytes);
  }

  void validate(Shape s, Op op, Trial trial) {
    const size_t bytes = ParallelInput::bytes(s);
    download(offsetof(ParallelBuffers, in) + bytes);
    untouched(got->before, kGuard + 4, "scratch prefix");
    untouched(got->after, kGuard - 4, "scratch suffix");
    if (std::memcmp(&seed->in, &got->in, bytes)) fail("selector mutated input");
    if (trial == NaNs) {
      // Match float_to_ordered_u32 before taking CPU block maxima. Ordinary
      // float comparisons already make -0 and +0 equal. Keep seed bit-exact.
      std::replace_if(got->in.scores, got->in.scores + s.rows * s.width(),
                      [](float v) { return std::isnan(v); }, -kInf);
    }
    verify(s, op, got->out, s.rows, got->in.pos, got->in.scores);
  }

  void run(Shape s) {
    const Op op = s.ratio == 1 ? Source : Dense;
    auto describe = [&](const char* phase) {
      std::snprintf(context, sizeof(context), "--parallel K%d H=%d R%d %s %s",
                    s.rows, s.horizon, s.ratio, kOps[op], phase);
    };
    describe("preflight/capture");
    std::memset(seed.get(), kFill, sizeof(*seed));
    seed->in.fill(s, Random);
    CHECK_OK(onecat_memcpy_h2d_async(gpu, seed.get(), sizeof(*seed), stream));
    if (s.horizon == 65536) preflight(s);
    capture_pair(op, [&](int ref) {
      const auto d = desc(s, ref);
      if (!ref) {
        CHECK_OK(parallel(d, kScratchBytes));
      } else if (op == Dense) {
        CHECK_OK(onecat_attn_mla_index_topk_causal(&d, stream));
      } else {
        CHECK_OK(onecat_attn_mla_index_topk_candidates(
            &d, gpu->out[ref].blocks.data, true, false, stream));
      }
    });
    validate(s, op, Random);  // Eager warm-up, before either graph has run.
    const Output eager = got->out[0];

    for (Trial t : {FullTies, ShortRows, WindowRows, Negative, ZeroTies, NaNs,
                    Random}) {
      describe(kTrials[t]);
      seed->in.fill(s, t);
      CHECK_OK(onecat_memcpy_h2d_async(&gpu->in, &seed->in,
                                       ParallelInput::bytes(s), stream));
      // Reuse dirty scratch across shrinking/growing rows, but never let an
      // earlier result satisfy a missing store in either graph.
      CHECK_OK(onecat_memset_async(gpu->out, kFill, sizeof(gpu->out), stream));
      for (int ref : {1, 0}) {
        CHECK_OK(onecat_graph_launch(graph, 2 * op + ref, stream));
      }
      validate(s, op, t);
      ++cases;
    }

    auto check_stable = [&] {
      if (std::memcmp(&eager, &got->out[0], sizeof(eager))) {
        fail("random graph output differs from eager");
      }
    };
    check_stable();
    describe("timed random");
    CHECK_OK(onecat_memset_async(gpu->out, kFill, sizeof(gpu->out), stream));
    const Timing t = measure(op);
    validate(s, op, Random);
    check_stable();
    std::printf("RADIX_PARALLEL K=%d H=%d op=%s ratio=%d width=%d cap=%d "
                "live_min=%d live_max=%d samples=%d repeats=%d "
                "ref_us=%.3f parallel_us=%.3f speedup=%.3f\n",
                s.rows, s.horizon, kOps[op], s.ratio, s.width(),
                desc(s, 1).max_pages_cap, seed->in.pos[0] + 1,
                seed->in.pos[s.rows - 1] + 1, kSamples, kRepeats, t.us[1],
                t.us[0], t.us[1] / t.us[0]);
    std::fflush(stdout);
  }
};

int run_parallel() {
  ParallelFixture fixture;
  std::puts("FP32 topk=512 paired graph medians (us/op), same K, "
            "scores=uniform[-4,4), H/live=tokens, ref=ONECAT_RADIX_FAST, "
            "speedup=ref/parallel");
  for (int ratio : {2, 1}) fixture.run({1, 32768, ratio});
  for (int rows : {1, 5, 6}) {
    for (int h : {65536, 67584, 98304, 131072, 163840, 196608, 229376,
                  kParallelHorizon}) {
      for (int ratio : {2, 1}) fixture.run({rows, h, ratio});
    }
  }
  std::printf("%d replay cases: ordered IDs, L20 lists and guards exact\n",
              fixture.cases);
  std::puts("[PASS] test_radix_b1 --parallel");
  return 0;
}

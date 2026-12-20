// SPDX-License-Identifier: Apache-2.0
// Operator benchmark, NOT a model throughput benchmark. Inputs are produced
// by pack_exl3_bank (use the printed byte offsets, not VRAM offsets), or
// by the explicit --target12 synthetic short-projection fixture below.
#include "onecat/ops_moe.h"
#include "onecat/runtime.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Optional separately linked comparison control; not part of the library.
#ifdef EXL3_CONTROL
#include "runtime/internal.hpp"
void* philbert_prepare(const OnecatMoeExl3ForwardDesc&);
void philbert_run(void*, const OnecatMoeExl3ForwardDesc&, cudaStream_t);
void philbert_free(void*);
#endif

namespace {
constexpr int H = 5120, E = 384, TOP = 6;
using Desc = OnecatMoeExl3ForwardDesc;
void check(OnecatStatus s) {
  if (s != ONECAT_OK) throw std::runtime_error(onecat_last_error());
}
void need(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
std::vector<int> values(const std::string& arg) {
  std::istringstream input(arg);
  std::string item;
  std::vector<int> result;
  while (std::getline(input, item, ',')) result.push_back(std::stoi(item));
  need(!result.empty(), "empty list");
  return result;
}
struct Device {
  OnecatSession sess{};
  OnecatStream stream{};
  OnecatEvent start{}, stop{};
  std::vector<void*> allocations;
  Device() {
    check(onecat_session_create(0, &sess));
    stream = onecat_session_compute_stream(sess);
    check(onecat_event_create(sess, true, &start));
    check(onecat_event_create(sess, true, &stop));
  }
  ~Device() {
    onecat_stream_sync(stream);
    for (auto p : allocations) onecat_vram_free(sess, p);
    onecat_event_destroy(start);
    onecat_event_destroy(stop);
    onecat_session_destroy(sess);
  }
  template <typename T> T* alloc(size_t n) {
    void* buf{};
    check(onecat_vram_alloc(sess, n * sizeof(T), &buf));
    allocations.push_back(buf);
    return static_cast<T*>(buf);
  }
  template <typename T> T* upload(const std::vector<T>& v) {
    auto* dst = alloc<T>(v.size());
    check(onecat_memcpy_h2d_async(dst, v.data(), v.size() * sizeof(T), stream));
    check(onecat_stream_sync(stream));
    return dst;
  }
  void* tensor(std::ifstream& f, size_t off, size_t bytes) {
    auto* dst = alloc<unsigned char>(bytes);
    std::vector<unsigned char> buf(std::min(bytes, size_t{32} << 20));
    f.seekg(off);
    for (size_t pos = 0; pos < bytes; pos += buf.size()) {
      auto take = std::min(bytes - pos, buf.size());
      need(bool(f.read(reinterpret_cast<char*>(buf.data()), take)), "short tensor");
      check(onecat_memcpy_h2d_async(dst + pos, buf.data(), take, stream));
      check(onecat_stream_sync(stream));
    }
    return dst;
  }
};

void run_case(Device& dev, Desc d, const std::vector<int>& policies,
              int samples, int repeats, int seed, int sticky, int unique, int live,
              void* control, const std::string& capture) {
  OnecatGraphCache graph{};
  check(onecat_graph_cache_create(dev.sess, &graph));
  auto stream = dev.stream;
  std::vector<float> reference, output(d.num_tokens * H), eager(output.size());
  std::vector<double> errors;
  const size_t bytes = output.size() * sizeof(float);
  auto poison = [&] {
    // An omitted write must not inherit a correct result from a previous policy.
    check(onecat_memset_async(d.output_fp32, 0xff, bytes, stream));
    // Poison all short TP4 scratch (including the plan) outside the timings.
    if (d.num_tokens <= 6 && (d.intermediate_size == 512 || d.intermediate_size == 640))
      check(onecat_memset_async(d.workspace, 0xff, std::min(d.workspace_bytes, size_t{4} << 20), stream));
  };
  for (int policy : policies) {
    d.tuning = policy;
    auto run = [&] {
#ifdef EXL3_CONTROL
      if (policy == -1) {
        need(control && d.num_tokens <= 256, "control only covers M<=256");
        philbert_run(control, d, onecat::detail::unwrap_stream(stream));
        return;
      }
#endif
      check(onecat_moe_exl3_forward_fp32(&d, stream));
    };
    poison();
    run();
    check(onecat_memcpy_d2h_async(eager.data(), d.output_fp32, bytes, stream));
    check(onecat_stream_sync(stream));
    check(onecat_graph_begin_capture(graph, stream));
    run();
    check(onecat_graph_end_capture(graph, policy + 2, stream));
    poison();
    check(onecat_graph_launch(graph, policy + 2, stream));
    check(onecat_memcpy_d2h_async(output.data(), d.output_fp32, bytes, stream));
    check(onecat_stream_sync(stream));
    need(std::memcmp(output.data(), eager.data(), bytes) == 0 &&
         std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }),
         "eager/replay mismatch or nonfinite/unwritten output");
    if (!live) need(std::all_of(output.begin(), output.end(), [](float x) { return x == 0; }),
                    "a rank with no local routes must contribute exactly zero");
    if (policy == 0 && !capture.empty()) {
      std::ofstream out(capture + ".m" + std::to_string(d.num_tokens) + ".f32", std::ios::binary);
      need(bool(out.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float))),
           "failed to export partial");
    }
    if (reference.empty()) reference = output;
    // The short-path 13/11 (M1) and 13/0 (verify) pairs must be bitwise
    // equal in either order. The general relative-error gate is not enough.
    auto same_order = [](int p) { return p == 0 || p == 11 || p == 13 || p == 14; };
    if ((same_order(policies.front()) && same_order(policy)) ||
        (policies.front() == 3 && policy == 12))
      need(std::memcmp(reference.data(), output.data(), bytes) == 0,
           "same-order EXL3 schedule changed FP32 bits; no timings accepted");
    double delta = 0, norm = 0;
    for (size_t j = 0; j < output.size(); ++j) {
      double error = double(output[j]) - reference[j];
      delta += error * error;
      norm += double(reference[j]) * reference[j];
    }
    double rel = std::sqrt(delta / std::max(1.e-30, norm));
    need(std::isfinite(rel) && rel <= 0.001 && (live == 0 || norm > 0),
         "nonfinite, zero or numerically divergent output; no timings accepted");
    errors.push_back(rel);
  }
  std::vector<int> order;
  for (int i = 0; i < int(policies.size()); ++i) order.push_back(i);
  std::mt19937 shuffle(7123 + seed);
  for (int sample = -1; sample < samples; ++sample) {
    if (order.size() == 2 && sample >= 0 && (sample & 1)) std::reverse(order.begin(), order.end());
    else std::shuffle(order.begin(), order.end(), shuffle);
    for (int j : order) {
      int policy = policies[j];
      check(onecat_event_record(dev.start, stream));
      for (int k = 0; k < repeats; ++k)
        check(onecat_graph_launch(graph, policy + 2, stream));
      check(onecat_event_record(dev.stop, stream));
      check(onecat_event_sync(dev.stop));
      float us{};
      check(onecat_event_elapsed_us(dev.start, dev.stop, &us));
      if (sample >= 0) {
        std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.8g\n", d.intermediate_size,
                    d.local_experts, d.num_tokens, seed, sticky, live, unique, policy,
                    sample, repeats, us / repeats, errors[j]);
      }
    }
  }
  std::fflush(stdout);
  onecat_graph_cache_destroy(graph);
}

// A single rank with 36 distinct backed experts, or reuse across adjacent
// tokens. No weight files or model required. Keep routing identical at both
// widths. K2.5/K5, rejected slots and graph input changes live in test_exl3.
void synthetic(int width, int samples, int repeats, int seed, int sticky) {
  constexpr int slots = 6 * TOP;
  const int stride = 3 * (H + width);
  std::mt19937 rng(seed), routes(seed);
  auto sample = [&] { return (int(rng() >> 16) - 32768) / 32768.f; };
  std::vector<uint32_t> codes, meta(4 * E);
  std::vector<half> scales(E * stride), hidden(6 * H);
  std::vector<int32_t> ids(slots);
  std::vector<float> weights(slots);
  codes.reserve(size_t(slots) * 3 * H * width * 8 / 64);
  constexpr int rates[TOP] = {6, 4, 6, 8, 6, 6};
  for (int s = 0; s < slots; ++s) {
    const int e = E - 1 - 7 * s;
    const int bits = rates[s % TOP];
    meta[4 * e] = static_cast<uint32_t>(codes.size());
    meta[4 * e + 1] = s;
    meta[4 * e + 2] = bits;
    for (int j = 0; j < 3 * H * width * bits / 64; ++j) codes.push_back(rng());
    for (int j = 0; j < stride; ++j)
      scales[s * stride + j] = __float2half_rn((j < 2 * H ? 0.65f : 0.1f) * sample());
    ids[s] = s >= TOP && routes() % 100 < unsigned(sticky) ? ids[s - TOP] : e;
    weights[s] = 0.25f + 0.1f * sample();
  }
  for (auto& x : hidden) x = __float2half_rn(sample());
  Device dev;
  Desc d{};
  d.num_experts = d.local_experts = E;
  d.top_k = TOP;
  d.hidden_size = H;
  d.intermediate_size = width;
  d.swiglu_limit = 10;
  d.codes_bytes = codes.size() * sizeof(uint32_t);
  d.codes = dev.upload(codes);
  d.scales = dev.upload(scales);
  d.meta = dev.upload(meta);
  d.hidden_states = dev.upload(hidden);
  d.expert_ids = dev.upload(ids);
  d.expert_weights = dev.upload(weights);
  d.output_fp32 = dev.alloc<float>(6 * H);
  d.workspace_bytes = 4u << 20;
  d.workspace = dev.alloc<char>(d.workspace_bytes);
  for (int m : {1, 5, 6}) {
    d.num_tokens = m;
    const std::set<int32_t> unique(ids.begin(), ids.begin() + m * TOP);
    run_case(dev, d, {13, m == 1 ? 11 : 0}, samples, repeats, seed, sticky,
             int(unique.size()), m * TOP, nullptr, "");
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc >= 2 && std::string(argv[1]) == "--target12") {
    need(argc == 6, "usage: bench_exl3 --target12 samples repeats seed sticky_percent");
    const int samples = std::stoi(argv[2]), repeats = std::stoi(argv[3]);
    const int seed = std::stoi(argv[4]), sticky = std::stoi(argv[5]);
    need(samples > 0 && repeats > 0 && sticky >= 0 && sticky <= 100, "invalid synthetic arguments");
    std::puts("inter,local,m,seed,sticky,live,unique,policy,sample,replays,us,rel_l2");
    for (int width : {512, 640}) synthetic(width, samples, repeats, seed, sticky);
    return 0;
  }
  need(argc == 15 || argc == 16, "usage: bench_exl3 rank.1cw codes_offset codes_bytes scales_offset meta_offset "
       "local_experts intermediate counts.txt M_list policy_list samples repeats seed sticky_percent [export_prefix]");
  std::ifstream f(argv[1], std::ios::binary);
  auto code_off = std::stoull(argv[2]), bytes = std::stoull(argv[3]);
  auto scale_off = std::stoull(argv[4]), meta_off = std::stoull(argv[5]);
  int local = std::stoi(argv[6]), i = std::stoi(argv[7]);
  std::ifstream hist(argv[8]);
  auto batches = values(argv[9]), policies = values(argv[10]);
  int samples = std::stoi(argv[11]), repeats = std::stoi(argv[12]);
  int seed = std::stoi(argv[13]), sticky = std::stoi(argv[14]);
  need(std::set<int>(policies.begin(), policies.end()).size() == policies.size() &&
       std::set<int>(batches.begin(), batches.end()).size() == batches.size(),
       "duplicate shapes or policies would invalidate pairing");
#ifdef EXL3_CONTROL
  constexpr int first_policy = -1;
#else
  constexpr int first_policy = 0;
#endif
  for (int p : policies) need(p >= first_policy && p <= 14, "policy unavailable in this build");
  int max_m = *std::max_element(batches.begin(), batches.end());
  need(local > 0 && local <= E && i > 0 && i <= 2304 && i % 128 == 0 &&
       bytes <= 3ull * local * H * i * 5 / 8 && bytes > 0 && max_m <= 8192 &&
       *std::min_element(batches.begin(), batches.end()) > 0 && samples > 0 && repeats > 0 &&
       sticky >= 0 && sticky <= 100, "invalid benchmark arguments");
  std::vector<double> counts(E);
  int positive = 0;
  for (auto& n : counts) {
    need(bool(hist >> n) && std::isfinite(n) && n >= 0, "invalid histogram");
    positive += n > 0;
  }
  need(positive >= TOP, "insufficient histogram support");
  std::vector<uint32_t> meta(E * 4);
  f.seekg(meta_off);
  need(bool(f.read(reinterpret_cast<char*>(meta.data()), E * 16)), "missing metadata");
  size_t cursor = 0;
  int rows = 0;
  for (int e = 0; e < E; ++e) {
    const auto* a = meta.data() + e * 4;
    if (a[2] == 0) {
      need(!(a[0] | a[1] | a[3]), "nonzero record for remote expert");
      continue;
    }
    need(a[0] == cursor / 4 && a[1] == unsigned(rows++) && !a[3] &&
         (a[2] == 4 || a[2] == 5 || a[2] == 6 || a[2] == 8 || a[2] == 10), "bad metadata");
    cursor += 3ull * H * i * a[2] / 16;
  }
  need(cursor == bytes && rows == local, "bad byte or row count");
  std::mt19937 gen(seed);
  std::vector<int> ids(max_m * TOP);
  std::vector<float> weights(ids.size());
  std::vector<half> x(max_m * H);
  for (int t = 0; t < max_m; ++t) {
    // Sample without replacement. 'sticky' reuses selected routes between
    // adjacent rows; neither mode is mislabeled as a captured router trace.
    auto freq = counts;
    float total = 0;
    for (int j = 0; j < TOP; ++j) {
      int s = t * TOP + j;
      int prev = t ? ids[s - TOP] : 0;
      int e = (t && gen() % 100 < unsigned(sticky) && freq[prev] > 0) ? prev
          : std::discrete_distribution<int>(freq.begin(), freq.end())(gen);
      freq[e] = 0;
      ids[s] = e;
      total += weights[s] = float(100 + gen() % 200);
    }
    for (int j = 0; j < TOP; ++j) weights[t * TOP + j] *= 1.5f / total;
  }
  std::normal_distribution<float> normal;
  for (auto& v : x) v = __float2half(normal(gen));
  Device dev;
  Desc d{};
  d.num_tokens = max_m;
  d.num_experts = E;
  d.local_experts = local;
  d.top_k = TOP;
  d.hidden_size = H;
  d.intermediate_size = i;
  d.swiglu_limit = 10;
  d.codes_bytes = bytes;
  d.codes = dev.tensor(f, code_off, bytes);
  d.scales = dev.tensor(f, scale_off, local * 3 * (H + i) * sizeof(half));
  d.meta = dev.upload(meta);
  d.hidden_states = dev.upload(x);
  d.expert_ids = dev.upload(ids);
  d.expert_weights = dev.upload(weights);
  d.output_fp32 = dev.alloc<float>(max_m * H);
  d.workspace_bytes = 160ull << 20;
  d.workspace = dev.alloc<char>(d.workspace_bytes);
  void* control = nullptr;
#ifdef EXL3_CONTROL
  if (std::find(policies.begin(), policies.end(), -1) != policies.end()) {
    need(max_m <= 256, "control: max M is 256");
    control = philbert_prepare(d);
  }
#endif
  std::puts("inter,local,m,seed,sticky,live,unique,policy,sample,replays,us,rel_l2");
  for (int m : batches) {
    d.num_tokens = m;
    std::set<int> unique;
    int live = 0;
    for (int s = 0; s < m * TOP; ++s) {
      if (meta[4 * ids[s] + 2]) { unique.insert(ids[s]); ++live; }
    }
    run_case(dev, d, policies, samples, repeats, seed, sticky, unique.size(), live, control,
             argc == 16 ? argv[15] : "");
  }
#ifdef EXL3_CONTROL
  if (control) philbert_free(control);
#endif
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "bench_exl3: %s\n", e.what());
  return 1;
}

// SPDX-License-Identifier: Apache-2.0
// Standalone V100 operator check, not a throughput/quality claim. B calls
// onecat_gemm_fp8 in the flag-ON DSO. Compile the original A launchers here
// with private names so they cannot interpose the DSO's own dispatchers.
#undef ONECAT_TARGET12_FP8
#define launch_fp8_qpn8_small_m bench_ref_fp8_small_m
#define launch_fp8_direct_kernel bench_ref_fp8_direct
#include "../kernels/gemm/dense_fp8_qpn8_sota.cu"
#include "../kernels/gemm/fp8_gemm_decode.cu"
#undef launch_fp8_direct_kernel
#undef launch_fp8_qpn8_small_m

#include "onecat/ops_moe.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Desc = OnecatGemmFp8Desc;

void need(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void check(OnecatStatus status) {
  if (status != ONECAT_OK) {
    throw std::runtime_error("OneCat status " + std::to_string(int(status)) + ": " +
                             onecat_last_error());
  }
}
void cu(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Device {
  OnecatSession session{};
  OnecatStream handle{};
  cudaStream_t stream{};
  cudaEvent_t marks[5]{};
  Device() {
    need(onecat_abi_version() == ONECAT_ABI_VERSION, "library/header ABI mismatch");
    check(onecat_session_create(0, &session));
    handle = onecat_session_compute_stream(session);
    stream = onecat::detail::unwrap_stream(handle);
    for (auto& e : marks) cu(cudaEventCreate(&e));
  }
  ~Device() {
    for (auto e : marks) cudaEventDestroy(e);
    onecat_session_destroy(session);
  }
};

template <class T>
struct Buffer {
  T* data{};
  explicit Buffer(size_t count) { cu(cudaMalloc(&data, count * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(data); }
  void upload(const std::vector<T>& host, cudaStream_t stream) {
    cu(cudaMemcpyAsync(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  }
};

// Mirror just the two routes in fp8_gemm_prefill.cu for the tested M<=8,
// QPN8, no-workspace descriptors. No independent reimplementation of A's math.
void reference(const Desc& d, cudaStream_t stream) {
  // K=576 now takes the contiguous 12-split route, not the old cyclic 4.
  if (d.k % 64 != 0 || d.bias) {
    check(onecat::sm70::fp8_detail::bench_ref_fp8_direct(
        &d, d.block_n, d.block_k, (d.k + d.block_k - 1) / d.block_k, stream));
    return;
  }
  onecat::sm70::dense_detail::MultiWeightPod w{};
  w.codes[0] = d.weight_codes;
  w.scales[0] = d.weight_scales;
  w.global_scales[0] = 1.0f;
  w.w_n[0] = w.w_end[0] = w.total_n = d.n;
  w.num_weights = 1;
  w.block_n = d.block_n;
  w.block_k = d.block_k;
  onecat::sm70::dense_detail::MultiOutPod o{};
  o.outs[0] = static_cast<half*>(d.output);
  o.out_n[0] = o.out_end[0] = d.n;
  o.num_outs = 1;
  check(onecat::sm70::dense_detail::bench_ref_fp8_small_m(
      static_cast<const half*>(d.input), nullptr, w, o, nullptr, nullptr, nullptr,
      0, nullptr, 0, {}, 0, false, d.m, d.n, d.k, nullptr, stream));
}

struct Graph {
  cudaGraphExec_t exec{};
  Graph(Device& device, const std::vector<Desc>& descs, bool candidate, bool eligible) {
    cu(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal));
    run(device, descs, candidate);
    cudaGraph_t graph{};
    cu(cudaStreamEndCapture(device.stream, &graph));
    size_t count = 0;
    cu(cudaGraphGetNodes(graph, nullptr, &count));
    need(count == descs.size(), "expected exactly one graph node per projection");
    std::vector<cudaGraphNode_t> nodes(count);
    cu(cudaGraphGetNodes(graph, nodes.data(), &count));
    for (auto node : nodes) {
      cudaGraphNodeType type{};
      cu(cudaGraphNodeGetType(node, &type));
      need(type == cudaGraphNodeTypeKernel, "unexpected non-kernel node");
      cudaKernelNodeParams p{};
      cu(cudaGraphKernelNodeGetParams(node, &p));
      // All old launches have 1D blocks and one row tile here. Inspect the
      // actual captured geometry; never report an unflagged DSO as a speedup.
      const Desc& d = descs.front();
      if (candidate && eligible) {
        const bool long_m1 = d.m == 1 && d.k >= 4096;
        const int cols = long_m1 && d.n == 512 ? 8 : d.n <= 1280 ? 16 : 32;
        const int split = d.k == 576 ? 12 : d.n == 8192 ? 8 : 16;
        const int warps = long_m1 ? (cols == 8 ? 20 : 16) : cols * split / 32;
        need(p.blockDim.x == 32 && p.blockDim.y == unsigned(warps) &&
                 p.gridDim.x == unsigned(32 / cols) && p.gridDim.y == unsigned(d.n / 32),
             "B did not select expected specialization; check loaded DSO and CUDA flags");
      } else {
        need(p.blockDim.y == 1 && p.gridDim.y == 1, "unexpected specialization on A/fallback");
      }
    }
    cu(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    cu(cudaGraphDestroy(graph));
  }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() { cudaGraphExecDestroy(exec); }
  static void run(Device& device, const std::vector<Desc>& descs, bool candidate) {
    for (const auto& d : descs) {
      if (candidate) check(onecat_gemm_fp8(device.session, &d, device.handle));
      else reference(d, device.stream);
    }
  }
};

// An independent one-hot check as well as dense A/B. E4M3FN exponent 15 is
// finite except for the two NaN codes (never generated below).
float decode(uint8_t byte) {
  const int e = (byte >> 3) & 15;
  const int mant = (byte & 7) + (e ? 8 : 0);
  return std::ldexp(float(byte & 128 ? -mant : mant), e ? e - 10 : -9);
}

struct Banks {
  int n, k, count;
  size_t weights, scale_count;
  Buffer<half> input, bias;
  Buffer<uint8_t> codes;
  Buffer<float> scales;
  Buffer<uint16_t> output;
  std::vector<uint16_t> row0;

  Banks(Device& dev, int n, int k, int l2)
      : n(n), k(k), count(std::max(4, 1 + 4 * l2 / (n * k))),
        weights(size_t(n) * k), scale_count(weights / 1024), input(count * 8 * k),
        bias(n), codes(count * weights), scales(count * scale_count), output(count * 10 * n) {
    // Keep offsets fixed through capture and replay. The weight ring alone
    // exceeds four L2 capacities; every node uses a distinct matrix and A.
    need(count * weights > 4ull * l2, "rotation too short");
    std::mt19937 rng(1214u ^ (unsigned(n) << 16) ^ unsigned(k));
    std::vector<uint8_t> w(count * weights);
    for (auto& b : w) {
      b = uint8_t(rng() >> 24);
      if ((b & 127) == 127) --b;
    }
    std::vector<float> sc(count * scale_count);
    for (auto& v : sc) v = float(16385 + (rng() & 65535)) * 0x1p-27f;
    std::vector<half> x(count * 8 * k), b(n);
    for (auto& v : x) v = __float2half_rn((int(rng() & 65535) - 32768) * 0x1p-15f);
    for (auto& v : b) v = __float2half_rn((int(rng() & 255) - 128) * 0x1p-8f);
    Buffer<uint8_t> raw(w.size());
    raw.upload(w, dev.stream);
    check(onecat_moe_fp8_qpn8_prepack(raw.data, codes.data, count, n, k, dev.handle));
    scales.upload(sc, dev.stream);
    bias.upload(b, dev.stream);

    // Exercise both sides of K16/32 and the last scale, outside timing.
    std::vector<half> probe(6 * k, __float2half_rn(0.0f));
    const int positions[] = {0, 15, 16, 31, 32, k - 1};
    for (int r = 0; r < 6; ++r) probe[r * k + positions[r]] = __float2half_rn(1.0f);
    input.upload(probe, dev.stream);
    Desc d = descriptor(0, 6);
    check(onecat_gemm_fp8(dev.session, &d, dev.handle));
    std::vector<half> got(6 * n);
    cu(cudaMemcpyAsync(got.data(), d.output, got.size() * sizeof(half), cudaMemcpyDeviceToHost,
                       dev.stream));
    cu(cudaStreamSynchronize(dev.stream));
    for (int r = 0; r < 6; ++r) {
      const int j = positions[r];
      for (int col = 0; col < n; ++col) {
        const float want = decode(w[col * k + j]) * sc[(col / 32) * (k / 32) + j / 32];
        const float actual = __half2float(got[r * n + col]);
        if (actual != __half2float(__float2half_rn(want))) {
          std::fprintf(stderr, "one-hot r=%d col=%d j=%d byte=%02x want=%g got=%g\n",
                       r, col, j, unsigned(w[col * k + j]), want, actual);
          throw std::runtime_error("independent FP8 one-hot mismatch");
        }
      }
    }
    input.upload(x, dev.stream);
    cu(cudaStreamSynchronize(dev.stream));
  }

  Desc descriptor(int bank, int m) const {
    Desc d{};
    d.input = input.data + bank * 8 * k;
    d.weight_codes = codes.data + bank * weights;
    d.weight_scales = scales.data + bank * scale_count;
    d.output = output.data + (bank * 10 + 1) * n;
    d.m = m;
    d.n = n;
    d.k = k;
    d.block_n = d.block_k = 32;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    return d;
  }

  // Poison before *every* eager/replay check. Compare raw FP16 including
  // signed zeros, reject all nonfinite/unwritten results and check red zones.
  std::vector<uint16_t> verify(Device& dev, const std::vector<Desc>& ds,
                               bool candidate, cudaGraphExec_t graph,
                               const std::vector<uint16_t>& gold) {
    std::vector<uint16_t> host(ds.size() * 10 * n);
    const size_t bytes = host.size() * sizeof(uint16_t);
    cu(cudaMemsetAsync(output.data, 0xff, bytes, dev.stream));
    if (graph) cu(cudaGraphLaunch(graph, dev.stream));
    else Graph::run(dev, ds, candidate);
    cu(cudaMemcpyAsync(host.data(), output.data, bytes, cudaMemcpyDeviceToHost, dev.stream));
    cu(cudaStreamSynchronize(dev.stream));
    for (size_t bank = 0; bank < ds.size(); ++bank) {
      const auto& d = ds[bank];
      bool nonzero = false;
      for (int i = 0; i < 10 * n; ++i) {
        const size_t pos = bank * 10 * n + i;
        const unsigned v = host[pos];
        if (i < n || i >= n + d.n * d.m) {
          need(v == 0xffff, "projection wrote into red zone");
        } else {
          need((v & 0x7c00) != 0x7c00, "unwritten or nonfinite projection");
          nonzero |= (v & 0x7fff) != 0;
          if (!gold.empty() && gold[pos] != v) {
            std::fprintf(stderr, "%s %s bank=%zu row=%d col=%d ref=%04x got=%04x\n",
                         candidate ? "B" : "A", graph ? "graph" : "eager", bank,
                         (i - n) / d.n, (i - n) % d.n, unsigned(gold[pos]), v);
            throw std::runtime_error("bitwise parity failure");
          }
        }
      }
      need(nonzero, "all-zero projection");
    }
    return host;
  }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return (v[(v.size() - 1) / 2] + v[v.size() / 2]) * 0.5;
}

void paired(Device& dev, Banks& banks, const std::vector<Desc>& ds, bool eligible,
            int samples, int repeats) {
  const auto& d = ds.front();
  const auto gold = banks.verify(dev, ds, false, nullptr, {});
  banks.verify(dev, ds, true, nullptr, gold);
  Graph a(dev, ds, false, eligible), b(dev, ds, true, eligible);
  banks.verify(dev, ds, false, a.exec, gold);
  banks.verify(dev, ds, true, b.exec, gold);
  if (!eligible) return;
  for (size_t j = 0; j < ds.size(); ++j) {
    auto first = gold.begin() + (10 * j + 1) * d.n;
    if (d.m == 1) banks.row0.insert(banks.row0.end(), first, first + d.n);
    else need(std::equal(first, first + d.n, banks.row0.begin() + j * d.n),
              "same row differs between M1 and verification");
  }
  std::fprintf(stderr, "M=%d N=%d K=%d A/B eager+graph bitwise OK, %zu weights (%zu bytes)\n",
               d.m, d.n, d.k, ds.size(), ds.size() * banks.weights);
  if (!samples) return;

  const cudaGraphExec_t abba[] = {a.exec, b.exec, b.exec, a.exec};
  std::vector<double> base, trial, speedup;
  for (int sample = -2; sample < samples; ++sample) {
    cu(cudaEventRecord(dev.marks[0], dev.stream));
    for (int part = 0; part < 4; ++part) {
      for (int r = 0; r < repeats; ++r) cu(cudaGraphLaunch(abba[part], dev.stream));
      cu(cudaEventRecord(dev.marks[part + 1], dev.stream));
    }
    cu(cudaEventSynchronize(dev.marks[4]));
    if (sample < 0) continue;
    double us[4];
    for (int part = 0; part < 4; ++part) {
      float ms{};
      cu(cudaEventElapsedTime(&ms, dev.marks[part], dev.marks[part + 1]));
      need(ms > 0 && std::isfinite(ms), "invalid event time");
      us[part] = ms * 1000.0 / (repeats * ds.size());
    }
    base.push_back((us[0] + us[3]) * 0.5);
    trial.push_back((us[1] + us[2]) * 0.5);
    speedup.push_back(base.back() / trial.back());
    std::printf("%d,%d,%d,%zu,%zu,%d,%d,%.5f,%.5f,%.5f,%.5f,%.6f\n", d.m, d.n, d.k,
                ds.size(), ds.size() * banks.weights, sample, repeats,
                us[0], us[1], us[2], us[3], speedup.back());
  }
  std::fflush(stdout);
  std::fprintf(stderr, "  median A %.3f us B %.3f us paired A/B %.4fx\n",
               median(base), median(trial), median(speedup));
}

void guards(Device& dev, Banks& banks) {
  // Single-node untimed negative controls. N-32 remains a valid prefix of
  // the prepacked tiles; larger scale blocks require no extra storage.
  for (int m : {2, 4, 7, 8}) paired(dev, banks, {banks.descriptor(0, m)}, false, 0, 0);
  auto d = banks.descriptor(0, 1);
  d.n -= 32;
  paired(dev, banks, {d}, false, 0, 0);
  d = banks.descriptor(0, 1);
  d.block_n = 64;
  paired(dev, banks, {d}, false, 0, 0);
  d = banks.descriptor(0, 6);
  d.block_k = 64;
  paired(dev, banks, {d}, false, 0, 0);
  d = banks.descriptor(0, 1);
  d.bias = banks.bias.data;
  paired(dev, banks, {d}, false, 0, 0);
}
}  // namespace

int main(int argc, char** argv) try {
  const bool only = argc == 2 && std::string(argv[1]) == "--check";
  need(argc == 1 || only || argc == 3, "usage: bench_target12_fp8 [--check | samples replays]");
  const int samples = only ? 0 : argc == 3 ? std::stoi(argv[1]) : 11;
  const int repeats = argc == 3 ? std::stoi(argv[2]) : 12;
  need((only || (samples > 0 && samples <= 10000)) && repeats > 0 && repeats <= 10000,
       "expected positive samples and replays <= 10000");
  cu(cudaSetDevice(0));
  cudaDeviceProp prop{};
  cu(cudaGetDeviceProperties(&prop, 0));
  need(prop.major == 7 && prop.minor == 0 && prop.l2CacheSize > 0, "requires SM70");
  std::fprintf(stderr, "%s SMs=%d L2=%d seed=1214 samples=%d replays=%d\n",
               prop.name, prop.multiProcessorCount, prop.l2CacheSize, samples, repeats);
  Device device;
  if (!only) std::puts("m,n,k,banks,weight_bytes,sample,replays,a1_us,b1_us,b2_us,a2_us,a_over_b");
  constexpr int shapes[][2] = {{1280, 5120}, {512, 5120}, {8192, 1280}, {1024, 4096},
                               {5120, 2048}, {1152, 5120}, {5120, 576}, {1024, 1280}};
  for (const auto& [n, k] : shapes) {
    std::fprintf(stderr, "checking [N,K]=[%d,%d]\n", n, k);
    Banks banks(device, n, k, prop.l2CacheSize);
    if (k == 576 || n == 1280) guards(device, banks);
    for (int m : {1, 5, 6}) {
      std::vector<Desc> ds;
      for (int j = 0; j < banks.count; ++j) ds.push_back(banks.descriptor(j, m));
      paired(device, banks, ds, true, samples, repeats);
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "bench_target12_fp8: %s\n", e.what());
  return 1;
}

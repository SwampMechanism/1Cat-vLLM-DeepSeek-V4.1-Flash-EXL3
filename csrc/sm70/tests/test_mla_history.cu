// SPDX-License-Identifier: Apache-2.0
// Standalone MLA history codec and address test. Four logical peers share one
// device; the CPU oracle does not use any device-format conversion helpers.
#include "../kernels/attention/mla_history.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace history = onecat::mla_history;
constexpr int kPages = 3;

void check_cuda(cudaError_t rc, const char* call, int line) {
  if (rc == cudaSuccess) return;
  std::fprintf(stderr, "[FAIL] line %d: %s: %s\n", line, call,
               cudaGetErrorString(rc));
  std::exit(EXIT_FAILURE);
}
#define CUDA_OK(call) check_cuda((call), #call, __LINE__)
#define REQUIRE(expr)                                                        \
  do {                                                                       \
    if (!(expr)) {                                                           \
      std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #expr);          \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

void check_descriptors() {
  alignas(16) uint8_t bases[64]{};
  OnecatMlaHistory h{};
  REQUIRE(history::valid(h, bases, 16, 128));
  h.rank = -1;
  h.blocks = -1;
  h.peers[0] = 1;
  REQUIRE(history::valid(h, bases, 8, 512));
  REQUIRE(!history::valid(h, nullptr, 8, 512));
  REQUIRE(!history::valid(h, bases + 8, 8, 512));
  REQUIRE(history::valid(h, bases, 12, 512));
  REQUIRE(!history::valid(h, bases, 0, 512));
  REQUIRE(!history::valid(h, bases, 8, 127));
  h.packed = 1;
  REQUIRE(!history::valid(h, bases, 8, 512));

  h.blocks = kPages;
  h.rank = 0;
  for (int i = 0; i < 4; ++i) {
    h.peers[i] = reinterpret_cast<uintptr_t>(bases + 16 * i + 4);
  }
  auto ok = [&] { return history::valid(h, bases + 4, 16, 128); };
  h.shards = 2;
  REQUIRE(!ok());
  h.shards = 4;
  REQUIRE(ok());
  REQUIRE(!history::valid(h, bases + 4, 12, 512));
  REQUIRE(!history::valid(h, bases + 20, 16, 128));
  REQUIRE(!history::valid(h, bases + 4, 16, 256));
  h.packed = 2;
  REQUIRE(!ok());
  h.packed = 0;
  REQUIRE(!ok());  // Four-byte alignment alone is insufficient for FP16.
  h.packed = 1;
  h.blocks = 0;
  REQUIRE(!ok());
  h.blocks = kPages;
  h.rank = -1;
  REQUIRE(!ok());
  h.rank = 4;
  REQUIRE(!ok());
  h.rank = 0;
  for (auto& p : h.peers) {
    const uint64_t saved = p;
    p = 0;
    REQUIRE(!ok());
    p = saved + 2;
    REQUIRE(!ok());
    p = saved;
  }
}

// Encode a unique logical row tag in six signs that survive both codecs.
float sample(int row, int col, int group) {
  if (col < 6) return (row & (1 << col)) ? -6.0f : 6.0f;
  if (col < group) {
    constexpr float ties[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    return ties[(row + col) % 7] * ((col & 1) ? -1.0f : 1.0f);
  }
  const int i = col % group;
  const float v = float((row * 79 + col * 113) % 257 - 128) / 32.0f;
  switch ((row + col / group) % 12) {
    case 0: return (i & 1) ? -0.0f : 0.0f;
    case 1: return float(i % 7 - 3) * 0x1p-24f;
    case 2: return float(i % 9 - 4) * 0x1p-10f;
    case 3: return (i & 1) ? -65504.0f : 65504.0f;
    case 4:
      if (i == 0) return NAN;
      if (i == 1) return INFINITY;
      return i == 2 ? -INFINITY : v;
    case 5: return i == group - 1 ? 6.375f : v;   // E4M3 midpoint, down
    case 6: return i == group - 1 ? -7.125f : v;  // E4M3 midpoint, up
    case 7: return v * 0.0078125f;
    case 8: return v * 413.0f;
    default: return v;
  }
}

float finite_input(half h) {
  const float x = __half2float(h);
  return std::isfinite(x) ? x : 0.0f;
}

float scale_value(int code, int dim) {
  if (dim == 128) return std::ldexp(1.0f, code - 127);
  const int e = code / 8, m = code % 8;
  return e ? std::ldexp(float(8 + m), e - 10) : std::ldexp(float(m), -9);
}

// Search the representable levels. Measure errors in original units so an
// exact tie is not perturbed by division or a pre-rounded reciprocal.
int scale_code(float peak, int dim) {
  if (peak == 0.0f) return dim == 128 ? 127 : 56;  // 1.0
  if (dim == 128) {
    int b = 127 - 24;
    while (6 * scale_value(b, dim) < peak) ++b;
    return b;
  }
  int best = 1;
  float error = INFINITY;
  for (int b = 1; b <= 126; ++b) {
    const float diff = std::fabs(peak - 6 * scale_value(b, dim));
    if (diff < error || (diff == error && b % 2 == 0)) {
      error = diff;
      best = b;
    }
  }
  return best;
}

void oracle(const half* src, int dim, bool packed, uint8_t* raw, half* out) {
  if (!packed) {
    std::memcpy(raw, src, dim * sizeof(half));
    std::memcpy(out, src, dim * sizeof(half));
    return;
  }
  constexpr float levels[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  const int group = dim == 512 ? 16 : 32;
  for (int start = 0; start < dim; start += group) {
    float peak = 0;
    for (int i = start; i < start + group; ++i) {
      peak = std::max(peak, std::fabs(finite_input(src[i])));
    }
    const int sb = scale_code(peak, dim);
    raw[dim / 2 + start / group] = uint8_t(sb);
    const float scale = scale_value(sb, dim);
    for (int i = start; i < start + group; ++i) {
      const float x = finite_input(src[i]);
      int best = 0;
      float error = std::fabs(x);
      for (int j = 1; j < 8; ++j) {
        const float diff = std::fabs(std::fabs(x) - levels[j] * scale);
        if (diff < error || (diff == error && j % 2 == 0)) {
          error = diff;
          best = j;
        }
      }
      const bool neg = x < 0 && best != 0;
      const int code = best + (neg ? 8 : 0);
      if (i % 2 == 0) {
        raw[i / 2] = uint8_t(code);
      } else {
        raw[i / 2] |= uint8_t(code << 4);
      }
      const float mag = std::min(65504.0f, levels[best] * scale);
      out[i] = __float2half_rn(neg ? -mag : mag);
    }
  }
}

struct Position {
  int page, offset;
};

// Append three invalid positions, plus the exclusive page bound for TP4.
__device__ __forceinline__ Position position(int row, int rows) {
  const int extra = row - kPages * rows;
  if (extra == 0) return {-1, rows - 1};
  if (extra == 1) return {0, -1};
  if (extra == 2) return {0, rows};
  if (extra == 3) return {kPages, 0};
  return {row / rows, row % rows};
}

__global__ __launch_bounds__(128, 4) void store_rows(
    const __grid_constant__ OnecatMlaHistory h, half* local, int rows, int dim,
    const half* src) {
  const int row = blockIdx.x;
  const Position p = position(row, rows);
  // Non-owners get a poison row so even writes over previously populated
  // peers cannot accidentally reproduce the expected value.
  const bool owned = h.shards == 0 || h.rank == (p.offset & 3);
  const int input = owned && row < kPages * rows ? row : kPages * rows;
  history::write_row(h, local, p.page, rows, p.offset, dim, src + input * dim);
}

__global__ __launch_bounds__(128, 4) void read_rows(
    const __grid_constant__ OnecatMlaHistory h, const half* local, int rows,
    int dim, uint64_t* addresses, uint4* out) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const Position p = position(row, rows);
  const half* ptr = history::row_ptr(h, local, p.page, rows, p.offset, dim);
  if (tid == 0) addresses[row] = reinterpret_cast<uintptr_t>(ptr);
  const int n = dim / 8;
  if (tid >= n + 3) return;
  // Also probe col == dim, a negative column and a misaligned column.
  const int col = tid <= n ? tid * 8 : (tid == n + 1 ? -8 : 1);
  out[row * (n + 3) + tid] = history::load8(ptr, col, dim, h.packed != 0);
}

void roundtrip(int rows, int dim, int shards, int packed) {
  std::printf("MLA history rows=%d dim=%d shards=%d packed=%d\n", rows, dim,
              shards, packed);
  const int ranks = shards ? 4 : 1;
  const int count = kPages * rows, probes = count + (shards ? 4 : 3);
  const int stride = packed ? (dim == 512 ? 288 : 68) : 2 * dim;
  const int pitch = dim + 24;  // three invalid vectors, expected to be zero
  const int guard = rows / ranks * stride + (packed ? 4 : 0);
  const int span = 2 * guard + count / ranks * stride;
  const int skew = rows == 8 ? 1 : 0;  // also exercise half-aligned sources
  std::vector<half> src((count + 1) * dim, __float2half_rn(42.0f));
  for (int i = 0; i < count * dim; ++i) {
    src[i] = __float2half_rn(sample(i / dim, i % dim, dim == 512 ? 16 : 32));
  }
  std::vector<uint8_t> expected(span * ranks, 0xa5), raw(expected.size());
  std::vector<half> want(probes * pitch, __float2half_rn(0)), got(want.size());
  std::vector<uint64_t> addresses(probes);
  uint8_t* arena = nullptr;
  half* input = nullptr;
  half* output = nullptr;
  uint64_t* ptrs = nullptr;
  CUDA_OK(cudaMalloc(&arena, raw.size()));
  CUDA_OK(cudaMalloc(&input, (src.size() + skew) * sizeof(half)));
  CUDA_OK(cudaMalloc(&output, got.size() * sizeof(half)));
  CUDA_OK(cudaMalloc(&ptrs, probes * sizeof(uint64_t)));
  CUDA_OK(cudaMemset(arena, 0xa5, raw.size()));
  CUDA_OK(cudaMemcpy(input + skew, src.data(), src.size() * sizeof(half),
                     cudaMemcpyHostToDevice));

  OnecatMlaHistory h{};
  h.shards = shards;
  h.blocks = shards ? kPages : -1;
  h.packed = packed;
  auto base = [&](int r) { return arena + r * span + guard; };
  for (int r = 0; r < 4; ++r) {
    h.peers[r] = shards ? reinterpret_cast<uintptr_t>(base(r)) : 1;
  }
  for (int r = 0; r < ranks; ++r) {
    h.rank = shards ? r : -1;
    auto* local = reinterpret_cast<half*>(base(r));
    REQUIRE(history::valid(h, local, rows, dim));
    for (int i = r; i < count; i += ranks) {
      oracle(src.data() + i * dim, dim, packed,
             expected.data() + r * span + guard + i / ranks * stride,
             want.data() + i * pitch);
    }
    store_rows<<<probes, 128>>>(h, local, rows, dim, input + skew);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(raw.data(), arena, raw.size(), cudaMemcpyDeviceToHost));
    // Check every shard after EACH writer, including both guard regions.
    for (int i = 0; i < span * ranks; ++i) {
      if (raw[i] == expected[i]) continue;
      std::fprintf(stderr,
                   "[FAIL] writer=%d peer=%d byte=%d got=%02x want=%02x\n",
                   r, i / span, i % span - guard, unsigned(raw[i]),
                   unsigned(expected[i]));
      std::exit(EXIT_FAILURE);
    }
  }

  for (int r = 0; r < ranks; ++r) {
    h.rank = shards ? r : -1;
    CUDA_OK(cudaMemset(output, 0xa5, got.size() * sizeof(half)));
    CUDA_OK(cudaMemset(ptrs, 0xa5, probes * sizeof(uint64_t)));
    read_rows<<<probes, 128>>>(h, reinterpret_cast<const half*>(base(r)), rows,
                                dim, ptrs, reinterpret_cast<uint4*>(output));
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(addresses.data(), ptrs, probes * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(got.data(), output, got.size() * sizeof(half),
                       cudaMemcpyDeviceToHost));
    for (int i = 0; i < probes; ++i) {
      void* addr = i < count ? base(i % ranks) + i / ranks * stride : nullptr;
      if (addresses[i] != reinterpret_cast<uintptr_t>(addr)) {
        std::fprintf(stderr, "[FAIL] reader=%d row=%d got=%p want=%p\n", r, i,
                     reinterpret_cast<void*>(addresses[i]), addr);
        std::exit(EXIT_FAILURE);
      }
      for (int j = 0; j < pitch; ++j) {
        const int k = i * pitch + j;
        if (std::memcmp(&got[k], &want[k], sizeof(half)) == 0) continue;
        std::fprintf(stderr, "[FAIL] reader=%d row=%d col=%d got=%g want=%g\n",
                     r, i, j, __half2float(got[k]), __half2float(want[k]));
        std::exit(EXIT_FAILURE);
      }
    }
  }
  CUDA_OK(cudaFree(ptrs));
  CUDA_OK(cudaFree(output));
  CUDA_OK(cudaFree(input));
  CUDA_OK(cudaFree(arena));
}

}  // namespace

int main() {
  check_descriptors();
  CUDA_OK(cudaSetDevice(0));
  for (int rows : {8, 16}) {
    for (int dim : {128, 512}) {
      roundtrip(rows, dim, 0, 0);
      roundtrip(rows, dim, 4, 0);
      roundtrip(rows, dim, 4, 1);
    }
  }
  std::puts("[PASS] MLA history addresses, ownership, bytes and decoded rows");
  return EXIT_SUCCESS;
}

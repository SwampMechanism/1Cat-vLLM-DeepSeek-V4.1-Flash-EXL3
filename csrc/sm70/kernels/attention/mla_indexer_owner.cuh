// SPDX-License-Identifier: Apache-2.0
// Included in mla_indexer_causal.cu so owner and dense verify use the same
// build gate, floating-point flags and ordered eight-head arithmetic.
#pragma once

#if defined(ONECAT_TARGET_FAST) && ONECAT_TARGET_FAST
namespace {

constexpr size_t kOwnerPacketArea = 65536;
constexpr int kOwnerThreads = 256;
static_assert(kVerifyTiles % 4 == 0 && kVerifyQRowBytes == kOwnerThreads * sizeof(uint2));
static_assert(kVerifyPacketRowBytes % 16 == 0 &&
              5 * kVerifyRows * kVerifyPacketRowBytes <= kOwnerPacketArea);
// Dense reference: on a full TP4 mesh with 16-byte-aligned buffers and
// widths divisible by 1024, LL takes precedence over pairwise one-shot.
// All counts outside LL must exceed the one-shot limit and use RS+AG.
static_assert(262144 / 4 <= onecat::comm::kLlArMaxPayloadU4);
static_assert(onecat::comm::kOneShotMaxElems <= 4 * onecat::comm::kLlArMaxPayloadU4);
static_assert(kOwnerPacketArea <= onecat::comm::kStageSlotBytes);
static_assert(6 * 262144 * sizeof(float) <= onecat::comm::kStageSlotBytes);

// A packet is [all Q rows][all weight rows], with no conversion or padding.
__device__ __forceinline__ void owner_pack_row(
    const OnecatMlaIndexPartialDesc& d, uint2* packet, bool multi_seq) {
  const int row = blockIdx.x, t = threadIdx.x;
  const int seq = __ldg(d.token_to_seq + row);
  const bool live = (multi_seq ? seq >= 0 : seq == 0) && __ldg(d.positions + row) >= d.ratio - 1;
  const int i = row * kOwnerThreads + t;
  packet[i] = live ? __ldg(static_cast<const uint2*>(d.q_idx_fp16) + i) : make_uint2(0, 0);
  if (t < 8) {
    auto* weights = reinterpret_cast<float*>(packet + d.num_rows * kOwnerThreads);
    const int j = row * 8 + t;
    weights[j] = live ? __ldg(d.q_weights_fp32 + j) : 0.f;
  }
}

__global__ __launch_bounds__(kOwnerThreads, 4) void mla_owner_pack_kernel(
    const __grid_constant__ OnecatMlaIndexPartialDesc d, uint2* packet) {
  owner_pack_row(d, packet, false);
}

// Match release ll_ar_sum4<false> and p2p_allreduce_rs_ag_fp32_kernel:
// both accumulate the four rank planes in order, not opposite-rank pairs.
// n is also the number of uint4 packets in the dense FP32 all-reduce.
__global__ __launch_bounds__(kOwnerThreads, 4) void mla_owner_reduce_kernel(
    const float* __restrict__ planes, float* __restrict__ stripe, int n) {
  const int i = blockIdx.x * kOwnerThreads + threadIdx.x;
  float sum = planes[i];
  // RS+AG starts at +0, LL at rank zero (relevant for signed zero).
  if (n > onecat::comm::kLlArMaxPayloadU4) sum = __fadd_rn(0.f, sum);
  sum = __fadd_rn(sum, planes[n + i]);
  sum = __fadd_rn(sum, planes[2 * n + i]);
  stripe[i] = __fadd_rn(sum, planes[3 * n + i]);
}

// i = row * (width / 4) + j. Each rank owns logical columns 4*j + rank.
__global__ __launch_bounds__(kOwnerThreads, 4) void mla_owner_remap_kernel(
    const float* __restrict__ planes, float4* __restrict__ dense, int n) {
  const int i = blockIdx.x * kOwnerThreads + threadIdx.x;
  dense[i] = make_float4(planes[i], planes[n + i], planes[2 * n + i], planes[3 * n + i]);
}

// Lengths are bounded by the shape gate and positive int32 page counts.
// Check both writable spans in full. For ordinal verify these are the dense
// scores (including internal scratch) and the separate selector output.
bool owner_buffers_ok(const OnecatMlaIndexPartialDesc& d, void* scratch, size_t bytes,
                      const int32_t* candidates = nullptr) {
  static_assert(sizeof(size_t) == 8);
  const size_t rows = d.num_rows, out_bytes = rows * d.max_comp_len * sizeof(float);
  const auto tmp = uintptr_t(scratch), out = uintptr_t(d.out_scores);
  if (bytes > UINTPTR_MAX - tmp || out_bytes > UINTPTR_MAX - out ||
      (tmp < out + out_bytes && out < tmp + bytes)) return false;
  auto input_ok = [&](uintptr_t p, size_t n) {
    return !(p & 3u) && n <= UINTPTR_MAX - p &&
           (p >= tmp + bytes || p + n <= tmp) && (p >= out + out_bytes || p + n <= out);
  };
  const size_t cache_bytes = size_t(d.history.blocks) * (d.page_size_comp / 4) *
                             kIndexDim * sizeof(__half);
  for (int r = 0; r < 4; ++r) {
    if (!input_ok(d.history.peers[r], cache_bytes)) return false;
  }
  return !(uintptr_t(d.q_idx_fp16) & 7u) &&
         (!candidates || input_ok(uintptr_t(candidates), rows * kCandidateBlocks * sizeof(int32_t))) &&
         input_ok(uintptr_t(d.q_idx_fp16), rows * kVerifyQRowBytes) &&
         input_ok(uintptr_t(d.q_weights_fp32), rows * 8 * sizeof(float)) &&
         input_ok(uintptr_t(d.token_to_seq), rows * sizeof(int32_t)) &&
         input_ok(uintptr_t(d.positions), rows * sizeof(int32_t)) &&
         input_ok(uintptr_t(d.block_table), size_t(d.max_blocks_per_seq) * sizeof(int32_t));
}

OnecatStatus owner_device_pointer(const void* ptr, int device) {
  cudaPointerAttributes attr{};
  ONECAT_CUDA_CHECK(cudaPointerGetAttributes(&attr, ptr));
  if (attr.type != cudaMemoryTypeDevice || attr.device != device || attr.devicePointer != ptr) {
    onecat::detail::set_last_error("MLA owner: expected mapped device storage on GPU %d", device);
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

OnecatStatus launch_owner(OnecatComm comm, const OnecatMlaIndexPartialDesc& d,
                          void* scratch, OnecatStream stream) {
  const auto cu = onecat::detail::unwrap_stream(stream);
  const size_t packet_bytes = size_t(d.num_rows) * kVerifyPacketRowBytes;
  auto* packets = static_cast<uint8_t*>(scratch) + packet_bytes;
  auto* stripe = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + kOwnerPacketArea);
  const int n = d.num_rows * (d.max_comp_len / 4);
  auto* planes = stripe + n;

  mla_owner_pack_kernel<<<d.num_rows, kOwnerThreads, 0, cu>>>(d, static_cast<uint2*>(scratch));
  ONECAT_CUDA_CHECK(cudaGetLastError());
  auto st = onecat_comm_all_gather(comm, scratch, packets, packet_bytes, ONECAT_DTYPE_UINT8, stream);
  if (st != ONECAT_OK) return st;

  // Borrow the gather destination for [Q rank, row, owned column].
  auto local = d;
  local.q_idx_fp16 = packets;
  local.q_weights_fp32 = reinterpret_cast<const float*>(packets + d.num_rows * kVerifyQRowBytes);
  local.out_scores = planes;
  if (d.num_rows == 1) {
    // Four 64-thread groups, one per gathered Q packet. All read only
    // the owner's stripe and use token zero's causal span and page table.
    v41_mla_index_score_verify_kernel<true, true><<<kVerifyTiles, 256, 0, cu>>>(local);
  } else {
    const dim3 grid(kVerifyTiles / 4, 4);
    v41_mla_index_score_verify_kernel<true><<<grid, kVerifyThreads, 0, cu>>>(local);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());

  // Even the shortest owner width (8192) gives eight full CTAs per row.
  mla_owner_reduce_kernel<<<n / kOwnerThreads, kOwnerThreads, 0, cu>>>(planes, stripe, n);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  st = onecat_comm_all_gather(comm, stripe, planes, n, ONECAT_DTYPE_FP32, stream);
  if (st != ONECAT_OK) return st;
  mla_owner_remap_kernel<<<n / kOwnerThreads, kOwnerThreads, 0, cu>>>(
      planes, static_cast<float4*>(d.out_scores), n);
  return onecat::detail::check_cuda(cudaGetLastError(), "MLA owner remap");
}

// Share every precondition and keep the same device guard through launch.
// The check specialization contains no kernel or collective dispatch.
template <bool Launch>
OnecatStatus owner_dispatch(
    OnecatComm comm, const OnecatMlaIndexPartialDesc* score,
    void* scratch, size_t scratch_bytes, OnecatStream stream) {
  if (!comm || !score || !stream || !scratch || !onecat::detail::unwrap_stream(stream)) {
    onecat::detail::set_last_error("MLA owner: missing communicator, descriptor, stream or scratch");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto& d = *score;
  const int64_t horizon = int64_t(d.max_comp_len) * d.ratio;
  const int64_t cap = int64_t(d.max_blocks_per_seq) * d.page_size_comp;
  // Keep the one-row dense SIMT reference separate from K5/K6 key reuse.
  const bool decode = d.num_rows == 1 && d.idx_heads == 8 &&
                      d.history.shards == 4 && !d.history.packed;
  // Expose exact medium widths to the TP preflight, not an implicit
  // dispatch. Selection stays with the graph owner before capture.
  const bool tier = (horizon >= 32768 && horizon <= 262144 && horizon % 32768 == 0) ||
                    horizon == 67584 || (!decode && d.ratio == 1 && horizon == 8192);
  if ((!decode && !reuse_index_keys(d)) || (d.ratio != 1 && d.ratio != 2) ||
      d.page_size_comp != 16 / d.ratio || !tier || cap < d.max_comp_len ||
      d.max_comp_len % (4 * kOwnerThreads) != 0 ||
      comm->backend != onecat::comm::CommBackend::LOCAL_P2P || comm->world_size != 4 ||
      !comm->has_nvlink_p2p || !comm->p2p_group || comm->p2p_group->world_size != 4 ||
      !comm->p2p_group->all_p2p) {
    onecat::detail::set_last_error("MLA owner: unsupported layout or TP4 group");
    return ONECAT_ERR_UNSUPPORTED;
  }
  // The whitelist bounds this product before any size or pointer arithmetic.
  const size_t count = size_t(d.num_rows) * d.max_comp_len;
  if (scratch_bytes < kOwnerPacketArea + 5 * count ||
      ((uintptr_t(scratch) | uintptr_t(d.out_scores)) & 15u)) {
    onecat::detail::set_last_error("MLA owner: short scratch or unaligned scratch/scores");
    return ONECAT_ERR_UNSUPPORTED;
  }

  const int device = onecat::detail::unwrap_stream_device(stream);
  const auto& group = *comm->p2p_group;
  if (!valid_index_score(d) || unsigned(comm->rank) >= 4 || comm->rank != d.history.rank ||
      device < 0 || comm->device_id != device || group.device_ids[comm->rank] != device ||
      !owner_buffers_ok(d, scratch, scratch_bytes)) {
    onecat::detail::set_last_error("MLA owner: invalid rank, device or overlapping/invalid buffers");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  // Metadata queries only: never copy or synchronize replay-varying inputs.
  for (int r = 0; r < 4; ++r) {
    const int peer = group.device_ids[r];
    if (peer < 0 || !group.dev_tables[r]) {
      onecat::detail::set_last_error("MLA owner: uninitialized TP4 peer %d", r);
      return ONECAT_ERR_INVALID_ARG;
    }
    int major, minor;
    ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, peer));
    ONECAT_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, peer));
    if (major != 7 || minor != 0) {
      onecat::detail::set_last_error("MLA owner: TP4 peer %d is not SM70", r);
      return ONECAT_ERR_UNSUPPORTED;
    }
    const auto st = owner_device_pointer(reinterpret_cast<const void*>(d.history.peers[r]), peer);
    if (st != ONECAT_OK) return st;
  }
  const void* local[] = {d.q_idx_fp16, d.q_weights_fp32, d.block_table, d.token_to_seq,
                         d.positions, d.out_scores, scratch};
  for (const void* p : local) {
    const auto st = owner_device_pointer(p, device);
    if (st != ONECAT_OK) return st;
  }
  if constexpr (Launch) {
    // No rank may retry after even the pack launch, including on a CUDA
    // cudaErrorNotSupported translated by the common error checker.
    const auto st = launch_owner(comm, d, scratch, stream);
    return st == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_COMM : st;
  }
  return ONECAT_OK;
}

}  // namespace

#if ONECAT_ORDINAL_VERIFY
#include "mla_indexer_ordinal.cuh"
#endif

extern "C" int32_t onecat_attn_mla_index_owner_available(void) { return 1; }

extern "C" OnecatStatus onecat_attn_mla_index_owner_check(
    OnecatComm comm, const OnecatMlaIndexPartialDesc* score,
    void* scratch, size_t scratch_bytes, OnecatStream stream) {
  return owner_dispatch<false>(comm, score, scratch, scratch_bytes, stream);
}

extern "C" OnecatStatus onecat_attn_mla_index_score_owner_fp32(
    OnecatComm comm, const OnecatMlaIndexPartialDesc* score,
    void* scratch, size_t scratch_bytes, OnecatStream stream) {
  return owner_dispatch<true>(comm, score, scratch, scratch_bytes, stream);
}

#else

extern "C" int32_t onecat_attn_mla_index_owner_available(void) { return 0; }

extern "C" OnecatStatus onecat_attn_mla_index_owner_check(
    OnecatComm, const OnecatMlaIndexPartialDesc*, void*, size_t, OnecatStream) {
  return ONECAT_ERR_UNSUPPORTED;
}

extern "C" OnecatStatus onecat_attn_mla_index_score_owner_fp32(
    OnecatComm, const OnecatMlaIndexPartialDesc*, void*, size_t, OnecatStream) {
  return ONECAT_ERR_UNSUPPORTED;
}

#endif

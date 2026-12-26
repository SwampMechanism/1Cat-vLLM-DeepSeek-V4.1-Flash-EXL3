// SPDX-License-Identifier: Apache-2.0
// TP4 compact verify, included with the owner helpers in mla_indexer_causal.cu.
#pragma once

#if ONECAT_ORBIT_SELECT
#include "mla_indexer_orbit.cuh"
#endif

namespace {
constexpr int kOrdinalStripe = kCandidateWindow / 4;
static_assert(kBlockWidth % 4 == 0 && kOwnerThreads == 256);
static_assert(kOrdinalStripe % kOwnerThreads == 0 && kOwnerPacketArea % 16 == 0);
static_assert(kVerifyRows * kVerifyPacketRowBytes <= 8 * onecat::comm::kAgLlChanU4);
static_assert(kVerifyRows * kOrdinalStripe * sizeof(float) <= 8 * onecat::comm::kAgLlChanU4);

__global__ __launch_bounds__(kOwnerThreads, 4) void mla_ordinal_pack_kernel(
    const __grid_constant__ OnecatMlaIndexPartialDesc d, uint2* packet) {
  owner_pack_row(d, packet, true);
}

// One query, 32 local keys, all 32 heads. An eight-key block preserves the
// low two bits: ordinal, logical key and physical page offset have one owner.
__global__ __launch_bounds__(kOwnerThreads, 2) void mla_ordinal_score_kernel(
    const __grid_constant__ OnecatMlaIndexPartialDesc d, const int32_t* __restrict__ blocks,
    const uint4* __restrict__ packets, float* __restrict__ stripe) {
  __shared__ float4 ks[32][33], qs[32][33];
  __shared__ float ws[32], part[16][32];
  __shared__ uint8_t valid[32];
  const int t = threadIdx.x, row = blockIdx.y, base = blockIdx.x * 32;
  const int seq = __ldg(d.token_to_seq + row), pos = __ldg(d.positions + row);
  const int length = index_visible(seq, pos, 1, d.max_comp_len);
  const int rank = d.history.rank, rows = d.num_rows, col = t & 15;
  const int dst = row * kOrdinalStripe + base;
  if (4 * base + rank >= candidate_columns(length)) {
    if (t < 32) stripe[dst + t] = 0.f;
    return;  // Uniform, including padding rows: don't form a negative table offset.
  }
  const auto* pages = d.block_table + int64_t(seq) * d.max_blocks_per_seq;
  constexpr int packet_u4 = kVerifyPacketRowBytes / sizeof(uint4);
  constexpr int query_u4 = kVerifyQRowBytes / sizeof(uint4);
  if (t < 32) {
    const auto* packet = packets + (t >> 3) * rows * packet_u4;
    const auto* weights = reinterpret_cast<const float*>(packet + rows * query_u4);
    ws[t] = __ldg(weights + 8 * row + (t & 7));
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int j = (t >> 4) + 16 * i;
    const auto* packet = packets + (j >> 3) * rows * packet_u4;
    const uint4 q = __ldg(packet + row * query_u4 + (j & 7) * 16 + col);
    const int key = compact_key(blocks, row, length, 4 * (base + j) + rank);
    // Reject the sentinel before /4: it may share a local row with a live key.
    const uint4 k = owner_key8(d, pages, key >> 2, key < length ? (length + 3) / 4 : 0,
                               col, valid + j);
    qs[j][2 * col] = index_expand4(q.x, q.y);
    qs[j][2 * col + 1] = index_expand4(q.z, q.w);
    ks[j][2 * col] = index_expand4(k.x, k.y);
    ks[j][2 * col + 1] = index_expand4(k.z, k.w);
  }
  __syncthreads();

  // Compact SIMT pairs ordinals o and o+32, not dense verify's o and o+16.
  const int pair = t >> 4, h = 2 * pair;
  const int k0 = verify_stripe_column<true>(col), k1 = verify_stripe_column<true>(col + 16);
  float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    const float4 x = ks[k0][i], y = ks[k1][i], a = qs[h][i], b = qs[h + 1][i];
    a00 = index_dot4(a, x, a00);
    a01 = index_dot4(a, y, a01);
    a10 = index_dot4(b, x, a10);
    a11 = index_dot4(b, y, a11);
  }
  // Both compact expressions round the odd head product before the even FFMA.
  const float w0 = ws[h], w1 = ws[h + 1];
  part[pair][k0] = __fmaf_rn(fmaxf(a00, 0.f), w0, __fmul_rn(fmaxf(a10, 0.f), w1));
  part[pair][k1] = __fmaf_rn(fmaxf(a01, 0.f), w0, __fmul_rn(fmaxf(a11, 0.f), w1));
  __syncthreads();
  if (t < 32) {
    float sum = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int p = r * 4;
      float x = valid[t] ? (((part[p][t] + part[p + 1][t]) + part[p + 2][t]) + part[p + 3][t])
                         : 0.f;
      // Reproduce the compact scorer's dense RS+AG seed, then compact LL's
      // per-rank sentinel escape and ordered FP32 sum (LL starts at rank 0).
      if (!r && size_t(rows) * d.max_comp_len / 4 > onecat::comm::kLlArMaxPayloadU4) {
        x = __fadd_rn(0.f, x);
      }
      x = __uint_as_float(onecat::comm::ll_ar_escape<false>(__float_as_uint(x)));
      sum = r ? __fadd_rn(sum, x) : x;
    }
    stripe[dst + t] = sum;
  }
}

// Bytes after the public [rows,16384] FP32 prefix. The packet area, local
// stripe and four gathered planes are unchanged, even with Orbit enabled.
constexpr size_t ordinal_tail_bytes(size_t rows) {
  const size_t stage = kOwnerPacketArea + 5 * rows * kOrdinalStripe * sizeof(float);
#if ONECAT_ORBIT_SELECT
  return stage + rows * sizeof(mla_orbit::Directory);
#else
  return stage;
#endif
}

// The shape gate bounds all size products. No num_seqs is carried by the ABI:
// the caller supplies disjoint table storage for every replay's sequence IDs.
bool ordinal_verify_ok(OnecatComm comm, const OnecatMlaIndexPartialDesc& d,
                       const OnecatMlaTopkCausalDesc& sel, const int32_t* blocks, int device) {
  const auto& group = *comm->p2p_group;
  const size_t tail = size_t(d.num_rows) * (d.max_comp_len - kCandidateWindow) * sizeof(float);
  return tail >= ordinal_tail_bytes(d.num_rows) && device >= 0 && comm->device_id == device &&
         comm->rank == d.history.rank && group.world_size == 4 &&
         group.device_ids[comm->rank] == device && group.dev_tables[comm->rank] &&
         !(uintptr_t(d.out_scores) & 15u) && !(uintptr_t(sel.out_topk_i32) & 3u) &&
         owner_buffers_ok(d, sel.out_topk_i32, size_t(d.num_rows) * sel.topk * sizeof(int32_t), blocks);
}

OnecatStatus launch_ordinal_verify(OnecatComm comm, const OnecatMlaIndexPartialDesc& d,
                                   const int32_t* blocks, OnecatStream stream,
                                   [[maybe_unused]] int32_t* topk) {
  const auto cu = onecat::detail::unwrap_stream(stream);
  const int rows = d.num_rows, n = rows * kOrdinalStripe;
  const size_t bytes = size_t(rows) * kVerifyPacketRowBytes;
  // Dense allocation: [compact prefix][one + four packets in 64 KiB][stripe][four planes].
  auto* packet = reinterpret_cast<uint8_t*>(static_cast<float*>(d.out_scores) + 4 * n);
  auto* packets = packet + bytes;
  auto* stripe = reinterpret_cast<float*>(packet + kOwnerPacketArea);
  auto* planes = stripe + n;
  mla_ordinal_pack_kernel<<<rows, kOwnerThreads, 0, cu>>>(d, reinterpret_cast<uint2*>(packet));
  ONECAT_CUDA_CHECK(cudaGetLastError());
  auto st = onecat_comm_all_gather(comm, packet, packets, bytes, ONECAT_DTYPE_UINT8, stream);
  if (st != ONECAT_OK) return st;

  const dim3 grid(kOrdinalStripe / 32, rows);
  mla_ordinal_score_kernel<<<grid, kOwnerThreads, 0, cu>>>(
      d, blocks, reinterpret_cast<const uint4*>(packets), stripe);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  // Gather raw bits, not FP32 LL packets: no second sentinel conversion.
  st = onecat_comm_all_gather(comm, stripe, planes, n * sizeof(float), ONECAT_DTYPE_UINT8, stream);
  if (st != ONECAT_OK) return st;
  mla_owner_remap_kernel<<<n / kOwnerThreads, kOwnerThreads, 0, cu>>>(
      planes, static_cast<float4*>(d.out_scores), n);
  st = onecat::detail::check_cuda(cudaGetLastError(), "MLA ordinal remap");
#if ONECAT_ORBIT_SELECT
  if (st != ONECAT_OK) return st;
  // Keep the remap above: callers observe a complete compact FP32 prefix.
  // Read the unmodified planes directly, with temporary storage after them.
  // Both launches are ordered before the next user of d.out_scores.
  static_assert(mla_orbit::kPlanes == 4 && kOrdinalStripe * sizeof(float) % 16 == 0);
  auto* tmp = reinterpret_cast<mla_orbit::Directory*>(planes + mla_orbit::kPlanes * n);
  const dim3 tiles(mla_orbit::kTiles, rows);
  // The ABI only promises int32 alignment. Change the local load width,
  // never admission, communication, or the number of graph nodes.
  if ((uintptr_t(blocks) & 7u) == 0) {
    mla_orbit::orbit_partition<true><<<tiles, 256, 0, cu>>>(
        planes, d.positions, blocks, d.max_comp_len, tmp);
  } else {
    mla_orbit::orbit_partition<false><<<tiles, 256, 0, cu>>>(
        planes, d.positions, blocks, d.max_comp_len, tmp);
  }
  st = onecat::detail::check_cuda(cudaGetLastError(), "MLA orbit partition");
  if (st != ONECAT_OK) return st;
  mla_orbit::orbit_emit<<<rows, 512, 0, cu>>>(tmp, d.positions, blocks, d.max_comp_len, topk);
  st = onecat::detail::check_cuda(cudaGetLastError(), "MLA orbit emit");
#endif
  return st;
}
}  // namespace

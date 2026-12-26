// SPDX-License-Identifier: Apache-2.0
// L2: Markov rank-256 transitions, grouped proposals and TP4 LL argmax.
// Keep 80 logical shards for identical group membership in both schedules.
// SILICON HYGIENE: Zero libtorch, zero getenv(), lmem == 0, <= 128 regs, AOT sm_70.

// Included inside v41_markov_5step.cu after the shared dot and LL helpers.
#if defined(ONECAT_PROPOSAL_STEP)
constexpr bool kMkPerStep = true;
#else
constexpr bool kMkPerStep = false;
#endif
constexpr int32_t kMkCtas = 80;
static_assert(kMkCtas == kMkMaxCtas && kMkStateMinBytes == 10368);

#if defined(ONECAT_PROPOSAL_SHADOW)
// Internal optional scratch extension for TP4 B1. The normal minimum size,
// ABI and all outputs are unchanged. Mirror: dspark_read_proposal_sample.
constexpr size_t kShadowOffset = 12u * 1024u;
constexpr size_t kShadowPairs = 1u + 5u * 4u;
static_assert(kShadowOffset >= kMkStateMinBytes);
static_assert(kShadowOffset + kShadowPairs * sizeof(uint2) <= 16u * 1024u);
#endif

#if defined(ONECAT_PROPOSAL_GROUPS)
// One uint2 header, then [step][rank][group]. Always exchange eight groups;
// legacy observations and the narrow branch fold them back to four per rank.
constexpr int kGroupsPerRank = 8;
constexpr int kGroupSlots = 4 * kGroupsPerRank, kNarrowSlots = kGroupSlots / 2;
constexpr size_t kGroupOffset = 13u * 1024u;
constexpr size_t kGroupWorkspaceBytes = 16u * 1024u;
constexpr size_t kGroupPairs = 1u + 5u * kGroupSlots;
static_assert(kGroupSlots == 32 && 2 * kGroupPairs == 322);
static_assert(kGroupsPerRank < kMkMaxR && kGroupsPerRank < kTop1MaxRows);
static_assert(kGroupOffset >= kMkStateMinBytes && kGroupOffset % alignof(uint2) == 0);
static_assert(kGroupOffset + kGroupPairs * sizeof(uint2) <= kGroupWorkspaceBytes);
#if defined(ONECAT_PROPOSAL_SHADOW)
static_assert(kShadowOffset + kShadowPairs * sizeof(uint2) <= kGroupOffset);
#endif

// Private B1 extension: eight read-only words at byte 16384 on EACH rank.
// [magic, ticket0..3, 0, 0, 0] is staged before enqueue, including graph replay.
constexpr size_t kBranchBytes = kGroupWorkspaceBytes + 8u * sizeof(uint32_t);
constexpr size_t kWideBytes = kGroupWorkspaceBytes + 64u;  // 32 bytes reserved.
constexpr int kBranchShard = 32320, kBranchVocab = 4 * kBranchShard;
constexpr uint32_t kBranchMagic = 0x51424e31u, kWideMagic = 0x51424e33u;
static_assert(kBranchShard == 404 * kMkCtas && kMkCtas % kGroupsPerRank == 0);
constexpr uint32_t kBranchUnit = 1u << 23;

// Reproduce XOR 4 of the CTA reduction in rank-major lanes 0..15. All 32
// lanes participate: the upper half supplies both rank 2 and rank 3.
__device__ __forceinline__ uint2 mk_narrow_pair(uint2 pair, int lane) {
  const int slot = lane % kNarrowSlots;
  const int src = (slot / 4) * kGroupsPerRank + slot % 4;
  const uint2 a = make_uint2(__shfl_sync(0xffffffffu, pair.x, src),
                            __shfl_sync(0xffffffffu, pair.y, src));
  const uint2 b = make_uint2(__shfl_sync(0xffffffffu, pair.x, src + 4),
                            __shfl_sync(0xffffffffu, pair.y, src + 4));
  const float av = __uint_as_float(a.x), bv = __uint_as_float(b.x);
  const bool lower = static_cast<int32_t>(b.y) < static_cast<int32_t>(a.y);
  return (bv > av || (bv == av && lower)) ? b : a;
}

// Inclusive scan on lanes 0..Slots-1. In each subtree, add the SAME left total
// to every right prefix. Nonnegative RN adds preserve order across the join
// and within both halves, including identical endpoints for zero weights.
template <int Slots>
__device__ __forceinline__ uint32_t mk_group_cdf(float score, float peak,
                                                 int lane, unsigned mask) {
  double prefix = exp(static_cast<double>(score) - static_cast<double>(peak));
#pragma unroll
  for (int span = 1; span < Slots; span *= 2) {
    const double left = __shfl_sync(mask, prefix, span - 1, 2 * span);
    if (lane & span) prefix = __dadd_rn(left, prefix);
  }
  const double total = __shfl_sync(mask, prefix, Slots - 1);
  // Count ticket midpoints <= CDF, rounding half up. The last positive slot
  // and any trailing zeros all end at UNIT; never donate a residual to padding.
  if (prefix == total) return kBranchUnit;
  return (__double2uint_rd(prefix * (2 * kBranchUnit) / total) + 1u) >> 1;
}

// Warp 1 owns the complete row in [rank][group] order, independent of which
// CTA arrived last. Use the same FP64 prefix tree for either active width.
template <int Slots>
__device__ __forceinline__ void mk_group_draw(
    uint2 pair, int lane, int step, const uint32_t* control, uint2* observation,
    int32_t* draft_out, int32_t* prev_tok) {
  constexpr unsigned mask = 0xffffffffu >> (32 - Slots);
  const float score = __uint_as_float(pair.x);
  float peak = score;
  uint32_t best = pair.y;
#pragma unroll
  for (int off = Slots / 2; off > 0; off >>= 1) {
    const float v = __shfl_xor_sync(mask, peak, off);
    const uint32_t id = __shfl_xor_sync(mask, best, off);
    if (v > peak || (v == peak && id < best)) {
      peak = v;
      best = id;
    }
  }
  const uint32_t ticket = step < 4 ? __ldg(control + 1 + step) : 0u;
  const unsigned same = __match_any_sync(mask, pair.y);
  // A masked -inf contributes zero; a row with no finite peak is invalid.
  const bool slot_ok = pair.y < kBranchVocab && __popc(same) == 1 &&
                       (isfinite(score) || score == -INFINITY);
  const bool valid = __all_sync(
      mask, slot_ok && isfinite(peak) && ticket < kBranchUnit);
  // Bad rows publish sum=0 for host rejection. Still advance with a safe ID
  // and perform every remaining poll, barrier and step on all four ranks.
  uint32_t mass = 0;
  bool take = !valid && lane == 0;
  if (valid) {
    if (step == 4) {
      take = pair.y == best;  // Same max-score, smallest-ID tie break as row 0.
      mass = take ? kBranchUnit : 0u;
    } else {
      const uint32_t end = mk_group_cdf<Slots>(score, peak, lane, mask);
      const uint32_t prior = __shfl_up_sync(mask, end, 1);
      const uint32_t begin = lane == 0 ? 0u : prior;
      mass = end - begin;
      take = begin <= ticket && ticket < end;
    }
  }
  if (observation != nullptr) {
    observation[1 + step * Slots + lane] = make_uint2(pair.y, mass);
  }
  if (take) {
    const int32_t token = valid ? static_cast<int32_t>(pair.y) : 0;
    draft_out[step] = token;
    mk_st_vol_i32(prev_tok, token);
  }
}
#endif

// The persistent control uses a software rendezvous, not a cooperative launch.
// In the per-step variant only the last CTA reduces and exchanges. All other
// CTAs retire; the next stream node supplies ordering, including graph replay.
// R_FIXED in {1, 2, 4} uses bank-free stride-9 FP32 SMEM & pure scalar
// registers (zero lmem); R_FIXED == 0 handles 5..16 via compact FP16 SMEM.
template <int R_FIXED>
__global__ __launch_bounds__(256, 1) void v41_markov_proposal_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ anchor_tokens, int32_t* __restrict__ draft_out,
    int32_t* __restrict__ ctrl, int32_t* __restrict__ prev_tok,
    float* __restrict__ ws_val, int32_t* __restrict__ ws_idx, MkTop1Peers peers,
    int32_t num_seqs, int32_t block_size, int32_t local_vocab,
    int32_t full_vocab, int32_t vocab_start, int32_t launch) {
  __shared__ union {
    float f[(R_FIXED > 0) ? R_FIXED : 1][32 * 9];
    uint16_t h[(R_FIXED == 0) ? kMkMaxR : 1][256];
  } s_emb;
  __shared__ float s_wval[8][(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ int32_t s_wid[8][(R_FIXED > 0) ? R_FIXED : kMkMaxR];
  __shared__ float s_own_v[kMkMaxR];
  __shared__ int32_t s_own_i[kMkMaxR];
  __shared__ bool s_is_last;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int emb_store_idx = tid + (tid >> 3);  // stride-9 bank-free layout
  const int emb_base = lane * 9;

  // Only the persistent control needs an epoch snapshot on every CTA.
  const int32_t base_done = kMkPerStep ? 0 : mk_ld_vol_i32(ctrl + 1);
  int32_t v0 = static_cast<int32_t>(
      (static_cast<int64_t>(cta) * local_vocab) / kMkCtas);
  int32_t v1 = static_cast<int32_t>(
      (static_cast<int64_t>(cta + 1) * local_vocab) / kMkCtas);
  int32_t stride = 1;
#if defined(ONECAT_PROPOSAL_GROUPS)
  // Only the armed Q32 mode on the exact TP4 geometry opts in. Interleave
  // the eight CTAs of each 3232-ID slab. Their old XOR groups now partition
  // the shard by ID % 8 rather than by 404-ID slices. No weight permutation,
  // extra scratch or change to the score arithmetic. v1 is a logical end.
  const bool branch = R_FIXED == 1 && peers.group_control != nullptr &&
                      __ldg(peers.group_control) == peers.group_magic;
  const bool wide = branch && peers.group_magic == kWideMagic;
  if (wide) {
    stride = kGroupsPerRank;
    v0 = (cta & ~7) * 404 + (cta & 7);
    v1 = v0 + 404;
  }
#else
  constexpr bool branch = false;
#endif
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;

  const int32_t begin = kMkPerStep ? launch : 0;
  const int32_t end = kMkPerStep ? launch + 1 : block_size;
  for (int32_t step = begin; step < end; ++step) {
    // 1. Load R embedding rows [R, 256] into SMEM.
    if constexpr (R_FIXED > 0) {
#pragma unroll
      for (int r = 0; r < R_FIXED; ++r) {
        if (r < num_seqs) {
          int32_t tok = (step == 0) ? __ldg(anchor_tokens + r)
                                    : mk_ld_vol_i32(prev_tok + r);
          if (tok < 0 || tok >= full_vocab) tok = 0;
          s_emb.f[r][emb_store_idx] = __half2float(
              __ldg(markov_embed_fp16 + static_cast<int64_t>(tok) * 256 + tid));
        }
      }
    } else {
      for (int r = 0; r < num_seqs; ++r) {
        int32_t tok = (step == 0) ? __ldg(anchor_tokens + r)
                                  : mk_ld_vol_i32(prev_tok + r);
        if (tok < 0 || tok >= full_vocab) tok = 0;
        const uint16_t* src_h =
            reinterpret_cast<const uint16_t*>(markov_embed_fp16) +
            static_cast<int64_t>(tok) * 256;
        s_emb.h[r][tid] = __ldg(src_h + tid);
      }
      if (lane == 0) {
        for (int r = 0; r < num_seqs; ++r) {
          s_wval[warp][r] = -INFINITY;
          s_wid[warp][r] = INT_MAX;
        }
      }
    }
    __syncthreads();

    // 2. Scan logical [v0, v1), loading BF16 weights ONCE across all R seqs.
    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    int32_t bi0 = INT_MAX, bi1 = INT_MAX, bi2 = INT_MAX, bi3 = INT_MAX;
    const __half* step_logits =
        base_logits_fp16 + static_cast<int64_t>(step) * local_vocab;

    int32_t scalar_begin = v0;
#if defined(ONECAT_PROPOSAL_TILE4)
    if constexpr (R_FIXED == 1) {
      if (block_size == 5) {
        // Seed the same warp top-1, then finish any incomplete tile below.
        scalar_begin = onecat::sm70::markov_tile4::scan(
            markov_head_bf16, step_logits, &s_emb.f[0][emb_base], vocab_start,
            v0, v1, stride, warp, lane, bv0, bi0);
      }
    }
#endif
    for (int32_t u = scalar_begin + warp; u < v1; u += 8) {
      const int32_t v = v0 + (u - v0) * stride;
      const uint4 wraw = __ldcs(
          reinterpret_cast<const uint4*>(
              markov_head_bf16 + static_cast<int64_t>(v) * 256) +
          lane);
      const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((wraw.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(wraw.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((wraw.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(wraw.w & 0xFFFF0000u);
      const int32_t gid = vocab_start + v;

      if constexpr (R_FIXED == 1) {
        const float dot =
            mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]);
        if (lane == 0) {
          const float sc = __half2float(__ldg(step_logits + v)) + dot;
          if (sc > bv0 || (sc == bv0 && gid < bi0)) {
            bv0 = sc;
            bi0 = gid;
          }
        }
      } else if constexpr (R_FIXED == 2) {
        const float d0 =
            mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]);
        if (lane == 0) {
          const float sc = __half2float(__ldg(step_logits + v)) + d0;
          if (sc > bv0 || (sc == bv0 && gid < bi0)) {
            bv0 = sc;
            bi0 = gid;
          }
        }
        const float d1 =
            mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[1][emb_base]);
        if (lane == 0) {
          const float sc =
              __half2float(__ldg(step_logits + seq_logit_stride + v)) + d1;
          if (sc > bv1 || (sc == bv1 && gid < bi1)) {
            bv1 = sc;
            bi1 = gid;
          }
        }
      } else if constexpr (R_FIXED == 4) {
        const float d0 =
            mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7, &s_emb.f[0][emb_base]);
        if (lane == 0) {
          const float sc = __half2float(__ldg(step_logits + v)) + d0;
          if (sc > bv0 || (sc == bv0 && gid < bi0)) {
            bv0 = sc;
            bi0 = gid;
          }
        }
        if (num_seqs > 1) {
          const float d1 = mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7,
                                       &s_emb.f[1][emb_base]);
          if (lane == 0) {
            const float sc =
                __half2float(__ldg(step_logits + seq_logit_stride + v)) + d1;
            if (sc > bv1 || (sc == bv1 && gid < bi1)) {
              bv1 = sc;
              bi1 = gid;
            }
          }
        }
        if (num_seqs > 2) {
          const float d2 = mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7,
                                       &s_emb.f[2][emb_base]);
          if (lane == 0) {
            const float sc =
                __half2float(__ldg(step_logits + 2 * seq_logit_stride + v)) +
                d2;
            if (sc > bv2 || (sc == bv2 && gid < bi2)) {
              bv2 = sc;
              bi2 = gid;
            }
          }
        }
        if (num_seqs > 3) {
          const float d3 = mk_dot8_f32(w0, w1, w2, w3, w4, w5, w6, w7,
                                       &s_emb.f[3][emb_base]);
          if (lane == 0) {
            const float sc =
                __half2float(__ldg(step_logits + 3 * seq_logit_stride + v)) +
                d3;
            if (sc > bv3 || (sc == bv3 && gid < bi3)) {
              bv3 = sc;
              bi3 = gid;
            }
          }
        }
      } else {
        for (int r = 0; r < num_seqs; ++r) {
          const float dr = mk_dot8_h16(w0, w1, w2, w3, w4, w5, w6, w7,
                                       &s_emb.h[r][lane * 8]);
          if (lane == 0) {
            const float sc =
                __half2float(
                    __ldg(step_logits + static_cast<int64_t>(r) * seq_logit_stride +
                          v)) +
                dr;
            if (sc > s_wval[warp][r] ||
                (sc == s_wval[warp][r] && gid < s_wid[warp][r])) {
              s_wval[warp][r] = sc;
              s_wid[warp][r] = gid;
            }
          }
        }
      }
    }

    if constexpr (R_FIXED > 0) {
      if (lane == 0) {
        s_wval[warp][0] = bv0;
        s_wid[warp][0] = bi0;
        if constexpr (R_FIXED >= 2) {
          s_wval[warp][1] = bv1;
          s_wid[warp][1] = bi1;
        }
        if constexpr (R_FIXED >= 4) {
          s_wval[warp][2] = bv2;
          s_wid[warp][2] = bi2;
          s_wval[warp][3] = bv3;
          s_wid[warp][3] = bi3;
        }
      }
    }
    __syncthreads();

    // 3. Reduce 8 warps -> per-CTA workspace.
    if (tid < num_seqs) {
      const int r = tid;
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float v = s_wval[w][r];
        const int32_t id = s_wid[w][r];
        if (v > mv || (v == mv && id < mid)) {
          mv = v;
          mid = id;
        }
      }
      ws_val[r * kMkCtas + cta] = mv;
      ws_idx[r * kMkCtas + cta] = mid;
    }

    // Publish each lane's partials before the CTA votes. No module-global
    // counter: independent workspaces must not contribute to each other.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      if constexpr (kMkPerStep) {
        // The final arrival resets the counter atomically for the next node.
        s_is_last = atomicInc(reinterpret_cast<uint32_t*>(ctrl), kMkCtas - 1) == kMkCtas - 1;
      } else {
        s_is_last = atomicAdd(ctrl, 1) == kMkCtas - 1;
      }
    }
    __syncthreads();

    // 4. Last CTA reduces 80 CTAs + 1-hop NVLink LL TP4 exchange -> draft_out & prev_tok.
    if (s_is_last) {
      if (!kMkPerStep && tid == 0) mk_st_vol_i32(ctrl, 0);
      const uint32_t tag =
          (peers.has_p2p != 0) ? (mk_ld_vol_u32(peers.seq_ptr) + 1u) : 0u;
      const size_t slot_off =
          static_cast<size_t>(tag & 3u) * kTop1SlotStrideU4;

      for (int r = warp; r < num_seqs; r += 8) {
        float bv = -INFINITY;
        int32_t bi = INT_MAX;
        for (int c = lane; c < kMkCtas; c += 32) {
          const float v = __ldcg(ws_val + r * kMkCtas + c);
          const int32_t id = __ldcg(ws_idx + r * kMkCtas + c);
          if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
          }
#if defined(ONECAT_PROPOSAL_GROUPS)
          if constexpr (R_FIXED == 1) {
            // Stride 32 and XOR 16,8 preserve cta % 8. Send lanes 0..7,
            // then XOR 4,2,1 as before for the independent row-0 winner.
            if (off == kGroupsPerRank && block_size == 5 &&
                peers.has_p2p != 0 && lane < kGroupsPerRank) {
              const int row = 1 + lane;  // B1 reserves row 0 for top-1.
              const size_t idx = slot_off + peers.rank * kTop1MaxRows + row;
              const uint4 pkt = make_uint4(__float_as_uint(bv), tag,
                                           static_cast<uint32_t>(bi), tag);
              mk_st_vol_u4(peers.buf_p0 + idx, pkt);
              mk_st_vol_u4(peers.buf_p1 + idx, pkt);
              mk_st_vol_u4(peers.buf_p2 + idx, pkt);
              s_own_v[row] = bv;
              s_own_i[row] = bi;
            }
          }
#endif
        }
        if (lane == 0) {
          if (peers.has_p2p != 0) {
            const uint4 pkt = make_uint4(__float_as_uint(bv), tag,
                                         static_cast<uint32_t>(bi), tag);
            const size_t own_idx =
                slot_off + static_cast<size_t>(peers.rank) * kTop1MaxRows +
                static_cast<size_t>(r);
            mk_st_vol_u4(peers.buf_p0 + own_idx, pkt);
            mk_st_vol_u4(peers.buf_p1 + own_idx, pkt);
            mk_st_vol_u4(peers.buf_p2 + own_idx, pkt);
            s_own_v[r] = bv;
            s_own_i[r] = bi;
          } else {
            const int32_t winner = (bi == INT_MAX) ? 0 : bi;
            draft_out[r * block_size + step] = winner;
            const int32_t clamped =
                (winner < 0 || winner >= full_vocab) ? 0 : winner;
            mk_st_vol_i32(prev_tok + r, clamped);
          }
        }
      }
      // As in the split reducer, publish all four-slot ring writes before polling.
      if (peers.has_p2p != 0) __threadfence_system();
      __syncthreads();

      if (peers.has_p2p != 0) {
#if defined(ONECAT_PROPOSAL_GROUPS)
        if constexpr (R_FIXED == 1) {
          // Warp 1 drains every peer row on EVERY rank before the existing
          // tag-commit barrier, regardless of scratch size or control words.
          if (block_size == 5 && warp == 1) {
            const int src = lane / kGroupsPerRank;
            const int row = 1 + lane % kGroupsPerRank;
            const uint2 pair = (src == peers.rank)
                ? make_uint2(__float_as_uint(s_own_v[row]),
                             static_cast<uint32_t>(s_own_i[row]))
                : mk_poll_top1_peer(peers.buf_self + slot_off +
                                        src * kTop1MaxRows + row, tag);
            if (wide) {
              mk_group_draw<kGroupSlots>(
                  pair, lane, step, peers.group_control,
                  peers.group_observation, draft_out, prev_tok);
            } else if (branch || peers.group_observation != nullptr) {
              const uint2 folded = mk_narrow_pair(pair, lane);
              if (lane < kNarrowSlots) {
                if (branch) {
                  mk_group_draw<kNarrowSlots>(
                      folded, lane, step, peers.group_control,
                      peers.group_observation, draft_out, prev_tok);
                } else {
                  const int idx = 1 + step * kNarrowSlots + lane;
                  peers.group_observation[idx] = folded;
                }
              }
            }
          }
        }
#endif
        if (tid < num_seqs) {
          const int r = tid;
          const int rk = peers.rank;
          const uint2 own_pk = make_uint2(__float_as_uint(s_own_v[r]),
                                          static_cast<uint32_t>(s_own_i[r]));
          const uint4* const base_self = peers.buf_self + slot_off + r;
          const uint2 r0 =
              (rk == 0) ? own_pk
                        : mk_poll_top1_peer(base_self + 0 * kTop1MaxRows, tag);
          const uint2 r1 =
              (rk == 1) ? own_pk
                        : mk_poll_top1_peer(base_self + 1 * kTop1MaxRows, tag);
          const uint2 r2 =
              (rk == 2) ? own_pk
                        : mk_poll_top1_peer(base_self + 2 * kTop1MaxRows, tag);
          const uint2 r3 =
              (rk == 3) ? own_pk
                        : mk_poll_top1_peer(base_self + 3 * kTop1MaxRows, tag);

#if defined(ONECAT_PROPOSAL_SHADOW)
          if constexpr (R_FIXED == 1) {
            if (peers.observation != nullptr) {
              // One last-CTA writer. Finish the packet on the final transition;
              // the observer reads it on this stream before any later draft.
              uint2* dst = peers.observation + 1 + 4 * step;
              dst[0] = r0;
              dst[1] = r1;
              dst[2] = r2;
              dst[3] = r3;
              if (step == 4) {
                peers.observation[0] = make_uint2(0x57423401u, __ldg(anchor_tokens));
              }
            }
          }
#endif
          float gv = __uint_as_float(r0.x);
          int32_t gi = static_cast<int32_t>(r0.y);
          const float v1r = __uint_as_float(r1.x);
          const int32_t i1r = static_cast<int32_t>(r1.y);
          if (v1r > gv || (v1r == gv && i1r < gi)) {
            gv = v1r;
            gi = i1r;
          }
          const float v2r = __uint_as_float(r2.x);
          const int32_t i2r = static_cast<int32_t>(r2.y);
          if (v2r > gv || (v2r == gv && i2r < gi)) {
            gv = v2r;
            gi = i2r;
          }
          const float v3r = __uint_as_float(r3.x);
          const int32_t i3r = static_cast<int32_t>(r3.y);
          if (v3r > gv || (v3r == gv && i3r < gi)) {
            gv = v3r;
            gi = i3r;
          }
          // Warp 1 is the sole writer in branch mode. Row 0 still drains
          // the original top-1 exchange and supplies the independent shadow.
          if (!branch) {
            const int32_t winner = (gi == INT_MAX) ? 0 : gi;
            draft_out[r * block_size + step] = winner;
            const int32_t clamped =
                (winner < 0 || winner >= full_vocab) ? 0 : winner;
            mk_st_vol_i32(prev_tok + r, clamped);
          }
        }
        __syncthreads();
        if (tid == 0) {
#if defined(ONECAT_PROPOSAL_GROUPS)
          if constexpr (R_FIXED == 1) {
            if (step == 4 && peers.group_observation != nullptr) {
              peers.group_observation[0] = make_uint2(
                  wide ? 0x57473139u : (branch ? 0x57473137u : 0x57473136u),
                  __ldg(anchor_tokens));
            }
          }
#endif
          mk_st_vol_u32(peers.seq_ptr, tag);
        }
      }
      if constexpr (kMkPerStep) {
        // Diagnostic only: wrap modulo 2^32. No CTA waits on this word.
        if (tid == 0) {
          auto* done = reinterpret_cast<uint32_t*>(ctrl + 1);
          mk_st_vol_u32(done, mk_ld_vol_u32(done) + 1u);
        }
      } else {
        __threadfence();
        __syncthreads();
        if (tid == 0) mk_st_vol_i32(ctrl + 1, base_done + step + 1);
      }
    }

    // Only the single-launch control can begin another step in this grid.
    if (!kMkPerStep && step + 1 < block_size) {
      const int32_t target_done = base_done + step + 1;
      if (tid == 0) {
        while (mk_ld_vol_i32(ctrl + 1) < target_done) {
        }
      }
      __syncthreads();
    }
  }
}

template <int Rows>
OnecatStatus enqueue_proposal(const OnecatSpecMarkovDesc& d, cudaStream_t stream,
                              MkTop1Peers peers) {
  auto* ctrl = static_cast<int32_t*>(d.workspace);
  auto* values = reinterpret_cast<float*>(ctrl + 32);
  auto* ids = ctrl + 32 + kMkMaxR * kMkCtas;
  const int32_t launches = kMkPerStep ? d.block_size : 1;
  for (int32_t i = 0; i < launches; ++i) {
    v41_markov_proposal_kernel<Rows><<<kMkCtas, 256, 0, stream>>>(
        static_cast<const __half*>(d.base_logits_fp16),
        static_cast<const __half*>(d.markov_embed_fp16),
        static_cast<const uint16_t*>(d.markov_head_bf16), d.prev_or_anchor_tokens,
        d.draft_out, ctrl, ctrl + 2, values, ids, peers, d.num_seqs,
        d.block_size, d.local_vocab, d.full_vocab, d.vocab_start, i);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
      return onecat::detail::check_cuda(err, "onecat_spec_markov_multi_step_bf16");
    }
  }
  return ONECAT_OK;
}

OnecatStatus launch_markov_proposal(const OnecatSpecMarkovDesc* desc,
                                    OnecatStream stream, MkTop1Peers peers) {
  const int32_t num_seqs = desc->num_seqs;
  if (peers.has_p2p && num_seqs == 1 && desc->block_size == 5 &&
      (reinterpret_cast<uintptr_t>(desc->workspace) % alignof(uint2)) == 0) {
#if defined(ONECAT_PROPOSAL_SHADOW)
    if (peers.rank == 0 &&
        desc->workspace_bytes >= kShadowOffset + kShadowPairs * sizeof(uint2)) {
      peers.observation = reinterpret_cast<uint2*>(
          static_cast<char*>(desc->workspace) + kShadowOffset);
    }
#endif
#if defined(ONECAT_PROPOSAL_GROUPS)
    // The TP4 handle selects the exchange. Like the shadow, only rank zero
    // needs a destination, and a smaller valid state still participates.
    if (peers.rank == 0 && desc->workspace_bytes >= kGroupWorkspaceBytes) {
      peers.group_observation = reinterpret_cast<uint2*>(
          static_cast<char*>(desc->workspace) + kGroupOffset);
    }
    const bool wide_capacity = desc->workspace_bytes == kWideBytes;
    if (desc->tp_size == 4 && desc->local_vocab == kBranchShard &&
        desc->full_vocab == kBranchVocab &&
        (wide_capacity || desc->workspace_bytes == kBranchBytes)) {
      peers.group_control = reinterpret_cast<const uint32_t*>(
          static_cast<char*>(desc->workspace) + kGroupWorkspaceBytes);
      peers.group_magic = wide_capacity ? kWideMagic : kBranchMagic;
    }
#endif
  }

  const auto cu = onecat::detail::unwrap_stream(stream);
  if (num_seqs == 1) return enqueue_proposal<1>(*desc, cu, peers);
  if (num_seqs == 2) return enqueue_proposal<2>(*desc, cu, peers);
  if (num_seqs <= 4) return enqueue_proposal<4>(*desc, cu, peers);
  return enqueue_proposal<0>(*desc, cu, peers);
}

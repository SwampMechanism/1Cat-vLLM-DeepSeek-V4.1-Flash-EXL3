// SPDX-License-Identifier: Apache-2.0
// Private to rejection_sampler.cu, after the TP merge, filter and Philox helpers.
#pragma once

constexpr uint32_t kTickets = 1u << 23;
constexpr int kProposalRows = 5;

OnecatStatus validate_sparse_proposal(const OnecatSpecRejectionTopkDesc* desc,
                                      const uint32_t* proposal_u32, bool wide) {
  if (desc == nullptr || desc->num_seqs != 1 || desc->tp_size != 4 ||
      desc->k != kMaxTopK || (desc->verify_k != 5 && desc->verify_k != 6) ||
      desc->draft_col_offset != 1 || desc->draft_row_stride != desc->verify_k ||
      desc->draft_probs != nullptr || desc->out_accepted_logprobs != nullptr) {
    onecat::detail::set_last_error(
        wide ? "onecat_spec_rejection_sample_sparse_wide: unsupported descriptor"
             : "onecat_spec_rejection_sample_sparse: unsupported descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (proposal_u32 == nullptr || desc->draft_tokens == nullptr ||
      desc->seeds == nullptr || desc->temperatures == nullptr ||
      desc->top_ks == nullptr || desc->top_ps == nullptr ||
      desc->min_ps == nullptr || desc->out_accepted_counts == nullptr ||
      desc->out_accepted_tokens == nullptr ||
      (desc->gathered_packed == nullptr &&
       (desc->gathered_vals == nullptr || desc->gathered_ids == nullptr))) {
    onecat::detail::set_last_error(
        wide ? "onecat_spec_rejection_sample_sparse_wide: null required pointer"
             : "onecat_spec_rejection_sample_sparse: null required pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

template <int kProposalSlots>
struct SparseVerifyRow {
  float val[128], prob[kMaxTopK], lse, probe;
  int32_t id[128];
  uint32_t q_id[kProposalSlots], q_mass[kProposalSlots];
  uint32_t residual[kMaxTopK];  // Q(target ID) first, then the residual CDF
  int32_t token;
  bool has_lse, accepted;
};

// Multiply-high maps a full word to [0,bound). Reject the excess low products
// (2^32 mod bound) so every result has exactly floor(2^32/bound) preimages.
// x and y have their own retry sequences; counter c3 = 1 belongs to PP0.
__device__ __forceinline__ uint32_t sparse_draw(
    uint32_t bound, uint32_t word, bool use_y, uint64_t seed, uint64_t step,
    uint32_t row) {
  uint32_t retry = 2u;
  for (;;) {
    const uint32_t low = word * bound;
    if (low >= bound || low >= (0u - bound) % bound) return __umulhi(word, bound);
    if (retry == 0u) return bound;  // fail closed rather than reuse a counter
    const uint2 next = philox4x32_10_words(seed, step, row, retry++);
    word = use_y ? next.y : next.x;
  }
}

// Count midpoints (i + 1/2) / 2^23 <= the FP32 prefix. Truncate the doubled
// prefix before adding one: adding 0.5f in float can round across a boundary.
__device__ __forceinline__ uint32_t sparse_cdf_end(float prefix, bool last) {
  if (last || prefix >= 1.0f) return kTickets;
  return (__float2uint_rd(prefix * 0x1p24f) + 1u) >> 1;
}

// Preserve the stock one-hot path's strict float comparison and renormalized
// y draw, including on delta rows mixed with non-degenerate proposals.
template <int kProposalSlots>
__device__ __forceinline__ int32_t sparse_delta(
    SparseVerifyRow<kProposalSlots>& s, int kept, int32_t draft, float2 u) {
  float sum = 0.0f;
  for (int i = 0; i < kept; ++i) {
    if (s.id[i] == draft) {
      if (u.x < s.prob[i]) return draft;
      s.prob[i] = 0.0f;
    }
    sum += s.prob[i];
  }
  if (!(sum > 0.0f)) return -1;
  const float inv = 1.0f / sum;
  for (int i = 0; i < kept; ++i) s.prob[i] *= inv;
  return s.id[sample_categorical_t0(s.prob, kept, u.y)];
}

template <int kProposalSlots>
__device__ __forceinline__ int32_t sparse_pick(
    SparseVerifyRow<kProposalSlots>& s, int kept, int32_t draft,
    uint32_t q_draft, uint64_t seed, uint64_t step, uint32_t row) {
  const uint2 words = philox4x32_10_words(seed, step, row, 0u);
  if (draft < 0) {  // unconditional bonus, no proposal row
    return s.id[sample_categorical_t0(s.prob, kept, philox_midpoints(words).x)];
  }
  if (q_draft == kTickets) {
    return sparse_delta(s, kept, draft, philox_midpoints(words));
  }

  // Same ordered positive FP32 adds and last-positive tail as categorical.
  // Difference *cumulative* endpoints, not independently rounded probabilities.
  float prefix = 0.0f;
  uint32_t prev = 0, p_draft = 0, residual_sum = 0;
  for (int i = 0; i < kept; ++i) {
    if (s.prob[i] > 0.0f) prefix = __fadd_rn(prefix, s.prob[i]);
    const uint32_t end = sparse_cdf_end(prefix, i + 1 == kept);
    const uint32_t p = end - prev;
    prev = end;
    if (s.id[i] == draft) p_draft = p;
    const uint32_t q = s.residual[i];
    if (p > q) residual_sum += p - q;
    s.residual[i] = residual_sum;
  }
  if (p_draft >= q_draft) return draft;
  const uint32_t x = sparse_draw(q_draft, words.x, false, seed, step, row);
  if (x >= q_draft) return -1;
  if (x < p_draft) return draft;
  if (residual_sum == 0) return -1;
  const uint32_t y = sparse_draw(residual_sum, words.y, true, seed, step, row);
  for (int i = 0; i < kept; ++i) {
    if (y < s.residual[i]) return s.id[i];
  }
  return -1;
}

// One 128-thread merge group per row in a single CTA. All groups execute the
// same TP4 sort barriers, including the bonus. Even width five carries all
// five Q rows; check the last row's law but never read a fifth draft then.
template <int kProposalSlots>
__global__ __launch_bounds__(768, 1) void spec_rejection_sample_sparse_kernel(
    OnecatSpecRejectionTopkDesc a, const uint32_t* proposal) {
  static_assert(kProposalSlots == 16 || kProposalSlots == 32);
  // One warp covers the whole support, including cross-half duplicates.
  constexpr uint32_t kSlotMask = kProposalSlots == 32 ? 0xffffffffu : 0xffffu;
  __shared__ SparseVerifyRow<kProposalSlots> rows[6];
  const int row = threadIdx.x / 128;
  const int tid = threadIdx.x % 128;
  const bool bonus = row == a.verify_k - 1;
  auto& s = rows[row];
  bool bad = false;
  if (threadIdx.x == 0) {
    bad = __ldg(a.temperatures) != 1.0f || __ldg(a.top_ks) != kMaxTopK ||
          __ldg(a.top_ps) != 1.0f || __ldg(a.min_ps) != 0.0f;
  }
  if (row < kProposalRows && tid < kProposalSlots) {
    const uint32_t* slot = proposal + 2 * (row * kProposalSlots + tid);
    const uint32_t mass = __ldg(slot + 1);
    const uint32_t id = mass ? __ldg(slot) : UINT32_MAX;
    const uint32_t same = __match_any_sync(kSlotMask, id);
    bad |= mass != 0 && (id > INT32_MAX || __popc(same) != 1);
    s.q_id[tid] = id;
    s.q_mass[tid] = mass;
  }

  // The normal merge can discard malformed candidates (e.g. NaN). Reject
  // them here instead of silently sampling a different law. -inf is padding.
  for (int r = tid / kMaxTopK; r < 4; r += 2) {
    const int packet = r * a.verify_k + row, slot = tid % kMaxTopK;
    float v;
    int32_t id;
    if (a.gathered_packed) {
      const auto* p = a.gathered_packed + packet * (2 * kMaxTopK + 2) + slot;
      v = __uint_as_float(__ldg(p));
      id = static_cast<int32_t>(__ldg(p + kMaxTopK));
    } else {
      v = __ldg(a.gathered_vals + packet * kMaxTopK + slot);
      id = __ldg(a.gathered_ids + packet * kMaxTopK + slot);
    }
    bad |= v != -INFINITY && (!isfinite(v) || id < 0);
  }

  tp_merge_row_topk_smem(a.gathered_packed, a.gathered_vals, a.gathered_ids,
                         a.gathered_lse, a.gathered_probe_vals, a.tp_size,
                         a.verify_k, row, a.k, tid, s.val, s.id, &s.lse,
                         &s.probe, &s.has_lse);

  // Join by global ID, including Q entries other than the sampled draft.
  // Duplicate target IDs would incorrectly spend Q more than once.
  if (tid < kMaxTopK && s.id[tid] >= 0 && isfinite(s.val[tid])) {
    const int32_t id = s.id[tid];
    for (int i = 0; i < tid; ++i) bad |= s.id[i] == id;
    if (!bonus) {
      uint32_t q = 0;
#pragma unroll 1
      for (int i = 0; i < kProposalSlots; ++i) {
        if (s.q_id[i] == static_cast<uint32_t>(id)) q = s.q_mass[i];
      }
      s.residual[tid] = q;
    }
  }

  int32_t draft = -1, kept = 0;
  uint32_t q_draft = 0;
  if (tid == 0) {
    if (row < kProposalRows) {
      if (!bonus) draft = __ldg(a.draft_tokens + 1 + row);
      uint32_t sum = 0;
#pragma unroll 1
      for (int i = 0; i < kProposalSlots; ++i) {
        const uint32_t mass = s.q_mass[i];
        bad |= mass > kTickets;  // bounded terms imply no overflow on valid rows
        sum += mass;
        if (s.q_id[i] == static_cast<uint32_t>(draft)) q_draft = mass;
      }
      bad |= sum != kTickets || (!bonus && (draft < 0 || q_draft == 0));
    }
    float lse_eff;
    int32_t n_valid;
    compute_filtered_probs_t0(s.val, s.id, s.prob, a.k, 1.0f, 1.0f, kMaxTopK,
                              0.0f, s.lse, s.has_lse, lse_eff, n_valid, kept);
    // The last positive weight can underflow when normalized.
    while (kept > 0 && s.prob[kept - 1] == 0.0f) --kept;
    bad |= kept == 0;
  }
  const bool valid = !__syncthreads_or(bad);
  if (tid == 0) {
    const int32_t token = valid ? sparse_pick(s, kept, draft, q_draft,
                                              __ldg(a.seeds), a.step_offset, row)
                                : -1;
    bad = token < 0;
    s.token = token;
    // On rejection P(draft) < Q(draft), so the residual cannot emit draft.
    s.accepted = !bonus && token == draft;
  }
  const bool failed = __syncthreads_or(bad);
  if (threadIdx.x == 0) {
    int count = failed ? -1 : a.verify_k;
    for (int j = 0; j < a.verify_k; ++j) {
      if (j < count && !rows[j].accepted) count = j + 1;
      a.out_accepted_tokens[j] = j < count ? rows[j].token : -1;
    }
    a.out_accepted_counts[0] = count;
  }
}

template <int kProposalSlots>
OnecatStatus launch_sparse_proposal(const OnecatSpecRejectionTopkDesc* desc,
                                    const uint32_t* proposal_u32,
                                    OnecatStream stream) {
  constexpr bool wide = kProposalSlots == 32;
  const auto status = validate_sparse_proposal(desc, proposal_u32, wide);
  if (status != ONECAT_OK) return status;
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, wide ? "onecat_spec_rejection_sample_sparse_wide(dev)"
                            : "onecat_spec_rejection_sample_sparse(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_rejection_sample_sparse_kernel<kProposalSlots>
      <<<1, 128 * desc->verify_k, 0, cu_stream>>>(*desc, proposal_u32);
  return onecat::detail::check_cuda(
      cudaGetLastError(), wide ? "onecat_spec_rejection_sample_sparse_wide"
                               : "onecat_spec_rejection_sample_sparse");
}

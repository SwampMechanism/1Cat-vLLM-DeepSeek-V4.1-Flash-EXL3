// SPDX-License-Identifier: Apache-2.0
// Included after the SIMT scorer and radix selector in mla_indexer_causal.cu.
#pragma once

// Later ratio-one indexers can score the already selected blocks directly.
// L20's *own* dense reduction and candidate generation must precede this call
// on every rank. The list is per query, not per sequence. The short replay
// path is identity and does not read the list. No capture-time host decisions
// depend on positions, token IDs or any other device data.
OnecatStatus onecat_attn_mla_index_verify_candidates_fp32(
    OnecatComm comm, const OnecatMlaIndexPartialDesc* d,
    const OnecatMlaTopkCausalDesc* sel, const int32_t* blocks, OnecatStream stream) {
  if (!comm || !stream || !d || !sel || !blocks || !valid_index_score(*d) ||
      !sel->out_topk_i32 || d->num_rows < 0 || d->max_comp_len <= 0 ||
      sel->num_rows != d->num_rows || sel->ratio != d->ratio ||
      sel->max_comp_len != d->max_comp_len || sel->positions != d->positions ||
      sel->scores != d->out_scores || sel->max_pages_cap <= 0 ||
      sel->topk <= 0) {
    onecat::detail::set_last_error("inconsistent MLA verify candidate descriptors");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int rows = d->num_rows, width = d->max_comp_len;
  // Release LOCAL_P2P: aligned compact FP32 always takes LL. Dense is
  // LL or RS+AG; both add ranks 0,1,2,3 in order. Exclude the pairwise
  // one-shot path. The LL dispatch limit is payload, not channel capacity.
  static_assert(kCandidateWindow % 16 == 0);
  static_assert(6 * kCandidateWindow * sizeof(float) <=
                16u * onecat::comm::kLlArMaxPayloadU4);
  constexpr int kFirstConsumer = 98304;
  static_assert(5 * kFirstConsumer > onecat::comm::kOneShotMaxElems);
  static_assert(262144 / 4 <= onecat::comm::kLlArMaxPayloadU4);
  const bool decode = rows == 1;
  const bool tier = (width >= (decode ? 32768 : kFirstConsumer) && width <= 262144 &&
                     width % 32768 == 0) || (decode && width == 67584);
  if ((!decode && rows != 5 && rows != 6) || d->idx_heads != 8 || d->ratio != 1 ||
      d->page_size_comp != 16 || sel->topk != 512 ||
      int64_t(d->max_blocks_per_seq) * d->page_size_comp != sel->max_pages_cap ||
      !tier || width > sel->max_pages_cap ||
      d->history.shards != 4 || d->history.packed ||
      comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->has_nvlink_p2p ||
      comm->world_size != 4 || !comm->p2p_group || !comm->p2p_group->all_p2p ||
      (uintptr_t(d->out_scores) & 15u)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t count = size_t(rows) * kCandidateWindow;
  auto overlaps = [&](const void* ptr, size_t bytes) {
    const auto a = uintptr_t(d->out_scores), b = uintptr_t(ptr);
    return a <= b ? b - a < count * sizeof(float) : a - b < bytes;
  };
  const int device = onecat::detail::unwrap_stream_device(stream);
  if (comm->device_id != device || comm->rank != d->history.rank ||
      overlaps(blocks, size_t(rows) * kCandidateBlocks * sizeof(int32_t)) ||
      overlaps(sel->out_topk_i32, size_t(rows) * sel->topk * sizeof(int32_t)) ||
      overlaps(d->q_idx_fp16, size_t(rows) * 8 * kIndexDim * sizeof(__half)) ||
      overlaps(d->q_weights_fp32, size_t(rows) * 8 * sizeof(float)) ||
      overlaps(d->token_to_seq, size_t(rows) * sizeof(int32_t)) ||
      overlaps(d->positions, size_t(rows) * sizeof(int32_t)) ||
      overlaps(d->block_table, size_t(d->max_blocks_per_seq) * sizeof(int32_t))) {
    onecat::detail::set_last_error("MLA verify candidates: inconsistent rank or overlapping workspace");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice guard(device);
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = onecat::detail::unwrap_stream(stream);
  const dim3 grid(rows, 240 / rows);
  v41_mla_index_score_partial_kernel<8, true><<<grid, 128, 0, cu>>>(
      static_cast<const __half*>(d->q_idx_fp16), static_cast<const __half*>(d->k_idx_cache_fp16),
      d->q_weights_fp32, d->block_table, d->token_to_seq, d->positions,
      static_cast<float*>(d->out_scores), d->page_size_comp, d->max_blocks_per_seq,
      1, width, d->history, blocks);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  const auto result = onecat_comm_all_reduce(comm, d->out_scores, d->out_scores,
                                             count, ONECAT_DTYPE_FP32, stream);
  // A retry after the first launch could desynchronise TP collectives.
  if (result == ONECAT_ERR_UNSUPPORTED) return ONECAT_ERR_COMM;
  if (result != ONECAT_OK) return result;
  // Read by ordinal, emit logical IDs including the pinned newest block.
#ifdef ONECAT_RADIX_FAST
  constexpr int threads = kRadixThreads;
#else
  constexpr int threads = 256;
#endif
  v41_mla_index_topk_causal_kernel<false, Search::Compact, threads>
      <<<rows, threads, 0, cu>>>(sel->scores, sel->positions, sel->out_topk_i32,
                               1, width, sel->max_pages_cap, sel->topk, blocks);
  return onecat::detail::check_cuda(cudaGetLastError(), "FP32 MLA verify candidates");
}

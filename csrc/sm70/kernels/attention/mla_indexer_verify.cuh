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
  // Compact TP4 one-shot and dense RS+AG use the same FP32 vector reducer:
  // (rank0 + rank2) + (rank1 + rank3), up to operand swaps. Neither has
  // scalar tails or takes the <=256 KiB LL path. Padding is written but not
  // considered by the selector. Keep all eligibility guards before enqueue.
  static_assert(5 * kCandidateWindow * sizeof(float) > onecat::comm::kLlArMaxBytes);
  static_assert(6 * kCandidateWindow <= onecat::comm::kOneShotMaxElems);
  static_assert(kCandidateWindow % 16 == 0);
  // Only consumers move down one tier. Their aligned dense reference still
  // uses RS+AG, with the same rank pairing as the compact one-shot AR.
  constexpr int kFirstConsumer = 98304;
  static_assert(5 * kFirstConsumer > onecat::comm::kOneShotMaxElems);
  if ((rows != 5 && rows != 6) || d->idx_heads != 8 || d->ratio != 1 ||
      d->page_size_comp != 16 || sel->topk != 512 ||
      int64_t(d->max_blocks_per_seq) * d->page_size_comp != sel->max_pages_cap ||
      width < kFirstConsumer || width > 262144 || width % 32768 || width > sel->max_pages_cap ||
      d->history.shards != 4 || d->history.packed ||
      comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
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
  // Matches launch_topk's FP32 K5/K6 policy. Read scores by ordinal,
  // but scatter the original logical IDs, including the pinned newest block.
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

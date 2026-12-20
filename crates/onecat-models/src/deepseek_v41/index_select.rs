// SPDX-License-Identifier: Apache-2.0
//! Post-reduction selection on a full MLA score stripe. Candidate consumers
//! using compact storage never enter this path.
use super::DeepseekV41Rank;
use super::types::{CANDIDATE_BLOCKS, CANDIDATE_SOURCE, CANDIDATE_WINDOW};
use anyhow::Result;
use onecat_ops::{DeviceMutPtr, OnecatMlaTopkCausalDesc, OnecatStream, mla};

#[derive(Clone, Copy)]
pub(super) struct IndexPolicy {
    pub sampled: bool,
    pub b1: bool,
    pub compact: bool,
    pub owner: bool,
}

fn full_source(id: usize, ratio: i32) -> bool {
    matches!((id, ratio), (2 | 8 | 14, 2) | (CANDIDATE_SOURCE, 1))
}

impl DeepseekV41Rank {
    pub(super) fn select_index(
        &self,
        d: &OnecatMlaTopkCausalDesc,
        id: usize,
        bounded_tile: bool,
        fp16: bool,
        row_start: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        // The owner exchange and legacy reduction leave the same dense
        // prefix. Decode opts in separately from sampled K5/K6.
        if (d.num_rows == 1 || cfg!(feature = "mla-parallel-verify"))
            && bounded_tile
            && !fp16
            && row_start == 0
            && full_source(id, d.ratio)
            && self.can_bound_sampled_verify()
            && mla::try_mla_index_topk_parallel_fp32(
                d,
                self.d_idx_candidates.as_ref(),
                &self.d_workspace,
                stream,
            )?
        {
            return Ok(());
        }
        if let Some(buf) = &self.d_idx_candidates
            && id >= CANDIDATE_SOURCE
            && d.max_comp_len as usize > CANDIDATE_WINDOW
        {
            let dst = DeviceMutPtr::from_buf_offset(buf, row_start * CANDIDATE_BLOCKS * 4);
            mla::attn_mla_index_topk_candidates(d, dst, id == CANDIDATE_SOURCE, fp16, stream)
        } else if fp16 {
            mla::attn_mla_index_topk_causal_fp16(d, stream)
        } else {
            mla::attn_mla_index_topk_causal(d, stream)
        }
    }
}

#[test]
fn parallel_selector_excludes_reused_history_and_consumers() {
    for id in 0..40 {
        assert_eq!(full_source(id, 1), id == 20);
        assert_eq!(full_source(id, 2), [2, 8, 14].contains(&id));
        assert!(!full_source(id, 0));
    }
}

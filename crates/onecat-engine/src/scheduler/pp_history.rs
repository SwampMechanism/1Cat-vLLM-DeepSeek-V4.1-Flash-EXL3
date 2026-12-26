// SPDX-License-Identifier: Apache-2.0
//! The PP1 history-only frame is an irreversible scheduling decision. It must
//! precede every observable boundary by a complete local dependency cone.

use super::{ContinuousScheduler, DSPARK_CONTEXT_WINDOW, ScheduledStep};

// Nineteen 128-wide causal windows (19*127), plus substantial slack. Reserve
// the draft's final 128 positions separately, even when no snapshot exists.
const REBUILD: usize = 3072;

fn protected(start: usize, end: usize, prompt: usize, targets: &[usize]) -> bool {
    let Some(limit) = end.checked_add(REBUILD) else {
        return false;
    };
    end.checked_sub(start) == Some(1024)
        && prompt.saturating_sub(DSPARK_CONTEXT_WINDOW) >= limit
        && targets.iter().all(|&at| at <= start || at >= limit)
}

impl ContinuousScheduler {
    /// Use submitted positions, not prompt_processed: a successor can be
    /// reserved before the predecessor is acknowledged. Never add a cut.
    pub(crate) fn pp_history_only(&self, step: &ScheduledStep) -> bool {
        if !cfg!(feature = "pp-history-prefill")
            || !self.isolated_pp_prefill()
            || self.policy.pp_stages() != 2
            || self.prefix_replay_tokens != DSPARK_CONTEXT_WINDOW
            || self.prefill_chunk != 1024
            || self.mtp_steps != 0
            || self.kv_pool.has_hicache()
            || self.has_active_lane_jobs()
            || !self.waiting.is_empty()
            || !step.restore_gdn_copies.is_empty()
            || !step.save_gdn_copies.is_empty()
            || !step.pinned_restore_hashes.is_empty()
            || !step.pending_gdn_saves.is_empty()
            || !step.tail_saves.is_empty()
            || !step.deferred_tail_saves.is_empty()
            || step.split_save.is_some()
        {
            return false;
        }
        let ([seq], [meta]) = (self.running.as_slice(), step.seqs.as_slice()) else {
            return false;
        };
        let x = &step.input;
        let end = seq.kv_len;
        let Some(start) = end.checked_sub(meta.chunk_tokens) else {
            return false;
        };
        let req = &seq.req;
        req.id == meta.seq_id
            && seq.is_prefilling()
            && !req.cancel.is_cancelled()
            && !req.tx.is_closed()
            && req.vision_images.is_empty()
            && req.lora_adapter.is_none()
            && req.mrope_positions.is_none()
            && !meta.produces_output
            && meta.jump_forward_tokens.is_empty()
            && !x.is_pure_decode
            && x.logit_token_indices.is_empty()
            && x.num_seqs == 1
            && x.state_slots == [seq.gdn_slot]
            && seq.gdn_slot >= 0
            && x.num_tokens == 1024
            && x.seq_lens == [end as i32]
            && x.positions.iter().copied().eq(start as i32..end as i32)
            && protected(
                start,
                end,
                req.prompt_tokens
                    .len()
                    .saturating_sub(if cfg!(feature = "pp-dspark-tail") {
                        16
                    } else {
                        0
                    }),
                &seq.checkpoint_targets,
            )
    }
}

#[test]
fn protect_checkpoints_inside_the_frame_after_restore_and_before_draft() {
    let cuts = [8192, 16384, 17248];
    assert!(protected(4096, 5120, 17386, &cuts));
    assert!(!protected(5120, 6144, 17386, &cuts));
    assert!(!protected(7168, 8192, 17386, &cuts));
    assert!(protected(8192, 9216, 17386, &cuts));
    assert!(!protected(8192, 9216, 17386, &[8600]));
    assert!(protected(0, 1024, 4224, &[]));
    assert!(!protected(0, 1024, 4223, &[]));
    assert!(!protected(0, 256, 8192, &[]));
    assert!(!protected(0, usize::MAX, usize::MAX, &[]));
}

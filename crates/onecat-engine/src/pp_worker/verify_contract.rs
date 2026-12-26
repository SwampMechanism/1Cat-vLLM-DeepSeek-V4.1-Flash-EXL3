// SPDX-License-Identifier: Apache-2.0
//! PP speculation owns slots only until the scheduler releases them. Drain
//! the TCP FIFO even for a retired generation, but never apply its reply.

use anyhow::{Result, ensure};
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use crate::scheduler::ScheduledStep;

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, SpecSlotState};
use super::coordinator::PpCoordinator;
use super::wire::{PpWireFrame, STEP_MODE_VERIFY6_DSPARK};

impl PpCoordinator {
    /// Remote fill writes outside the frame FIFO. Retire the former slot owner
    /// and drop even copies from *other* slots into the newly reserved pages.
    pub(crate) fn reserved_for_remote_fill(&mut self, slot: i32, blocks: &[i32]) {
        self.retire_spec_slot(slot);
        for i in (0..self.pending_kv_copy_dst.len()).rev() {
            if blocks.contains(&self.pending_kv_copy_dst[i]) {
                self.pending_kv_copy_src.remove(i);
                self.pending_kv_copy_dst.remove(i);
            }
        }
    }

    pub(super) fn retire_spec_slot(&mut self, slot: i32) {
        #[cfg(feature = "engram-early-anchor")]
        self.early.retire(slot);
        let Some(st) = self.spec_slots.get_mut(slot as usize) else {
            return;
        };
        st.clear();
        st.owner = None;
        // A slot can be recycled even with the same seq_id after preemption.
        for mb in &mut self.in_flight {
            for seq in &mut mb.seqs {
                if seq.slot == slot {
                    seq.retired = true;
                }
            }
        }
        for i in (0..self.pending_commit_slots.len()).rev() {
            if self.pending_commit_slots[i] == slot {
                self.pending_commit_slots.remove(i);
                self.pending_commit_accept_idx.remove(i);
            }
        }
        let start = self.staging_base + slot * self.staging_per_slot as i32;
        let pages = start..start + self.staging_per_slot as i32;
        for i in (0..self.pending_kv_copy_src.len()).rev() {
            if pages.contains(&self.pending_kv_copy_src[i]) {
                self.pending_kv_copy_src.remove(i);
                self.pending_kv_copy_dst.remove(i);
            }
        }
    }

    pub(super) fn bind_spec_slots(&mut self, scheduled: &ScheduledStep) -> Result<()> {
        for &slot in &scheduled.released_gdn_slots {
            self.release_finished_slot(slot);
        }
        if !self.dspark_enabled {
            return Ok(());
        }
        for &slot in &scheduled.input.reset_state_slots {
            self.retire_spec_slot(slot);
        }
        ensure!(
            scheduled.input.state_slots.len() == scheduled.seqs.len(),
            "incomplete PP slot ownership"
        );
        for (&slot, meta) in scheduled.input.state_slots.iter().zip(&scheduled.seqs) {
            let i = slot as usize;
            ensure!(i < self.spec_slots.len(), "invalid PP state slot {slot}");
            if self.spec_slots[i].owner != Some(meta.seq_id) {
                self.retire_spec_slot(slot);
                self.spec_slots[i].owner = Some(meta.seq_id);
            }
        }
        Ok(())
    }
}

impl SpecSlotState {
    /// Consume exactly one matching draft block at dispatch, not at policy
    /// selection. The unused suffix belongs to this anchor, never the next.
    pub(super) fn append_verify_row(
        &mut self,
        pos: i32,
        tok: i32,
        k: usize,
        ids: &mut Vec<i32>,
        positions: &mut Vec<i32>,
    ) -> Result<i32> {
        ensure!((2..=DSPARK_VERIFY_K).contains(&k), "bad verify K={k}");
        let end = pos
            .checked_add(k as i32)
            .ok_or_else(|| anyhow::anyhow!("verify overflow"))?;
        #[cfg(feature = "pp-sparse-q")]
        {
            self.groups = None;
        } // non-trial consumption also retires the offer
        let (_, _, drafts) = self
            .pending_drafts
            .take_if(|(p, t, _)| (*p, *t) == (pos, tok))
            .ok_or_else(|| anyhow::anyhow!("missing or stale PP verify proposals"))?;
        // Record the actual verify inputs, after sparse/group re-sampling.
        #[cfg(feature = "pp-tail-shadow")]
        {
            self.issued_tail = Some(super::tail_receipt::Issued {
                pos,
                tok,
                k,
                drafts,
            });
        }
        ids.push(tok);
        ids.extend_from_slice(&drafts[..k - 1]);
        positions.extend(pos..end);
        Ok(end)
    }
}

/// Called before posting NCCL receives, not after the first GPU metadata copy.
pub(super) fn validate_frame(frame: &PpWireFrame, slots: usize, pages: usize) -> Result<()> {
    super::stream_prefill::validate_history(frame, slots)?;
    ensure!(
        frame.commit_slots.len() == frame.commit_accept_idx.len()
            && frame.kv_copy_src.len() == frame.kv_copy_dst.len()
            && frame.commit_slots.iter().all(|&s| (s as usize) < slots)
            && frame
                .commit_accept_idx
                .iter()
                .all(|&i| (i as usize) < DSPARK_VERIFY_K)
            && frame
                .kv_copy_src
                .iter()
                .chain(&frame.kv_copy_dst)
                .all(|&p| (p as usize) < pages),
        "invalid PP commit or staged KV copy"
    );
    if frame.micro_batch_id == super::paired_rows::PAIR_ID {
        super::paired_rows::validate(frame)?;
    } else if !frame.proposal_q.is_empty() {
        #[cfg(feature = "pp-sparse-q")]
        super::group_draft::check_frame(frame)?;
        #[cfg(not(feature = "pp-sparse-q"))]
        anyhow::bail!("sparse proposal not supported");
    }
    if frame.mode != STEP_MODE_VERIFY6_DSPARK {
        return Ok(());
    }
    let step = &frame.step;
    let x = &step.input;
    let b = x.num_seqs as usize;
    let k = x.max_q_len as usize;
    let bucket = step.graph_bucket.unwrap_or(b);
    let stride = x.max_blocks_per_seq as usize;
    ensure!(
        (1..=DSPARK_MAX_CONCURRENCY).contains(&b)
            && (2..=DSPARK_VERIFY_K).contains(&k)
            && (b..=slots.min(DSPARK_MAX_CONCURRENCY)).contains(&bucket)
            && x.num_tokens as usize == b * k
            && x.positions.len() == b * k
            && x.token_ids.len() == b * k
            && x.state_slots.len() == b
            && x.seq_lens.len() == b
            && x.query_start_loc.len() == b + 1
            && x.query_start_loc[b] == x.num_tokens
            && stride > 0
            && stride.checked_mul(b) == Some(x.block_table.len()),
        "invalid DSpark verify shape B={b} K={k} bucket={bucket}"
    );
    ensure!(
        step.sparse_batch(),
        "DSpark sparse verify cannot truncate full-vocabulary sampling"
    );
    for i in 0..b {
        let slot = x.state_slots[i];
        let len = x.seq_lens[i];
        let required = (len as usize).div_ceil(16);
        ensure!(
            x.query_start_loc[i] == (i * k) as i32
                && len >= k as i32
                && len <= x.max_kv_len
                && (slot as usize) < slots
                && !x.state_slots[..i].contains(&slot)
                && (0..k).all(|j| x.positions[i * k + j] == len - (k - j) as i32)
                && required <= stride
                && x.block_table[i * stride..i * stride + required]
                    .iter()
                    .all(|&p| (p as usize) < pages),
            "invalid DSpark verify row {i}"
        );
    }
    Ok(())
}

pub(super) fn validate_reply(
    b: usize,
    k: usize,
    counts: &[i32],
    tokens: &[i32],
    drafts: &[i32],
    vocab: usize,
) -> Result<()> {
    ensure!(
        (1..=DSPARK_MAX_CONCURRENCY).contains(&b)
            && (2..=DSPARK_VERIFY_K).contains(&k)
            && counts.len() == b
            && drafts.len() == b * DSPARK_BLOCK_SIZE
            && counts.iter().all(|&c| (1..=k as i32).contains(&c))
            && counts.iter().map(|&c| c as usize).sum::<usize>() == tokens.len()
            && tokens.iter().chain(drafts).all(|&t| (t as usize) < vocab),
        "invalid DSpark reply: expected {b} rows at producing K={k}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_only_packed_replies_for_the_producing_width() {
        for k in 2..=DSPARK_VERIFY_K {
            for n in 1..=k {
                assert!(validate_reply(1, k, &[n as i32], &vec![5; n], &[4; 5], 10).is_ok());
            }
        }
        for bad in [-1, 0, 4] {
            assert!(validate_reply(1, 3, &[bad], &[5; 3], &[4; 5], 10).is_err());
        }
        assert!(validate_reply(1, 3, &[3], &[5; 2], &[4; 5], 10).is_err());
        assert!(validate_reply(1, 3, &[3], &[5; 3], &[4; 4], 10).is_err());
        assert!(validate_reply(1, 3, &[3], &[5; 3], &[10; 5], 10).is_err());
    }
}

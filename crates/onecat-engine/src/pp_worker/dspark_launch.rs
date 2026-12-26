// SPDX-License-Identifier: Apache-2.0
//! Logical verify rows, sampled prelaunch admission and physical PP frame credits.

use anyhow::Result;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use super::adaptive_verify::SpecSlotState;
use super::coordinator::{PpCoordinator, is_dsv41_eos};
use super::radix_sync::{MicroBatchSlice, plan_micro_batches};
use super::wire::PpStepWire;
use crate::engine::sampler::derive_seq_seed;
use crate::scheduler::{ContinuousScheduler, ScheduledStep};

/// Each isolated client owns a logical trial even if a later step combines
/// two compatible target forwards into a single physical frame.
pub(super) fn verify_slices(indices: &[usize], pp: usize, isolated: bool) -> Vec<MicroBatchSlice> {
    if !isolated {
        return plan_micro_batches(indices, pp);
    }
    indices
        .iter()
        .map(|&row| MicroBatchSlice {
            micro_batch_id: row as u32,
            seq_indices: vec![row],
        })
        .collect()
}

/// Predict only the RNG of a normal PP decode, never scheduler/KV ownership.
pub(super) struct SampledRound {
    rng: [(u64, usize); 4], // (request seed, generated length) in scheduler order
}

impl SampledRound {
    pub(super) fn admit(
        step: &PpStepWire,
        scheduled: &ScheduledStep,
        scheduler: &ContinuousScheduler,
        k: usize,
        batches: impl Iterator<Item = (u32, usize, usize)>,
    ) -> Option<Self> {
        if (scheduled.seqs.len(), k) != (4, 5) || !batches.eq([(0, 2, 5), (1, 2, 5)]) {
            return None;
        }
        Self::checked_rng(step, scheduled, scheduler, k)
    }

    pub(super) fn admit_rows(
        step: &PpStepWire,
        scheduled: &ScheduledStep,
        scheduler: &ContinuousScheduler,
        batches: impl ExactSizeIterator<Item = (usize, usize, usize)>, // original row, VB, producing K
    ) -> Option<Self> {
        let b = scheduled.seqs.len();
        if !(2..=4).contains(&b)
            || batches.len() != b
            || !batches
                .enumerate()
                .all(|(i, (row, vb, k))| i == row && vb == 1 && matches!(k, 5 | 6))
        {
            return None;
        }
        // Always prove room for the largest next window, even after a short reply.
        Self::checked_rng(step, scheduled, scheduler, DSPARK_BLOCK_SIZE + 1)
    }

    fn checked_rng(
        step: &PpStepWire,
        scheduled: &ScheduledStep,
        scheduler: &ContinuousScheduler,
        k: usize,
    ) -> Option<Self> {
        let x = &step.input;
        let b = scheduled.seqs.len();
        if !scheduler.pp_mla_windows
            || scheduler.running_count() != b
            || scheduler.waiting_count() != 0
            // Two K<=6 windows can cross at most one 16-token page per row.
            // This is headroom, not a reservation; the staging checks still apply.
            || scheduler.kv_blocks_free() < b
            || !x.is_pure_decode
            || x.num_seqs as usize != b
            || x.num_tokens != x.num_seqs
            || !x.reset_state_slots.is_empty()
            || !x.rope_pos_deltas.is_empty()
            || !x.lora_adapter_ids.is_empty()
            || step.step_offset != 0
            || step.all_greedy
            || step.has_penalties_bias_or_mask()
            || step.penalty_csr.is_some()
            || step.requests_logprobs()
            || scheduled.needs_sync_detok()
        {
            return None;
        }
        let mut rng = [(0, 0); 4];
        for (i, meta) in scheduled.seqs.iter().enumerate() {
            let seq = scheduler.running.iter().find(|s| s.req.id == meta.seq_id)?;
            let n = seq.generated_tokens.len();
            let p = &meta.sampling;
            if !meta.produces_output
                || meta.cancel.is_cancelled()
                || seq.req.tx.is_closed()
                || seq.gdn_slot != *x.state_slots.get(i)?
                || x.state_slots[..i].contains(&seq.gdn_slot)
                || !p.temperature.is_finite()
                || p.temperature <= 0.0
                || p.top_k <= 1
                || !(0.0 < p.top_p && p.top_p <= 1.0)
                || !(0.0..=1.0).contains(&p.min_p)
                || p.repetition_penalty != 1.0
                || p.has_penalties_or_bias()
                || p.logprobs
                || p.top_logprobs != 0
                || !step.sparse_row(i)
                || step.temperatures.get(i) != Some(&p.temperature)
                || step.top_ks.get(i) != Some(&p.top_k)
                || step.top_ps.get(i) != Some(&p.top_p)
                || step.min_ps.get(i) != Some(&p.min_p)
                || p.max_tokens.saturating_sub(n) < 2 * k
                || scheduler.max_context.saturating_sub(seq.all_tokens.len()) < 2 * k
                || meta.seed != derive_seq_seed(p.seed, n as u64)
                || step.seeds.get(i) != Some(&meta.seed)
            {
                return None;
            }
            rng[i] = (p.seed, n);
        }
        Some(Self { rng })
    }

    // Only after validate_reply and pp_may_continue for *every* row of the MB.
    // commit_pp_spec_step emits the correction/bonus too; it is not a draft count.
    pub(super) fn arm(&self, slot: &mut SpecSlotState, orig_i: usize, accepted: usize) -> u64 {
        let (base, n) = self.rng[orig_i];
        let seed = derive_seq_seed(base, (n + accepted) as u64);
        slot.prelaunch_seed = Some(seed);
        seed
    }
}

impl PpCoordinator {
    /// A prompt must not reuse a verification slot with a live rollback result.
    pub(super) fn prepare_prompt_slots(&mut self, step: &PpStepWire) -> Result<()> {
        if !self.in_flight.is_empty() {
            self.drain_in_flight()?;
        }
        for &slot in &step.input.state_slots {
            if let Some(st) = self.spec_slots.get_mut(slot as usize) {
                anyhow::ensure!(
                    st.prefetched_result.is_none(),
                    "cannot overwrite a live DSpark verification with prefill"
                );
                st.clear();
            }
        }
        Ok(())
    }

    pub(super) fn can_prelaunch_seq(
        &self,
        slot: i32,
        next_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        known_blocks: &[i32],
    ) -> bool {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return false;
        }
        if acc_slice.iter().any(|&t| is_dsv41_eos(t)) {
            return false;
        }
        let draft_k = verify_k.clamp(1, DSPARK_VERIFY_K).saturating_sub(1);
        if next_pos + (draft_k as i32) >= self.graph_max_kv_len {
            return false;
        }
        let st = &self.spec_slots[slot as usize];
        if st.pending_drafts.is_none() {
            return false;
        }
        st.can_prelaunch_blocks(
            next_pos as usize,
            draft_k,
            self.block_size,
            self.staging_per_slot,
            known_blocks,
        )
    }
}

/// A queued frame has no GPU work and has not posted an IB receive.
/// Do not let the number of clients determine pipeline depth. In particular,
/// a fourth frame (or a speculative fifth) must not enter a two-stage pipe
/// while both credits are in use. A carried frame already owns a credit.
pub(super) struct VerifyWindow<T> {
    limit: usize,
    live: usize,
    deferred: std::collections::VecDeque<T>,
}

impl<T> VerifyWindow<T> {
    pub(super) fn new(isolated: bool, live: usize) -> Result<Self> {
        let limit = if isolated { 2 } else { usize::MAX };
        anyhow::ensure!(live <= limit, "too many verify frames on entry");
        Ok(Self {
            limit,
            live,
            deferred: Default::default(),
        })
    }
    pub(super) fn offer(&mut self, frame: T) -> Option<T> {
        if self.live < self.limit {
            self.live += 1;
            Some(frame)
        } else {
            self.deferred.push_back(frame);
            None
        }
    }
    pub(super) fn completed(&mut self) -> Result<Option<T>> {
        anyhow::ensure!(self.live > 0, "verify reply without a credit");
        if let Some(frame) = self.deferred.pop_front() {
            return Ok(Some(frame));
        }
        self.live -= 1;
        Ok(None)
    }
    pub(super) fn finish(self, carry: usize) -> Result<()> {
        anyhow::ensure!(
            self.deferred.is_empty() && self.live == carry,
            "unsubmitted verify frame or lost carry"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "dspark_launch_tests.rs"]
pub(super) mod tests;

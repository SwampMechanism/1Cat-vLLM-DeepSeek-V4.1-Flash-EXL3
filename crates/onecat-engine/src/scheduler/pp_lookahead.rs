// SPDX-License-Identifier: Apache-2.0
//! One reservation ahead on consecutive text chunks of a single prompt. Normal
//! scheduling resumes after the drain. Only the submitted cursor (kv_len) may run ahead.

use anyhow::{Result, ensure};
use onecat_kv::CheckpointTier;
use onecat_models::deepseek_v41::DSPARK_CONTEXT_WINDOW;

use super::{ActiveSequence, ContinuousScheduler, ScheduledStep, vision_prefix};

#[path = "pp_history.rs"]
mod pp_history;

#[cfg(feature = "pp-restore-pipe")]
#[path = "pp_restore.rs"]
mod pp_restore;

#[cfg(all(test, feature = "pp-restore-pipe"))]
#[path = "pp_restore_tests.rs"]
mod pp_restore_tests;

impl ContinuousScheduler {
    /// Only cross a periodic save if publishing it cannot replace a single page
    /// in the successor's block table. Use raw Radix LPM, not the shorter joint
    /// KV + window hit: even one extra resident block would be canonicalized.
    /// No other sequence can extend the tree between reservation and ACK.
    fn pp_can_retire_early(&self, seq: &ActiveSequence, step: &ScheduledStep, end: usize) -> bool {
        if step.pending_gdn_saves.is_empty() {
            return step.save_gdn_copies.is_empty();
        }
        let ([(id, at, slot, _, CheckpointTier::Periodic)], [(src, dst)]) = (
            step.pending_gdn_saves.as_slice(),
            step.save_gdn_copies.as_slice(),
        ) else {
            return false;
        };
        let published = self
            .kv_pool
            .sequence_last_block_hash(seq.req.id)
            .map_or(0, |(n, _)| n);
        // Include one suffix token so the raw lookup sees every block through
        // `end`, including pages after the first image, without the replay cap.
        let Some(tokens) = seq.req.prompt_tokens.get(..=end) else {
            return false;
        };
        let resident =
            self.raw_prompt_prefix_blocks(tokens, &seq.req.vision_images, seq.req.lora_hash());
        self.hybrid_cache.is_some()
            && self.kv_pool.prefix_cache_enabled()
            && *id == seq.req.id
            && *at == end
            && *src == seq.gdn_slot
            && dst == slot
            && resident == published
    }

    pub(crate) fn pp_can_look_ahead(&self, current: &ScheduledStep) -> bool {
        self.pp_successor_tokens(current).is_some()
    }

    /// Called before any early retirement. A mixed pair is different from a
    /// four-frame turn between cold prompts: only one decoder, no live FIFO,
    /// and only for medium prompts where blocking the second stage on every
    /// physical frame materially increases TTFT. Never re-cut the prompt.
    pub(crate) fn pp_prompt_frame_limit(&self) -> usize {
        if self.running.len() == 1 {
            return usize::MAX;
        }
        if !cfg!(feature = "pp-cold-pipe")
            || !self.isolated_pp_prefill()
            || self
                .running
                .iter()
                .any(|s| s.req.cancel.is_cancelled() || s.req.tx.is_closed())
        {
            return 1;
        }
        let mut prompts = self.running.iter().filter(|s| s.is_prefilling());
        let Some(first) = prompts.next() else {
            return 1;
        };
        let count = 1 + prompts.count();
        if count == self.running.len() {
            return 4;
        }
        if cfg!(feature = "pp-mixed-pair")
            && self.running.len() == 2
            && self.prefill_chunk == 1024
            && (4096..=20480).contains(&first.req.prompt_tokens.len())
            && first.req.vision_images.is_empty()
            && self.decoders_fit()
        {
            return 2;
        }
        1
    }

    fn pp_successor_tokens(&self, current: &ScheduledStep) -> Option<(usize, usize)> {
        let [meta] = current.seqs.as_slice() else {
            return None;
        };
        let owner = self.running.iter().position(|s| s.req.id == meta.seq_id)?;
        let seq = &self.running[owner];
        #[cfg(feature = "pp-restore-pipe")]
        if Self::pp_restore_head(seq, current) {
            return self.pp_restore_successor(current).map(|n| (owner, n));
        }
        if !seq.is_prefilling()
            || self.pp_prompt_frame_limit() == 1
            || self.running.iter().any(|s| {
                s.req.id != meta.seq_id
                    && s.is_prefilling()
                    && s.req.prompt_tokens.len().saturating_sub(s.prompt_processed)
                        <= self.prefill_chunk
            })
        {
            return None;
        }
        let eligible = self.pp_mla_windows
            && self.mtp_steps == 0 // PP speculation belongs to the coordinator, not scheduler MTP
            && (self.hybrid_cache.is_some() || !self.allow_prefix_reuse)
            && (128..2048).contains(&self.prefill_chunk)
            && self.waiting.is_empty()
            && !self.has_active_lane_jobs()
            && seq.req.id == meta.seq_id
            && !seq.req.cancel.is_cancelled()
            && !seq.req.tx.is_closed()
            && current.input.vision_inputs.is_empty()
            && seq.req.mrope_positions.is_none()
            && seq.req.lora_adapter.is_none()
            && !current.input.is_pure_decode
            && current.input.num_seqs == 1
            && current.input.logit_token_indices.is_empty()
            && !meta.produces_output
            && meta.jump_forward_tokens.is_empty()
            && current.pinned_restore_hashes.is_empty()
            && current.restore_gdn_copies.is_empty()
            && !self.kv_pool.has_hicache()
            && current.hicache_prefetch_ops.is_empty()
            && current.hicache_evict_ops.is_empty()
            && seq.kv_len == seq.prompt_processed + meta.chunk_tokens
            && current.input.seq_lens == [seq.kv_len as i32]
            && current.input.state_slots == [seq.gdn_slot];
        if !eligible {
            return None;
        }

        // Test the real scheduler cut (including C2 alignment and replay), not
        // the nominal budget. Never invent an extra cut to fit the draft window.
        let left = seq.req.prompt_tokens.len().checked_sub(seq.kv_len)?;
        let (chunk, _) = self.choose_prefill_chunk(owner, seq.kv_len, left, self.prefill_chunk);
        if chunk == 0 || left - chunk < DSPARK_CONTEXT_WINDOW {
            return None;
        }
        // Drain *before* reserving a vision chunk: build_prefill_from advances
        // the KV cursor and can allocate a checkpoint. Keep the original cuts.
        if seq
            .req
            .vision_images
            .iter()
            .any(|img| vision_prefix::overlaps_chunk(img, seq.kv_len, seq.kv_len + chunk))
        {
            return None;
        }
        // Two consecutive saves need distinct reservations. With no spare slot,
        // drain first so the ordinary tier-aware eviction sees the older save.
        if !current.pending_gdn_saves.is_empty()
            && seq
                .checkpoint_targets
                .binary_search(&(seq.kv_len + chunk))
                .is_ok()
            && self
                .hybrid_cache
                .as_ref()
                .is_none_or(|hc| hc.free_gdn_slots() == 0)
        {
            return None;
        }
        self.pp_can_retire_early(seq, current, seq.kv_len)
            .then_some((owner, chunk))
    }

    /// The caller must retire `current` before asking for another lookahead.
    /// Neither `schedule_next` nor admission/eviction of active sequences is safe here.
    pub(crate) fn reserve_pp_successor(
        &mut self,
        current: &ScheduledStep,
    ) -> Option<ScheduledStep> {
        let (owner, budget) = self.pp_successor_tokens(current)?;
        let start = self.running.get(owner)?.kv_len;
        self.build_prefill_from(budget, Some((owner, start)))
    }

    /// The second prompt frame is already reserved, not yet submitted. Borrow
    /// exactly one independent decoder without scheduling, eviction or admission.
    /// Hybrid decodes never publish Radix keys; even a full-width acceptance
    /// must fit without evicting a key or preempting the live prompt.
    pub(crate) fn reserve_pp_bridge(
        &mut self,
        next: &ScheduledStep,
        ready: impl FnOnce(u64, i32, i32, i32, &[i32]) -> bool,
    ) -> Option<ScheduledStep> {
        use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
        let [prompt] = next.seqs.as_slice() else {
            return None;
        };
        if !cfg!(feature = "pp-mixed-bridge")
            || self.pp_prompt_frame_limit() != 2
            || self.hybrid_cache.is_none()
            || self.kv_pool.has_hicache()
            || !self.waiting.is_empty()
            || self.has_active_lane_jobs()
            || self.mtp_steps != 0
            || prompt.produces_output
            || !next.released_gdn_slots.is_empty()
            || !self.pending_released_gdn_slots.is_empty()
        {
            return None;
        }
        let idx = self.running.iter().position(|s| !s.is_prefilling())?;
        let s = &self.running[idx];
        let req = &s.req;
        let params = &req.sampling;
        let available = self
            .kv_pool
            .free_blocks()
            .saturating_sub(self.kv_pool.radix_evictable_blocks());
        if req.id == prompt.seq_id
            || s.gdn_slot < 0
            || next.input.state_slots.contains(&s.gdn_slot)
            || req.lora_adapter.is_some()
            || !req.vision_images.is_empty()
            || req.mrope_positions.is_some()
            || req.mrope_position_delta != 0
            || req.token_mask.is_some()
            || params.logprobs
            || params.top_logprobs != 0
            || params.temperature != 1.0
            || !(2..=64).contains(&params.top_k)
            || params.has_penalties_or_bias()
            || s.needs_gdn_reset
            || s.kv_len.checked_add(DSPARK_VERIFY_K)? > self.max_context
            || self.extra_kv_blocks_needed(req.id, s.kv_len, DSPARK_VERIFY_K) > available
            || !ready(
                req.id,
                s.gdn_slot,
                i32::try_from(s.kv_len).ok()?,
                *s.generated_tokens.last()?,
                self.kv_pool.block_table(req.id)?,
            )
        {
            return None;
        }
        self.build_decode_step(&[idx])
    }

    /// Called after the first ACK and the one-row verification reply. Never
    /// evict all cancelled requests here: the second prompt is still live on
    /// both stages. Charge the exposed decode tail even when nobody receives it.
    pub(crate) fn finish_pp_bridge(
        &mut self,
        decoder: &ScheduledStep,
        accepted: &[Vec<i32>],
        widths: &[usize],
        tokenizer: &impl crate::tokenizer::TokenizerDecode,
        tail: std::time::Duration,
    ) -> Option<super::StepCommitStats> {
        self.observe_step_timing(true, tail.as_micros() as u64);
        self.policy.prefill_yields += 1;
        if self.all_step_seqs_cancelled(decoder) {
            self.commit_aborted_step(decoder);
            return None;
        }
        Some(self.commit_pp_spec_step_with_widths(decoder, accepted, widths, None, tokenizer))
    }

    /// Retire the older prompt-only frame after its FIFO ACK. No sampling or
    /// release (even on disconnect): the newer frame still owns KV.
    /// The last frame always takes the normal commit path after the drain.
    pub(crate) fn ack_pp_predecessor(
        &mut self,
        current: &ScheduledStep,
        next: &ScheduledStep,
    ) -> Result<usize> {
        let ([prev], [succ]) = (current.seqs.as_slice(), next.seqs.as_slice()) else {
            anyhow::bail!("PP lookahead lost its single sequence");
        };
        let Some((owner, seq)) = self
            .running
            .iter()
            .enumerate()
            .find(|(_, s)| s.req.id == prev.seq_id)
        else {
            anyhow::bail!("PP lookahead lost the reservation owner");
        };
        #[cfg(feature = "pp-restore-pipe")]
        if Self::pp_restore_head(seq, current) {
            return self.ack_pp_restore(current, next);
        }
        let end = seq.prompt_processed + prev.chunk_tokens;
        ensure!(
            prev.seq_id == seq.req.id
                && succ.seq_id == seq.req.id
                && !prev.produces_output
                && !succ.produces_output
                && current.pinned_restore_hashes.is_empty()
                && current.input.state_slots == [seq.gdn_slot]
                && next.input.state_slots == [seq.gdn_slot]
                && current.input.seq_lens == [end as i32]
                && next.input.positions.first().copied() == Some(end as i32)
                && seq.kv_len == end + succ.chunk_tokens
                && next.input.seq_lens == [seq.kv_len as i32]
                && self.pp_can_retire_early(seq, current, end),
            "PP prefill reservation no longer matches acknowledged frame"
        );
        if let [(_, _, _, hash, _)] = current.pending_gdn_saves.as_slice() {
            // Both stages saved this window before replying. Publish only the
            // acknowledged prefix, never the submitted cursor (already at n+1).
            vision_prefix::commit_kv_prefix(
                &mut self.kv_pool,
                &self.prompt_keys,
                prev.seq_id,
                &seq.all_tokens,
                end,
                &seq.req.vision_images,
            );
            ensure!(
                self.kv_pool.sequence_last_block_hash(prev.seq_id)
                    == Some((end / self.kv_pool.block_size(), *hash))
                    && self.kv_pool.block_table(prev.seq_id)
                        == Some(next.input.block_table.as_slice()),
                "PP checkpoint changed the reserved KV mapping or boundary"
            );
            self.commit_pending_gdn_saves(&current.pending_gdn_saves);
        }
        self.running[owner].prompt_processed = end;
        Ok(prev.chunk_tokens)
    }
}

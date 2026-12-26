// SPDX-License-Identifier: Apache-2.0
//! One extra PP2 edge, from the first restored frame to an ordinary prompt
//! continuation. No new cuts, slot allocator, cache publication or draft mode.

use anyhow::{Context, Result};
use onecat_kv::{CheckpointTier, HybridStateKind, unified_radix::hash_text_block};
use onecat_models::deepseek_v41::DSPARK_CONTEXT_WINDOW;

use crate::scheduler::{ActiveSequence, ContinuousScheduler, ScheduledStep};

const BLOCK: usize = 16;
const FIRST: usize = 1024;

struct RestoreEdge {
    hash: u64,
    first_end: usize,
    successor_tokens: usize,
}

impl ContinuousScheduler {
    // Even a partially stripped restore must not fall through to cold retirement.
    // restored_prefix_hash itself persists until finish (parent demotion).
    pub(super) fn pp_restore_head(seq: &ActiveSequence, step: &ScheduledStep) -> bool {
        !step.pinned_restore_hashes.is_empty()
            || !step.restore_gdn_copies.is_empty()
            || (seq.prompt_processed > 0
                && seq
                    .prompt_processed
                    .checked_add(seq.initial_uncached_tokens)
                    == Some(seq.req.prompt_tokens.len()))
    }

    pub(super) fn pp_restore_successor(&self, head: &ScheduledStep) -> Option<usize> {
        if self.all_step_seqs_cancelled(head) {
            return None;
        }
        Some(self.restore_edge(head, None)?.successor_tokens)
    }

    /// Called only after collect_local_step and a matching empty PP1 FIFO ACK.
    /// A disconnect now prevents further reservations, NOT retirement: PP1 may
    /// still be using the successor's active ring, pages and private save slot.
    pub(super) fn ack_pp_restore(
        &mut self,
        head: &ScheduledStep,
        next: &ScheduledStep,
    ) -> Result<usize> {
        let edge = self
            .restore_edge(head, Some(next))
            .context("PP restore ACK no longer matches the pinned reservation")?;
        self.unpin_hybrid_hash(edge.hash);
        self.running[0].prompt_processed = edge.first_end;
        tracing::debug!(
            end = edge.first_end,
            successor_tokens = edge.successor_tokens,
            "PP rolling restore acknowledged"
        );
        Ok(FIRST)
    }

    /// One live row, not necessarily a one-slot configuration. No independent
    /// work or maintenance can change ownership while the pair is outstanding.
    fn restore_owner(&self) -> Option<&ActiveSequence> {
        let [seq] = self.running.as_slice() else {
            return None;
        };
        let req = &seq.req;
        let pool = &self.kv_pool;
        if !self.isolated_pp_prefill()
            || self.policy.pp_stages() != 2
            || self.mtp_steps != 0 // DSpark belongs to the PP coordinator
            || self.prefix_replay_tokens != DSPARK_CONTEXT_WINDOW
            || self.prefill_chunk != FIRST
            || !self.allow_prefix_reuse
            || self.disable_local_prefill_prefix_reuse
            || !pool.prefix_cache_enabled()
            || pool.block_size() != BLOCK
            || pool.dcp_size() != 1
            || pool.has_hicache()
            || !pool.last_evicted_hashes().is_empty()
            || !self.pending_hicache_prefetch.is_empty()
            || !self.pending_released_gdn_slots.is_empty()
            || !self.waiting.is_empty()
            || self.has_active_lane_jobs()
            || !self.pd_pending_holds.is_empty()
            || !self.pd_held_prefills.is_empty()
            || !self.pd_newly_held.is_empty()
            || !self.pd_reserved_decodes.is_empty()
            || req.lora_adapter.is_some()
            || !req.vision_images.is_empty()
            || req.mrope_positions.is_some()
            || req.mrope_position_delta != 0
            || req.prefix_leader_id.is_some()
            || req.sampling.n != 1
            || req.token_mask.is_some()
            || req.sampling.logprobs
            || req.sampling.top_logprobs != 0
            || !seq.generated_tokens.is_empty()
            || seq.needs_gdn_reset
            || seq.needs_engram_seed
            || seq.needs_penalty_seed
            || seq.needs_ngram_prefix_seed
            || seq.pending_gdn_restore.is_some()
            || seq.mtp_ready
        {
            return None;
        }
        Some(seq)
    }

    /// Same read-only proof at probe, reservation and retirement. Only the
    /// submitted cursor and the optional private snapshot differ after reserve.
    fn restore_edge(
        &self,
        head: &ScheduledStep,
        reserved: Option<&ScheduledStep>,
    ) -> Option<RestoreEdge> {
        let (&[hash], &[(source, active)]) = (
            head.pinned_restore_hashes.as_slice(),
            head.restore_gdn_copies.as_slice(),
        ) else {
            return None;
        };
        let seq = self.restore_owner()?;
        let req = &seq.req;
        let pool = &self.kv_pool;
        let cache = self.hybrid_cache.as_ref()?;
        let snapshot = cache.get(hash)?;
        let start = seq.prompt_processed;
        let prompt = &req.prompt_tokens;
        // Snapshot and active slots are in distinct namespaces (both can be 0).
        if start == 0
            || !start.is_multiple_of(BLOCK)
            || prompt.len() > self.max_context.min(i32::MAX as usize)
            || prompt.len().checked_sub(start)? != seq.initial_uncached_tokens
            || seq.restored_prefix_hash != Some(hash)
            || snapshot.ref_count != 1
            || snapshot.token_count != start
            || snapshot.state != HybridStateKind::GdnSlot(source)
            || source as usize >= cache.gdn_slot_capacity()
            || active != seq.gdn_slot
            || active as usize > self.free_gdn_slots.len() // one occupied zero-based slot
            || self.free_gdn_slots.contains(&active)
            || pool.sequence_lora_hash(req.id) != Some(0)
            || pool.sequence_last_block_hash(req.id) != Some((start / BLOCK, hash))
            || !pool.contains_prefix_hash(hash)
            || head.input.reset_state_slots != [active]
            || !head.pending_gdn_saves.is_empty()
            || !head.save_gdn_copies.is_empty()
        {
            return None;
        }

        let first_end = start.checked_add(FIRST)?;
        let left = prompt.len().checked_sub(first_end)?;
        // Do not cross even a skipped/slot-starved save on the restore frame.
        if seq.checkpoint_targets.iter().any(|&t| t <= first_end)
            || seq.checkpoint_targets.last().copied()
                != Some(self.reusable_prompt_blocks(prompt.len()) * BLOCK)
        {
            return None;
        }
        let (chunk, _) = self.choose_prefill_chunk(0, first_end, left, self.prefill_chunk);
        if chunk == 0
            || !chunk.is_multiple_of(BLOCK)
            || left.checked_sub(chunk)? < DSPARK_CONTEXT_WINDOW
        {
            return None;
        }
        let end = first_end + chunk;
        let submitted = if reserved.is_some() { end } else { first_end };
        let table = pool.block_table(req.id)?;
        if seq.kv_len != submitted
            || pool.seq_len(req.id) != submitted
            || table.len() != submitted / BLOCK
            || pool.used_blocks() != table.len()
            || !text_frame(seq, head, start, first_end, table)
        {
            return None;
        }

        // A raw Radix extension would start with exactly this child. Check it
        // from the pinned parent, without rehashing the entire long prompt.
        if pool.contains_prefix_hash(hash_text_block(hash, &prompt[start..start + BLOCK])) {
            return None;
        }
        let saves = seq.checkpoint_targets.binary_search(&end).is_ok();
        let outstanding = usize::from(reserved.is_some() && saves);
        if cache.len() + cache.free_gdn_slots() + outstanding != cache.gdn_slot_capacity() {
            return None;
        }
        if let Some(next) = reserved {
            if !text_frame(seq, next, first_end, end, table)
                || !next.input.reset_state_slots.is_empty()
                || !next.pinned_restore_hashes.is_empty()
                || !next.restore_gdn_copies.is_empty()
            {
                return None;
            }
        } else {
            // free_blocks includes evictable Radix pages. A reservation must
            // not evict even an unrelated page or displace a checkpoint.
            let free = pool
                .free_blocks()
                .checked_sub(pool.radix_evictable_blocks())?;
            if self.extra_kv_blocks_needed(req.id, first_end, chunk) > free
                || (saves && cache.free_gdn_slots() == 0)
            {
                return None;
            }
        }
        if saves {
            let child = hash_text_block(hash, &prompt[start..end]);
            if cache.contains(child) || pool.contains_prefix_hash(child) {
                return None;
            }
            if let Some(next) = reserved {
                let &[(src, dst)] = next.save_gdn_copies.as_slice() else {
                    return None;
                };
                let tier = if seq.periodic_checkpoints.binary_search(&end).is_ok() {
                    CheckpointTier::Periodic
                } else {
                    CheckpointTier::Endpoint
                };
                if src != active
                    || dst == source
                    || next.pending_gdn_saves != [(req.id, end, dst, child, tier)]
                    || !cache.is_gdn_slot_reserved(dst)
                {
                    return None;
                }
            }
        } else if let Some(next) = reserved
            && (!next.save_gdn_copies.is_empty() || !next.pending_gdn_saves.is_empty())
        {
            return None;
        }
        Some(RestoreEdge {
            hash,
            first_end,
            successor_tokens: chunk,
        })
    }
}

/// Both cuts end on complete pages. The first table must still be the exact
/// prefix of the live mapping after the scheduler appends the second frame.
fn text_frame(
    seq: &ActiveSequence,
    step: &ScheduledStep,
    start: usize,
    end: usize,
    table: &[i32],
) -> bool {
    let x = &step.input;
    let ([meta], [seed]) = (step.seqs.as_slice(), x.engram_prefix_seeds.as_slice()) else {
        return false;
    };
    let prompt = &seq.req.prompt_tokens;
    let n = end - start;
    meta.seq_id == seq.req.id
        && meta.chunk_tokens == n
        && !meta.produces_output
        && meta.jump_forward_tokens.is_empty()
        && meta.token_mask.is_none()
        && meta.lora_slot == -1
        && !meta.needs_penalty_seed
        && step.released_gdn_slots.is_empty()
        && step.hicache_prefetch_ops.is_empty()
        && step.hicache_evict_ops.is_empty()
        && step.ngram_prefix_seeds.is_empty()
        && !x.is_pure_decode
        && x.num_seqs == 1
        && x.num_tokens == n as i32
        && x.max_q_len == x.num_tokens
        && x.max_kv_len == end as i32
        && x.query_start_loc == [0, x.num_tokens]
        && x.seq_lens == [x.max_kv_len]
        && x.state_slots == [seq.gdn_slot]
        && x.logit_token_indices.is_empty()
        && x.lora_adapter_ids.is_empty()
        && x.vision_inputs.is_empty()
        && x.mrope_positions.is_none()
        && x.rope_pos_deltas.is_empty()
        && x.mtp_shifted_tokens.is_empty()
        && x.mtp_seq_slots.is_empty()
        && x.mtp_produces_output.is_empty()
        && seed.as_slice() == &prompt[start - 3..start]
        && x.token_ids == prompt[start..end]
        && seq.all_tokens.get(start..end) == Some(x.token_ids.as_slice())
        && x.positions.iter().copied().eq(start as i32..end as i32)
        && x.max_blocks_per_seq == (end / BLOCK) as i32
        && x.block_table == table[..end / BLOCK]
        && x.slot_mapping.len() == n
        && x.slot_mapping.iter().enumerate().all(|(i, &slot)| {
            let pos = start + i;
            slot >= 0
                && slot as usize / BLOCK == table[pos / BLOCK] as usize
                && slot as usize % BLOCK == pos % BLOCK
        })
}

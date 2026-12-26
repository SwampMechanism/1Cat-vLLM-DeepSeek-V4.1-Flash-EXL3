// SPDX-License-Identifier: Apache-2.0
//! Opt-in, colocated PP2. Only one kind of save certifies a short replay:
//! an isolated prompt-only frame that generated a complete context by itself.
//! The canonical page and MLA caches remain authoritative for every admission.

use anyhow::Result;
use onecat_kv::{CheckpointTier, HybridPrefixCache, HybridStateKind, PrefixKey};
use onecat_models::deepseek_v41::{DSPARK_CONTEXT_WINDOW as WINDOW, DeepseekV41Rank};
use onecat_plan::{PdRole, SM70ExecutionPlan};

use super::{AdmittedPrefixPlan, ContinuousScheduler, GenerateRequest, touch_resident_ancestors};
use crate::scheduler::prefix_boundaries::checkpoint_slot_budget;

const BLOCK: usize = 16;
const CHUNK: usize = 1024;
const CELLS: usize = DeepseekV41Rank::DRAFT_TAIL_CELLS;

#[derive(Default)]
pub(in crate::scheduler) struct DraftTailBank {
    enabled: bool,
    generation: u32,
    cells: [Option<Endpoint>; CELLS],
}

struct Endpoint {
    owner: u64,
    active: i32,
    slot: i32,
    ticket: i32,
    end: usize,
    hash: u64,
    session: Option<u64>,
    suffix: Vec<i32>,
    committed: bool,
}

impl Endpoint {
    fn resident(&self, cache: &HybridPrefixCache) -> bool {
        cache.get(self.hash).is_some_and(|e| {
            e.state == HybridStateKind::GdnSlot(self.slot)
                && e.token_count == self.end
                && e.save_pins == 0
        })
    }

    fn pinned(&self, cache: &HybridPrefixCache) -> bool {
        if !self.committed {
            return cache.is_gdn_slot_reserved(self.slot);
        }
        self.resident(cache) && cache.get(self.hash).is_some_and(|e| e.ref_count != 0)
    }

    fn covers(&self, req: &GenerateRequest) -> bool {
        self.committed
            && self.session == req.sampling.session_id
            && req.prompt_tokens.get(self.end..).is_some_and(|rest| {
                (1..WINDOW).contains(&rest.len()) && rest.starts_with(&self.suffix)
            })
    }
}

impl DraftTailBank {
    // Invalidation is by MLA slot, not by cell. A different slot may have
    // replaced this endpoint while the old MLA parent was still resident.
    pub(super) fn invalidate(&mut self, slot: i32) {
        let cell = &mut self.cells[slot as usize % CELLS];
        if cell.as_ref().is_some_and(|e| e.slot == slot) {
            *cell = None;
        }
    }
}

fn plain(req: &GenerateRequest) -> bool {
    req.vision_images.is_empty()
        && req.mrope_positions.is_none()
        && req.mrope_position_delta == 0
        && req.lora_adapter.is_none()
        && req.token_mask.is_none()
        && req.prefix_leader_id.is_none()
        && req.sampling.n == 1
        && !req.sampling.logprobs
        && req.sampling.top_logprobs == 0
        && !req.sampling.has_penalties_or_bias()
        && !req.cancel.is_cancelled()
        && !req.tx.is_closed()
}

impl ContinuousScheduler {
    /// Invoked only after PP handshake, loading and the all-rank minimum slot
    /// count. An unconfigured scheduler (including PD) retains stock replay.
    pub(crate) fn configure_draft_tail(&mut self, plan: &SM70ExecutionPlan) {
        self.draft_tail.enabled = plan.scheduler.pd_role == PdRole::Colocated
            && DeepseekV41Rank::draft_tail_profile(plan)
            && !cfg!(feature = "pp-tail-reuse");
    }

    #[cfg(test)]
    pub(in crate::scheduler) fn enable_test_draft_tail(&mut self) {
        self.draft_tail.enabled = true;
    }

    fn draft_cache(&self) -> Option<&HybridPrefixCache> {
        let cache = self.hybrid_cache.as_ref()?;
        (self.draft_tail.enabled
            && self.isolated_pp_prefill()
            && self.policy.pp_stages() == 2
            && self.prefix_replay_tokens == WINDOW
            && self.prefill_chunk == CHUNK
            && (1..=4).contains(&self.max_concurrency)
            && self.mtp_steps == 0
            && !self.mtp_prefix_next
            && self.allow_prefix_reuse
            && !self.disable_local_prefill_prefix_reuse
            && self.kv_pool.prefix_cache_enabled()
            && self.kv_pool.block_size() == BLOCK
            && self.kv_pool.dcp_size() == 1
            && (1..=256).contains(&cache.gdn_slot_capacity())
            && !self.kv_pool.has_hicache()
            && self.l2_state_cache.is_none()
            && !self.tail_snapshots
            && !self.decode_frontier_checkpoints
            && !self.has_active_lane_jobs()
            && self.pd_pending_holds.is_empty()
            && self.pd_held_prefills.is_empty()
            && self.pd_newly_held.is_empty()
            && self.pd_reserved_decodes.is_empty())
        .then_some(cache)
    }

    /// Keep the normal replay checkpoint for forks and edits, including edits
    /// to the uncached suffix. The extra cut must generate a complete window
    /// *after* that checkpoint. A block-aligned prompt leaves only 112 rows
    /// before the last block and must stay on the ordinary replay path.
    pub(super) fn plan_draft_tail(
        &self,
        req: &GenerateRequest,
        mut plan: AdmittedPrefixPlan,
    ) -> AdmittedPrefixPlan {
        let Some(cache) = self.draft_cache() else {
            return plan;
        };
        let Some((&old, interior)) = plan.checkpoint_targets.split_last() else {
            return plan;
        };
        let budget = checkpoint_slot_budget(
            cache.gdn_slot_capacity(),
            self.checkpoint_concurrency(cache, plan.cached_tokens),
        );
        let len = req.prompt_tokens.len();
        let end = len.saturating_sub(1) / BLOCK * BLOCK;
        let prev = interior.last().copied().unwrap_or(plan.cached_tokens);
        let rows = end.saturating_sub(prev);
        let last = if rows == 0 { 0 } else { 1 + (rows - 1) % CHUNK };
        if plan.checkpoint_targets.len() >= budget.min(cache.free_gdn_slots())
            || !plain(req)
            || self.detok_states.contains_key(&req.id)
            || len > self.max_context
            || len > i32::MAX as usize
            || old != self.reusable_prompt_blocks(len) * BLOCK
            || old <= prev
            || end.checked_sub(old) != Some(WINDOW)
            || last <= WINDOW
            || plan.split_checkpoints.is_fork(old)
            || plan.periodic_checkpoints.contains(&old)
            || self.raw_prompt_prefix_blocks(&req.prompt_tokens, &[], 0)
                > plan.cached_tokens / BLOCK
        {
            return plan;
        }
        plan.checkpoint_targets.push(end);
        plan
    }

    pub(super) fn draft_save_fits(&self, idx: usize, end: usize) -> bool {
        let seq = &self.running[idx];
        if !self.draft_tail.enabled
            || seq.req.prompt_tokens.len().saturating_sub(end) >= self.prefix_replay_tokens
        {
            return true;
        }
        let Some(cache) = self.draft_cache() else {
            return false;
        };
        cache.free_gdn_slots() > 0
            && end.checked_sub(seq.prompt_processed) == Some(WINDOW)
            && self
                .kv_pool
                .sequence_last_block_hash(seq.req.id)
                .is_some_and(|(blocks, hash)| {
                    blocks == seq.prompt_processed / BLOCK && cache.contains(hash)
                })
    }

    /// Allocator metadata and pins always use the plain slot. Only the PP copy
    /// gets a generation ticket. A failed reservation still saves an ordinary
    /// MLA checkpoint; no such checkpoint can discharge the 128-row debt.
    pub(super) fn reserve_draft_tail(
        &mut self,
        idx: usize,
        end: usize,
        slot: i32,
        hash: u64,
        tier: CheckpointTier,
    ) -> i32 {
        self.draft_tail.invalidate(slot);
        let Some(cache) = self.draft_cache() else {
            return slot;
        };
        let seq = &self.running[idx];
        let req = &seq.req;
        let cell = slot as usize % CELLS;
        let Some(suffix) = req.prompt_tokens.get(end..) else {
            return slot;
        };
        if tier != CheckpointTier::Endpoint
            || !cache.is_gdn_slot_reserved(slot)
            || !(1..=BLOCK).contains(&suffix.len())
            || !end.is_multiple_of(BLOCK)
            || seq.kv_len != end
            || !(WINDOW..=CHUNK).contains(&end.saturating_sub(seq.prompt_processed))
            || !seq.prompt_processed.is_multiple_of(BLOCK)
            || seq.checkpoint_targets.last() != Some(&end)
            || seq.split_checkpoints.is_fork(end)
            || !seq.generated_tokens.is_empty()
            || !plain(req)
            || self.draft_tail.cells[cell]
                .as_ref()
                .is_some_and(|e| e.pinned(cache))
            || self.raw_prompt_prefix_blocks(&req.prompt_tokens, &[], 0)
                != self
                    .kv_pool
                    .sequence_last_block_hash(req.id)
                    .map_or(0, |(n, _)| n)
        {
            return slot;
        }
        let generation = self.draft_tail.generation.saturating_add(1);
        let Some(ticket) = DeepseekV41Rank::draft_tail_ticket(slot, generation) else {
            return slot;
        };
        self.draft_tail.generation = generation;
        self.draft_tail.cells[cell] = Some(Endpoint {
            owner: req.id,
            active: seq.gdn_slot,
            slot,
            ticket,
            end,
            hash,
            session: req.sampling.session_id,
            suffix: suffix.to_vec(),
            committed: false,
        });
        ticket
    }

    /// The short suffix excludes rolling reservations (which require >=128
    /// rows left). Only the normal commit after the worker ACK can reach this
    /// point with a matching endpoint. Aborted reservations are never hits.
    pub(super) fn commit_draft_tail(
        &mut self,
        owner: u64,
        end: usize,
        slot: i32,
        hash: u64,
        tier: CheckpointTier,
    ) {
        let cell = &mut self.draft_tail.cells[slot as usize % CELLS];
        let Some(e) = cell else { return };
        if e.slot != slot || e.committed {
            return;
        }
        if (e.owner, e.end, e.hash) != (owner, end, hash)
            || tier != CheckpointTier::Endpoint
            || !self.hybrid_cache.as_ref().is_some_and(|hc| e.resident(hc))
            || self.kv_pool.sequence_last_block_hash(owner) != Some((end / BLOCK, hash))
            || !self.running.iter().any(|s| {
                s.req.id == owner
                    && s.gdn_slot == e.active
                    && s.prompt_processed == end
                    && s.kv_len == end
                    && plain(&s.req)
                    && s.req.prompt_tokens.get(end..) == Some(e.suffix.as_slice())
            })
        {
            *cell = None;
            return;
        }
        e.committed = true;
    }

    /// This is the ONLY lookup beyond the normal cap. Check even the old
    /// uncached suffix, and require a contiguous L1 path through the exact
    /// canonical key. Do not substitute another endpoint on a partial match.
    pub(super) fn draft_tail_hit(&self, req: &GenerateRequest) -> Option<(PrefixKey, i32)> {
        let hc = self.draft_cache()?;
        if !plain(req)
            || self.detok_states.contains_key(&req.id)
            || req.prompt_tokens.len() > self.max_context
            || !self
                .draft_tail
                .cells
                .iter()
                .flatten()
                .any(|e| e.covers(req))
        {
            return None;
        }
        self.prompt_keys
            .with(&req.prompt_tokens, &[], 0, BLOCK, false, |keys| {
                let resident = self.kv_pool.match_prefix_len(keys);
                let e = self
                    .draft_tail
                    .cells
                    .iter()
                    .flatten()
                    .filter(|e| {
                        let blocks = e.end / BLOCK;
                        e.covers(req)
                            && (1..=resident).contains(&blocks)
                            && keys.get(blocks - 1) == Some(&e.hash)
                            && e.resident(hc)
                    })
                    .max_by_key(|e| e.end)?;
                Some((
                    PrefixKey {
                        block_hashes: keys[..e.end / BLOCK].to_vec(),
                    },
                    e.ticket,
                ))
            })
    }

    pub(super) fn register_draft_tail(
        &mut self,
        req: &GenerateRequest,
    ) -> Result<Option<AdmittedPrefixPlan>> {
        let Some((key, ticket)) = self.draft_tail_hit(req) else {
            return Ok(None);
        };
        let blocks = key.len();
        let n = req.prompt_tokens.len();
        let m = self
            .kv_pool
            .register_sequence_with_key(req.id, &key, n, blocks)?;
        if m.cached_blocks == blocks
            && m.cached_tokens == blocks * BLOCK
            && let Some((matched, slot, hash)) = self.lookup_restore(key.as_slice())
            && matched == blocks
            && self.kv_pool.sequence_last_block_hash(req.id) == Some((blocks, hash))
            && let Some(hc) = self.hybrid_cache.as_mut()
            && self.draft_tail.cells[slot as usize % CELLS]
                .as_ref()
                .is_some_and(|e| {
                    e.slot == slot
                        && e.ticket == ticket
                        && e.hash == hash
                        && e.covers(req)
                        && e.resident(hc)
                })
            && hc.pin(hash)
        {
            touch_resident_ancestors(hc, key.as_slice(), blocks, BLOCK);
            self.prefix_cache_lookups += 1;
            self.prefix_cache_total_prompt_tokens += n as u64;
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += m.cached_tokens as u64;
            tracing::debug!(
                slot,
                cached = m.cached_tokens,
                replay = n - m.cached_tokens,
                "PP draft endpoint hit"
            );
            return Ok(Some(AdmittedPrefixPlan {
                cached_tokens: m.cached_tokens,
                needs_gdn_reset: false,
                pending_gdn_restore: Some((ticket, hash)),
                checkpoint_targets: Vec::new(),
                periodic_checkpoints: Vec::new(),
                split_checkpoints: Default::default(),
            }));
        }
        self.kv_pool.free_sequence(req.id);
        Ok(None)
    }
}

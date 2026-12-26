// SPDX-License-Identifier: Apache-2.0
//! One-shot continuation for a dedicated, single-principal PP2 worker. A session
//! hint only DENIES reuse; it is not authentication. `pp-tail-shadow` retains
//! IDs only. `pp-tail-reuse` additionally leases the exact live page table and
//! active ring until the next admission. No decode pages are published to Radix.

use super::{ContinuousScheduler, prefix::AdmittedPrefixPlan};
use crate::request::{CancellationToken, GenerateRequest};
use std::time::{Duration, Instant};

const TTL: Duration = Duration::from_secs(12);
const WINDOW: usize = 128;
const BLOCK: usize = 16;

#[derive(Default)]
pub(super) struct Continuation {
    enabled: bool,
    next: Option<(u64, i32, usize)>,
    receipt: Option<(u64, i32, usize)>,
    previous: Option<Lease>,
}

struct Lease {
    from: u64,
    slot: i32,
    session: Option<u64>,
    cancel: CancellationToken,
    created: Instant,
    prompt: usize,
    ids: Vec<i32>,
}

fn text_only(req: &GenerateRequest) -> bool {
    req.vision_images.is_empty()
        && req.mrope_positions.is_none()
        && req.mrope_position_delta == 0
        && req.lora_adapter.is_none()
        && req.token_mask.is_none()
        && req.prefix_leader_id.is_none()
        && req.sampling.n == 1
        && req.sampling.stop_strings.is_empty()
        && !req.sampling.logprobs
        && req.sampling.top_logprobs == 0
        && !req.sampling.has_penalties_or_bias()
        && !req.cancel.is_cancelled()
}

impl Lease {
    // The 1152-row active ring still contains all nine possible windows:
    // 128 history + 128 rollback + 31 guard/alignment + 6 speculative writes.
    fn matching_end(&self, next: &GenerateRequest) -> Option<usize> {
        if self.created.elapsed() >= TTL
            || self.cancel.is_cancelled()
            || !text_only(next)
            || self.from == next.id
            || next.sampling.session_id != self.session
            || next.tx.is_closed()
        {
            return None;
        }
        let max = self
            .ids
            .len()
            .min(next.prompt_tokens.len().checked_sub(WINDOW)?)
            / BLOCK
            * BLOCK;
        let min = self
            .ids
            .len()
            .checked_sub(WINDOW)?
            .max(self.prompt + 1)
            .next_multiple_of(BLOCK);
        if min > max || self.ids[..min] != next.prompt_tokens[..min] {
            return None;
        }
        let mut end = min;
        while end < max && self.ids[end..end + BLOCK] == next.prompt_tokens[end..end + BLOCK] {
            end += BLOCK;
        }
        Some(end)
    }
}

impl ContinuousScheduler {
    pub(crate) fn enable_private_observation(&mut self) {
        self.tail.enabled = true;
    }

    pub(super) fn begin_private_candidate(
        &mut self,
        req: &GenerateRequest,
        slot: i32,
        preempted: bool,
    ) {
        self.tail.receipt = None;
        self.tail.next = (!preempted
            && self.running.is_empty()
            && self.waiting.is_empty()
            && self.tail_geometry()
            && text_only(req))
        .then_some((req.id, slot, req.prompt_tokens.len()));
    }

    /// Track an uninterrupted chain starting at the first post-prefill anchor.
    /// A lost, plain, preempted, mixed, prefetched or stale round disqualifies
    /// the whole sequence, not merely its final token. No rescanning past IDs.
    pub(crate) fn record_private_verify(
        &mut self,
        step: &super::ScheduledStep,
        accepted: &[Vec<i32>],
        receipt: Option<(u64, i32, usize)>,
    ) {
        self.tail.receipt = None;
        let Some((id, slot, pos)) = self.tail.next.take() else {
            return;
        };
        let (Some((owner, gdn, end)), [seq], [meta], [ids]) = (
            receipt,
            self.running.as_slice(),
            step.seqs.as_slice(),
            accepted,
        ) else {
            return;
        };
        if (id, slot) != (owner, gdn)
            || seq.req.id != id
            || meta.seq_id != id
            || seq.gdn_slot != slot
            || !self.waiting.is_empty()
            || !text_only(&seq.req)
            || !(1..=6).contains(&ids.len())
            || !step.input.is_pure_decode
            || step.input.positions != [pos as i32]
            || step.input.seq_lens != [(pos + 1) as i32]
            || step.input.state_slots != [slot]
            || seq.generated_tokens.is_empty()
            || seq.kv_len != pos + 1
            || seq.all_tokens.len() != pos + 1
            || step.input.token_ids.len() != 1
            || step.input.token_ids.first() != seq.generated_tokens.last()
            || pos.checked_sub(BLOCK).map(|p| p / BLOCK * BLOCK) != Some(end)
        {
            return;
        }
        self.tail.next = Some((id, slot, pos + ids.len()));
        self.tail.receipt = receipt;
    }

    fn tail_geometry(&self) -> bool {
        self.tail.enabled
            && self.pp_mla_windows
            && self.allow_prefix_reuse
            && self.policy.pp_stages() == 2
            && self.kv_pool.dcp_size() == 1
            && self.kv_pool.prefix_cache_enabled()
            && !self.disable_local_prefill_prefix_reuse
            && self.hybrid_cache.is_some()
            && self.prefill_chunk == 1024
            && self.prefix_replay_tokens == WINDOW
            && self.mtp_steps == 0
            && self.kv_pool.block_size() == BLOCK
            && !self.kv_pool.has_hicache()
            && self.pending_hicache_prefetch.is_empty()
            && !self.has_active_lane_jobs()
            && self.pd_pending_holds.is_empty()
            && self.pd_held_prefills.is_empty()
            && self.pd_reserved_decodes.is_empty()
            && self.pd_newly_held.is_empty()
    }

    pub(super) fn observe_finished_tail(&mut self, idx: usize, emitted: usize) {
        self.tail.next = None;
        let Some((from, slot, end)) = self.tail.receipt.take() else {
            return;
        };
        if self.tail.previous.is_some()
            || !self.tail_geometry()
            || self.running.len() != 1
            || !self.waiting.is_empty()
            || slot < 0
            || self.free_gdn_slots.contains(&slot)
            || !end.is_multiple_of(BLOCK)
            || end < 2 * WINDOW
        {
            return;
        }
        let Some(s) = self.running.get(idx) else {
            return;
        };
        let prompt = s.req.prompt_tokens.len();
        if s.req.id != from
            || s.gdn_slot != slot
            || !text_only(&s.req)
            || s.is_prefilling()
            || s.pending_gdn_restore.is_some()
            || s.needs_gdn_reset
            || s.kv_len != self.kv_pool.seq_len(from)
            || s.kv_len.checked_add(emitted) != Some(s.all_tokens.len())
            || !(1..=6).contains(&emitted)
            || !(17..=32).contains(&s.kv_len.saturating_sub(end))
            || end <= prompt
            || s.all_tokens.len() != prompt + s.generated_tokens.len()
            || s.all_tokens.len() > 262_144
            || s.all_tokens[..prompt] != s.req.prompt_tokens
        {
            return;
        }
        self.tail.previous = Some(Lease {
            from,
            slot,
            session: s.req.sampling.session_id,
            cancel: s.req.cancel.clone(),
            created: Instant::now(),
            prompt,
            ids: s.all_tokens[..end].to_vec(),
        });
        tracing::info!(
            prompt,
            frontier = end,
            lease = cfg!(feature = "pp-tail-reuse"),
            "PP private tail offered"
        );
    }

    #[cfg(feature = "pp-tail-reuse")]
    pub(super) fn owns_private_tail(&self, id: u64, slot: i32) -> bool {
        self.tail
            .previous
            .as_ref()
            .is_some_and(|l| l.from == id && l.slot == slot)
    }

    pub(crate) fn discard_private_tail(&mut self) {
        self.tail.next = None;
        self.tail.receipt = None;
        if let Some(lease) = self.tail.previous.take() {
            if cfg!(feature = "pp-tail-reuse") {
                self.kv_pool.free_sequence(lease.from);
                self.release_gdn_slot(lease.slot);
            }
            tracing::info!("PP private tail dropped");
        }
    }

    // Called before scoring requests. Never let an idle lease block another
    // admission, especially in a one-slot or saturated configuration.
    pub(super) fn expire_private_tail(&mut self) {
        let Some(l) = self.tail.previous.as_ref() else {
            return;
        };
        if l.created.elapsed() >= TTL
            || l.cancel.is_cancelled()
            || !self.running.is_empty()
            || !self.tail_geometry()
            || self.waiting.len() > 1
            || self.waiting.front().is_some_and(|w| {
                self.free_gdn_slots.is_empty()
                    || !w.preempted_generated_tokens.is_empty()
                    || !self.can_admit_request(&w.req)
            })
        {
            self.discard_private_tail();
        }
    }

    pub(super) fn take_private_tail(
        &mut self,
        req: &GenerateRequest,
        preempted: bool,
    ) -> Option<AdmittedPrefixPlan> {
        let l = self.tail.previous.as_ref()?;
        let end = if preempted
            || !self.running.is_empty()
            || !self.waiting.is_empty()
            || !self.tail_geometry()
        {
            None
        } else {
            l.matching_end(req)
        };
        let eligible = end.unwrap_or(0);
        let previous_prompt = l.prompt;
        let public = if eligible > 0 {
            self.peek_matched_prefix_blocks(&self.peek_resident_hashes(&req.prompt_tokens, &[], 0))
                * BLOCK
        } else {
            0
        };
        tracing::info!(
            eligible,
            previous_prompt,
            public,
            "PP private tail comparison"
        );
        #[cfg(feature = "pp-tail-reuse")]
        if let Some(keep) = end
            && keep > public
            && self.adopt_private_tail(req, keep)
        {
            // The existing ring is already at the right physical slot. Reset C2,
            // Engram and draft state, seed from the new prompt and keep full replay.
            // Standard save planning and the pool both veto global publication.
            let (targets, periodic, splits) =
                self.plan_hybrid_checkpoints_for_prompt(&req.prompt_tokens, BLOCK, keep, &[]);
            self.prefix_cache_lookups += 1;
            self.prefix_cache_hits += 1;
            self.prefix_cache_total_prompt_tokens += req.prompt_tokens.len() as u64;
            self.prefix_cache_hit_tokens += keep as u64;
            tracing::info!(keep, public, "PP private tail moved");
            return Some(AdmittedPrefixPlan {
                cached_tokens: keep,
                needs_gdn_reset: true,
                pending_gdn_restore: None,
                checkpoint_targets: targets,
                periodic_checkpoints: periodic,
                split_checkpoints: splits,
            });
        }
        self.discard_private_tail();
        None
    }

    #[cfg(feature = "pp-tail-reuse")]
    fn adopt_private_tail(&mut self, req: &GenerateRequest, keep: usize) -> bool {
        let Some(l) = self.tail.previous.as_ref() else {
            return false;
        };
        if self.free_gdn_slots.contains(&l.slot)
            || self.pending_released_gdn_slots.contains(&l.slot)
            || req.prompt_tokens.len().saturating_sub(keep).div_ceil(BLOCK)
                > self.kv_pool.free_blocks()
            || !self.kv_pool.move_private_tail(l.from, req.id, keep)
        {
            return false;
        }
        // Consumed immediately by admit_waiting, before any other allocation.
        self.free_gdn_slots.push_front(l.slot);
        self.tail.previous = None;
        true
    }
}

#[cfg(test)]
#[path = "pp_tail_tests.rs"]
mod tests;

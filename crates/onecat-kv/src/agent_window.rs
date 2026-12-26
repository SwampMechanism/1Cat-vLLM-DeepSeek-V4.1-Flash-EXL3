// SPDX-License-Identifier: Apache-2.0
//! Two-tier PP MLA window replacement on the shared hybrid slot and pin lifecycle.

use super::{CheckpointTier, HybridPrefixCache, HybridStateKind, PagedKvPool};

impl HybridPrefixCache {
    /// Dedicated zero-based PP window bank. Select slot ranking and deferred
    /// page reclamation together, including for lane and restore reservations.
    pub fn new_agent_windows(pool: &mut PagedKvPool, slots: usize) -> Self {
        let mut cache = Self::new_gdn(0, slots);
        cache.agent_windows = true;
        cache.default_periodic_reserve = if slots >= 16 { slots / 8 } else { 0 };
        cache.periodic_reserve = cache.default_periodic_reserve;
        pool.prefer_unanchored_tails();
        cache
    }

    /// Superseded turns remain ordinary endpoints for the two-tier PP grid budget.
    pub fn planning_endpoint_count(&self) -> usize {
        if self.agent_windows {
            self.len() - self.periodic_count()
        } else {
            self.endpoint_count()
        }
    }

    /// Each grid probe advances the PP clock, even a miss. A bulk refresh
    /// would tie the ancestors and change the age of all peers.
    pub(super) fn touch_agent_ancestors(&mut self, ancestors: &[u64], block_size: usize) {
        let interval = self.policy.retention_interval_tokens;
        if interval != 0 {
            let step = (interval / block_size).max(1);
            for blk in (step..=ancestors.len()).step_by(step) {
                self.touch(ancestors[blk - 1]);
            }
        }
    }

    /// Called only after the shared free list is exhausted. Fork/session metadata
    /// must not affect the order, and a periodic save at the floor cannot displace
    /// an endpoint. The caller drains the detached anchor before page allocation.
    pub(super) fn reclaim_agent_slot(&mut self, tier: CheckpointTier) -> Option<i32> {
        let periodic = self.periodic_count();
        let reserve = self.periodic_reserve;
        let want_periodic = match tier {
            CheckpointTier::Periodic => periodic >= reserve,
            CheckpointTier::Endpoint => periodic > reserve,
            CheckpointTier::Superseded => return None,
        };
        let victim = self
            .entries
            .iter()
            .filter(|(_, e)| {
                e.ref_count == 0
                    && matches!(e.state, HybridStateKind::GdnSlot(_))
                    && (tier == CheckpointTier::Endpoint
                        || periodic < reserve
                        || e.tier == CheckpointTier::Periodic)
            })
            .min_by_key(|&(&hash, e)| {
                // Half a pool of recency per doubling of the full prefix above 1K,
                // capped at 256K. An abandoned long window eventually ages out.
                let doublings = (e.token_count / 1024).clamp(1, 256).ilog2() as u64;
                let bonus = doublings * (self.gdn_slot_capacity as u64 / 2);
                (
                    (e.tier == CheckpointTier::Periodic) != want_periodic,
                    e.lru_tick.saturating_add(bonus),
                    e.lru_tick,
                    hash,
                )
            })
            .map(|(&hash, _)| hash)?;
        self.detach_victim(victim)?;
        self.free_gdn_slots.pop_front()
    }
}

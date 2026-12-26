// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Longest-prefix lookups against resident KV blocks and hybrid state checkpoints.

use std::sync::atomic::Ordering;

use super::{
    CheckpointTier, HybridPrefixCache, HybridPrefixEntry, PagedKvPool, prefill_cost_units,
};

impl HybridPrefixCache {
    /// Finds the longest prefix in `block_hashes` (contiguous resident KV hashes, e.g. from
    /// [`PagedKvPool::peek_prefix_hashes`]) that has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix(
        &self,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        for matched_blocks in (1..=block_hashes.len()).rev() {
            if let Some(entry) = self.entries.get(&block_hashes[matched_blocks - 1]) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                self.matched_tokens
                    .fetch_add(entry.token_count as u64, Ordering::Relaxed);
                return Some((matched_blocks, entry));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Finds the longest contiguous prefix whose KV blocks are ALL resident in `kv_pool`
    /// AND whose terminal block has a matching hybrid state checkpoint.
    pub fn lookup_longest_prefix_with_pool(
        &self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        self.lookup_longest_prefix(&block_hashes[..resident_len])
    }

    /// Mutable variant of [`Self::lookup_longest_prefix_with_pool`] that also refreshes
    /// `lru_tick`, `hit_count`, and FlashStates `cost_priority`. Uses O(`entries.len()`) direct
    /// probing when `resident_len` exceeds `2 * entries.len()` (sub-2 us even at 1M context).
    pub fn lookup_longest_prefix_mut(
        &mut self,
        kv_pool: &PagedKvPool,
        block_hashes: &[u64],
    ) -> Option<(usize, &HybridPrefixEntry)> {
        let resident_len = block_hashes
            .iter()
            .take_while(|&&h| kv_pool.contains_prefix_hash(h))
            .count();
        let bs = kv_pool.block_size();
        let found = if bs > 0 && resident_len > self.entries.len().saturating_mul(2) {
            let mut best: Option<(usize, u64)> = None;
            let mut all_aligned = true;
            for (&h, e) in &self.entries {
                if e.token_count == 0 || !e.token_count.is_multiple_of(bs) {
                    all_aligned = false;
                    break;
                }
                let m = e.token_count / bs;
                if m >= 1
                    && m <= resident_len
                    && block_hashes[m - 1] == h
                    && best.is_none_or(|(bm, _)| m > bm)
                {
                    best = Some((m, h));
                }
            }
            if all_aligned {
                best
            } else {
                (1..=resident_len).rev().find_map(|m| {
                    self.entries
                        .contains_key(&block_hashes[m - 1])
                        .then_some((m, block_hashes[m - 1]))
                })
            }
        } else {
            (1..=resident_len).rev().find_map(|m| {
                self.entries
                    .contains_key(&block_hashes[m - 1])
                    .then_some((m, block_hashes[m - 1]))
            })
        };
        let Some((matched_blocks, h)) = found else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let t = self.next_tick();
        let clock = self.aging_clock;
        let tok_count = {
            let e = self.entries.get_mut(&h)?;
            e.lru_tick = t;
            e.hit_count = e.hit_count.saturating_add(1);
            // Only concurrent readers (not background saves) imply a shared branch.
            if !self.agent_windows && e.readers() > 0 {
                e.is_fork = true;
                e.tier = CheckpointTier::Endpoint;
            } else if e.tier == CheckpointTier::Superseded {
                // Retried historical turn: restore active Endpoint status so retries stay warm.
                e.tier = CheckpointTier::Endpoint;
            }
            e.cost_priority = clock + prefill_cost_units(e.rebuild_tokens, e.is_fork, e.hit_count);
            e.token_count as u64
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        self.matched_tokens.fetch_add(tok_count, Ordering::Relaxed);
        Some((matched_blocks, self.entries.get(&h)?))
    }
}

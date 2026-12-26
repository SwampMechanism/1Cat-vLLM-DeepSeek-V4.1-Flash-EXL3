// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Prefix cache configuration and hit, tier, and eviction metrics.

use onecat_kv::{
    HybridCacheTierMetrics, HybridCheckpointLevel, HybridPrefixCache, RadixEvictionPolicy,
    SparseCheckpointPolicy,
};

use super::{ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS};

impl ContinuousScheduler {
    /// Enables the bounded L2 CPU host HiCache backing evicted L1 KV blocks & state snapshots.
    pub fn with_hicache(mut self, max_bytes: usize, bytes_per_block: usize) -> Self {
        self.enable_hicache(max_bytes, bytes_per_block);
        self
    }

    /// Enables (or disables when `max_bytes == 0`) the L2 CPU host HiCache on this scheduler.
    pub fn enable_hicache(&mut self, max_bytes: usize, bytes_per_block: usize) {
        if self.allow_prefix_reuse && max_bytes > 0 && bytes_per_block > 0 {
            self.kv_pool.enable_hicache(max_bytes, bytes_per_block);
        }
    }

    /// PP ranks use a separate, zero-based snapshot bank, not the active MLA rings.
    /// PD Decode imports terminal state instead and keeps its KV-only delta cache.
    pub(crate) fn with_pp_mla_windows(mut self, slots: usize) -> Self {
        self.pp_mla_windows = true;
        self.prefill_chunk = self.prefill_chunk.max(2);
        if self.disable_local_prefill_prefix_reuse {
            return self;
        }
        self.allow_prefix_reuse &= slots > 0;
        // Only the EXL3 PP MLA path enters this builder. Keep normal hybrid
        // pools (and feature-off PP windows) on the configured FlashStates path.
        if cfg!(feature = "pp-agent-cache") && self.allow_prefix_reuse {
            self.hybrid_cache = Some(HybridPrefixCache::new_agent_windows(
                &mut self.kv_pool,
                slots,
            ));
        } else {
            self = self.with_hybrid_prefix_cache(0, slots);
        }
        self.with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
    }

    /// Caps concurrent host GDN/SWA snapshots tracked in L2 HiCache to match `RankHiCacheHost`.
    pub fn set_hicache_max_gdn_snapshots(&mut self, max_gdn_snapshots: usize) {
        self.kv_pool
            .set_hicache_max_gdn_snapshots(max_gdn_snapshots);
    }

    /// Attaches a GPU state prefix-snapshot checkpoint cache covering dedicated slots
    /// `[slot_start .. slot_start + num_prefix_slots)` disjoint from active slots, and enables
    /// FlashStates Unit Eviction + Orphan-First KV eviction on `PagedKvPool`.
    pub fn with_hybrid_prefix_cache(self, slot_start: i32, num_prefix_slots: usize) -> Self {
        self.with_hybrid_prefix_cache_kind(slot_start, num_prefix_slots, false)
    }

    /// Variant of [`Self::with_hybrid_prefix_cache`] allowing pure sliding-window families
    /// (e.g. Muse-Glimmer SWA-2048) to use Tombstone semantics without unit-evicting Global KV.
    pub fn with_hybrid_prefix_cache_kind(
        mut self,
        slot_start: i32,
        num_prefix_slots: usize,
        pure_sliding_window: bool,
    ) -> Self {
        if self.allow_prefix_reuse && num_prefix_slots > 0 {
            if !pure_sliding_window {
                self.kv_pool.enable_state_unit_eviction();
            }
            self.hybrid_cache = Some(
                HybridPrefixCache::new_gdn(slot_start, num_prefix_slots)
                    .with_endpoint_capacity(self.max_concurrency),
            );
        }
        self
    }

    /// Configures the anti-starvation aging threshold (in bypass/wait steps) for LPM admission.
    pub fn with_lpm_max_wait_steps(mut self, max_wait_steps: u64) -> Self {
        self.lpm_max_wait_steps = max_wait_steps.max(1);
        self
    }

    /// Configures the sparse recurrent-state checkpoint retention policy.
    pub fn with_sparse_checkpoint_policy(mut self, policy: SparseCheckpointPolicy) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_policy(policy);
        }
        self
    }

    /// Configures the SGLang `--radix-eviction-policy` (`StateCost` | `Lru`) for state checkpoints.
    pub fn with_radix_eviction_policy(mut self, policy: RadixEvictionPolicy) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_eviction_policy(policy);
        }
        self
    }

    /// Configures the SGLang `--hybrid-cache-checkpoints-level` (`Minimal` | `ForkEndpoint` | `Chunked`).
    pub fn with_hybrid_checkpoint_level(mut self, level: HybridCheckpointLevel) -> Self {
        if let Some(ref mut hc) = self.hybrid_cache {
            hc.set_checkpoint_level(level);
        }
        self
    }

    #[inline]
    pub fn hybrid_cache_tier_metrics(&self) -> Option<HybridCacheTierMetrics> {
        self.hybrid_cache
            .as_ref()
            .map(HybridPrefixCache::tier_metrics)
    }

    #[inline]
    pub fn unit_eviction_stats(&self) -> onecat_kv::UnitEvictionStats {
        self.kv_pool.unit_eviction_stats()
    }

    #[inline]
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.prefix_cache_hit_tokens
    }

    #[inline]
    pub fn prefix_cache_total_prompt_tokens(&self) -> u64 {
        self.prefix_cache_total_prompt_tokens
    }

    #[inline]
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
    }

    #[inline]
    pub fn prefix_cache_lookups(&self) -> u64 {
        self.prefix_cache_lookups
    }
}

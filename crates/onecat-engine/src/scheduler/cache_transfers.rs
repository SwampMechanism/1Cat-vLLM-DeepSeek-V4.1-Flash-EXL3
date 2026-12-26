// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! L2 state and HiCache transfers between the scheduler and workers.

use onecat_kv::{
    HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp, L2StateCache, L2StateMetrics,
    StateL2DemoteOp, StateL2PromoteOp,
};

use super::ContinuousScheduler;

impl ContinuousScheduler {
    /// Enables decoupled Premix L2 CPU warm state tier (`l2_state_slots` bounded capacity).
    /// Also narrows L1 session soft-protection to 1 newest turn so turn `T-1` demotes smoothly
    /// to CPU L2 rather than occupying scarce GPU L1 slots (2x active session concurrency).
    pub fn with_l2_state_cache(mut self, l2_state_slots: usize) -> Self {
        if l2_state_slots > 0
            && let Some(ref mut hc) = self.hybrid_cache
        {
            hc.set_session_soft_protect_turns(1);
            self.l2_state_cache = Some(L2StateCache::new(l2_state_slots));
        }
        self
    }

    #[inline]
    pub fn l2_state_metrics(&self) -> L2StateMetrics {
        self.l2_state_cache
            .as_ref()
            .map_or_else(L2StateMetrics::default, L2StateCache::metrics)
    }

    pub fn take_state_l2_ops(&mut self) -> (Vec<StateL2DemoteOp>, Vec<StateL2PromoteOp>) {
        (
            std::mem::take(&mut self.pending_state_l2_demotes),
            std::mem::take(&mut self.pending_state_l2_promotes),
        )
    }

    pub fn requeue_state_l2_ops(
        &mut self,
        demotes: &[StateL2DemoteOp],
        promotes: &[StateL2PromoteOp],
    ) {
        if !demotes.is_empty() {
            let mut r = Vec::with_capacity(demotes.len() + self.pending_state_l2_demotes.len());
            r.extend_from_slice(demotes);
            r.append(&mut self.pending_state_l2_demotes);
            self.pending_state_l2_demotes = r;
        }
        if !promotes.is_empty() {
            let mut r = Vec::with_capacity(promotes.len() + self.pending_state_l2_promotes.len());
            r.extend_from_slice(promotes);
            r.append(&mut self.pending_state_l2_promotes);
            self.pending_state_l2_promotes = r;
        }
    }

    #[inline]
    pub fn hicache_metrics(&self) -> HiCacheMetrics {
        self.kv_pool.hicache_metrics()
    }

    pub fn take_hicache_evict_ops(&mut self) -> Vec<HiCacheEvictOp> {
        self.kv_pool.take_evict_ops()
    }

    pub fn take_hicache_prefetch_ops(&mut self) -> Vec<HiCachePrefetchOp> {
        let mut ops = std::mem::take(&mut self.pending_hicache_prefetch);
        ops.extend(self.kv_pool.take_prefetch_ops());
        ops
    }

    /// Re-queues released GDN slots that were drained into a step consumed locally via
    /// OverlapScheduler v2 lookahead without dispatching a `WorkerCmd::Step`.
    pub fn requeue_released_gdn_slots(&mut self, slots: &[i32]) {
        if !slots.is_empty() {
            let mut restored =
                Vec::with_capacity(slots.len() + self.pending_released_gdn_slots.len());
            restored.extend_from_slice(slots);
            restored.append(&mut self.pending_released_gdn_slots);
            self.pending_released_gdn_slots = restored;
        }
    }

    /// Re-queues drained HiCache DMA ops that were not dispatched to GPU workers.
    pub fn requeue_hicache_ops(
        &mut self,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
    ) {
        self.kv_pool.requeue_evict_ops(evict_ops);
        if !prefetch_ops.is_empty() {
            let mut restored =
                Vec::with_capacity(prefetch_ops.len() + self.pending_hicache_prefetch.len());
            restored.extend_from_slice(prefetch_ops);
            restored.append(&mut self.pending_hicache_prefetch);
            self.pending_hicache_prefetch = restored;
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
//! PP window replacement, restore lifetime, and allocation-pressure regressions.

use super::*;
use CheckpointTier::{Endpoint, Periodic};
use HybridStateKind::GdnSlot;

fn windows(slots: usize) -> HybridPrefixCache {
    HybridPrefixCache::new_agent_windows(&mut PagedKvPool::new(1, 16, true), slots)
}

fn save(cache: &mut HybridPrefixCache, hash: u64, tokens: usize, tier: CheckpointTier) -> i32 {
    let slot = cache.alloc_checkpoint_slot_with_tier(tier).unwrap();
    // A constant incremental cost distinguishes prefix length from StateCost.
    cache.insert_checkpoint_with_meta(hash, tokens, GdnSlot(slot), tier, false, 16);
    assert_eq!(cache.get(hash).unwrap().state, GdnSlot(slot));
    slot
}

#[test]
fn full_prefix_log_bonus_ages_out_on_the_exact_tick() {
    // Five slots: floor(5/2) * log2(4) = 4. The old endpoint ties
    // tick 5, so it loses by raw age before the short endpoint at tick 5.
    let mut cache = windows(5);
    save(&mut cache, 1, 4096, Endpoint);
    for hash in 2..=9 {
        save(&mut cache, hash, 2032, Endpoint);
    }
    let victims: Vec<_> = cache
        .drain_detached_evictions()
        .into_iter()
        .map(|ev| ev.block_hash)
        .collect();
    assert_eq!(victims, [2, 3, 4, 1]);

    // Three slots: even a 1M prefix gets only eight extra ticks, not ten.
    let mut cache = windows(3);
    save(&mut cache, 1, 1 << 20, Endpoint);
    for hash in 2..=10 {
        save(&mut cache, hash, 16, Endpoint);
    }
    assert!(cache.contains(1));
    assert_eq!(cache.alloc_checkpoint_slot(), Some(0));
    assert!(!cache.contains(1));
}

#[test]
fn equal_saturated_scores_break_ties_by_raw_tick_then_hash() {
    let mut cache = windows(3);
    for hash in [11, 7, 3] {
        save(&mut cache, hash, 8192, Endpoint);
        cache.entries.get_mut(&hash).unwrap().lru_tick = u64::MAX - u64::from(hash != 3);
    }
    assert_eq!(cache.alloc_checkpoint_slot(), Some(1));
    assert_eq!(cache.alloc_checkpoint_slot(), Some(0));
    assert!(cache.contains(3));
}

#[test]
fn reserve_has_no_concurrency_threshold_or_upper_clamp() {
    for (slots, expected) in [(8, 0), (15, 0), (16, 2), (17, 2), (24, 3), (2064, 258)] {
        let mut cache = windows(slots).with_endpoint_capacity(1);
        cache.set_checkpoint_level(HybridCheckpointLevel::ForkEndpoint);
        assert_eq!(cache.periodic_reserve(), expected);
    }
    let mut tiny = windows(15);
    for hash in 1..=15 {
        save(&mut tiny, hash, 16, Endpoint);
    }
    assert_eq!(tiny.alloc_checkpoint_slot_with_tier(Periodic), None);

    let mut cache = windows(16);
    for hash in 1..=16 {
        save(&mut cache, hash, 16, Endpoint);
    }
    cache.mark_parent_extended(2, 3);
    assert_eq!(cache.planning_endpoint_count(), 16);
    // Superseded is still an endpoint for PP, not the first victim.
    assert_eq!(save(&mut cache, 17, 16, Periodic), 0);
    assert_eq!(save(&mut cache, 18, 16, Periodic), 1);
    assert_eq!(save(&mut cache, 19, 16, Endpoint), 2);
    assert_eq!(save(&mut cache, 20, 16, Periodic), 0);
    assert!(cache.pin(18) && cache.pin(20));
    assert_eq!(cache.alloc_checkpoint_slot_with_tier(Periodic), None);
    assert!(cache.unpin(18) && cache.unpin(20));
    for hash in 4..=16 {
        assert!(cache.pin(hash));
    }
    assert!(cache.pin(19));
    // When every endpoint is pinned the reserve is a preference, not a lock.
    assert_eq!(cache.alloc_checkpoint_slot(), Some(1));
}

#[test]
fn excess_periodic_victims_outrank_even_the_oldest_short_endpoint() {
    let mut cache = windows(16);
    for hash in 1..=13 {
        save(&mut cache, hash, 16, Endpoint);
    }
    for hash in 14..=16 {
        save(&mut cache, hash, 262_144, Periodic);
    }
    assert!(cache.pin(14));
    assert_eq!(save(&mut cache, 17, 16, Endpoint), 14); // hash 15, not pinned 14
    assert_eq!(cache.periodic_count(), 2);
    assert_eq!(save(&mut cache, 18, 16, Endpoint), 0);
    assert!(cache.contains(14) && cache.contains(16));
}

#[test]
fn ancestor_probes_age_in_grid_order_including_misses() {
    let mut cache = windows(4);
    cache.set_policy(SparseCheckpointPolicy::sparse_default().with_retention_interval(32));
    save(&mut cache, 1, 16, Endpoint);
    save(&mut cache, 2, 32, Periodic);
    save(&mut cache, 6, 96, Periodic);
    cache.mark_parent_extended(2, 6);
    cache.touch_resident_ancestors_fast(&[1, 2, 3, 4, 5, 6, 7, 8], 8, 16);
    assert_eq!(cache.get(1).unwrap().lru_tick, 1);
    assert_eq!(cache.get(2).unwrap().lru_tick, 4);
    assert_eq!(cache.get(6).unwrap().lru_tick, 6);
    assert_eq!(cache.periodic_count(), 2);
}

#[test]
fn duplicate_abort_and_cross_hash_alias_cannot_free_a_restore_source() {
    for mut cache in [windows(2), HybridPrefixCache::new_gdn(0, 2)] {
        let src = save(&mut cache, 7, 8192, Periodic);
        assert!(cache.pin(7) && cache.pin(7));
        let other = cache.alloc_checkpoint_slot().unwrap();
        cache.insert_checkpoint(7, 4096, GdnSlot(other));
        cache.insert_checkpoint(8, 4096, GdnSlot(src));
        assert!(!cache.contains(8));
        cache.recycle_state_slot(src);
        cache.recycle_state_slot(-1);
        cache.recycle_state_slot(2);
        assert_eq!(cache.free_state_slots(), 1);
        assert_eq!(cache.alloc_checkpoint_slot(), Some(other));
        assert!(cache.unpin(7));
        assert!(cache.invalidate_hash(7).is_none());
        assert_eq!(cache.alloc_checkpoint_slot(), None);
        let entry = cache.get(7).unwrap();
        assert_eq!(
            (&entry.state, entry.token_count, entry.ref_count),
            (&GdnSlot(src), 8192, 1)
        );
        assert!(cache.unpin(7));
        assert_eq!(cache.alloc_checkpoint_slot(), Some(src));
    }
}

#[test]
fn idle_detach_waits_for_pressure_and_ranks_exposed_pages_globally() {
    let mut pool = PagedKvPool::new(4, 16, true);
    let mut cache = HybridPrefixCache::new_agent_windows(&mut pool, 2);
    let keys = pool.compute_block_hashes(&[1; 32]);
    let newer = pool.compute_block_hashes(&[2; 16])[0];
    for (id, len) in [(1, 32), (2, 16)] {
        let tokens = vec![id as i32; len];
        pool.register_sequence(id, &tokens, true).unwrap();
        pool.append_slots(id, len).unwrap();
        pool.commit_prefix_blocks(id, &tokens);
        pool.free_sequence(id);
    }
    for (hash, len) in [(keys[1], 32), (keys[0], 16)] {
        save(&mut cache, hash, len, Endpoint);
        assert!(pool.attach_state_anchor(hash));
    }
    assert_eq!(cache.alloc_checkpoint_slot(), Some(0));
    let detached = cache.drain_detached_evictions();
    assert_eq!(detached.len(), 1);
    let ev = &detached[0];
    assert_eq!(ev.block_hash, keys[1]);
    assert_eq!(
        pool.reclaim_unit_evicted_state(ev.block_hash, &ev.state, true),
        0
    );
    assert_eq!(pool.radix_cached_blocks(), 3);
    assert_eq!(pool.radix.state_anchor_count(), 1);
    assert!(pool.radix.has_state_anchor(keys[0]));
    pool.radix.assert_invariants();

    pool.register_sequence(3, &[], false).unwrap();
    pool.append_slots(3, 16).unwrap(); // last unhashed page
    assert!(pool.last_evicted_hashes().is_empty());
    pool.append_slots(3, 48).unwrap();
    // Older exposed tail, newer whole orphan, then the remaining live window.
    assert_eq!(pool.last_evicted_hashes(), [keys[1], newer, keys[0]]);
    assert_eq!(cache.sync_evictions(&mut pool), 1);
    assert_eq!(pool.orphan_kv_blocks_reclaimed(), 2);
    assert_eq!(pool.unit_evictions(), 0);
    pool.radix.assert_invariants();
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 4);
}

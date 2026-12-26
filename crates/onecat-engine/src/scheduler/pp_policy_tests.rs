// SPDX-License-Identifier: Apache-2.0
//! PP window interactions with release scheduling and checkpoint policy.

use super::*;
use crate::scheduler::{PdDecodeReserveSpec, PdReserveOutcome};

#[cfg(feature = "pp-isolated-rows")]
#[test]
fn rotation_survives_removal_and_a_peer_publishing_the_same_cut() {
    let mut s = windows(256, 3, 128, WINDOW_CHECKPOINTS);
    let (a, rx_a) = request(1, 400);
    let (b, _rx_b) = request(2, 400);
    let (c, _rx_c) = request(3, 400);
    s.enqueue(a);
    s.enqueue(b);
    s.enqueue(c);
    let first = next(&mut s);
    assert_eq!(first.seqs[0].seq_id, 1);
    commit(&mut s, &first);
    drop(rx_a);
    for end in [128, 256, 272] {
        for id in [2, 3] {
            let step = next(&mut s);
            assert_eq!(step.seqs[0].seq_id, id);
            assert_eq!(step.input.seq_lens, [end]);
            assert_eq!(!step.save_gdn_copies.is_empty(), end == 272 && id == 2);
            commit(&mut s, &step);
        }
    }
    assert_eq!(s.hybrid_cache.as_ref().unwrap().len(), 1);
}

#[cfg(feature = "pp-isolated-rows")]
#[test]
fn cancelling_one_warm_sibling_keeps_the_other_agent_window_pinned() {
    let mut s = windows(128, 2, 512, WINDOW_CHECKPOINTS + 1);
    // Fill through the first slot beyond the base PP bank.
    let len = |i: usize| (DSPARK_CONTEXT_WINDOW + 16 * i) as i32;
    for i in 1..=WINDOW_CHECKPOINTS + 1 {
        prime(&mut s, i as u64, len(i));
    }
    let (mut leader, _rx1) = request(100, len(WINDOW_CHECKPOINTS + 1));
    let (mut sibling, _rx2) = request(101, len(WINDOW_CHECKPOINTS + 1));
    leader.sampling.session_id = Some(37);
    sibling.sampling.session_id = leader.sampling.session_id;
    sibling.prefix_leader_id = Some(leader.id);
    s.enqueue(leader);
    s.enqueue(sibling);
    let first = next(&mut s);
    let hash = first.pinned_restore_hashes[0];
    assert_eq!(first.restore_gdn_copies[0].0, WINDOW_CHECKPOINTS as i32);
    assert_eq!(pins(&s, hash), 2);
    first.seqs[0].cancel.cancel();
    assert_eq!(s.commit_aborted_step(&first), [100]);
    assert_eq!(pins(&s, hash), 1);
    let second = next(&mut s);
    assert_eq!(second.seqs[0].seq_id, 101);
    assert_eq!(second.pinned_restore_hashes, [hash]);
    commit(&mut s, &second);
    assert_eq!(pins(&s, hash), 0);
}

#[test]
fn pending_restore_survives_eviction_until_the_aborted_frame_retires() {
    let mut s = windows(32, 1, 512, 1);
    prime(&mut s, 1, 384);
    let (req, rx) = request(2, 416);
    s.enqueue(req);
    let hit = next(&mut s);
    let hash = hit.pinned_restore_hashes[0];
    drop(rx);
    s.evict_cancelled();
    let (id, slot, ..) = s.alloc_temp_embed_seq(32 * 16).unwrap();
    assert!(!s.kv_pool.contains_prefix_hash(hash));
    assert_eq!(pins(&s, hash), 1);
    assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);
    s.free_temp_embed_seq(id, slot);
    s.commit_aborted_step(&hit);
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert!(!hc.contains(hash));
    assert_eq!(hc.free_gdn_slots(), 1);
}

#[test]
fn pp_window_turnover_preserves_long_restore_without_extra_slots() {
    // StateCost + the interior reserve replace the old agent-only slot ranking.
    let mut s = windows(4096, 4, 1024, WINDOW_CHECKPOINTS);
    prime(&mut s, 1, 32_896);
    for id in 2..=25 {
        let (mut req, _rx) = request(id, 512);
        req.prompt_tokens[0] = id as i32;
        s.enqueue(req);
        while s.has_work() {
            let step = next(&mut s);
            commit(&mut s, &step);
        }
    }
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!((hc.len(), hc.periodic_count()), (WINDOW_CHECKPOINTS, 2));
    let (retry, _rx) = request(26, 32_896);
    s.enqueue(retry);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 32_768);
    assert_eq!(hit.restore_gdn_copies.len(), 1);
    s.commit_aborted_step(&hit);
    assert_eq!(pins(&s, hit.pinned_restore_hashes[0]), 0);
}

#[test]
fn pp_agent_reclaims_a_detached_tail_before_an_older_window_then_uses_lru() {
    let mut s = windows(3, 1, 512, WINDOW_CHECKPOINTS);
    let pool = &mut s.kv_pool;
    for (id, n) in [(1, 16), (2, 32)] {
        let tokens = vec![id as i32; n];
        pool.register_sequence(id, &tokens, true).unwrap();
        pool.append_slots(id, n).unwrap();
        pool.commit_prefix_blocks(id, &tokens);
        let hashes = pool.compute_block_hashes(&tokens);
        assert!(pool.attach_state_anchor(hashes[0]));
        if let Some(&tail) = hashes.get(1) {
            // The leaf is pinned at detach, so unit eviction must leave both pages intact.
            assert!(pool.attach_state_anchor(tail));
            let state = onecat_kv::HybridStateKind::GdnSlot(2);
            assert_eq!(pool.reclaim_unit_evicted_state(tail, &state, false), 0);
        }
        pool.free_sequence(id);
    }
    let old = pool.compute_block_hashes(&[1; 16])[0];
    let newer = pool.compute_block_hashes(&[2; 32]);
    pool.register_sequence(3, &[], false).unwrap();
    pool.append_slots(3, 32).unwrap();
    if cfg!(feature = "pp-agent-cache") {
        assert_eq!(pool.take_evicted_hashes(), [newer[1], old]);
        assert_eq!(pool.orphan_kv_blocks_reclaimed(), 1);
    } else {
        assert_eq!(pool.take_evicted_hashes(), [old, newer[1]]);
    }
    assert!(pool.contains_prefix_hash(newer[0]));
    pool.free_sequence(3);
    assert_eq!(pool.free_blocks(), 3);
}

#[test]
fn minimal_windows_keep_session_endpoints_and_demote_linear_parents() {
    let mut s = windows(2048, 1, 1024, WINDOW_CHECKPOINTS)
        .with_hybrid_checkpoint_level(HybridCheckpointLevel::Minimal);
    for (id, len) in [(1, 17_408), (2, 17_472)] {
        let (mut req, _rx) = request(id, len);
        req.sampling.session_id = Some(37);
        s.enqueue(req);
        while s.has_work() {
            let step = next(&mut s);
            assert!(s.running[0].periodic_checkpoints.is_empty());
            commit(&mut s, &step);
        }
    }
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!((hc.endpoint_count(), hc.superseded_count()), (1, 1));
    let tokens: Vec<_> = (0..17_472).collect();
    let hashes = s.kv_pool.peek_prefix_hashes(&tokens);
    let endpoint = hc.get(*hashes.last().unwrap()).unwrap();
    assert_eq!(endpoint.session_id, Some(37));
    assert_eq!(endpoint.token_count, 17_472 - DSPARK_CONTEXT_WINDOW);
}

#[test]
fn pd_delta_uses_raw_image_pages_but_local_fallback_starts_cold() {
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(64, 16, true),
        1,
        1,
        512,
        4096,
        true,
        0,
        0,
        vec![],
    )
    .with_disable_local_prefill_prefix_reuse(true)
    .with_pp_mla_windows(0)
    .with_prefix_replay(DSPARK_CONTEXT_WINDOW);
    let (mut req, _rx) = request(1, 385);
    req.vision_images.push(image(0, 16, 11));
    let tokens = req.prompt_tokens.clone();
    let images = req.vision_images.clone();
    s.enqueue(req);
    let step = next(&mut s);
    commit(&mut s, &step);
    assert_eq!(s.pd_peek_prefix_blocks(&tokens, &images, 0), 24);
    assert_eq!(s.pd_peek_prefix_blocks(&tokens, &[], 0), 0);
    let PdReserveOutcome::Reserved(r) = s.pd_reserve_decode(PdDecodeReserveSpec {
        seq_id: 2,
        prompt_tokens: tokens,
        vision_images: images.clone(),
        lora_hash: 0,
        src_parities: vec![0; 25],
    }) else {
        panic!("expected PD delta reservation");
    };
    assert_eq!((r.cached_blocks, r.delta_block_ids.len()), (24, 1));
    assert!(s.is_pd_protected_slot(r.state_slot));
    s.pd_abort_decode_reserve(2);
    assert!(!s.is_pd_protected_slot(r.state_slot));
    let (mut req, _rx) = request(3, 385);
    req.vision_images = images;
    s.enqueue(req);
    let local = next(&mut s);
    assert_eq!(local.input.positions[0], 0);
    assert_eq!(local.input.reset_state_slots, [0]);
    assert!(local.restore_gdn_copies.is_empty());
}

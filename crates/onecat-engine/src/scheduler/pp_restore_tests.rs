// SPDX-License-Identifier: Apache-2.0
//! CPU-only: admit real Radix + MLA hits and compare against serial scheduling.

use onecat_kv::{CheckpointTier, HybridStateKind, PagedKvPool};
use onecat_models::deepseek_v41::DSPARK_CONTEXT_WINDOW;
use onecat_vision::RgbImage;
use tokio::sync::mpsc;

use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenOutput, VisionImageInput,
};
use crate::scheduler::vision_prefix::last_block_hash_for_prefix;
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};

type Receiver = mpsc::UnboundedReceiver<TokenOutput>;

fn scheduler(blocks: usize, rows: usize, snapshots: usize) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(blocks, 16, true),
        rows,
        rows,
        1024,
        65_536,
        true,
        0,
        0,
        Vec::new(),
    )
    .with_pp_stages(2)
    .with_prefix_replay(DSPARK_CONTEXT_WINDOW)
    .with_pp_mla_windows(snapshots)
}

fn request(id: u64, len: usize) -> (GenerateRequest, Receiver) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            id,
            prompt_tokens: (0..len as i32).collect(),
            sampling: SamplingParams {
                max_tokens: 1,
                temperature: 1.0,
                top_k: 64,
                ..SamplingParams::default()
            },
            lora_adapter: None,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            prefix_leader_id: None,
            token_mask: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn next(s: &mut ContinuousScheduler) -> ScheduledStep {
    let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
        panic!("expected a PP step");
    };
    step
}

fn prime(s: &mut ContinuousScheduler, cached: usize) {
    let (req, _rx) = request(1, cached + 128);
    s.enqueue(req);
    while s.has_work() {
        let step = next(s);
        let _ = s.commit_step_fast(&step, &[7]);
    }
    assert_eq!(s.l1_cached_blocks(), cached / 16);
}

fn hit(s: &mut ContinuousScheduler, cached: usize, fresh: usize) -> (ScheduledStep, Receiver) {
    let (req, rx) = request(2, cached + fresh);
    s.enqueue(req);
    let mut step = next(s);
    assert_eq!(step.input.positions[0] as usize, cached);
    assert_eq!(step.pinned_restore_hashes.len(), 1);
    // pp_loop releases prior coordinator generations before probing lookahead.
    assert_eq!(step.released_gdn_slots, [0]);
    assert!(!s.pp_can_look_ahead(&step));
    step.released_gdn_slots.clear();
    (step, rx)
}

fn warm(cached: usize, fresh: usize) -> (ContinuousScheduler, ScheduledStep, Receiver) {
    let mut s = scheduler(2048, 1, 16);
    prime(&mut s, cached);
    let (head, rx) = hit(&mut s, cached, fresh);
    (s, head, rx)
}

fn pins(s: &ContinuousScheduler, hash: u64) -> u32 {
    s.hybrid_cache
        .as_ref()
        .unwrap()
        .get(hash)
        .unwrap()
        .ref_count
}

fn same_frame(a: &ScheduledStep, b: &ScheduledStep) {
    assert_eq!(a.input.token_ids, b.input.token_ids);
    assert_eq!(a.input.positions, b.input.positions);
    assert_eq!(a.input.seq_lens, b.input.seq_lens);
    assert_eq!(a.input.query_start_loc, b.input.query_start_loc);
    assert_eq!(a.input.state_slots, b.input.state_slots);
    assert_eq!(a.input.reset_state_slots, b.input.reset_state_slots);
    assert_eq!(a.input.slot_mapping, b.input.slot_mapping);
    assert_eq!(a.input.block_table, b.input.block_table);
    assert_eq!(a.input.engram_prefix_seeds, b.input.engram_prefix_seeds);
    assert_eq!(a.input.logit_token_indices, b.input.logit_token_indices);
    assert_eq!(a.restore_gdn_copies, b.restore_gdn_copies);
    assert_eq!(a.save_gdn_copies, b.save_gdn_copies);
    assert_eq!(a.pending_gdn_saves, b.pending_gdn_saves);
    assert_eq!(a.seqs[0].seed, b.seqs[0].seed);
}

#[test]
fn restore_hit_reserve_ack_finish_matches_serial_and_restores_the_new_endpoint() {
    for (fresh, second, tail) in [(1168, 16, 128), (2175, 1008, 143), (2176, 1024, 128)] {
        let (mut s, head, _rx) = warm(256, fresh);
        let (mut serial, first, _serial_rx) = warm(256, fresh);
        same_frame(&head, &first);
        assert_eq!(head.input.reset_state_slots, [0]);
        assert_eq!(head.restore_gdn_copies, [(0, 0)]);
        assert_eq!(head.input.engram_prefix_seeds, [[253, 254, 255]]);
        let parent = head.pinned_restore_hashes[0];
        assert!(s.pp_can_look_ahead(&head));
        assert_eq!(s.running[0].kv_len, 1280);
        let body = s.reserve_pp_successor(&head).unwrap();
        let end = 1280 + second;
        assert_eq!(body.seqs[0].chunk_tokens, second);
        assert_eq!(body.input.engram_prefix_seeds, [[1277, 1278, 1279]]);
        assert!(body.input.reset_state_slots.is_empty());
        assert!(body.restore_gdn_copies.is_empty() && body.pinned_restore_hashes.is_empty());
        assert!(body.input.block_table.starts_with(&head.input.block_table));
        assert_eq!(s.running[0].prompt_processed, 256);
        assert_eq!(s.running[0].kv_len, end);
        assert_eq!(s.kv_pool.seq_len(2), end);
        assert_eq!(pins(&s, parent), 1);
        assert!(s.reserve_pp_successor(&head).is_none());
        assert!(s.reserve_pp_successor(&body).is_none());
        let (_, at, dst, child, tier) = body.pending_gdn_saves[0];
        assert_eq!((at, tier), (end, CheckpointTier::Endpoint));
        assert_ne!(dst, head.restore_gdn_copies[0].0);
        assert!(!s.hybrid_cache.as_ref().unwrap().contains(child));
        assert!(!s.kv_pool.contains_prefix_hash(child));
        assert_eq!(s.ack_pp_predecessor(&head, &body).unwrap(), 1024);
        assert!(s.ack_pp_predecessor(&head, &body).is_err());
        assert_eq!(pins(&s, parent), 0);
        assert_eq!(s.running[0].prompt_processed, 1280);
        assert_eq!(s.running[0].restored_prefix_hash, Some(parent));
        assert_eq!(s.kv_pool.sequence_last_block_hash(2), Some((16, parent)));
        assert!(!s.hybrid_cache.as_ref().unwrap().contains(child));
        assert_eq!(s.l1_cached_blocks(), 16);
        assert!(!s.pp_can_look_ahead(&body));
        assert!(!s.pp_prompt_tail_visible(&body.seqs[0]));

        assert_eq!(serial.commit_step_fast(&first, &[]).0.prefill_tokens, 1024);
        let serial_body = next(&mut serial);
        same_frame(&body, &serial_body);
        let (stats, emitted) = s.commit_step_fast(&body, &[]);
        assert!(emitted.is_empty());
        assert_eq!(stats.prefill_tokens, second);
        assert_eq!(
            s.kv_pool.sequence_last_block_hash(2),
            Some((end / 16, child))
        );
        assert_eq!(pins(&s, child), 0);
        let _ = serial.commit_step_fast(&serial_body, &[]);
        let output = next(&mut s);
        let serial_output = next(&mut serial);
        same_frame(&output, &serial_output);
        assert_eq!(output.input.num_tokens, tail);
        assert_eq!(output.input.logit_token_indices, [tail - 1]);
        let (stats, emitted) = s.commit_step_fast(&output, &[19]);
        let _ = serial.commit_step_fast(&serial_output, &[19]);
        assert_eq!(1024 + second + stats.prefill_tokens, fresh);
        assert_eq!(stats.finished_seqs, 1);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].token_id, 19);
        assert!(!s.has_work());
        assert_eq!(s.kv_pool.free_blocks(), 2048);
        assert_eq!(s.l1_cached_blocks(), serial.l1_cached_blocks());
        assert_eq!(s.prefix_cache_hit_tokens(), 256);
        let (req, _retry_rx) = request(3, 256 + fresh);
        s.enqueue(req);
        let retry = next(&mut s);
        assert_eq!(retry.input.positions[0] as usize, end);
        assert_eq!(retry.input.reset_state_slots, [0]);
        assert_eq!(retry.restore_gdn_copies, [(dst, 0)]);
        assert_eq!(retry.pinned_restore_hashes, [child]);
        assert_eq!(s.commit_aborted_step(&retry), [3]);
        assert_eq!(pins(&s, child), 0);
    }
}

#[test]
fn restore_does_not_recut_replay_or_cross_a_first_save() {
    for fresh in [300, 512, 1024, 1152, 1167] {
        let (mut s, head, _rx) = warm(256, fresh);
        assert!(!s.pp_can_look_ahead(&head));
        assert!(s.reserve_pp_successor(&head).is_none());
        let hash = head.pinned_restore_hashes[0];
        assert_eq!(pins(&s, hash), 1);
        let _ = s.commit_step_fast(&head, &[]);
        assert_eq!(pins(&s, hash), 0);
        assert!(next(&mut s).seqs[0].produces_output);
    }
    for cached in [7168, 7680] {
        let (mut s, head, _rx) = warm(cached, 3200);
        assert_eq!(head.input.seq_lens, [8192]);
        assert_eq!(head.pending_gdn_saves[0].4, CheckpointTier::Periodic);
        assert!(s.reserve_pp_successor(&head).is_none());
        let _ = s.commit_step_fast(&head, &[]);
        assert_eq!(s.l1_cached_blocks(), 512);
    }
}

#[test]
fn solo_restore_in_four_slot_pool_joins_normal_roll_after_the_first_ack() {
    let mut s = scheduler(2048, 4, 16);
    prime(&mut s, 8192);
    let (head, _rx) = hit(&mut s, 8192, 2192);
    assert_eq!(head.restore_gdn_copies, [(0, 1)]);
    assert_eq!(head.input.reset_state_slots, [1]);
    let second = s.reserve_pp_successor(&head).unwrap();
    assert!(second.pending_gdn_saves.is_empty());
    assert_eq!(second.input.seq_lens, [10_240]);
    assert!(s.reserve_pp_successor(&second).is_none());
    s.ack_pp_predecessor(&head, &second).unwrap();
    let third = s.reserve_pp_successor(&second).unwrap();
    assert_eq!(third.input.num_tokens, 16);
    assert_eq!(third.input.state_slots, [1]);
    assert_eq!(s.ack_pp_predecessor(&second, &third).unwrap(), 1024);
    assert_eq!(s.l1_cached_blocks(), 8192 / 16);
    assert_eq!(s.commit_step_fast(&third, &[]).0.prefill_tokens, 16);
    assert_eq!(s.l1_cached_blocks(), 10_256 / 16);
    let output = next(&mut s);
    assert_eq!(output.input.num_tokens, 128);
    assert_eq!(s.commit_step_fast(&output, &[7]).0.finished_seqs, 1);
}

#[test]
fn restore_then_periodic_then_endpoint_keeps_depth_two_and_fifo_publication() {
    let (mut s, head, _rx) = warm(6656, 2688);
    let periodic = s.reserve_pp_successor(&head).unwrap();
    assert_eq!(periodic.input.num_tokens, 512);
    assert_eq!(periodic.pending_gdn_saves[0].4, CheckpointTier::Periodic);
    assert!(s.reserve_pp_successor(&periodic).is_none());
    s.ack_pp_predecessor(&head, &periodic).unwrap();
    assert_eq!(s.l1_cached_blocks(), 6656 / 16);
    let endpoint = s.reserve_pp_successor(&periodic).unwrap();
    assert_eq!(endpoint.input.seq_lens, [9216]);
    assert_ne!(periodic.save_gdn_copies, endpoint.save_gdn_copies);
    assert_eq!(s.ack_pp_predecessor(&periodic, &endpoint).unwrap(), 512);
    assert_eq!(s.l1_cached_blocks(), 8192 / 16);
    assert_eq!(
        s.kv_pool.block_table(2),
        Some(endpoint.input.block_table.as_slice())
    );
    let _ = s.commit_step_fast(&endpoint, &[]);
    assert_eq!(s.l1_cached_blocks(), 9216 / 16);
    let output = next(&mut s);
    assert_eq!(output.input.num_tokens, 128);
    let _ = s.commit_step_fast(&output, &[7]);
    assert!(!s.has_work());
}

#[test]
fn restore_cancel_yield_and_disconnect_hold_resources_until_their_own_drain() {
    for cancel in [false, true] {
        let (mut s, head, _rx) = warm(256, 2176);
        let hash = head.pinned_restore_hashes[0];
        assert!(s.pp_can_look_ahead(&head));
        if cancel {
            head.seqs[0].cancel.cancel();
            assert!(s.reserve_pp_successor(&head).is_none());
            assert_eq!(pins(&s, hash), 1);
            assert_eq!(s.commit_aborted_step(&head), [2]);
        } else {
            // Coordinator yielded after PP0, before reserve: ordinary ACK/drain.
            assert_eq!(s.commit_step_fast(&head, &[]).0.prefill_tokens, 1024);
            assert_eq!(s.running[0].prompt_processed, 1280);
            let serial = next(&mut s);
            assert!(serial.input.reset_state_slots.is_empty());
            assert_eq!(s.commit_aborted_step(&serial), [2]);
        }
        assert_eq!(pins(&s, hash), 0);
        assert_eq!(s.kv_pool.free_blocks(), 2048);
    }
    for (fresh, abort) in [(3200, false), (2176, true), (2176, false)] {
        let (mut s, head, rx) = warm(256, fresh);
        let hash = head.pinned_restore_hashes[0];
        let second = s.reserve_pp_successor(&head).unwrap();
        drop(rx);
        assert_eq!(pins(&s, hash), 1);
        s.ack_pp_predecessor(&head, &second).unwrap();
        assert_eq!(pins(&s, hash), 0);
        assert_eq!(s.kv_pool.seq_len(2), 2304);
        assert!(s.free_gdn_slots.is_empty());
        assert!(s.reserve_pp_successor(&second).is_none());
        assert_eq!(second.pending_gdn_saves.len(), usize::from(fresh == 2176));
        assert_eq!(s.l1_cached_blocks(), 16);
        if abort {
            assert_eq!(s.commit_aborted_step(&second), [2]);
        } else {
            // A successful second ACK commits the save even after disconnect.
            let (stats, emitted) = s.commit_step_fast(&second, &[]);
            assert_eq!(stats.prefill_tokens, 1024);
            assert!(emitted.is_empty());
        }
        let (end, slot, restored, free) = if fresh == 2176 && !abort {
            let (_, at, dst, child, tier) = second.pending_gdn_saves[0];
            assert_eq!((at, tier), (2304, CheckpointTier::Endpoint));
            assert_eq!(pins(&s, child), 0);
            (2304, dst, child, 14)
        } else {
            (256, head.restore_gdn_copies[0].0, hash, 15)
        };
        assert_eq!(s.running_count(), 0);
        assert_eq!(s.take_released_gdn_slots(), [0]);
        assert_eq!(s.kv_pool.free_blocks(), 2048);
        assert_eq!(s.l1_cached_blocks(), end / 16);
        assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), free);
        let (req, _retry_rx) = request(3, 2432);
        s.enqueue(req);
        let retry = next(&mut s);
        assert_eq!(retry.input.reset_state_slots, [0]);
        assert_eq!(retry.pinned_restore_hashes, [restored]);
        assert_eq!(retry.restore_gdn_copies, [(slot, 0)]);
        assert_eq!(retry.input.positions[0] as usize, end);
        assert_eq!(s.commit_aborted_step(&retry), [3]);
    }
}

#[test]
fn restore_rejects_other_live_rows_waiters_and_non_text_even_outside_the_cut() {
    for rows in [2, 4] {
        let mut s = scheduler(2048, rows, 16);
        prime(&mut s, 256);
        let mut clients = Vec::new();
        for id in 2..2 + rows as u64 {
            let (mut req, rx) = request(id, 5000);
            if id != 2 {
                req.prompt_tokens[0] = id as i32;
            }
            clients.push(rx);
            s.enqueue(req);
        }
        let mut head = next(&mut s);
        head.released_gdn_slots.clear();
        assert_eq!(s.running_count(), rows);
        assert_eq!(head.seqs[0].seq_id, 2);
        assert_eq!(pins(&s, head.pinned_restore_hashes[0]), 1);
        assert!(!s.pp_can_look_ahead(&head));
        assert!(s.reserve_pp_successor(&head).is_none());
    }
    let (mut s, head, _rx) = warm(256, 3200);
    assert!(s.pp_can_look_ahead(&head));
    s.running[0].req.vision_images.push(VisionImageInput::new(
        RgbImage::solid(32, 32, [1, 2, 3]).unwrap(),
        17,
        3072,
        16,
    ));
    assert!(!s.pp_can_look_ahead(&head));
    s.running[0].req.vision_images.clear();
    s.running[0].req.mrope_position_delta = 1;
    assert!(!s.pp_can_look_ahead(&head));
    s.running[0].req.mrope_position_delta = 0;
    s = s.with_pp_stages(3);
    assert!(!s.pp_can_look_ahead(&head));
    s = s.with_pp_stages(2).with_prefix_replay(1);
    assert!(!s.pp_can_look_ahead(&head));
    s = s.with_prefix_replay(128);
    let (waiter, _rx3) = request(3, 256);
    s.enqueue(waiter);
    assert!(s.reserve_pp_successor(&head).is_none());
    assert_eq!(s.running[0].kv_len, 1280);
}

#[test]
fn restore_reservation_never_evicts_snapshots_or_radix_and_rejects_raw_adoption() {
    let mut s = scheduler(2048, 1, 1);
    prime(&mut s, 256);
    let (head, _rx) = hit(&mut s, 256, 2176);
    assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);
    assert!(s.reserve_pp_successor(&head).is_none());
    assert_eq!(pins(&s, head.pinned_restore_hashes[0]), 1);
    assert_eq!(s.kv_pool.seq_len(2), 1280);

    // 152 pages fit the whole request, but 9 independent Radix pages leave
    // only 63 unhashed: the 64-page successor would evict one of them.
    let mut s = scheduler(152, 1, 16);
    prime(&mut s, 256);
    let extra = vec![42; 144];
    s.kv_pool.register_sequence(9, &extra, false).unwrap();
    s.kv_pool.append_slots(9, extra.len()).unwrap();
    s.kv_pool.commit_prefix_blocks(9, &extra);
    s.kv_pool.free_sequence(9);
    let (head, _rx) = hit(&mut s, 256, 2176);
    assert_eq!(s.kv_pool.free_blocks(), 72);
    assert_eq!(s.kv_pool.radix_evictable_blocks(), 9);
    assert!(!s.pp_can_look_ahead(&head));
    assert!(s.reserve_pp_successor(&head).is_none());
    assert_eq!(s.l1_cached_blocks(), 25);
    assert_eq!(s.kv_pool.seq_len(2), 1280);

    let mut s = scheduler(2048, 1, 16);
    prime(&mut s, 256);
    let tokens: Vec<_> = (0..273).collect();
    let m = s.kv_pool.register_sequence(9, &tokens, true).unwrap();
    assert_eq!(m.cached_tokens, 256);
    s.kv_pool.append_slots(9, 16).unwrap();
    s.kv_pool.commit_prefix_blocks(9, &tokens);
    s.kv_pool.free_sequence(9);
    let (head, _rx) = hit(&mut s, 256, 2176);
    assert_eq!(s.l1_cached_blocks(), 17);
    assert!(s.reserve_pp_successor(&head).is_none());
    assert_eq!(s.kv_pool.seq_len(2), 1280);
}

#[test]
fn restore_ack_rejects_matching_save_descriptors_for_free_or_published_slots() {
    for (cached, forged) in [(256, 2), (17_248, 1)] {
        let (mut s, head, _rx) = warm(cached, 2176);
        let parent = head.pinned_restore_hashes[0];
        let mut second = s.reserve_pp_successor(&head).unwrap();
        let (_, _, dst, child, _) = second.pending_gdn_saves[0];
        let cache = s.hybrid_cache.as_ref().unwrap();
        assert!(cache.is_gdn_slot_reserved(dst));
        assert_ne!(forged, head.restore_gdn_copies[0].0);
        if cached == 256 {
            // Slot 0 holds the parent, 1 is private and 2 is still free.
            assert_eq!((dst, cache.free_gdn_slots()), (1, 14));
        } else {
            // An older periodic snapshot, distinct from the pinned endpoint.
            let tokens = &s.running[0].req.prompt_tokens[..16_384];
            let hash = last_block_hash_for_prefix(tokens, &[], 0, 16).unwrap();
            assert_eq!(
                cache.get(hash).unwrap().state,
                HybridStateKind::GdnSlot(forged)
            );
        }
        second.save_gdn_copies[0].1 = forged;
        second.pending_gdn_saves[0].2 = forged;
        assert!(s.ack_pp_predecessor(&head, &second).is_err());
        assert_eq!(pins(&s, parent), 1);
        assert_eq!(s.running[0].prompt_processed, cached);
        let cache = s.hybrid_cache.as_ref().unwrap();
        assert!(cache.is_gdn_slot_reserved(dst));
        assert!(!cache.contains(child));
        assert!(!s.kv_pool.contains_prefix_hash(child));
    }
}

#[test]
fn restore_bad_descriptors_and_failed_ack_do_not_release_or_publish() {
    let (mut s, mut head, _rx) = warm(256, 2176);
    let hash = head.pinned_restore_hashes[0];
    head.pinned_restore_hashes.clear();
    assert!(!s.pp_can_look_ahead(&head));
    head.restore_gdn_copies.clear();
    assert!(!s.pp_can_look_ahead(&head));
    head.pinned_restore_hashes.push(hash);
    head.restore_gdn_copies.push((1, 0));
    assert!(!s.pp_can_look_ahead(&head));
    head.restore_gdn_copies[0] = (0, 0);
    head.input.reset_state_slots.clear();
    assert!(!s.pp_can_look_ahead(&head));
    head.input.reset_state_slots.push(0);
    s.running[0].needs_gdn_reset = true;
    assert!(s.reserve_pp_successor(&head).is_none());
    s.running[0].needs_gdn_reset = false;
    s.pending_released_gdn_slots.push(0);
    assert!(!s.pp_can_look_ahead(&head));
    s.pending_released_gdn_slots.clear();
    s.free_gdn_slots.push_back(0);
    assert!(!s.pp_can_look_ahead(&head));
    s.free_gdn_slots.clear();
    head.input.positions[1] += 1;
    assert!(!s.pp_can_look_ahead(&head));
    head.input.positions[1] -= 1;
    head.seqs[0].chunk_tokens = usize::MAX;
    assert!(!s.pp_can_look_ahead(&head));
    head.seqs[0].chunk_tokens = 1024;
    s.unpin_hybrid_hash(hash);
    assert!(s.reserve_pp_successor(&head).is_none());
    assert!(s.hybrid_cache.as_mut().unwrap().pin(hash));
    let mut second = s.reserve_pp_successor(&head).unwrap();
    let child = second.pending_gdn_saves[0].3;
    second.input.reset_state_slots.push(0);
    assert!(s.ack_pp_predecessor(&head, &second).is_err());
    second.input.reset_state_slots.clear();
    second.input.block_table[0] ^= 1;
    assert!(s.ack_pp_predecessor(&head, &second).is_err());
    second.input.block_table[0] ^= 1;
    second.pending_gdn_saves[0].3 ^= 1;
    assert!(s.ack_pp_predecessor(&head, &second).is_err());
    second.pending_gdn_saves[0].3 = child;
    second.seqs[0].seq_id = 9;
    assert!(s.ack_pp_predecessor(&head, &second).is_err());
    second.seqs[0].seq_id = 2;
    head.pinned_restore_hashes[0] ^= 1;
    assert!(s.ack_pp_predecessor(&head, &second).is_err());
    assert_eq!(pins(&s, hash), 1);
    assert_eq!(s.running[0].prompt_processed, 256);
    assert_eq!(s.kv_pool.seq_len(2), 2304);
    assert_eq!(s.kv_pool.sequence_last_block_hash(2), Some((16, hash)));
    assert!(!s.hybrid_cache.as_ref().unwrap().contains(child));
    assert!(s.free_gdn_slots.is_empty());
}

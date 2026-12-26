// SPDX-License-Identifier: Apache-2.0
use super::*;
use onecat_models::deepseek_v41::DeepseekV41Rank;

fn enabled(slots: usize) -> ContinuousScheduler {
    let mut s = windows(4096, 4, 1024, slots);
    s.enable_test_draft_tail();
    s
}

fn drain(s: &mut ContinuousScheduler) {
    while s.has_work() {
        let step = next(s);
        commit(s, &step);
    }
}

fn through_legacy(s: &mut ContinuousScheduler, at: i32) -> ScheduledStep {
    let step = next(s);
    assert_eq!(step.input.seq_lens, [at]);
    assert_eq!(step.save_gdn_copies[0].1, step.pending_gdn_saves[0].2);
    assert!(!s.pp_prompt_tail_visible(&step.seqs[0]));
    commit(s, &step);
    next(s)
}

#[test]
fn only_acknowledged_endpoints_can_discharge_the_replay_debt() {
    for len in [1009, 1010, 1023] {
        let mut s = enabled(16);
        let (req, _rx) = request(1, len);
        s.enqueue(req);
        let frame = through_legacy(&mut s, 880);
        let ticket = DeepseekV41Rank::draft_tail_ticket(1, 1).unwrap();
        assert_eq!(frame.input.seq_lens, [1008]);
        assert_eq!(frame.input.num_tokens, 128);
        assert!(frame.input.logit_token_indices.is_empty());
        assert!(s.pp_prompt_tail_visible(&frame.seqs[0]));
        assert!(!s.pp_can_look_ahead(&frame));
        assert_eq!(frame.save_gdn_copies, [(0, ticket)]);
        let (_, end, slot, hash, tier) = frame.pending_gdn_saves[0];
        assert_eq!((end, slot, tier), (1008, 1, CheckpointTier::Endpoint));
        assert!(s.hybrid_cache.as_ref().unwrap().is_gdn_slot_reserved(slot));
        assert_eq!(s.l1_cached_blocks(), 880 / 16);
        commit(&mut s, &frame);
        assert_eq!(s.l1_cached_blocks(), 63);
        let tail = next(&mut s);
        assert_eq!(tail.input.num_tokens, len - 1008);
        assert_eq!(tail.input.logit_token_indices, [len - 1009]);
        commit(&mut s, &tail);

        for (id, replay) in [(2, len - 1008), (3, 127), (4, 128)] {
            let (req, _rx) = request(id, 1008 + replay);
            s.enqueue(req);
            let hit = next(&mut s);
            let active = hit.input.state_slots[0];
            assert_eq!(hit.input.reset_state_slots, [active]);
            assert_eq!(hit.input.engram_prefix_seeds, [[1005, 1006, 1007]]);
            assert_eq!(hit.input.positions[0], 1008);
            assert_eq!(hit.input.num_tokens, replay);
            assert_eq!(hit.pinned_restore_hashes, [hash]);
            assert_eq!(pins(&s, hash), 1);
            // >=128 goes through the original lookup: no dependence on draft storage.
            let source = if replay < 128 { ticket } else { slot };
            assert_eq!(hit.restore_gdn_copies, [(source, active)]);
            assert!(!s.pp_can_look_ahead(&hit));
            assert!(hit.save_gdn_copies.is_empty());
            commit(&mut s, &hit);
            assert_eq!(pins(&s, hash), 0);
        }
        assert_eq!(s.prefix_cache_hit_tokens(), 3 * 1008);
        assert_eq!(s.prefix_replay_tokens, 128);
    }
}

#[test]
fn chat_append_and_fork_keep_the_ordinary_replay_boundary() {
    for (len, edited, old, end) in [(9715, 9720, 9584, 9712), (2326, 2327, 2192, 2320)] {
        let mut s = enabled(82);
        prime(&mut s, 1, len);
        // An append before a chat template's closing tokens is not a token append.
        for (id, size, edit, expected) in [
            (2, len, false, end),
            (3, edited, false, end),
            (4, edited, true, old),
            (5, edited, true, old),
            (6, len, false, end),
        ] {
            let (mut req, _rx) = request(id, size);
            if edit {
                req.prompt_tokens[len as usize - 2] = -1;
            }
            let before = s.prefix_cache_hit_tokens();
            s.enqueue(req);
            let hit = next(&mut s);
            assert_eq!(hit.input.positions[0], expected);
            assert_eq!(hit.input.num_tokens, size - expected);
            assert_eq!(s.prefix_cache_hit_tokens() - before, expected as u64);
            assert_eq!(hit.restore_gdn_copies[0].0 < 82, edit);
            commit(&mut s, &hit);
        }
    }
}

#[test]
fn abort_cancel_preempt_and_reuse_cannot_publish_a_stale_generation() {
    let mut s = enabled(2);
    let (req, _rx1) = request(1, 1023);
    s.enqueue(req);
    let saved = through_legacy(&mut s, 880);
    let first_ticket = saved.save_gdn_copies[0].1;
    s.commit_aborted_step(&saved);
    assert_eq!(s.l1_cached_blocks(), 880 / 16);
    assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 1);
    let (retry, _rx2) = request(2, 1023);
    s.enqueue(retry);
    let fallback = next(&mut s);
    assert_eq!(fallback.input.positions[0], 880);
    s.commit_aborted_step(&fallback);
    // Recycle the pair through actual page eviction, not a fresh scheduler.
    let (id, slot, ..) = s.alloc_temp_embed_seq(4096 * 16).unwrap();
    s.free_temp_embed_seq(id, slot);
    let (req, _rx3) = request(3, 1023);
    s.enqueue(req);
    let fresh = through_legacy(&mut s, 880);
    let (_, _, dst, hash, _) = fresh.pending_gdn_saves[0];
    assert_ne!(fresh.save_gdn_copies[0].1, first_ticket);
    assert_eq!(
        fresh.save_gdn_copies[0].1,
        DeepseekV41Rank::draft_tail_ticket(dst, 2).unwrap()
    );
    commit(&mut s, &fresh);
    drain(&mut s);
    let (hit, _rx4) = request(4, 1023);
    s.enqueue(hit);
    s.admit_waiting();
    assert_eq!(pins(&s, hash), 1);
    s.preempt_running_at(0);
    assert_eq!(pins(&s, hash), 0);
    let retry = next(&mut s);
    assert_eq!(retry.input.positions[0], 880); // readmission, not a new request
    s.commit_aborted_step(&retry);

    let (id, slot, ..) = s.alloc_temp_embed_seq(4096 * 16).unwrap();
    s.free_temp_embed_seq(id, slot);
    let (mut other, rx5) = request(5, 1023);
    other.prompt_tokens[0] = 123;
    s.enqueue(other);
    let recycled = through_legacy(&mut s, 880);
    assert!(recycled.save_gdn_copies[0].1 > 2);
    drop(rx5);
    commit(&mut s, &recycled); // completed ACK, cancelled owner: no short certificate
    // Check the cancelled branch before a cold reservation can evict its parent.
    for id in [6, 7] {
        let (mut req, _rx) = request(id, 1023);
        if id == 6 {
            req.prompt_tokens[0] = 123;
        }
        s.enqueue(req);
        let fallback = next(&mut s);
        assert_eq!(fallback.input.positions[0], if id == 6 { 880 } else { 0 });
        s.commit_aborted_step(&fallback);
    }
}

#[test]
fn periodic_anchors_survive_and_endpoint_never_rides_a_standard_rolling_frame() {
    let mut s = enabled(16);
    let (req, _rx) = request(1, 17_386);
    s.enqueue(req);
    let mut step = next(&mut s);
    assert_eq!(s.running[0].checkpoint_targets, [8192, 16384, 17248, 17376]);
    assert_eq!(s.running[0].periodic_checkpoints, [8192, 16384]);
    while let Some(next) = s.reserve_pp_successor(&step) {
        s.ack_pp_predecessor(&step, &next).unwrap();
        step = next;
    }
    assert_eq!(step.input.seq_lens, [17_248]);
    assert_eq!(step.save_gdn_copies, [(0, 2)]);
    commit(&mut s, &step);
    let endpoint = next(&mut s);
    assert_eq!(endpoint.input.num_tokens, 128);
    assert!(s.pp_prompt_tail_visible(&endpoint.seqs[0]));
    assert_ne!(endpoint.save_gdn_copies[0].1, 3);
    commit(&mut s, &endpoint);
    drain(&mut s);
    let (mut edit, _rx2) = request(2, 17_386);
    edit.prompt_tokens[16_511] = 42;
    s.enqueue(edit);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 16_384);
    assert_eq!(hit.restore_gdn_copies[0].0, 1);
    s.commit_aborted_step(&hit);
}

#[test]
fn ledger_repeat_append_and_middle_edit_use_distinct_proofs() {
    let mut s = windows(16_384, 4, 1024, 82);
    s.max_context = 262_144;
    s.enable_test_draft_tail();
    let (req, _rx) = request(1, 132_925);
    s.enqueue(req);
    let mut step = next(&mut s);
    while step.input.seq_lens[0] < 132_912 {
        if let Some(next) = s.reserve_pp_successor(&step) {
            s.ack_pp_predecessor(&step, &next).unwrap();
            step = next;
        } else {
            commit(&mut s, &step);
            step = next(&mut s);
        }
    }
    assert_eq!(step.input.seq_lens, [132_912]);
    assert_eq!(step.input.num_tokens, 128);
    assert!(s.pp_prompt_tail_visible(&step.seqs[0]));
    let ticket = step.save_gdn_copies[0].1;
    assert_ne!(ticket, step.pending_gdn_saves[0].2);
    commit(&mut s, &step);
    drain(&mut s);
    for (id, len, edit, expected) in [
        (2, 132_925, None, 132_912),
        (3, 132_928, None, 132_912),
        (4, 132_928, Some(132_924), 132_784),
        (5, 132_924, Some(100_000), 98_304),
    ] {
        let (mut req, _rx) = request(id, len);
        if let Some(pos) = edit {
            req.prompt_tokens[pos] = -1;
        }
        s.enqueue(req);
        let hit = next(&mut s);
        assert_eq!(hit.input.positions[0], expected);
        assert_eq!(hit.restore_gdn_copies[0].0 == ticket, edit.is_none());
        commit(&mut s, &hit);
        drain(&mut s);
    }
}

#[test]
fn full_previous_prompt_and_qualified_text_are_required_for_a_short_hit() {
    for case in 0..8 {
        let mut s = enabled(16);
        prime(&mut s, 1, 1023);
        let (mut req, _rx) = request(2, 1023);
        match case {
            0 => req.prompt_tokens[1007] = 77,
            1 => req.prompt_tokens[1022] = 77, // beyond the canonical hash
            2 => req.sampling.session_id = Some(19),
            3 => req.vision_images.push(image(0, 4, 80)),
            4 => req.mrope_position_delta = 1,
            5 => req.sampling.logprobs = true,
            6 => req.prompt_tokens[879] = 77,
            _ => {
                req.prompt_tokens.pop();
            }
        }
        s.enqueue(req);
        let step = next(&mut s);
        if matches!(case, 3 | 6) {
            assert!(step.restore_gdn_copies.is_empty());
            assert_eq!(step.input.positions[0], 0);
        } else {
            assert_eq!(step.restore_gdn_copies[0].0, 0);
            assert_eq!(step.input.positions[0], 880);
        }
        s.commit_aborted_step(&step);
    }
}

#[test]
fn keep_legacy_cut_for_an_incomplete_capture_grid_or_exhausted_budget() {
    for (len, slots, cuts) in [
        (1024, 16, vec![896]), // only 112 rows to the proposed cut
        (1152, 16, vec![1024]),
        (1168, 16, vec![1040]),
        (1169, 16, vec![1040, 1168]),
        (1023, 1, vec![880]),
        (17_386, 8, vec![16_384, 17_248]),
    ] {
        let mut s = enabled(slots);
        let (req, _rx) = request(1, len);
        s.enqueue(req);
        let step = next(&mut s);
        assert_eq!(s.running[0].checkpoint_targets, cuts);
        commit(&mut s, &step);
        drain(&mut s);
        let (req, _rx2) = request(2, len);
        s.enqueue(req);
        let hit = next(&mut s);
        assert_eq!(hit.input.positions[0] as usize, *cuts.last().unwrap());
        assert_eq!(hit.restore_gdn_copies[0].0 >= slots as i32, len == 1169);
        s.commit_aborted_step(&hit);
    }
}

#[test]
fn losing_the_spare_slot_after_admission_never_evicts_the_legacy_save() {
    let mut s = enabled(2);
    let (req, _rx) = request(1, 1023);
    s.enqueue(req);
    let old = next(&mut s);
    assert_eq!(s.running[0].checkpoint_targets, [880, 1008]);
    commit(&mut s, &old);
    let hc = s.hybrid_cache.as_mut().unwrap();
    let spare = hc.alloc_checkpoint_slot().unwrap();
    let extra = next(&mut s);
    assert!(extra.save_gdn_copies.is_empty());
    assert!(extra.pending_gdn_saves.is_empty());
    commit(&mut s, &extra);
    drain(&mut s);
    let hc = s.hybrid_cache.as_mut().unwrap();
    assert_eq!(hc.evictions(), 0);
    hc.recycle_gdn_slot(spare);
    let (req, _rx2) = request(2, 1023);
    s.enqueue(req);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 880);
    assert_eq!(hit.restore_gdn_copies[0].0, 0);
    s.commit_aborted_step(&hit);
}

#[test]
fn a_pinned_tail_cannot_be_overwritten_by_a_different_mla_slot() {
    let cells = DeepseekV41Rank::DRAFT_TAIL_CELLS;
    let mut s = enabled(cells + 2);
    for i in 0..cells / 2 {
        let (mut req, _rx) = request(1 + i as u64, 513);
        req.prompt_tokens[0] = i as i32;
        s.enqueue(req);
        drain(&mut s);
    }
    let (mut other, _rx1) = request(200, 513);
    other.prompt_tokens[0] = -2;
    s.enqueue(other);
    let old = next(&mut s);
    assert_eq!(old.save_gdn_copies[0].1, cells as i32);
    commit(&mut s, &old);
    let (hit, _rx2) = request(201, 513);
    s.enqueue(hit);
    s.admit_waiting();
    let (ticket, hash) = s.running[1].pending_gdn_restore.unwrap();
    assert_eq!(ticket, DeepseekV41Rank::draft_tail_ticket(1, 1).unwrap());
    assert_eq!(pins(&s, hash), 1);
    s.pp_prefill_cursor = 0;
    let collision = next(&mut s);
    assert_eq!(collision.seqs[0].seq_id, 200);
    assert_eq!(collision.save_gdn_copies[0].1, cells as i32 + 1); // untagged, target only
    commit(&mut s, &collision);
    let restore = next(&mut s);
    assert_eq!(restore.restore_gdn_copies[0].0, ticket);
    commit(&mut s, &restore);
    assert_eq!(pins(&s, hash), 0);
}

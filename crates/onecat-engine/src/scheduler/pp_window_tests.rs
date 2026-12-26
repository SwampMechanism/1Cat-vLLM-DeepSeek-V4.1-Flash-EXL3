// SPDX-License-Identifier: Apache-2.0
//! CPU scheduler contract for PP-local MLA windows. No runner or tokenizer required.

use onecat_kv::{CheckpointTier, HybridCheckpointLevel, PagedKvPool};
use onecat_models::deepseek_v41::DSPARK_CONTEXT_WINDOW;
use onecat_plan::exl3::WINDOW_CHECKPOINTS;
use onecat_vision::RgbImage;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledStep, ScheduledWork};
use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenOutput, VisionImageInput,
};

fn windows(blocks: usize, active: usize, chunk: usize, snapshots: usize) -> ContinuousScheduler {
    let enabled = snapshots > 0;
    ContinuousScheduler::new(
        PagedKvPool::new(blocks, 16, enabled),
        active,
        active,
        chunk,
        65_536,
        enabled,
        0,
        0,
        Vec::new(),
    )
    .with_pp_stages(2)
    .with_prefix_replay(DSPARK_CONTEXT_WINDOW)
    .with_pp_mla_windows(snapshots)
}

fn request(id: u64, len: i32) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            id,
            prompt_tokens: (0..len).collect(),
            sampling: SamplingParams {
                max_tokens: 1,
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

fn commit(s: &mut ContinuousScheduler, step: &ScheduledStep) {
    let _ = s.commit_step_fast(step, &vec![7; step.seqs.len()]);
}

#[cfg(any(feature = "pp-fair-turns", feature = "pp-cold-pipe"))]
#[path = "pp_turn_tests.rs"]
mod pp_turn_tests;

#[path = "pp_policy_tests.rs"]
mod policy_tests;

#[path = "pp_window_turnover_tests.rs"]
mod turnover_tests;

#[cfg(feature = "pp-dspark-tail")]
#[path = "pp_draft_tail_tests.rs"]
mod draft_tail_tests;

fn pins(s: &ContinuousScheduler, hash: u64) -> u32 {
    let hc = s.hybrid_cache.as_ref().unwrap();
    hc.get(hash).unwrap().ref_count
}

fn prime(s: &mut ContinuousScheduler, id: u64, len: i32) {
    let (req, _rx) = request(id, len);
    s.enqueue(req);
    while s.has_work() {
        let step = next(s);
        commit(s, &step);
    }
}

#[cfg(feature = "pp-isolated-rows")]
#[test]
fn isolated_prompts_keep_solo_chunks_and_rotate_without_starving_decode() {
    for b in 1..=4 {
        let mut s = windows(4096, b, 128, WINDOW_CHECKPOINTS);
        let mut clients = Vec::new();
        for i in 0..b {
            let (mut q, rx) = request(100 + i as u64, 400);
            q.prompt_tokens[0] = 700 + i as i32;
            q.sampling.max_tokens = 8;
            clients.push(rx);
            s.enqueue(q);
        }
        let mut starts = vec![Vec::new(); b];
        let mut first_pass = Vec::new();
        let mut turns = 0;
        while s.has_work() {
            let step = next(&mut s);
            turns += 1;
            assert!(turns < 64);
            if !step.input.is_pure_decode {
                assert_eq!(step.seqs.len(), 1);
                let i = (step.seqs[0].seq_id - 100) as usize;
                if starts[i].is_empty() {
                    first_pass.push(i);
                }
                starts[i].push(step.input.positions[0]);
            }
            commit(&mut s, &step);
        }
        assert_eq!(first_pass, (0..b).collect::<Vec<_>>());
        assert!(starts.iter().all(|v| v == &[0, 128, 256, 272]));
    }
}

#[test]
fn pp_window_endpoint_is_before_the_entire_replay_suffix() {
    let s = windows(4096, 1, 4096, WINDOW_CHECKPOINTS);
    for len in [1usize, 128, 143, 144, 145, 159, 160, 384, 385, 32_783] {
        let end = len.saturating_sub(128) / 16 * 16;
        let (targets, periodic, splits) = s.plan_hybrid_checkpoints(len, 16, 0, &[32, end + 16]);
        assert!(splits.iter().all(|&t| t <= end && targets.contains(&t)));
        assert_eq!(targets.last().copied().unwrap_or(0), end);
        for t in targets {
            assert!(t > 0 && t.is_multiple_of(16) && t <= end);
        }
        assert!(periodic.iter().all(|&t| t < end));
    }
    let mut s = s.with_prefix_replay(1);
    let (req, _rx) = request(1, 32);
    s.enqueue(req);
    let step = next(&mut s);
    assert_eq!(step.input.seq_lens, [16]);
    assert_eq!(step.save_gdn_copies, [(0, 0)]);
}

#[test]
fn fresh_and_recycled_slots_reset_before_seeding_and_restoring() {
    let mut s = windows(128, 1, 4096, WINDOW_CHECKPOINTS);
    let (req, _rx) = request(1, 385);
    s.enqueue(req);
    let first = next(&mut s);
    assert_eq!(first.input.reset_state_slots, [0]);
    assert_eq!(first.input.seq_lens, [256]);
    assert!(first.input.logit_token_indices.is_empty());
    assert!(first.restore_gdn_copies.is_empty());
    assert_eq!(first.save_gdn_copies, [(0, 0)]);
    assert!(!s.pp_prompt_tail_visible(&first.seqs[0]));
    assert!(s.hybrid_cache.as_ref().unwrap().is_empty());
    assert_eq!(s.l1_cached_blocks(), 0);
    commit(&mut s, &first);
    let tail = next(&mut s);
    assert_eq!(tail.input.num_tokens, 129);
    assert!(tail.input.reset_state_slots.is_empty());
    assert!(tail.save_gdn_copies.is_empty());
    commit(&mut s, &tail);
    assert_eq!(s.l1_cached_blocks(), 16);

    let (mut req, _rx) = request(2, 416);
    req.sampling.max_tokens = 2;
    s.enqueue(req);
    let hit = next(&mut s);
    assert_eq!(hit.released_gdn_slots, [0]);
    assert_eq!(hit.input.reset_state_slots, [0]);
    assert_eq!(hit.input.engram_prefix_seeds, [[253, 254, 255]]);
    assert_eq!(hit.input.positions[0], 256);
    assert_eq!(hit.input.seq_lens, [288]);
    assert_eq!(hit.restore_gdn_copies, [(0, 0)]);
    assert_eq!(hit.save_gdn_copies, [(0, 1)]);
    let pinned = hit.pinned_restore_hashes[0];
    assert_eq!(pins(&s, pinned), 1);
    commit(&mut s, &hit);
    assert_eq!(pins(&s, pinned), 0);
    let tail = next(&mut s);
    assert_eq!(tail.input.num_tokens, 128);
    assert!(tail.input.reset_state_slots.is_empty());
    assert!(tail.restore_gdn_copies.is_empty());
    commit(&mut s, &tail);
    let decode = next(&mut s);
    assert!(decode.input.is_pure_decode);
    assert!(decode.restore_gdn_copies.is_empty() && decode.save_gdn_copies.is_empty());
    commit(&mut s, &decode);
    assert_eq!(s.l1_cached_blocks(), 18);
}

#[test]
fn joint_lookup_skips_a_too_deep_or_evicted_snapshot_and_recycles_aborts() {
    let mut s = windows(128, 1, 4096, WINDOW_CHECKPOINTS);
    prime(&mut s, 1, 384); // 256
    prime(&mut s, 2, 416); // 288
    let (req, _rx) = request(3, 415); // can reuse <=272; no snapshot there
    s.enqueue(req);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 256);
    assert_eq!(hit.restore_gdn_copies, [(0, 0)]);
    assert_eq!(hit.input.seq_lens, [272]);
    assert_eq!(hit.save_gdn_copies, [(0, 2)]);
    s.commit_aborted_step(&hit);
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.free_gdn_slots(), WINDOW_CHECKPOINTS - 2);
    assert_eq!(hc.get(hit.pinned_restore_hashes[0]).unwrap().ref_count, 0);

    let (req, _rx) = request(4, 416);
    let hashes = s.kv_pool.peek_prefix_hashes(&req.prompt_tokens);
    assert_eq!(hashes.len(), 18);
    let hc = s.hybrid_cache.as_mut().unwrap();
    assert!(hc.invalidate_hash(hashes[17]).is_some());
    s.enqueue(req);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 256);
    assert_eq!(hit.restore_gdn_copies, [(0, 0)]);
    s.commit_aborted_step(&hit);
    // Physical eviction must invalidate the remaining snapshot too.
    let (id, slot, ..) = s.alloc_temp_embed_seq(128 * 16).unwrap();
    s.free_temp_embed_seq(id, slot);
    assert!(s.hybrid_cache.as_ref().unwrap().is_empty());
    let (req, _rx) = request(5, 416);
    s.enqueue(req);
    let cold = next(&mut s);
    assert_eq!(cold.input.positions[0], 0);
    assert_eq!(cold.input.reset_state_slots, [0]);
    assert!(cold.restore_gdn_copies.is_empty());
}

#[test]
fn preemption_releases_the_pin_and_readmission_cannot_overwrite_its_source() {
    let mut s = windows(128, 1, 4096, 1);
    prime(&mut s, 1, 384);
    let (req, _rx) = request(2, 416);
    s.enqueue(req);
    s.admit_waiting();
    let (_, hash) = s.running[0].pending_gdn_restore.unwrap();
    assert_eq!(pins(&s, hash), 1);
    s.preempt_running_at(0);
    assert_eq!(pins(&s, hash), 0);
    let retry = next(&mut s);
    assert_eq!(retry.input.positions[0], 256);
    assert_eq!(retry.input.reset_state_slots, [0]);
    assert_eq!(retry.restore_gdn_copies, [(0, 0)]);
    assert!(retry.save_gdn_copies.is_empty());
    commit(&mut s, &retry);
    assert_eq!(s.l1_cached_blocks(), 16);
    assert_eq!(pins(&s, hash), 0);
}

#[test]
fn lpm_followers_and_tight_admission_count_only_joint_blocks() {
    // Leave nine available blocks after the release watermark for one decoder.
    let mut s = windows(37, 2, 1024, WINDOW_CHECKPOINTS);
    let (mut leader, _rx1) = request(1, 416);
    leader.sampling.max_tokens = 2;
    let (mut follower, _rx2) = request(2, 416);
    follower.prefix_leader_id = Some(1);
    s.enqueue(leader);
    s.enqueue(follower);
    let save = next(&mut s);
    assert_eq!(save.input.num_seqs, 1);
    assert!(s.is_waiting_on_prefix_leader(&s.waiting[0]));
    commit(&mut s, &save);
    assert!(!s.is_waiting_on_prefix_leader(&s.waiting[0]));
    let tails = next(&mut s);
    assert_eq!(tails.input.reset_state_slots, [1]);
    assert_eq!(tails.restore_gdn_copies, [(0, 1)]);
    if cfg!(feature = "pp-isolated-rows") {
        // The follower receives the same 288-token checkpoint, but its
        // replay must not be concatenated to the leader's replay.
        assert_eq!(tails.input.query_start_loc, [0, 128]);
        assert_eq!(tails.seqs[0].seq_id, 2);
        commit(&mut s, &tails);
        let leader_tail = next(&mut s);
        assert_eq!(leader_tail.input.query_start_loc, [0, 128]);
        assert_eq!(leader_tail.seqs[0].seq_id, 1);
        assert!(leader_tail.input.reset_state_slots.is_empty());
        assert!(leader_tail.restore_gdn_copies.is_empty());
        commit(&mut s, &leader_tail);
    } else {
        assert_eq!(tails.input.query_start_loc, [0, 128, 256]);
        commit(&mut s, &tails);
    }
    // The leader pins 26 blocks; the watermark reserves two. Nine remaining
    // blocks fit a shared 8-block tail but not a cold 24-block prompt.
    assert_eq!(s.kv_blocks_free(), 11);
    let (short, _rx3) = request(3, 384);
    let (same, _rx4) = request(4, 416);
    assert!(!s.can_admit_request(&short));
    assert!(s.can_admit_request(&same));
    s.enqueue(short);
    s.enqueue(same);
    assert_eq!(s.select_next_waiting_idx(), Some(1));
}

#[test]
fn radix_only_match_neither_wins_lpm_nor_bypasses_a_queued_leader() {
    let mut s = windows(128, 1, 4096, WINDOW_CHECKPOINTS);
    prime(&mut s, 1, 416); // only checkpoint at 288, beyond the next prompt's 256 cap
    let (mut cold, _rx2) = request(2, 384);
    cold.prompt_tokens[0] = 99;
    let (leader, _rx3) = request(3, 384);
    let (mut follower, _rx4) = request(4, 384);
    follower.prefix_leader_id = Some(3);
    s.enqueue(cold);
    s.enqueue(leader);
    s.enqueue(follower);
    assert!(s.is_waiting_on_prefix_leader(&s.waiting[2]));
    assert_eq!(s.select_next_waiting_idx(), Some(0));
    let (warm, _rx5) = request(5, 416);
    s.enqueue(warm);
    assert_eq!(s.select_next_waiting_idx(), Some(3));
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 288);
    assert_eq!(hit.restore_gdn_copies, [(0, 0)]);
}

#[test]
fn rolling_pp_reserves_one_ahead_and_drains_before_prefix_publication() {
    let mut s = windows(1024, 4, 1024, WINDOW_CHECKPOINTS);
    let (req, _rx) = request(1, 4225);
    s.enqueue(req);
    let mut head = next(&mut s);
    assert_eq!(head.input.reset_state_slots, [0]);
    for start in [1024, 2048, 3072] {
        let tail = s.reserve_pp_successor(&head).unwrap();
        assert_eq!(tail.input.num_tokens, 1024);
        assert_eq!(tail.input.positions[0], start);
        assert_eq!(
            tail.input.engram_prefix_seeds,
            [[start - 3, start - 2, start - 1]]
        );
        assert!(tail.input.reset_state_slots.is_empty());
        assert!(tail.input.logit_token_indices.is_empty());
        assert!(tail.input.block_table.starts_with(&head.input.block_table));
        assert_eq!(s.running[0].prompt_processed, start as usize - 1024);
        assert_eq!(s.running[0].kv_len, start as usize + 1024);
        assert!(s.reserve_pp_successor(&head).is_none());
        assert_eq!(s.ack_pp_predecessor(&head, &tail).unwrap(), 1024);
        assert!(s.ack_pp_predecessor(&head, &tail).is_err());
        assert_eq!(s.l1_cached_blocks(), 0);
        head = tail;
    }
    assert_eq!(head.save_gdn_copies.len(), 1);
    assert!(s.reserve_pp_successor(&head).is_none());
    assert_eq!(s.commit_step_fast(&head, &[]).0.prefill_tokens, 1024);
    assert_eq!(s.l1_cached_blocks(), 256);
    let output = next(&mut s);
    assert_eq!(output.input.num_tokens, 129);
    assert_eq!(output.input.logit_token_indices, [128]);
    commit(&mut s, &output);
    let (retry, _rx2) = request(2, 4225);
    s.enqueue(retry);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 4096);
    assert_eq!(hit.restore_gdn_copies.len(), 1);
    assert!(!s.pp_can_look_ahead(&hit));
}

#[test]
fn rolling_pp_crosses_both_periodic_saves_and_drains_at_replay() {
    for chunk in [256, 512, 1024] {
        let mut s = windows(1087, 4, chunk, WINDOW_CHECKPOINTS); // exact KV capacity
        let (req, _rx) = request(1, 17_386);
        s.enqueue(req);
        let mut frame = next(&mut s);
        assert_eq!(s.running[0].checkpoint_targets, [8192, 16_384, 17_248]);
        let mut tokens = 0usize;
        for end in (chunk..17_248).step_by(chunk) {
            assert_eq!(frame.input.seq_lens, [end as i32]);
            assert_eq!(frame.input.positions[0], tokens as i32);
            assert!(frame.input.logit_token_indices.is_empty());
            let successor = s.reserve_pp_successor(&frame).unwrap();
            assert!(s.reserve_pp_successor(&successor).is_none());
            assert_eq!(s.running[0].prompt_processed, tokens);
            assert_eq!(s.l1_cached_blocks(), tokens / 8192 * 512);
            if end.is_multiple_of(8192) {
                let (_, at, slot, hash, tier) = frame.pending_gdn_saves[0];
                assert_eq!((at, tier), (end, CheckpointTier::Periodic));
                assert!(!s.hybrid_cache.as_ref().unwrap().contains(hash));
                assert!(
                    successor
                        .save_gdn_copies
                        .iter()
                        .all(|&(_, dst)| dst != slot)
                );
            }
            tokens += s.ack_pp_predecessor(&frame, &successor).unwrap();
            assert_eq!(tokens, end);
            assert_eq!(s.l1_cached_blocks(), end / 8192 * 512);
            assert_eq!(
                s.hybrid_cache.as_ref().unwrap().periodic_count(),
                end / 8192
            );
            assert_eq!(
                s.kv_pool.block_table(1),
                Some(successor.input.block_table.as_slice())
            );
            frame = successor;
        }
        assert_eq!(frame.input.num_tokens, (17_248 % chunk) as i32);
        assert_eq!(frame.input.seq_lens, [17_248]);
        assert!(!s.pp_prompt_tail_visible(&frame.seqs[0]));
        assert!(s.reserve_pp_successor(&frame).is_none());
        let endpoint = frame.save_gdn_copies[0].1;
        let (stats, emitted) = s.commit_step_fast(&frame, &[]);
        assert!(emitted.is_empty());
        tokens += stats.prefill_tokens;
        assert_eq!(tokens, 17_248);
        let hc = s.hybrid_cache.as_ref().unwrap();
        assert_eq!((hc.periodic_count(), hc.endpoint_count()), (2, 1));
        assert_eq!(hc.len() + hc.free_gdn_slots(), WINDOW_CHECKPOINTS);

        let output = next(&mut s);
        assert_eq!(output.input.num_tokens, 138);
        assert_eq!(output.input.logit_token_indices, [137]);
        let (stats, emitted) = s.commit_step_fast(&output, &[7]);
        assert_eq!(emitted.len(), 1);
        assert_eq!(tokens + stats.prefill_tokens, 17_386);
        assert_eq!(s.prefix_cache_total_prompt_tokens(), 17_386);
        assert_eq!(s.l1_cached_blocks(), 17_248 / 16);
        let (retry, _rx2) = request(2, 17_386);
        s.enqueue(retry);
        let hit = next(&mut s);
        assert_eq!(hit.input.positions[0], 17_248);
        assert_eq!(hit.restore_gdn_copies[0].0, endpoint);
        assert_eq!(s.prefix_cache_hit_tokens(), 17_248);
    }
}

fn first_8k_save(s: &mut ContinuousScheduler) -> ScheduledStep {
    for _ in 0..7 {
        let step = next(s);
        commit(s, &step);
    }
    let save = next(s);
    assert_eq!(save.input.seq_lens, [8192]);
    assert_eq!(save.pending_gdn_saves[0].4, CheckpointTier::Periodic);
    save
}

#[test]
fn rolling_pp_drains_before_canonicalizing_even_one_radix_only_page() {
    let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
    prime(&mut s, 1, 384); // window at 256; only the first page will match
    let (mut req, _rx) = request(2, 12_288);
    req.prompt_tokens[16] = 99;
    assert_eq!(s.kv_pool.match_prompt_prefix_blocks(&req.prompt_tokens), 1);
    s.enqueue(req);
    let save = first_8k_save(&mut s);
    assert_eq!(s.prefix_cache_hit_tokens(), 0);
    assert!(s.reserve_pp_successor(&save).is_none());
    assert_eq!(s.kv_pool.seq_len(2), 8192);
    commit(&mut s, &save);
    let after = next(&mut s);
    assert_ne!(after.input.block_table[0], save.input.block_table[0]);
    assert_eq!(after.input.positions[0], 8192);
}

fn image(at: usize, len: usize, hash: u64) -> VisionImageInput {
    VisionImageInput::new(RgbImage::solid(32, 32, [1, 2, 3]).unwrap(), hash, at, len)
}

#[test]
fn rolling_pp_drains_before_each_image_and_resumes_only_on_text_pairs() {
    let mut s = windows(1024, 1, 1024, 0);
    let (mut req, _rx) = request(1, 9344);
    // Exact boundary, split image, then a single patch at the last row of a chunk.
    req.vision_images = vec![image(2048, 2048, 11), image(7167, 1, 22)];
    s.enqueue(req);
    let mut head = next(&mut s);
    for block in 0..9 {
        let start = block * 1024;
        assert_eq!(head.input.positions[0], start as i32);
        let rows = &head.input.vision_inputs;
        assert_eq!(!rows.is_empty(), matches!(block, 2 | 3 | 6));
        if matches!(block, 2 | 3) {
            assert_eq!(rows[0].content_hash, 11);
            let mapped = &rows[0].step_token_positions;
            assert_eq!(mapped.iter().filter(|&&p| p >= 0).count(), 1024);
            assert_eq!(mapped[start - 2048], 0);
        } else if block == 6 {
            assert_eq!(rows[0].step_token_positions, [1023]);
        }
        let roll = matches!(block, 0 | 4 | 7);
        assert_eq!(s.pp_can_look_ahead(&head), roll);
        if let Some(tail) = s.reserve_pp_successor(&head) {
            assert!(roll && tail.input.vision_inputs.is_empty());
            assert_eq!(s.ack_pp_predecessor(&head, &tail).unwrap(), 1024);
            head = tail;
        } else {
            assert!(!roll);
            assert_eq!(s.running[0].prompt_processed, start);
            assert_eq!(s.running[0].kv_len, start + 1024);
            assert_eq!(s.kv_pool.seq_len(1), start + 1024);
            commit(&mut s, &head);
            head = next(&mut s);
        }
    }
    assert_eq!(head.input.num_tokens, 128);
    assert_eq!(head.input.logit_token_indices, [127]);
    commit(&mut s, &head);
}

#[test]
fn rolling_pp_uses_the_checkpoint_cut_not_the_nominal_budget_before_vision() {
    let mut s = windows(1024, 1, 768, WINDOW_CHECKPOINTS);
    let (mut req, _rx) = request(1, 12_288);
    req.vision_images.push(image(8192, 512, 11));
    s.enqueue(req);
    for _ in 0..9 {
        let step = next(&mut s);
        commit(&mut s, &step);
    }
    let head = next(&mut s);
    assert_eq!(head.input.seq_lens, [7680]);
    let save = s.reserve_pp_successor(&head).unwrap();
    assert_eq!(save.input.num_tokens, 512);
    assert!(save.input.vision_inputs.is_empty());
    s.ack_pp_predecessor(&head, &save).unwrap();
    assert!(s.reserve_pp_successor(&save).is_none());
    commit(&mut s, &save);
    let visual = next(&mut s);
    assert_eq!(visual.input.positions[0], 8192);
    assert_eq!(visual.input.vision_inputs.len(), 1);
}

#[test]
fn rolling_pp_publishes_image_keys_at_periodic_saves_and_restores_a_text_suffix() {
    let mut s = windows(2048, 1, 1024, WINDOW_CHECKPOINTS);
    let (mut req, _rx) = request(1, 12_416);
    req.vision_images.push(image(0, 1024, 11));
    s.enqueue(req);
    let first = next(&mut s);
    assert!(!s.pp_can_look_ahead(&first));
    commit(&mut s, &first);
    let mut head = next(&mut s);
    for start in (2048..12_288).step_by(1024) {
        let tail = s.reserve_pp_successor(&head).unwrap();
        assert_eq!(tail.input.positions[0], start);
        if start == 8192 {
            assert_eq!(head.pending_gdn_saves[0].4, CheckpointTier::Periodic);
        }
        s.ack_pp_predecessor(&head, &tail).unwrap();
        head = tail;
    }
    commit(&mut s, &head);
    let last = next(&mut s);
    commit(&mut s, &last);
    let (mut retry, _rx2) = request(2, 17_408);
    retry.vision_images.push(image(0, 1024, 11));
    s.enqueue(retry);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 12_288);
    assert!(hit.input.vision_inputs.is_empty());
    assert_eq!(hit.restore_gdn_copies.len(), 1);
    assert!(!s.pp_can_look_ahead(&hit));
    commit(&mut s, &hit);
    let head = next(&mut s);
    assert!(s.pp_can_look_ahead(&head));
    s.commit_aborted_step(&head);
    let (mut different, _rx3) = request(3, 12_416);
    different.vision_images.push(image(0, 1024, 22));
    s.enqueue(different);
    let cold = next(&mut s);
    assert_eq!(cold.input.positions[0], 0);
    assert_eq!(cold.input.vision_inputs[0].content_hash, 22);
}

#[test]
fn rolling_pp_detects_radix_only_image_pages_before_the_successor_owns_them() {
    let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
    let (mut warm, _rx) = request(1, 384);
    warm.vision_images.push(image(0, 4, 11));
    s.enqueue(warm);
    while s.has_work() {
        let step = next(&mut s);
        commit(&mut s, &step);
    }
    let (mut req, _rx2) = request(2, 12_288);
    req.vision_images.push(image(0, 4, 11));
    req.prompt_tokens[16] = 99; // only the first page matches, with no restorable window
    assert_eq!(s.kv_pool.match_prompt_prefix_blocks(&req.prompt_tokens), 0);
    s.enqueue(req);
    let save = first_8k_save(&mut s);
    assert_eq!(s.prefix_cache_hit_tokens(), 0);
    assert!(s.reserve_pp_successor(&save).is_none());
    assert_eq!(s.kv_pool.seq_len(2), 8192);
    commit(&mut s, &save);
    let after = next(&mut s);
    assert_ne!(after.input.block_table[0], save.input.block_table[0]);
    assert!(s.pp_can_look_ahead(&after));
}

#[test]
fn rolling_pp_cannot_cross_a_save_when_l1_publication_is_disabled() {
    let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
    s.kv_pool = PagedKvPool::new(1024, 16, false);
    let (req, _rx) = request(1, 12_288);
    s.enqueue(req);
    let save = first_8k_save(&mut s);
    assert!(s.reserve_pp_successor(&save).is_none());
    commit(&mut s, &save);
    assert_eq!(s.l1_cached_blocks(), 0);
    assert_eq!(
        s.hybrid_cache.as_ref().unwrap().free_gdn_slots(),
        WINDOW_CHECKPOINTS
    );
}

#[test]
fn rolling_pp_adjacent_saves_keep_only_acknowledged_slots_on_cancel() {
    for len in [8576, 8577] {
        for abort_tail in [false, true] {
            let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
            let (req, _rx) = request(1, len);
            let cancel = req.cancel.clone();
            s.enqueue(req);
            let save = first_8k_save(&mut s);
            let tail = s.reserve_pp_successor(&save).unwrap();
            assert_eq!(tail.input.seq_lens, [8448]);
            assert_ne!(save.save_gdn_copies, tail.save_gdn_copies);
            assert_eq!(s.ack_pp_predecessor(&save, &tail).unwrap(), 1024);
            assert_eq!(s.l1_cached_blocks(), 8192 / 16);
            let (end, expected_slot) = if abort_tail {
                cancel.cancel();
                // Only the outstanding frame can be rolled back after ACK(8192).
                assert_eq!(s.commit_aborted_step(&tail), [1]);
                (8192, save.save_gdn_copies[0].1)
            } else {
                commit(&mut s, &tail);
                let output = next(&mut s);
                assert_eq!(output.input.num_tokens, len - 8448);
                commit(&mut s, &output);
                (8448, tail.save_gdn_copies[0].1)
            };
            let hc = s.hybrid_cache.as_ref().unwrap();
            assert_eq!(hc.len() + hc.free_gdn_slots(), WINDOW_CHECKPOINTS);
            assert_eq!(s.running_count(), 0);
            let (mut retry, _rx2) = request(2, len);
            retry.prompt_tokens[8448] = 99;
            s.enqueue(retry);
            let hit = next(&mut s);
            assert_eq!(hit.input.positions[0], end);
            assert_eq!(hit.restore_gdn_copies[0].0, expected_slot);
        }
    }
}

#[test]
fn rolling_pp_drains_before_adjacent_saves_compete_for_the_last_slot() {
    // Retain all seven linear parents as endpoints for this slot-pressure case.
    // The default release policy would evict a Superseded parent first.
    let mut s =
        windows(1024, 1, 1024, 8).with_hybrid_checkpoint_level(HybridCheckpointLevel::Chunked);
    for id in 1..=7 {
        prime(&mut s, id, 128 + 16 * id as i32);
    }
    let (mut req, _rx) = request(8, 9184);
    req.prompt_tokens[0] = 99;
    s.enqueue(req);
    let save = first_8k_save(&mut s);
    assert_eq!(s.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);
    assert!(s.reserve_pp_successor(&save).is_none());
    commit(&mut s, &save);
    let replay = next(&mut s);
    assert_eq!(replay.input.seq_lens, [9056]);
    // T21 reserves an interior checkpoint only at >=16 slots. Stock #1980
    // reserves one already at eight slots and a single active sequence.
    let agent = cfg!(feature = "pp-agent-cache");
    if agent {
        assert_eq!(replay.save_gdn_copies, save.save_gdn_copies);
    } else {
        assert_ne!(replay.save_gdn_copies[0].1, save.save_gdn_copies[0].1);
    }
    commit(&mut s, &replay);
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.contains(save.pending_gdn_saves[0].3), !agent);
    assert_eq!(
        (hc.periodic_count(), hc.endpoint_count()),
        if agent { (0, 8) } else { (1, 7) }
    );
}

#[test]
fn rolling_pp_cancel_after_periodic_reservation_releases_only_on_drain() {
    let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
    let (req, rx) = request(1, 12_288);
    s.enqueue(req);
    let save = first_8k_save(&mut s);
    let successor = s.reserve_pp_successor(&save).unwrap();
    drop(rx);
    assert_eq!(s.ack_pp_predecessor(&save, &successor).unwrap(), 1024);
    assert!(s.ack_pp_predecessor(&save, &successor).is_err());
    assert_eq!(s.running_count(), 1);
    assert_eq!(s.kv_pool.seq_len(1), 9216);
    assert_eq!(s.l1_cached_blocks(), 512);
    assert!(s.reserve_pp_successor(&successor).is_none());
    assert_eq!(s.commit_step_fast(&successor, &[]).0.prefill_tokens, 1024);
    assert_eq!(s.running_count(), 0);
    assert_eq!(s.kv_pool.free_blocks(), 1024);
    let (retry, _rx2) = request(2, 12_288);
    s.enqueue(retry);
    let hit = next(&mut s);
    assert_eq!(hit.input.positions[0], 8192);
    assert_eq!(hit.restore_gdn_copies[0].0, save.save_gdn_copies[0].1);
    assert!(!s.pp_can_look_ahead(&hit)); // restore pin, despite a long suffix
}

#[test]
fn cancelled_pp_window_keeps_its_slot_through_the_last_ack() {
    let mut s = windows(1024, 1, 1024, WINDOW_CHECKPOINTS);
    let (req, rx) = request(1, 6401);
    s.enqueue(req);
    let first = next(&mut s);
    let second = s.reserve_pp_successor(&first).unwrap();
    drop(rx);
    s.ack_pp_predecessor(&first, &second).unwrap();
    assert_eq!(s.running_count(), 1);
    assert!(!s.pp_can_look_ahead(&second));
    assert_eq!(s.commit_step_fast(&second, &[]).0.prefill_tokens, 1024);
    assert_eq!(s.running_count(), 0);
    assert_eq!(s.l1_cached_blocks(), 0);
    assert_eq!(s.kv_pool.free_blocks(), 1024);
}

#[test]
fn rolling_pp_never_steals_a_draft_tail_or_a_waiters_turn() {
    for (chunk, len, snapshots, allowed) in [
        (1024, 2175, 0, false),
        (1024, 2176, 0, true),
        (1024, 2177, 0, true),
        (1025, 2176, 0, true), // C2 rounds the nonfinal chunk down to 1024
        (1024, 2175, WINDOW_CHECKPOINTS, true), // replay at 2032 leaves 143
    ] {
        let mut s = windows(1024, 1, chunk, snapshots);
        let (req, _rx) = request(1, len);
        s.enqueue(req);
        let first = next(&mut s);
        assert_eq!(s.pp_can_look_ahead(&first), allowed);
        let (other, _other_rx) = request(2, 25);
        s.enqueue(other);
        assert!(s.reserve_pp_successor(&first).is_none());
    }
}

#[test]
fn short_fallback_odd_budget_and_peer_split_respect_replay() {
    let mut s = windows(128, 2, 63, WINDOW_CHECKPOINTS);
    let (a, _rx1) = request(1, 321);
    let (b, _rx2) = request(2, 464);
    s.enqueue(a);
    s.enqueue(b);
    let first = next(&mut s);
    assert_eq!(first.input.seq_lens, [62]);
    assert_eq!(s.running[0].checkpoint_targets, [192]);
    assert!(s.running[1].checkpoint_targets.iter().all(|&t| t <= 336));

    for (len, slots) in [(143, WINDOW_CHECKPOINTS), (416, 0)] {
        let mut s = windows(128, 1, 1024, slots);
        prime(&mut s, 1, len);
        let (req, _rx) = request(2, len);
        s.enqueue(req);
        let step = next(&mut s);
        assert_eq!(step.input.num_tokens, len);
        assert_eq!(step.input.reset_state_slots, [0]);
        assert!(step.restore_gdn_copies.is_empty() && step.save_gdn_copies.is_empty());
        assert_eq!(s.prefix_cache_hit_tokens(), 0);
    }
}

// SPDX-License-Identifier: Apache-2.0
//! CPU-only checks against the real PP scheduler, without a stage pool.

use std::sync::Arc;

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::*;
use crate::pp_worker::adaptive_verify::{PrefetchedVerifyResult, resolve_dspark_verify_k};
use crate::request::{GenerateRequest, SamplingParams, TokenMaskProvider, TokenOutput};
use crate::scheduler::ScheduledWork;

fn next(s: &mut ContinuousScheduler) -> ScheduledStep {
    let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
        panic!("expected PP scheduler step");
    };
    step
}

pub(in crate::pp_worker) fn decode(
    b: usize,
) -> (
    ContinuousScheduler,
    ScheduledStep,
    Vec<mpsc::UnboundedReceiver<TokenOutput>>,
) {
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(64, 16, false),
        b,
        b,
        256,
        256,
        false,
        0,
        0,
        vec![1, 128805],
    );
    let mut clients = Vec::new();
    for i in 0..b {
        let (tx, rx) = mpsc::unbounded_channel();
        clients.push(rx);
        s.enqueue(GenerateRequest {
            id: 100 + i as u64,
            prompt_tokens: vec![2; 13],
            sampling: SamplingParams {
                seed: [0, u64::MAX, 41, 42][i],
                temperature: 0.8,
                top_k: if i == 0 { 2 } else { 64 },
                top_p: 0.95,
                min_p: 0.01,
                stop_token_ids: vec![8],
                ..Default::default()
            },
            lora_adapter: None,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            token_mask: None,
            prefix_leader_id: None,
            cancel: Default::default(),
            tx,
        });
    }
    let prompt = next(&mut s);
    assert_eq!(prompt.seqs.len(), b);
    let _ = s.commit_step_fast(&prompt, &vec![2; b]);
    // These are decode tests: start every row at exactly one generated token.
    // The production isolated prefill schedule is tested in pp_window_tests.
    let mut s = s.with_pp_mla_windows(0);
    let step = next(&mut s);
    (s, step, clients)
}

pub(in crate::pp_worker) fn wire(d: &ScheduledStep) -> PpStepWire {
    let rows = &d.seqs;
    PpStepWire {
        input: d.input.clone(),
        restore_gdn_copies: vec![],
        save_gdn_copies: vec![],
        graph_bucket: Some(rows.len()),
        temperatures: rows.iter().map(|m| m.sampling.temperature).collect(),
        top_ks: rows.iter().map(|m| m.sampling.top_k).collect(),
        top_ps: rows.iter().map(|m| m.sampling.top_p).collect(),
        min_ps: rows.iter().map(|m| m.sampling.min_p).collect(),
        repetition_penalties: vec![1.0; rows.len()],
        presence_penalties: vec![0.0; rows.len()],
        frequency_penalties: vec![0.0; rows.len()],
        penalty_csr: None,
        logit_bias: vec![],
        token_mask_bitmasks: vec![],
        want_logprobs: vec![],
        top_logprobs: vec![],
        all_greedy: false,
        seeds: rows.iter().map(|m| m.seed).collect(),
        step_offset: 0,
    }
}

/// A single greedy verify crossing the 16-token page boundary, as seen by PP1.
pub(in crate::pp_worker) fn greedy_frame(k: usize) -> crate::pp_worker::wire::PpWireFrame {
    use crate::pp_worker::wire::{PpWireFrame, STEP_MODE_VERIFY6_DSPARK};
    let (_, scheduled, _clients) = decode(1);
    let mut step = wire(&scheduled);
    step.all_greedy = true;
    step.temperatures = vec![0.0];
    let x = &mut step.input;
    let (pos, tok) = (x.positions[0], x.token_ids[0]);
    let mut slot = SpecSlotState {
        pending_drafts: Some((pos, tok, [21, 22, 23, 24, 25])),
        ..Default::default()
    };
    x.is_pure_decode = false;
    x.positions.clear();
    x.token_ids.clear();
    x.max_kv_len = slot
        .append_verify_row(pos, tok, k, &mut x.token_ids, &mut x.positions)
        .unwrap();
    x.seq_lens = vec![x.max_kv_len];
    x.num_tokens = k as i32;
    x.max_q_len = k as i32;
    x.query_start_loc = vec![0, k as i32];
    x.logit_token_indices.clear();
    x.reset_state_slots.clear();
    x.max_blocks_per_seq = 2;
    x.block_table = vec![3, 4];
    let f = PpWireFrame {
        mode: STEP_MODE_VERIFY6_DSPARK,
        micro_batch_id: 0,
        commit_slots: x.state_slots.clone(),
        commit_accept_idx: vec![5],
        kv_copy_src: Vec::new(),
        kv_copy_dst: Vec::new(),
        prefix_deltas: Vec::new(),
        proposal_q: Vec::new(),
        step,
    };
    PpWireFrame::decode(&f.encode()).unwrap()
}

#[test]
fn greedy_k6_rollback_index_survives_a_change_of_verify_width() {
    for k in [5, 6] {
        let frame = greedy_frame(k);
        crate::pp_worker::verify_contract::validate_frame(&frame, 4, 64).unwrap();
        assert!(frame.step.is_pure_greedy() && frame.step.temperatures.is_empty());
        assert_eq!(frame.step.input.num_tokens, k as i32);
        assert_eq!(frame.commit_accept_idx, [5]);
    }
}

#[test]
fn projected_rng_and_anchor_match_real_commit_across_pages_and_row_reordering() {
    let tok = Tokenizer::from_bytes(
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"t0":0,"a":2,"b":3,"c":4,"d":5},"unk_token":"t0"}}"#,
    )
    .unwrap();
    let (b, k) = (4, 5);
    let (mut s, mut d, _clients) = decode(b);
    let mut slots = vec![SpecSlotState::default(); b];
    for t in 0..k {
        let shapes = [(0, b / 2, k), (1, b / 2, k)];
        let plan = SampledRound::admit(&wire(&d), &d, &s, k, shapes.into_iter()).unwrap();
        let tokens: Vec<_> = (0..b)
            .map(|i| vec![2 + i as i32; 1 + (t + i) % k])
            .collect();
        let mut seeds = vec![0; b];
        for (i, accepted) in tokens.iter().enumerate() {
            assert!(s.pp_may_continue(&d.seqs[i], accepted));
            let slot = d.input.state_slots[i] as usize;
            seeds[i] = plan.arm(&mut slots[slot], i, accepted.len());
        }
        let stats = s.commit_pp_spec_step_with_widths(&d, &tokens, &vec![k - 1; b], None, &tok);
        assert_eq!(
            stats.mtp_accepted_tokens,
            tokens.iter().map(Vec::len).sum::<usize>()
        );
        s.running.rotate_left(1);
        let after = next(&mut s);
        let actual = wire(&after);
        for (row, meta) in after.seqs.iter().enumerate() {
            let i = d.seqs.iter().position(|m| m.seq_id == meta.seq_id).unwrap();
            assert_eq!(meta.seed, seeds[i]);
            assert_eq!(
                after.input.positions[row],
                d.input.positions[i] + tokens[i].len() as i32
            );
            assert_eq!(after.input.token_ids[row], *tokens[i].last().unwrap());
            let slot = &mut slots[after.input.state_slots[row] as usize];
            slot.confirm_prelaunch_seed(&actual, row).unwrap();
            assert!(slot.prelaunch_seed.is_none());
        }
        d = after;
    }
}

#[test]
fn stable_overlap_keeps_native_geometry_even_as_clients_finish() {
    for b in [4, 3, 2, 1] {
        let (s, d, _clients) = decode(b);
        let k = resolve_dspark_verify_k(b, true);
        let plan = plan_micro_batches(&(0..b).collect::<Vec<_>>(), 2);
        let shapes = plan
            .iter()
            .map(|m| (m.micro_batch_id, m.seq_indices.len(), k));
        let admitted = SampledRound::admit(&wire(&d), &d, &s, k, shapes).is_some();
        assert_eq!(admitted, b == 4);
        if b == 2 {
            assert_eq!(plan.len(), 1);
            assert_eq!(plan[0].seq_indices, [0, 1]);
            assert_eq!(k, 6);
            let split = [(0, 1, 6), (1, 1, 6)];
            assert!(SampledRound::admit(&wire(&d), &d, &s, k, split.into_iter()).is_none());
        }
    }
}

#[test]
fn isolated_rows_keep_original_positions_across_odd_counts_and_partial_carry() {
    for b in 2..=4 {
        let (s, d, _clients) = decode(b);
        let w = wire(&d);
        let plan = verify_slices(&(0..b).collect::<Vec<_>>(), 2, true);
        let shapes: Vec<_> = plan
            .iter()
            .map(|m| {
                (
                    m.seq_indices[0],
                    m.seq_indices.len(),
                    5 + m.seq_indices[0] % 2,
                )
            })
            .collect();
        let eligible = |v: &[(usize, usize, usize)]| {
            SampledRound::admit_rows(&w, &d, &s, v.iter().copied()).is_some()
        };
        assert!(eligible(&shapes));
        assert!(!eligible(&shapes[..b - 1]));
        let mut bad = shapes.clone();
        bad.swap(0, 1);
        assert!(!eligible(&bad));
        for bogus in [(0, 1, 4), (0, 2, 5), (1, 1, 6)] {
            bad = shapes.clone();
            bad[0] = bogus;
            assert!(!eligible(&bad));
        }
    }
    let slices = verify_slices(&[2, 0], 2, true);
    assert_eq!(slices[0].seq_indices, [2]);
    assert_eq!(slices[1].seq_indices, [0]);
}

#[test]
fn bounded_verify_depth_preserves_fifo_and_never_strands_a_carried_row() {
    for n in 1..=4 {
        for carry in 0..=1 {
            for ahead in 0..=usize::from(n > 1) {
                let mut pipe = VerifyWindow::new(true, carry).unwrap();
                let mut sent = (0..carry).collect::<Vec<_>>();
                for i in carry..n {
                    sent.extend(pipe.offer(i));
                }
                assert_eq!(sent.len(), n.min(2));
                for i in 0..n {
                    assert_eq!(sent[i], i);
                    sent.extend(pipe.completed().unwrap());
                    if i == 0 && ahead == 1 {
                        sent.extend(pipe.offer(n));
                    }
                    assert!(sent.len() <= i + 1 + 2);
                }
                pipe.finish(ahead).unwrap();
                assert_eq!(sent, (0..n + ahead).collect::<Vec<_>>());
            }
        }
    }
    assert!(VerifyWindow::<usize>::new(true, 3).is_err());
    assert!(
        VerifyWindow::<usize>::new(true, 0)
            .unwrap()
            .completed()
            .is_err()
    );
    assert!(
        VerifyWindow::<usize>::new(true, 1)
            .unwrap()
            .finish(0)
            .is_err()
    );
}

#[test]
fn only_complete_native_batches_at_the_producing_width() {
    let (s, d, mut clients) = decode(4);
    for (k, mbs) in [(5, [(0, 3, 5), (1, 1, 5)]), (6, [(0, 2, 6), (1, 2, 6)])] {
        assert!(SampledRound::admit(&wire(&d), &d, &s, k, mbs.into_iter()).is_none());
    }
    clients.pop().unwrap().close();
    assert!(!eligible(&s, &d, &wire(&d)));
}

fn eligible(s: &ContinuousScheduler, d: &ScheduledStep, w: &PpStepWire) -> bool {
    SampledRound::admit(w, d, s, 5, [(0, 2, 5), (1, 2, 5)].into_iter()).is_some()
}

#[test]
fn stale_or_stateful_sampling_cannot_launch_even_on_one_bad_row() {
    let (s, mut d, _clients) = decode(4);
    assert!(eligible(&s, &d, &wire(&d)));
    let corrupt: &[fn(&mut PpStepWire)] = &[
        |w| w.step_offset = 1,
        |w| w.seeds[3] ^= 1,
        |w| w.input.reset_state_slots.push(3),
        |w| w.repetition_penalties[3] = 1.1,
        |w| w.presence_penalties[3] = -0.5,
        |w| w.frequency_penalties[3] = 0.1,
        |w| w.penalty_csr = Some(Default::default()),
        |w| w.logit_bias.push(vec![(2, 0.2)]),
        |w| w.token_mask_bitmasks.push(Some(vec![1])),
        |w| w.want_logprobs.push(true),
        |w| w.top_logprobs.push(1),
    ];
    for change in corrupt {
        let mut w = wire(&d);
        change(&mut w);
        assert!(!eligible(&s, &d, &w));
    }
    for k in [-1, 0, 1, 65] {
        d.seqs[3].sampling.top_k = k;
        assert!(!eligible(&s, &d, &wire(&d)));
    }
    d.seqs[3].sampling.top_k = 64;
    struct Dormant;
    impl TokenMaskProvider for Dormant {
        fn allowed_token_mask(&self, _: &str, _: usize) -> Option<Vec<u8>> {
            None
        }
    }
    d.seqs[3].token_mask = Some(Arc::new(Dormant));
    assert!(!eligible(&s, &d, &wire(&d)));
}

#[test]
fn require_two_windows_and_recheck_terminal_tokens_and_late_cancel() {
    let (mut s, mut d, _clients) = decode(4);
    let w = wire(&d);
    d.seqs[3].sampling.max_tokens = 1 + 10;
    s.max_context = 14 + 10;
    assert!(eligible(&s, &d, &w));
    s.max_context -= 1;
    assert!(!eligible(&s, &d, &w));
    s.max_context += 1;
    d.seqs[3].sampling.max_tokens -= 1;
    assert!(!eligible(&s, &d, &w));
    d.seqs[3].sampling.max_tokens += 1;
    d.seqs[3].sampling.stop_strings.push("end".into());
    assert!(!eligible(&s, &d, &w));
    d.seqs[3].sampling.stop_strings.clear();
    assert!(eligible(&s, &d, &w));
    for stop in [1, 128805, 8] {
        assert!(!s.pp_may_continue(&d.seqs[3], &[2, stop, 3]));
    }
    d.seqs[3].cancel.cancel();
    assert!(!s.pp_may_continue(&d.seqs[3], &[2]));
    assert!(!eligible(&s, &d, &w));
}

#[test]
fn drained_seed_is_checked_before_consumption_and_forgotten_on_reuse() {
    let (_s, d, _clients) = decode(4);
    let mut w = wire(&d);
    let mut slot = SpecSlotState {
        prelaunch_seed: Some(d.seqs[0].seed),
        prefetched_result: Some(PrefetchedVerifyResult {
            verify_k: 5,
            expected_pos: d.input.positions[0],
            expected_tok: d.input.token_ids[0],
            accepted_tokens: vec![3],
            new_drafts: None,
        }),
        ..Default::default()
    };
    w.step_offset = 1;
    assert!(slot.confirm_prelaunch_seed(&w, 0).is_err());
    w.step_offset = 0;
    w.seeds[0] ^= 1;
    assert!(slot.confirm_prelaunch_seed(&w, 0).is_err());
    assert!(slot.prefetched_result.is_some());
    slot.clear(); // retire_spec_slot on cancel, preemption or reset
    assert!(slot.prefetched_result.is_none() && slot.prelaunch_seed.is_none());
    slot.confirm_prelaunch_seed(&w, 0).unwrap();
}

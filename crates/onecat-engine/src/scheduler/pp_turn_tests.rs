// SPDX-License-Identifier: Apache-2.0
use super::*;

#[cfg(feature = "pp-cold-pipe")]
#[test]
fn rolling_owner_can_be_second_while_first_keeps_its_page_and_cursor() {
    let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
    let (a, _a_rx) = request(101, 12345);
    let (mut b, b_rx) = request(102, 12345);
    b.prompt_tokens[0] = 77;
    s.enqueue(a);
    s.enqueue(b);
    let first = next(&mut s);
    assert_eq!(first.seqs[0].seq_id, 101);
    commit(&mut s, &first);
    let old_pages = s.kv_pool.block_table(101).unwrap().to_vec();
    let one = next(&mut s);
    assert_eq!(one.seqs[0].seq_id, 102);
    let two = s.reserve_pp_successor(&one).unwrap();
    assert_eq!(two.seqs[0].seq_id, 102);
    assert_eq!(two.input.positions[0], 1024);
    assert_eq!(s.running[1].prompt_processed, 0);
    drop(b_rx);
    s.ack_pp_predecessor(&one, &two).unwrap();
    assert_eq!(s.running[1].prompt_processed, 1024);
    assert!(!s.pp_can_look_ahead(&two));
    assert_eq!(s.kv_pool.block_table(101).unwrap(), old_pages);
    commit(&mut s, &two);
    assert_eq!(s.running_count(), 1);
    let resumed = next(&mut s);
    assert_eq!(resumed.seqs[0].seq_id, 101);
    assert_eq!(resumed.input.positions[0], 1024);
}

#[cfg(feature = "pp-mixed-pair")]
#[test]
fn mixed_pair_keeps_the_decode_owner_and_charges_the_drained_interval_once() {
    use std::time::Duration;
    let mut s = windows(4096, 3, 1024, WINDOW_CHECKPOINTS);
    let (mut a, _a_rx) = request(101, 72);
    a.sampling.max_tokens = 500;
    s.enqueue(a);
    let start = next(&mut s);
    commit(&mut s, &start);
    let pages = s.kv_pool.block_table(101).unwrap().to_vec();
    let (mut b, _b_rx) = request(102, 8192);
    b.prompt_tokens[0] = 77;
    s.enqueue(b);
    let first = next(&mut s);
    assert_eq!(s.pp_prompt_frame_limit(), 2);
    let second = s.reserve_pp_successor(&first).unwrap();
    assert_eq!(s.running[1].prompt_processed, 0);
    s.ack_pp_predecessor(&first, &second).unwrap();
    assert_eq!(s.running[1].prompt_processed, 1024);
    s.observe_pp_turn(&second, Duration::from_millis(900));
    commit(&mut s, &second);
    assert_eq!(s.running[1].prompt_processed, 2048);
    assert_eq!(s.kv_pool.block_table(101).unwrap(), pages);
    for _ in 0..12 {
        let d = next(&mut s);
        assert!(d.input.is_pure_decode);
        assert_eq!(d.seqs[0].seq_id, 101);
        s.observe_pp_turn(&d, Duration::from_millis(30));
        commit(&mut s, &d);
    }
    let third = next(&mut s);
    assert_eq!(third.input.positions[0], 2048);
    assert_eq!(third.seqs[0].seq_id, 102);
    let (z, _z_rx) = request(103, 4096);
    s.enqueue(z);
    assert!(!s.pp_can_look_ahead(&third));
}

#[cfg(feature = "pp-mixed-bridge")]
#[test]
fn mixed_bridge_preserves_prompt_pages_seed_and_one_physical_turn() {
    use std::time::Duration;
    let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
    let (mut a, _a_rx) = request(101, 79);
    a.sampling.temperature = 1.0;
    a.sampling.top_k = 64;
    a.sampling.max_tokens = 4;
    let seed = a.sampling.seed;
    s.enqueue(a);
    let start = next(&mut s);
    commit(&mut s, &start);
    let (mut b, _b_rx) = request(102, 8192);
    b.prompt_tokens[0] = 77;
    s.enqueue(b);
    let one = next(&mut s);
    let two = s.reserve_pp_successor(&one).unwrap();
    let pages = s.kv_pool.block_table(102).unwrap().to_vec();
    let slot = start.input.state_slots[0];
    assert!(s.reserve_pp_bridge(&two, |_, _, _, _, _| false).is_none());
    assert_eq!(s.running[0].kv_len, 79);
    s.running[0].req.sampling.logprobs = true;
    assert!(s.reserve_pp_bridge(&two, |_, _, _, _, _| true).is_none());
    s.running[0].req.sampling.logprobs = false;
    let d = s
        .reserve_pp_bridge(&two, |id, owner, pos, tok, blocks| {
            (id, owner, pos, tok) == (101, slot, 79, 7) && blocks.len() == 5
        })
        .unwrap();
    assert_eq!(
        d.seqs[0].seed,
        crate::engine::sampler::derive_seq_seed(seed, 1)
    );
    assert_eq!(d.input.positions, [79]);
    assert_eq!(s.running[1].prompt_processed, 0);
    s.ack_pp_predecessor(&one, &two).unwrap();
    let tokenizer = tokenizers::Tokenizer::from_bytes(
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0,"b":1},"unk_token":"a"}}"#,
    )
    .unwrap();
    // Delivery trims the last accepted ID. Finishing this row shifts the
    // unacknowledged prompt in the running list, not its slot or cursor.
    let cs = s
        .finish_pp_bridge(
            &d,
            &[vec![0, 1, 0, 1]],
            &[4],
            &tokenizer,
            Duration::from_micros(12345),
        )
        .unwrap();
    assert_eq!(s.scheduler_telemetry().decode_time_us, 12345);
    assert_eq!(s.scheduler_telemetry().prefill_yields, 1);
    assert_eq!(
        (cs.mtp_rounds, cs.decode_tokens, cs.mtp_verified_tokens),
        (1, 3, 4)
    );
    assert_eq!(s.running.len(), 1);
    assert_eq!(s.running[0].prompt_processed, 1024);
    assert_eq!(s.kv_pool.block_table(102).unwrap(), pages);
    s.observe_pp_turn(&two, Duration::from_millis(900));
    commit(&mut s, &two);
    assert_eq!(next(&mut s).input.positions[0], 2048);
}

#[cfg(feature = "pp-mixed-bridge")]
#[test]
fn cancelled_bridge_never_emits_or_releases_the_second_prompt() {
    let tokenizer = tokenizers::Tokenizer::from_bytes(
        br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0,"b":1},"unk_token":"a"}}"#,
    )
    .unwrap();
    for close in [false, true] {
        let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
        let (mut a, mut rx) = request(101, 79);
        a.sampling.temperature = 1.0;
        a.sampling.top_k = 64;
        a.sampling.max_tokens = 50;
        let cancel = a.cancel.clone();
        s.enqueue(a);
        let start = next(&mut s);
        commit(&mut s, &start);
        let (mut b, _b_rx) = request(102, 8192);
        b.prompt_tokens[0] = 77;
        s.enqueue(b);
        let one = next(&mut s);
        let two = s.reserve_pp_successor(&one).unwrap();
        let pages = s.kv_pool.block_table(102).unwrap().to_vec();
        let d = s.reserve_pp_bridge(&two, |_, _, _, _, _| true).unwrap();
        if close {
            rx.close();
        } else {
            cancel.cancel();
        }
        // Even simultaneous cancellation must defer B's release to its ACK.
        two.seqs[0].cancel.cancel();
        s.ack_pp_predecessor(&one, &two).unwrap();
        assert!(
            s.finish_pp_bridge(
                &d,
                &[vec![0, 1]],
                &[4],
                &tokenizer,
                std::time::Duration::from_micros(9000)
            )
            .is_none()
        );
        assert!(rx.try_recv().is_err());
        assert_eq!(s.scheduler_telemetry().decode_time_us, 9000);
        assert!(s.kv_pool.block_table(101).is_none());
        assert_eq!(s.take_released_gdn_slots(), d.input.state_slots);
        assert_eq!(s.kv_pool.block_table(102).unwrap(), pages);
        assert_eq!(s.running[0].prompt_processed, 1024);
        commit(&mut s, &two);
        assert_eq!(s.running_count(), 0);
        assert_eq!(s.take_released_gdn_slots(), two.input.state_slots);
    }
}

#[cfg(feature = "pp-fair-turns")]
#[test]
fn mixed_turn_never_steals_a_replay_tail_or_delays_new_arrivals() {
    use std::time::Duration;
    let mut s = windows(4096, 3, 1024, WINDOW_CHECKPOINTS);
    let (mut a, _a_rx) = request(101, 72);
    a.sampling.max_tokens = 100;
    s.enqueue(a);
    let start = next(&mut s);
    commit(&mut s, &start);
    let (mut b, _b_rx) = request(102, 32768);
    b.prompt_tokens[0] = 77;
    s.enqueue(b);
    let prompt = next(&mut s);
    assert!(!s.pp_can_look_ahead(&prompt));
    s.observe_pp_turn(&prompt, Duration::from_millis(610));
    commit(&mut s, &prompt);
    for _ in 0..6 {
        let d = next(&mut s);
        assert!(d.input.is_pure_decode);
        assert_eq!(d.seqs[0].seq_id, 101);
        s.observe_pp_turn(&d, Duration::from_millis(30));
        commit(&mut s, &d);
    }
    let (z, _z_rx) = request(103, 50);
    s.enqueue(z);
    let arrived = next(&mut s);
    assert!(!arrived.input.is_pure_decode);
    assert_eq!(arrived.seqs[0].seq_id, 103);
    assert!(arrived.seqs[0].produces_output);
}

#[cfg(feature = "pp-fair-turns")]
mod fair {
    use super::*;
    use std::time::Duration;

    fn timed(s: &mut ContinuousScheduler, decode: bool, ms: u64) -> ScheduledStep {
        let step = next(s);
        assert_eq!(step.input.is_pure_decode, decode);
        s.observe_pp_turn(&step, Duration::from_millis(ms));
        commit(s, &step);
        step
    }

    fn start_decoder(s: &mut ContinuousScheduler, id: u64) -> mpsc::UnboundedReceiver<TokenOutput> {
        let (mut req, rx) = request(id, 72);
        req.sampling.max_tokens = 500;
        s.enqueue(req);
        assert_eq!(timed(s, false, 0).seqs[0].seq_id, id);
        rx
    }

    #[test]
    fn mixed_turn_is_charged_in_physical_steps_not_output_ids() {
        let tokenizer = tokenizers::Tokenizer::from_bytes(
            br#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0,"b":1},"unk_token":"a"}}"#,
        ).unwrap();
        for (remaining, cost, count, charge) in [(4096, 600, 8, 30), (64_000, 10_000, 1, 1100)] {
            let mut s = windows(8192, 2, 1024, WINDOW_CHECKPOINTS);
            let _decoder = start_decoder(&mut s, 1);
            let (req, _rx) = request(2, 1024 + remaining);
            s.enqueue(req);
            assert_eq!(timed(&mut s, false, cost).input.seq_lens, [1024]);
            for _ in 0..count {
                let d = next(&mut s);
                assert!(d.input.is_pure_decode);
                s.observe_pp_turn(&d, Duration::from_millis(charge));
                let stats =
                    s.commit_pp_spec_step_with_widths(&d, &[vec![0, 1, 0]], &[2], None, &tokenizer);
                assert_eq!(stats.decode_tokens, 3);
            }
            assert_eq!(timed(&mut s, false, 0).input.positions[0], 1024);
        }
    }

    #[test]
    fn zero_cost_replies_cannot_starve_prompts_or_bank_credit() {
        let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
        let decoder = start_decoder(&mut s, 1);
        let (req, long) = request(2, 33_024);
        s.enqueue(req);
        for start in [0, 1024] {
            assert_eq!(timed(&mut s, false, 1000).input.positions[0], start);
            // One mandatory decode plus exactly 48 extras even if time never advances.
            for _ in 0..=48 {
                assert_eq!(timed(&mut s, true, 0).seqs[0].seq_id, 1);
            }
        }
        assert_eq!(timed(&mut s, false, 1000).input.positions[0], 2048);
        timed(&mut s, true, 0);
        drop(long); // Discard a live extension, not just an exhausted turn.
        let (req, _rx) = request(3, 2176);
        s.enqueue(req);
        assert_eq!(timed(&mut s, false, 0).input.positions[0], 0);
        timed(&mut s, true, 0);
        assert_eq!(timed(&mut s, false, 1000).input.seq_lens, [2048]);
        timed(&mut s, true, 0);
        assert_eq!(timed(&mut s, false, 1000).input.num_tokens, 128);

        drop(decoder);
        let (a, _a_rx) = request(4, 33_024);
        let (b, _b_rx) = request(5, 4096);
        s.enqueue(a);
        s.enqueue(b);
        timed(&mut s, false, 1000);
        assert!(
            !s.pp_turn.take(&s.running),
            "no credit from an unmixed prefill"
        );
    }

    #[test]
    fn saturated_admission_keeps_one_decode_per_prompt_even_as_owners_finish() {
        let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
        let _decoder = start_decoder(&mut s, 1);
        let (req, _long) = request(2, 4224);
        s.enqueue(req);
        assert_eq!(timed(&mut s, false, 1000).input.positions[0], 0);
        // Arrive with a timed extension outstanding, then stay queued through
        // several long chunks and a succession of one-step prompt owners.
        let mut clients = Vec::new();
        for id in 3..=7 {
            let (req, rx) = request(id, 72);
            clients.push(rx);
            s.enqueue(req);
        }
        for start in [1024, 2048, 3072, 4096] {
            assert_eq!(timed(&mut s, true, 0).seqs[0].seq_id, 1);
            assert_eq!(s.waiting_count(), 5);
            assert_eq!(timed(&mut s, false, 1000).input.positions[0], start);
        }
        for id in 3..=6 {
            assert_eq!(timed(&mut s, true, 0).seqs[0].seq_id, 1);
            assert!(s.waiting_count() > 0);
            assert_eq!(timed(&mut s, false, 1000).seqs[0].seq_id, id);
        }
    }

    #[test]
    fn shortest_live_suffix_limits_a_long_owners_turn() {
        let mut s = windows(4096, 3, 1024, WINDOW_CHECKPOINTS)
            .with_schedule_policy(crate::scheduler::SchedulePolicy::Fcfs);
        let _decoder = start_decoder(&mut s, 1);
        let (a, _a_rx) = request(2, 33_024);
        let (b, _b_rx) = request(3, 128);
        s.enqueue(a);
        s.enqueue(b);
        assert_eq!(timed(&mut s, false, 1000).seqs[0].seq_id, 2);
        timed(&mut s, true, 0);
        assert_eq!(timed(&mut s, false, 0).seqs[0].seq_id, 3);
    }

    #[test]
    fn only_near_verify_extends_a_tiny_prompts_turn() {
        let mut s = windows(4096, 2, 1024, WINDOW_CHECKPOINTS);
        let _decoder = start_decoder(&mut s, 1);
        let (req, _rx) = request(2, 512);
        s.enqueue(req);
        assert_eq!(timed(&mut s, false, 1000).input.num_tokens, 384);
        let turns = if cfg!(feature = "pp-near-verify") {
            4
        } else {
            1
        };
        for _ in 0..turns {
            timed(&mut s, true, 30);
        }
        assert_eq!(timed(&mut s, false, 0).input.num_tokens, 128);
    }

    #[test]
    fn fair_turn_uses_one_shared_budget_for_multiple_decoders() {
        let mut s = windows(4096, 3, 1024, WINDOW_CHECKPOINTS);
        let _a = start_decoder(&mut s, 1);
        let _b = start_decoder(&mut s, 2);
        timed(&mut s, true, 0);
        let (req, _rx) = request(3, 5120);
        s.enqueue(req);
        timed(&mut s, false, 2000);
        // Fair: 40% of 2 s, charged once per batch. Near: optional time is
        // restricted to one decoder and one text prompt.
        let turns = if cfg!(feature = "pp-near-verify") {
            1
        } else {
            8
        };
        for _ in 0..turns {
            assert_eq!(timed(&mut s, true, 100).seqs.len(), 2);
        }
        assert_eq!(timed(&mut s, false, 0).input.positions[0], 1024);
    }
}

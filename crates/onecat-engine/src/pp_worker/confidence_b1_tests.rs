// SPDX-License-Identifier: Apache-2.0
use super::super::{Window, paired_horizon, tests::trial};
use super::*;
use crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame;

const VOCAB: usize = 129_280;
const HALF: u32 = 1 << 22;
const TOKENS: [i32; 6] = [42; 6];

// Keep the ID/stripe contract of the actual Q16 or Q32 build. The same
// proposal IDs can have very different probabilities.
fn law(masses: [u32; 4]) -> Vec<u32> {
    let mut q = sparse_frame(6, 512).proposal_q;
    for (row, mass) in q.chunks_exact_mut(STRIDE).zip(masses) {
        let bins = row.as_chunks_mut::<2>().0;
        bins.iter_mut().find(|p| p[0] == 42).unwrap()[1] = mass;
        bins.iter_mut().find(|p| p[0] != 42).unwrap()[1] = 2 * HALF - mass;
    }
    q
}

#[test]
fn exact_drawn_prefix_probability_not_max_mass_or_one_hot_fifth() {
    for (last, expected) in [
        (HALF - 1, Sample::Low),
        (HALF, Sample::High),
        (HALF + 1, Sample::High),
    ] {
        let q = law([HALF, HALF, HALF, last]);
        assert_eq!(classify(&q, &TOKENS, VOCAB), Some(expected));
    }
    let q = law([1, 2 * HALF, 2 * HALF, 2 * HALF]);
    assert_eq!(classify(&q, &TOKENS, VOCAB), Some(Sample::Low));
    for n in [0, STRIDE, WORDS - 1] {
        assert_eq!(classify(&q[..n], &TOKENS, VOCAB), None);
    }
    let mut bad = TOKENS;
    bad[5] = 0;
    assert_eq!(classify(&q, &bad, VOCAB), None);
    let mut bad = q;
    bad[1] = u32::MAX;
    assert_eq!(classify(&bad, &TOKENS, VOCAB), None);
    assert_eq!(classify(&law([0; 4]), &TOKENS, VOCAB), None);
}

fn planning(w: &Window) -> Trial {
    let mut t = trial(w);
    t.yield_only = true;
    t.verify_k = w.choose_yield(t.position, t.horizon);
    t.drafts = [42; 5];
    t
}

fn plan(slot: &mut SpecSlotState, q: &[u32]) -> Trial {
    let mut t = planning(&slot.b1);
    slot.pending_drafts = Some((t.position, 42, t.drafts));
    t.select_with_q(slot, q, VOCAB);
    t
}

#[test]
fn learn_on_paired_replies_only_then_charge_for_the_fifth_in_both_directions() {
    let mut slot = SpecSlotState::default();
    let high = law([HALF; 4]);
    let low = law([HALF - 1; 4]);
    let cold = plan(&mut slot, &high);
    assert_eq!((cold.verify_k, cold.confidence), (6, Sample::Excluded));
    slot.b1.record(&cold, true, &[42], 1);
    // On K5, only a bonus matching draft five earns an extra token.
    for i in 0..YIELD_WINDOW {
        let strong = i % 2 == 0;
        let t = plan(&mut slot, if strong { &high } else { &low });
        assert_eq!(t.verify_k, 5);
        let mut reply = [42; 5];
        if !strong {
            reply[4] = 99;
        }
        slot.b1.record(&t, true, &reply, 1);
    }
    assert!(slot.b1.confidence.active);
    assert!(!slot.b1.prefer_short);
    assert_eq!(plan(&mut slot, &[]).verify_k, 6);
    // Now high earns 2/30, low 0/32. Overall 2/62 no longer pays for K6.
    for i in 0..YIELD_WINDOW {
        let (q, k, n) = if i < 8 {
            (&low, 5, 4)
        } else {
            (&high, 6, if i < 10 { 6 } else { 3 })
        };
        let t = plan(&mut slot, q);
        assert_eq!(t.verify_k, k);
        let mut reply = TOKENS;
        reply[n - 1] = 99;
        slot.b1.record(&t, true, &reply[..n], u32::MAX);
    }
    assert!(slot.b1.confidence.active && slot.b1.prefer_short);
    assert_eq!(plan(&mut slot, &high).verify_k, 6);
    assert_eq!(plan(&mut slot, &[]).verify_k, 5);
    assert_eq!(plan(&mut slot, &low).verify_k, 5);
    // No sticky policy after an uninformative window.
    for _ in 0..YIELD_WINDOW {
        let t = plan(&mut slot, &low);
        slot.b1.record(&t, true, &[42], 30_000);
    }
    assert!(!slot.b1.confidence.active);
    assert_eq!(plan(&mut slot, &high).verify_k, 5);
}

#[test]
fn price_dead_band_and_coverage_must_both_qualify() {
    let qualifies = |n, m, lo, hi| {
        let c = Calibration {
            low: Bin {
                rounds: n,
                useful_six: lo,
                extra: 1,
            },
            high: Bin {
                rounds: m,
                useful_six: hi,
                extra: 1,
            },
            ..Default::default()
        };
        c.rollover(512, false, 0).active
    };
    assert!(qualifies(8, 8, 23, 18)); // 4.35% < 4.5%, 5.56% > 5.5%
    assert!(!qualifies(8, 8, 22, 18));
    assert!(!qualifies(8, 8, 23, 19));
    assert!(!qualifies(8, 8, 18, 23));
    assert!(!qualifies(8, 7, 23, 18));
    assert!(!qualifies(13, 3, 23, 16));
    assert!(qualifies(12, 4, 23, 18));
}

fn active_slot(short: bool) -> SpecSlotState {
    let mut slot = SpecSlotState {
        owner: Some(42),
        ..Default::default()
    };
    slot.b1.next = Some((100, 512));
    slot.b1.prefer_short = short;
    slot.b1.confidence.active = true;
    slot
}

#[test]
fn resolve_before_staging_keep_the_original_draw_q_and_producing_width() -> anyhow::Result<()> {
    let mut step = sparse_frame(1, 101).step;
    step.input.is_pure_decode = true;
    step.input.state_slots = vec![0];
    assert!(step.b1_candidate(true, &[(1, 5), (1, 6)]));
    let (packet, drafts) = sparse_q::test_packet(1234, 42);
    let (ids, q) = sparse_q::sample(&packet, 42, drafts, VOCAB as i32, step.seeds[0])?;
    // Conditional fixtures have uniform support, legacy scores are one-hot.
    let expected = if cfg!(feature = "pp-branch-q") { 5 } else { 6 };
    for (batch, prelaunch) in [(1, false), (2, false), (3, true), (4, false), (4, true)] {
        let mut slot = active_slot(expected == 6);
        slot.pending_drafts = Some((100, 42, drafts));
        slot.save_groups(packet.clone());
        let mut t = planning(&slot.b1);
        t.drafts = drafts;
        let mut source = step.clone();
        source.input.num_seqs = batch;
        source.input.num_tokens = batch;
        t.confidence = Sample::for_source(&source);
        if prelaunch {
            slot.prelaunch_seed = Some(step.seeds[0]);
        }
        let base = t.verify_k;
        assert_ne!(base, expected);
        assert_eq!(t.propose(std::slice::from_mut(&mut slot), &step, VOCAB)?, q);
        assert_eq!(t.drafts, ids);
        assert_eq!(t.verify_k, if batch > 1 { base } else { expected });
        let k = t.verify_k;
        assert!(slot.groups.is_none());
        let mut staged = Vec::new();
        slot.append_verify_row(100, 42, k, &mut staged, &mut Vec::new())?;
        assert_eq!(staged.len(), k);
        assert_eq!(staged[1..], ids[..k - 1]);
        sparse_q::validate(&q, &staged, VOCAB as i32)?;
        let mut reply = ids[..k - 1].to_vec();
        reply.push(42);
        t.finish(std::slice::from_mut(&mut slot), true, &reply)?;
        assert_eq!(t.verify_k, k);
        reply.push(42);
        assert!(
            t.finish(std::slice::from_mut(&mut slot), true, &reply)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn missing_or_stale_offer_keeps_either_baseline_but_corruption_still_fails() -> anyhow::Result<()> {
    let mut step = sparse_frame(1, 101).step;
    step.input.is_pure_decode = true;
    step.input.state_slots = vec![0];
    let (packet, drafts) = sparse_q::test_packet(1234, 42);
    for short in [false, true] {
        for stale in [false, true] {
            let mut slot = active_slot(short);
            if stale {
                slot.pending_drafts = Some((99, 42, drafts));
                slot.save_groups(packet.clone());
            }
            slot.pending_drafts = Some((100, 42, drafts));
            let mut t = planning(&slot.b1);
            t.drafts = drafts;
            let base = t.verify_k;
            let q = t.propose(std::slice::from_mut(&mut slot), &step, VOCAB)?;
            assert!(q.is_empty());
            assert_eq!((t.verify_k, t.confidence), (base, Sample::Missing));
            assert_eq!(t.drafts, drafts);
        }
    }
    let mut slot = active_slot(true);
    slot.pending_drafts = Some((100, 42, drafts));
    slot.save_groups(vec![1]);
    let mut t = planning(&slot.b1);
    t.drafts = drafts;
    assert!(
        t.propose(std::slice::from_mut(&mut slot), &step, VOCAB)
            .is_err()
    );
    Ok(())
}

#[test]
fn cannot_borrow_confidence_across_captures_slots_or_unpaired_replies() {
    let low = law([HALF - 1; 4]);
    let mut a = active_slot(false);
    let mut b = active_slot(false);
    let t = plan(&mut a, &low);
    assert_eq!(t.verify_k, 5);
    assert_eq!(paired_horizon(507, &[512, 1024]), None);
    for (pos, horizon) in [(101, 512), (100, 1024)] {
        let mut next = planning(&a.b1);
        next.position = pos;
        next.horizon = horizon;
        next.verify_k = a.b1.choose_yield(pos, horizon);
        a.pending_drafts = Some((pos, 42, next.drafts));
        next.select_with_q(&a, &low, VOCAB);
        assert_eq!(next.verify_k, 6);
    }
    a.b1.record(&t, false, &[42], 1);
    assert_eq!(plan(&mut a, &low).verify_k, 6);
    assert_eq!(plan(&mut b, &low).verify_k, 5);
    b.clear(); // preemption can reuse even the same owner
    assert!(!b.b1.confidence.active);
    b.owner = Some(43);
    t.finish(std::slice::from_mut(&mut b), true, &[42]).unwrap();
    assert!(b.b1.next.is_none());
    assert_eq!(plan(&mut b, &low).verify_k, 6);
}

#[cfg(feature = "pp-local-b1")]
#[test]
fn local_split_is_not_a_new_logical_horizon() {
    let mut slot = active_slot(false);
    let low = law([HALF - 1; 4]);
    for (pos, k) in [(5114, 5), (5115, 6), (5116, 5)] {
        slot.b1.next = Some((pos, 8192));
        assert_eq!(plan(&mut slot, &low).verify_k, k);
        assert_eq!(slot.b1.next, Some((pos, 8192)));
    }
}

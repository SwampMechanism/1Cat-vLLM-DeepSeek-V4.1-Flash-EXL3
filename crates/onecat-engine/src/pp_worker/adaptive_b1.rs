// SPDX-License-Identifier: Apache-2.0
//! PP2 trials for solo and isolated rows. Decide before dispatch, learn after validation.
//! No extra forwards, random draws, token filtering or DSpark state resets.

use std::time::Instant;

use anyhow::{Result, ensure};
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use super::PpCoordinator;
use super::adaptive_verify::{B1_SHORT_K, SpecSlotState};
use super::wire::PpStepWire;
use crate::scheduler::ContinuousScheduler;

// Consume only an existing sparse draw; this policy never selects a sampler.
#[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
#[path = "confidence_b1.rs"]
mod confidence;

const ROUNDS: usize = 32;
// Four challengers per window. Distinct residues mod 4 and a one-step
// rotation avoid locking 64/128-step diagnostic samples to the same arm.
const PROBES: [usize; 4] = [3, 13, 18, 28];
const ENTER_BPS: u64 = 150;
const STAY_BPS: u64 = 50;

// One T5/T6 prior from paired SM70 samples (~0.947 at all three tiers).
// Use the held-out fifth proposal as a counterfactual on K5, so the
// throughput policy doesn't need forced probes or host scheduling noise.
const YIELD_WINDOW: usize = 16;
const DISCOUNT_BPS: u32 = 500;
const HYSTERESIS_BPS: u32 = 50;

#[derive(Debug, Clone, Default)]
pub(super) struct Window {
    // Also the PP1 vote: only a validated, paired reply advances the cursor.
    next: Option<(i32, i32)>, // (anchor position, sampled horizon)
    prefer_short: bool,
    phase: usize,
    rounds: usize,
    short_rounds: usize,
    micros: [u32; ROUNDS], // K5 grows from the left, K6 from the right
    lost: u32,
    useful_six: u32,
    sparse_rounds: u32,
    alternate_rounds: u32,
    #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
    confidence: confidence::Calibration,
}

fn twice_median(times: &mut [u32]) -> u64 {
    times.sort_unstable();
    u64::from(times[(times.len() - 1) / 2]) + u64::from(times[times.len() / 2])
}

impl Window {
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    fn choose(&self, position: i32, horizon: i32) -> usize {
        // First round after a gap, new owner or graph change always probes K6.
        let probe = PROBES.contains(&((self.rounds + self.phase) % ROUNDS));
        if self.next == Some((position, horizon)) && (self.prefer_short ^ probe) {
            B1_SHORT_K
        } else {
            DSPARK_VERIFY_K
        }
    }

    fn choose_yield(&self, position: i32, horizon: i32) -> usize {
        if self.next == Some((position, horizon)) && self.prefer_short {
            B1_SHORT_K
        } else {
            DSPARK_VERIFY_K
        }
    }

    fn record(&mut self, trial: &Trial, paired: bool, accepted: &[i32], micros: u32) {
        if !paired || micros == 0 {
            self.reset();
            return;
        }
        let next = Some((trial.position + accepted.len() as i32, trial.horizon));
        if self.next != Some((trial.position, trial.horizon)) {
            // Cold K6 is a capability handshake, not a latency measurement.
            self.reset();
            self.next = next;
            // Only a K6 handshake can enable the lower-cost first window.
            self.prefer_short = trial.yield_only && trial.verify_k == DSPARK_VERIFY_K;
            return;
        }
        self.next = next;
        let short = trial.verify_k == B1_SHORT_K;
        let i = if short {
            self.short_rounds += 1;
            self.short_rounds - 1
        } else {
            ROUNDS - 1 - (self.rounds - self.short_rounds)
        };
        self.micros[i] = micros;
        self.rounds += 1;

        // With a deterministic proposal q=1, K6 earns its extra token iff
        // all five drafts pass. On K5 the bonus after four successes is drawn
        // from that same filtered target p. A match to the *held-out* fifth
        // therefore estimates exactly the same event in expectation. Never
        // deliver the held-out proposal or change the sampled bonus.
        let extra = accepted.len() == DSPARK_VERIFY_K
            || (short && accepted.len() == B1_SHORT_K && accepted.last() == trial.drafts.last());
        let useful_six = accepted.len() as u32 + u32::from(short && extra);
        self.lost += u32::from(extra);
        self.useful_six += useful_six;
        if trial.yield_only {
            #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
            self.confidence.record(trial.confidence, extra, useful_six);
            self.sparse_rounds += u32::from(trial.sparse);
            self.alternate_rounds += u32::from(trial.alternate);
            if self.rounds == YIELD_WINDOW {
                let threshold = if self.prefer_short {
                    DISCOUNT_BPS + HYSTERESIS_BPS
                } else {
                    DISCOUNT_BPS - HYSTERESIS_BPS
                };
                let prefer_short = self.lost * 10_000 < self.useful_six * threshold;
                tracing::info!(
                    slot = trial.slot,
                    position = trial.position,
                    horizon = trial.horizon,
                    k5_rounds = self.short_rounds,
                    lost = self.lost,
                    useful_six = self.useful_six,
                    sparse_rounds = self.sparse_rounds,
                    alternate_rounds = self.alternate_rounds,
                    prefer_short,
                    "PP sampled B1 verify window"
                );
                *self = Self {
                    next,
                    prefer_short,
                    #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
                    confidence: self.confidence.rollover(
                        trial.horizon,
                        self.prefer_short,
                        self.short_rounds,
                    ),
                    ..Self::default()
                };
            }
            return;
        }
        if self.rounds != ROUNDS {
            return;
        }

        // U5/T5 > U6/T6 iff 1 - T5/T6 > (U6 - U5)/U6. Use the same starts
        // for both token estimates, not two independent acceptance averages.
        // Four probes give a median robust to one stalled dispatch per arm.
        if self.short_rounds.min(ROUNDS - self.short_rounds) < PROBES.len() {
            self.reset();
            return;
        }
        let (five, six) = self.micros.split_at_mut(self.short_rounds);
        let t5 = twice_median(five);
        let t6 = twice_median(six);
        let margin = if self.prefer_short {
            STAY_BPS
        } else {
            ENTER_BPS
        };
        let useful = u64::from(self.useful_six);
        // Exact at the hysteresis boundaries. At most 2*u32::MAX us,
        // 32*6 useful tokens and 10_000 basis points fit easily in u64.
        let prefer_short = t6.saturating_sub(t5) * useful * 10_000
            > t6 * (u64::from(self.lost) * 10_000 + useful * margin);
        tracing::info!(
            slot = trial.slot,
            position = trial.position,
            horizon = trial.horizon,
            k5_us = t5 as f64 / 2.0,
            k6_us = t6 as f64 / 2.0,
            k5_rounds = self.short_rounds,
            lost = self.lost,
            useful_six = self.useful_six,
            prefer_short,
            "PP sampled B1 verify window"
        );
        *self = Self {
            next,
            prefer_short,
            phase: (self.phase + 1) % ROUNDS,
            ..Self::default()
        };
    }
}

#[derive(Debug, Clone)]
pub(super) struct Trial {
    owner: u64,
    slot: usize,
    position: i32,
    horizon: i32,
    pub(super) verify_k: usize,
    drafts: [i32; DSPARK_BLOCK_SIZE],
    yield_only: bool,
    sparse: bool,
    alternate: bool,
    #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
    confidence: confidence::Sample,
    // The key belongs to the producing logical row, including a prelaunch.
    #[cfg(feature = "pp-wide-q")]
    offer_seed: Option<u64>,
    #[cfg(feature = "pp-q-profile")]
    profile: Option<super::q_profile::Draw>,
    started: Instant,
}

impl Trial {
    #[cfg(feature = "pp-sparse-q")]
    pub(super) fn propose(
        &mut self,
        slots: &mut [SpecSlotState],
        step: &PpStepWire,
        vocab: usize,
    ) -> Result<Vec<u32>> {
        let st = slots
            .get_mut(self.slot)
            .ok_or_else(|| anyhow::anyhow!("missing proposal slot"))?;
        ensure!(st.owner == Some(self.owner), "proposal owner changed");
        let q = st.draw_groups(step, vocab)?;
        // Last planning point: both widths use this same draw. No width has
        // reached the profile, staging, pair selection or wire builder yet.
        #[cfg(feature = "pp-confidence-b1")]
        self.select_with_q(st, &q, vocab);
        let (_, _, ids) = st
            .pending_drafts
            .ok_or_else(|| anyhow::anyhow!("missing live proposals"))?;
        self.sparse = !q.is_empty();
        self.alternate = self.drafts[..self.verify_k - 1] != ids[..self.verify_k - 1];
        #[cfg(feature = "pp-q-profile")]
        {
            // SampledRound::arm sets the seed before propose; a FIFO match
            // clears it before finish. Capture both the path and the original
            // greedy chain here, not from the next reply's group packet.
            self.profile = super::group_draft::eligible(step).then(|| {
                super::q_profile::Draw::capture(
                    self.verify_k,
                    &self.drafts,
                    &ids,
                    &q,
                    st.prelaunch_seed.is_some(),
                )
            });
        }
        self.drafts = ids;
        Ok(q)
    }

    /// Check PP1's actual draw before a live or drained reply can publish its
    /// drafts. Positive mass alone does not prove that this row drew the ID.
    #[cfg(feature = "pp-wide-q")]
    pub(super) fn check_offer(
        &self,
        paired: bool,
        packet: &[u32],
        accepted: &[i32],
        drafts: &[i32],
    ) -> Result<()> {
        let Some(seed) = self.offer_seed.filter(|_| paired) else {
            ensure!(packet.is_empty(), "unexpected conditional offer");
            return Ok(());
        };
        let anchor = *accepted
            .last()
            .ok_or_else(|| anyhow::anyhow!("missing offer anchor"))?;
        let tickets = super::sparse_q::branch_tickets(seed);
        super::sparse_q::check_generation(packet, tickets, anchor, drafts)
    }

    pub(super) fn finish(
        &self,
        slots: &mut [SpecSlotState],
        paired: bool,
        accepted: &[i32],
    ) -> Result<()> {
        let us = u32::try_from(self.started.elapsed().as_micros()).unwrap_or(0);
        // Only the last token can be a correction or bonus. A bad prefix
        // means the already-produced KV/aux rows belong to another sequence
        // of tokens: fail before scheduling a commit, never resample it.
        ensure!(
            accepted.len() <= self.verify_k
                && accepted
                    .split_last()
                    .is_some_and(|(_, prefix)| self.drafts.get(..prefix.len()) == Some(prefix)),
            "PP B1 verify reply disagrees with the producing draft prefix"
        );
        if let Some(st) = slots.get_mut(self.slot)
            && st.owner == Some(self.owner)
        {
            st.b1.record(self, paired, accepted, us);
            #[cfg(feature = "pp-q-profile")]
            if let Some(draw) = &self.profile {
                st.q_profile.record(
                    draw,
                    self.verify_k,
                    accepted,
                    paired,
                    st.prelaunch_seed.is_some(),
                );
            }
        }
        Ok(())
    }
}

fn paired_horizon(position: i32, horizons: &[i32]) -> Option<i32> {
    // Do not compare two different graph sizes at a one-row boundary.
    let short_end = position.checked_add(B1_SHORT_K as i32)?;
    let end = position.checked_add(DSPARK_VERIFY_K as i32)?;
    let h = horizons.iter().copied().find(|&h| short_end <= h)?;
    (end <= h).then_some(h)
}

impl PpStepWire {
    pub(super) fn b1_candidate(&self, dynamic: bool, shapes: &[(usize, usize)]) -> bool {
        dynamic
            && self.input.is_pure_decode
            && self.input.num_tokens == 1
            && self.b1_sampling()
            && shapes.contains(&(1, DSPARK_VERIFY_K))
            && shapes.contains(&(1, B1_SHORT_K))
    }
}

impl PpCoordinator {
    /// Called only after the existing K6 slot, anchor, context and staging
    /// checks. Never turn an ineligible K6 step into a K5 verification.
    pub(super) fn begin_b1_trial(
        &self,
        step: &PpStepWire,
        scheduler: &ContinuousScheduler,
        verify_indices: &[usize],
    ) -> Option<Trial> {
        if self.pp_size != 2
            || verify_indices != [0]
            || !self.in_flight.is_empty()
            || scheduler.running_count() != 1
            || scheduler.waiting_count() != 0
        {
            return None;
        }
        self.begin_row_trial(step)
    }

    // Also used for one B1 row of a pipeline. Queuing latency must never
    // feed its adaptive decision: pp-isolated-rows requires pp-yield-b1.
    fn begin_row_trial(&self, step: &PpStepWire) -> Option<Trial> {
        if !step.b1_candidate(self.spec_dynamic, &self.captured_verify_shapes) {
            return None;
        }
        let slot = *step.input.state_slots.first()? as usize;
        let st = self.spec_slots.get(slot)?;
        let (position, _, drafts) = st.pending_drafts?;
        let horizon = paired_horizon(position, self.stage0_pool.paired_horizons)?;
        let yield_only = cfg!(feature = "pp-yield-b1");
        Some(Trial {
            owner: st.owner?,
            slot,
            position,
            horizon,
            yield_only,
            sparse: false,
            alternate: false,
            #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
            confidence: confidence::Sample::for_source(step),
            #[cfg(feature = "pp-wide-q")]
            offer_seed: super::group_draft::eligible(step).then(|| step.seeds[0]),
            #[cfg(feature = "pp-q-profile")]
            profile: None,
            verify_k: if yield_only {
                st.b1.choose_yield(position, horizon)
            } else {
                st.b1.choose(position, horizon)
            },
            drafts,
            started: Instant::now(),
        })
    }

    #[cfg(feature = "pp-isolated-rows")]
    pub(super) fn prepare_isolated_trial(
        &mut self,
        step: &PpStepWire,
        row: usize,
        anchor: (i32, i32),
        seed: u64,
        include_resets: bool,
    ) -> Result<(Option<Trial>, Vec<u32>)> {
        // A projected step is only used for B1 sampling metadata. Real KV
        // addressing still goes through build_verify_from_specs, including
        // staging pages that the scheduler has not yet allocated.
        let mut projected = self.build_decode_subset_step(step, &[row], include_resets);
        let (pos, tok) = anchor;
        projected.input.positions[0] = pos;
        projected.input.token_ids[0] = tok;
        projected.input.seq_lens[0] = pos + 1;
        projected.input.max_kv_len = pos + 1;
        projected.seeds[0] = seed;
        let mut trial = self.begin_row_trial(&projected);
        let q = if let Some(t) = &mut trial {
            ensure!(
                self.spec_slots[t.slot]
                    .pending_drafts
                    .is_some_and(|(p, id, _)| (p, id) == anchor),
                "wrong isolated draft anchor"
            );
            // Projection makes even a C4 row look like B1. Keep those rows
            // on their existing independent policy, including prelaunch.
            #[cfg(feature = "pp-confidence-b1")]
            {
                t.confidence = confidence::Sample::for_source(step);
            }
            t.propose(&mut self.spec_slots, &projected, self.vocab_size)?
        } else {
            Vec::new()
        };
        Ok((trial, q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::adaptive_verify::SAMPLED_HORIZONS;

    pub(super) fn trial(w: &Window) -> Trial {
        let (position, horizon) = w.next.unwrap_or((100, 32_768));
        Trial {
            slot: 0,
            owner: 42,
            position,
            horizon,
            verify_k: w.choose(position, horizon),
            yield_only: false,
            sparse: false,
            alternate: false,
            #[cfg(all(feature = "pp-confidence-b1", feature = "pp-sparse-q"))]
            confidence: confidence::Sample::Missing,
            #[cfg(feature = "pp-wide-q")]
            offer_seed: None,
            #[cfg(feature = "pp-q-profile")]
            profile: None,
            drafts: [7; DSPARK_BLOCK_SIZE],
            started: Instant::now(),
        }
    }

    fn warm() -> Window {
        let mut w = Window::default();
        let t = trial(&w);
        assert_eq!(t.verify_k, 6);
        w.record(&t, true, &[3], 200_000);
        assert_eq!(w.rounds, 0);
        w
    }

    // T6 = 30 ms. Simulate both extremes of the marginal fifth proposal.
    fn run(w: &mut Window, t5: u32, full: bool) -> usize {
        let mut short = 0;
        let prior = w.prefer_short;
        let phase = w.phase;
        for i in 0..ROUNDS {
            let t = trial(w);
            let k = t.verify_k;
            assert_eq!(w.prefer_short, prior, "no mid-window oscillation");
            assert_eq!(k == 5, prior ^ PROBES.contains(&((i + phase) % ROUNDS)));
            short += usize::from(k == 5);
            let us = if k == 5 { t5 } else { 30_000 };
            let count = if full { k } else { 2 };
            w.record(&t, true, &[7; 6][..count], us);
        }
        assert_eq!(w.rounds, 0);
        short
    }

    #[test]
    fn yield_uses_only_prior_acceptance_and_requires_paired_handshake() {
        fn advance(w: &mut Window, paired: bool, all: bool, us: u32) -> usize {
            let mut t = trial(w);
            t.yield_only = true;
            let k = w.choose_yield(t.position, t.horizon);
            t.verify_k = k;
            w.record(&t, paired, &[7; 6][..if all { k } else { 2 }], us);
            k
        }
        for us in [1, 25_000, u32::MAX] {
            let mut w = Window::default();
            assert_eq!(advance(&mut w, false, false, us), 6);
            assert_eq!(advance(&mut w, true, true, us), 6);
            assert_eq!(w.rounds, 0);
            for (full, expected) in [(false, 5), (true, 5), (true, 6), (false, 6)] {
                for _ in 0..YIELD_WINDOW {
                    assert_eq!(advance(&mut w, true, full, us), expected);
                }
                assert_eq!(w.rounds, 0);
            }
            let (p, h) = w.next.unwrap();
            assert_eq!(w.choose_yield(p + 1, h), 6);
            assert_eq!(w.choose_yield(p, h + 1), 6);
            assert_eq!(advance(&mut w, false, false, us), 5);
            assert_eq!(w.next, None);
            assert_eq!(advance(&mut w, true, false, us), 6);
            assert_eq!(advance(&mut w, true, false, 0), 5);
            assert_eq!(w.next, None);
        }
    }

    #[test]
    fn probes_both_directions_and_falls_back_on_time_or_marginal_tokens() {
        let mut w = warm();
        assert_eq!(run(&mut w, 30_100, false), 4);
        assert!(!w.prefer_short);
        assert_eq!(run(&mut w, 27_000, false), 4);
        assert!(w.prefer_short);
        assert_eq!(run(&mut w, 27_000, true), 28);
        assert!(!w.prefer_short); // 10% faster cannot pay for losing 1/6
        assert_eq!(run(&mut w, 24_000, true), 4);
        assert!(w.prefer_short); // 20% can
        assert_eq!(run(&mut w, 30_000, false), 28);
        assert!(!w.prefer_short);
    }

    #[test]
    fn probes_do_not_alias_periodic_graph_samples() {
        let mut w = warm();
        let mut probes = [0; 128];
        for i in 0..ROUNDS * ROUNDS {
            let t = trial(&w);
            if t.verify_k == 5 {
                probes[i % 128] += 1;
            }
            w.record(&t, true, &[1], 30_000);
        }
        assert_eq!(probes, [1; 128]);
    }

    #[test]
    fn hysteresis_and_robust_cost_reject_a_single_stalled_k6() {
        let mut w = warm();
        run(&mut w, 29_550, false); // exactly 1.5%: do not enter
        assert!(!w.prefer_short);
        run(&mut w, 29_700, false); // +1% is below entry, above hold
        assert!(!w.prefer_short);
        run(&mut w, 29_000, false);
        run(&mut w, 29_700, false);
        assert!(w.prefer_short);
        for i in 0..ROUNDS {
            let t = trial(&w);
            let elapsed = match t.verify_k {
                5 => 29_850, // exactly 0.5%: do not hold
                _ if (i + w.phase) % ROUNDS == PROBES[0] => 120_000,
                _ => 30_000,
            };
            w.record(&t, true, &[1], elapsed);
        }
        assert!(!w.prefer_short);
    }

    #[test]
    fn held_out_is_evidence_only_on_a_real_k5_bonus() {
        let mut w = warm();
        for (k, tokens, lost, useful) in [
            (6, &[7][..], 0, 1),
            (6, &[7; 5][..], 0, 6),
            (6, &[7; 6][..], 1, 12),
            (5, &[7; 5][..], 2, 18),
        ] {
            let t = trial(&w);
            assert_eq!(t.verify_k, k);
            w.record(&t, true, tokens, 30_000);
            assert_eq!((w.lost, w.useful_six), (lost, useful));
        }
        for tokens in [&[7; 4][..], &[8; 5][..]] {
            let mut w = warm();
            w.prefer_short = true;
            let t = trial(&w);
            assert_eq!(t.verify_k, 5);
            w.record(&t, true, tokens, 28_000);
            assert_eq!((w.lost, w.useful_six), (0, tokens.len() as u32));
        }
    }

    #[test]
    fn missing_peer_vote_gap_or_slot_reuse_cannot_spend_old_evidence() {
        let mut w = Window::default();
        for _ in 0..2 * ROUNDS {
            let t = trial(&w);
            assert_eq!(t.verify_k, 6);
            w.record(&t, false, &[7], 30_000);
        }
        w = warm();
        run(&mut w, 25_000, false);
        let t = trial(&w);
        assert_eq!(t.verify_k, 5);
        assert_eq!(w.choose(t.position + 1, t.horizon), 6);
        assert_eq!(w.choose(t.position, 65_536), 6);
        let mut slot = SpecSlotState {
            b1: w,
            owner: Some(42),
            ..Default::default()
        };
        slot.clear(); // also used on preemption with the same seq_id
        assert_eq!(trial(&slot.b1).verify_k, 6);
        slot.owner = Some(43);
        slot.b1 = warm();
        let cursor = slot.b1.next;
        t.finish(std::slice::from_mut(&mut slot), true, &[7])
            .unwrap();
        assert_eq!(slot.b1.next, cursor);
        let t = trial(&slot.b1);
        slot.b1.record(&t, true, &[7], 0);
        assert_eq!(slot.b1.next, None);
    }

    #[cfg(feature = "pp-wide-q")]
    #[test]
    fn conditional_offer_must_match_the_producing_trial() -> Result<()> {
        use crate::pp_worker::sparse_q::test_packet;

        let mut t = trial(&warm());
        let (p, ids) = test_packet(1234, 42);
        assert!(t.check_offer(true, &p, &[42], &ids).is_err());
        t.check_offer(true, &[], &[42], &ids)?;
        t.offer_seed = Some(1234);
        t.check_offer(false, &[], &[42], &ids)?;
        assert!(t.check_offer(false, &p, &[42], &ids).is_err());
        assert!(t.check_offer(true, &[], &[42], &ids).is_err());
        assert!(t.check_offer(true, &p, &[42, 43], &ids).is_err());
        t.check_offer(true, &p, &[17, 42], &ids)?;
        let (_, other) = test_packet(1237, 42);
        assert!(t.check_offer(true, &p, &[42], &other).is_err());
        t.offer_seed = Some(1237);
        assert!(t.check_offer(true, &p, &[42], &ids).is_err());
        t.check_offer(true, &p, &[42], &other)
    }

    #[test]
    fn draft_prefix_is_mandatory_but_the_last_token_is_free() {
        for k in [5, 6] {
            let mut t = trial(&warm());
            t.verify_k = k;
            t.drafts = [10, 11, 12, 13, 14];
            let mut slots = [SpecSlotState {
                owner: Some(t.owner),
                ..Default::default()
            }];
            assert!(t.finish(&mut slots, true, &[]).is_err());
            assert!(t.finish(&mut slots, true, &[10, 99, 42]).is_err());
            assert!(
                t.finish(&mut slots, true, &[10, 11, 12, 13, 14, 15, 16])
                    .is_err()
            );
            assert_eq!(slots[0].b1.next, None);
            for n in 1..=k {
                let mut accepted = t.drafts[..n - 1].to_vec();
                accepted.push(42);
                t.finish(&mut slots, true, &accepted).unwrap();
            }
        }
    }

    #[cfg(feature = "pp-long-verify")]
    #[test]
    fn long_k5_needs_a_captured_k6_prefix_and_explicit_pairing() {
        use super::super::adaptive_verify::k5_targets;

        let paired = cfg!(feature = "pp-long-paired");
        let tiers = k5_targets(SAMPLED_HORIZONS);
        assert_eq!(paired_horizon(98_298, tiers), Some(98_304));
        assert_eq!(paired_horizon(98_299, tiers), None);
        assert_eq!(paired_horizon(98_300, tiers), paired.then_some(131_072));
        assert_eq!(paired_horizon(262_138, tiers), paired.then_some(262_144));
        assert_eq!(paired_horizon(262_139, tiers), None);
        for n in 0..=SAMPLED_HORIZONS.len() {
            let captured = &SAMPLED_HORIZONS[..n];
            let count = if paired {
                n
            } else {
                captured.iter().take_while(|&&h| h <= 98_304).count()
            };
            assert_eq!(k5_targets(captured), &captured[..count]);
        }
    }

    #[test]
    fn no_comparison_across_horizon_edges_or_partial_capture() {
        for (i, &h) in SAMPLED_HORIZONS.iter().enumerate() {
            assert_eq!(paired_horizon(h - 6, SAMPLED_HORIZONS), Some(h));
            assert_eq!(paired_horizon(h - 5, SAMPLED_HORIZONS), None);
            assert_eq!(paired_horizon(h - 6, &SAMPLED_HORIZONS[..i]), None);
            assert_eq!(
                paired_horizon(h - 4, SAMPLED_HORIZONS),
                SAMPLED_HORIZONS.get(i + 1).copied()
            );
        }
        assert_eq!(paired_horizon(i32::MAX, SAMPLED_HORIZONS), None);
    }
}

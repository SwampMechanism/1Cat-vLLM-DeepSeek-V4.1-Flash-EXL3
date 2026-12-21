// SPDX-License-Identifier: Apache-2.0
//! PP0 only. Hold the producing width and all draws through the first
//! departure fixed. The verifier returns n-1 accepted drafts and exactly
//! one correction/bonus. A different suffix cannot help unless the departure
//! itself passed. Even an oracle can then add at most K-n tokens this round.
//! No inference about later round starts, scheduler trimming or elapsed time.

use std::fmt;

use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use super::adaptive_verify::B1_SHORT_K;
use super::sparse_q::Candidates;

const WINDOW: u32 = 128;
const D: usize = DSPARK_BLOCK_SIZE;
const K: usize = DSPARK_VERIFY_K;

#[derive(Clone)]
pub(super) struct Draw {
    sparse: bool,
    prelaunch: bool,
    first: Option<usize>, // zero-based, never the K5 held-out draft
    candidates: Option<Candidates>,
}

impl fmt::Debug for Draw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Draw").finish_non_exhaustive()
    }
}

impl Draw {
    pub(super) fn capture(
        k: usize,
        greedy: &[i32; D],
        proposed: &[i32; D],
        q: &[u32],
        prelaunch: bool,
    ) -> Self {
        let first = greedy
            .iter()
            .zip(proposed)
            .take(k - 1)
            .position(|(g, y)| g != y);
        Self {
            sparse: !q.is_empty(),
            prelaunch,
            first,
            candidates: first.and_then(|_| Candidates::capture(q)),
        }
    }
}

// No IDs survive the verify reply, including while waiting on a drained row.
#[derive(Debug, Clone, Copy)]
struct Observation {
    k: usize,
    n: usize,
    sparse: bool,
    paired: bool,
    prelaunch: bool,
    drained: bool,
    first: Option<usize>,
    hit16: bool,
}

#[derive(Debug, Clone, Default)]
struct Stats {
    matched: u32,
    matched_out: u32,
    rounds: u32,
    out: u32,
    drained: u32,
    unpaired: u32,
    departed: u32,
    before: u32,
    at: u32,
    eligible: u32,
    suffix_accepted: u32,
    lost: u32,
    cap: u32,
    hit16: u32,
    cap16: u32,
    cap16_early: u32,
    lengths: [u32; K],
    first: [u32; D],
    passed: [u32; D],
    lost_pos: [u32; D],
    cap_first: [u32; D],
    hit_pos: [u32; D],
}

impl Stats {
    fn add(&mut self, o: Observation) {
        self.matched += 1;
        self.matched_out += o.n as u32;
        if !o.sparse {
            return; // e.g. cold handshake: no group packet yet
        }
        self.rounds += 1;
        self.out += o.n as u32;
        self.drained += u32::from(o.drained);
        self.unpaired += u32::from(!o.paired);
        let accepted = o.n - 1;
        self.lengths[accepted] += 1;
        let Some(d) = o.first else { return };
        self.departed += 1;
        self.first[d] += 1;
        if accepted < d {
            self.before += 1;
            return;
        }
        if accepted == d {
            self.at += 1;
            return;
        }
        self.passed[d] += 1;
        if d + 1 == o.k - 1 {
            return; // last verified draft: no suffix
        }
        self.eligible += 1;
        self.suffix_accepted += (accepted - d - 1) as u32;
        if o.n == o.k {
            return; // all passed; the last token is a bonus, not a rejection
        }
        let room = (o.k - o.n) as u32;
        self.lost += 1;
        self.lost_pos[accepted] += 1;
        self.cap += room;
        self.cap_first[d] += room;
        // The frozen suffix is one-hot. Its correction samples the target
        // outside that point. A proposal restricted to these same winners
        // cannot accept an out-of-set correction. Credit a perfect remainder
        // for every in-set one: an empirical upper bound, not expected lift.
        if o.hit16 {
            self.hit16 += 1;
            self.hit_pos[accepted] += 1;
            self.cap16 += room;
            if accepted < D - 1 {
                self.cap16_early += room; // keep proposal five deterministic
            }
        }
    }

    fn flush(&mut self, k: usize, prelaunch: bool) {
        if self.matched == 0 {
            return;
        }
        // Disjoint windows. All numeric counts, including histogram bins,
        // are additive. No slot, owner, token, seed, or per-round events.
        tracing::info!(
            k,
            prelaunch,
            matched = self.matched,
            matched_out = self.matched_out,
            rounds = self.rounds,
            out = self.out,
            drained = self.drained,
            unpaired = self.unpaired,
            departed = self.departed,
            before = self.before,
            at = self.at,
            eligible = self.eligible,
            suffix_accepted = self.suffix_accepted,
            lost = self.lost,
            cap = self.cap,
            hit16 = self.hit16,
            cap16 = self.cap16,
            cap16_early = self.cap16_early,
            lengths = %Bins(&self.lengths),
            first = %Bins(&self.first),
            passed = %Bins(&self.passed),
            lost_pos = %Bins(&self.lost_pos),
            cap_first = %Bins(&self.cap_first),
            hit_pos = %Bins(&self.hit_pos),
            "pp_q_profile"
        );
        *self = Self::default();
    }
}

struct Bins<'a>(&'a [u32]);

impl fmt::Display for Bins<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, count) in self.0.iter().enumerate() {
            if i != 0 {
                f.write_str(",")?;
            }
            write!(f, "{count}")?;
        }
        Ok(())
    }
}

// Independent of the adaptive window: include cold starts and graph fallback.
#[derive(Debug, Clone, Default)]
pub(super) struct Profile {
    bins: [[Stats; 2]; 2], // K5/K6 x ordinary/prelaunch
    deferred: Option<Observation>,
}

impl Profile {
    // Called only after prefix, length and owner validation in Trial::finish.
    pub(super) fn record(
        &mut self,
        draw: &Draw,
        k: usize,
        accepted: &[i32],
        paired: bool,
        drained: bool,
    ) {
        let Some((&last, prefix)) = accepted.split_last() else {
            return;
        };
        let o = Observation {
            k,
            n: accepted.len(),
            sparse: draw.sparse,
            paired,
            prelaunch: draw.prelaunch,
            drained,
            first: draw.first,
            hit16: accepted.len() < k
                && draw
                    .candidates
                    .as_ref()
                    .is_some_and(|ids| ids.contains(prefix.len(), last)),
        };
        if drained {
            // The prelaunch seed is still armed. Wait for the matching
            // scheduler seed and anchor; retirement discards unused work.
            self.deferred = Some(o);
        } else {
            self.add(o);
        }
    }

    pub(super) fn consume_drained(&mut self) {
        if let Some(o) = self.deferred.take() {
            self.add(o);
        }
    }

    fn add(&mut self, o: Observation) {
        let stats = &mut self.bins[o.k - B1_SHORT_K][usize::from(o.prelaunch)];
        stats.add(o);
        if stats.matched == WINDOW {
            stats.flush(o.k, o.prelaunch);
        }
    }

    pub(super) fn reset(&mut self) {
        self.deferred = None;
        for (i, pair) in self.bins.iter_mut().enumerate() {
            for (j, stats) in pair.iter_mut().enumerate() {
                stats.flush(B1_SHORT_K + i, j != 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::adaptive_verify::{PrefetchedVerifyResult, SpecSlotState};
    use crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame;
    use crate::pp_worker::q_layout::{GROUPS, STRIDE};
    use crate::pp_worker::sparse_q;

    // Exercise the score-based diagnostic with both support widths. The suffix
    // retains all other IDs but gives them zero tickets.
    fn sample(k: usize, seed: u64, prelaunch: bool) -> (Draw, [i32; D]) {
        let mut packet = vec![0x5747_3136, 42];
        let frame = sparse_frame(k as i32, 512);
        let greedy = [42, 43, 44, 45, 46];
        for (j, row) in frame.proposal_q.chunks_exact(STRIDE).enumerate() {
            let active = [greedy[j] as u32, 404 + j as u32];
            for (slot, pair) in row.chunks_exact(2).enumerate() {
                let id = if cfg!(feature = "pp-wide-q") {
                    // Move the two rank-zero candidates to their stripes, not to new IDs.
                    active
                        .into_iter()
                        .find(|&id| (id % GROUPS) as usize == slot)
                        .unwrap_or(pair[0] + j as u32 * GROUPS)
                } else {
                    pair[0] + j as u32
                };
                let score = if active.contains(&id) { 0.0 } else { f32::MIN };
                packet.extend([score.to_bits(), id]);
            }
        }
        let (ids, q) = sparse_q::sample_scores(&packet, 42, greedy, 129_280, seed).unwrap();
        let draw = Draw::capture(k, &greedy, &ids, &q, prelaunch);
        let again = sparse_q::sample_scores(&packet, 42, greedy, 129_280, seed).unwrap();
        assert_eq!(again, (ids, q));
        (draw, ids)
    }

    #[test]
    fn strict_suffix_only_for_every_departure_and_reply_length() {
        for k in [5, 6] {
            for (seed, d) in [(4, 1), (0, 2), (10, 3), (1, 4), (6, 0)] {
                let (draw, ids) = sample(k, seed, false);
                assert_eq!(draw.first.map_or(0, |i| i + 1), d);
                let mut expected = [42, 43, 44, 45, 46];
                if d != 0 {
                    expected[d - 1] = 404 + (d - 1) as i32;
                }
                assert_eq!(ids, expected);
                for n in 1..=k {
                    let mut p = Profile::default();
                    let mut reply = ids[..n - 1].to_vec();
                    reply.push(404 + (n - 1) as i32);
                    p.record(&draw, k, &reply, true, false);
                    let s = &p.bins[k - 5][0];
                    let passed = d != 0 && n > d;
                    let lost = passed && n < k;
                    let room = if lost { (k - n) as u32 } else { 0 };
                    assert_eq!((s.rounds, s.out, s.lengths[n - 1]), (1, n as u32, 1));
                    assert_eq!(s.before, u32::from(n < d));
                    assert_eq!(s.at, u32::from(n == d));
                    assert_eq!(s.passed.iter().sum::<u32>(), u32::from(passed));
                    assert_eq!(s.eligible, u32::from(passed && d < k - 1));
                    assert_eq!((s.lost, s.hit16), (u32::from(lost), u32::from(lost)));
                    assert_eq!((s.cap, s.cap16), (room, room));
                    assert_eq!(s.cap16_early, if n < D { room } else { 0 });
                    if lost {
                        assert_eq!((s.lost_pos[n - 1], s.hit_pos[n - 1]), (1, 1));
                        assert_eq!(s.cap_first[d - 1], room);
                    }
                }
            }
        }
    }

    #[test]
    fn only_the_rejection_rows_unused_winners_can_cover_the_correction() {
        let (draw, ids) = sample(6, 4, true);
        let mut p = Profile::default();
        for correction in [404, 405, 406, 999] {
            p.record(&draw, 6, &[ids[0], correction], false, false);
        }
        let s = &p.bins[1][1];
        assert_eq!((s.unpaired, s.eligible, s.lost, s.cap), (4, 4, 4, 16));
        assert_eq!((s.hit16, s.cap16), (1, 4));
        assert_eq!(Bins(&s.lost_pos).to_string(), "0,4,0,0,0");
    }

    #[test]
    fn drained_prelaunch_counts_once_on_consumption_never_on_retirement() {
        let (draw, ids) = sample(5, 4, true);
        let mut slot = SpecSlotState::default();
        for consume in [false, true] {
            let accepted = vec![ids[0], 405];
            slot.q_profile.record(&draw, 5, &accepted, true, true);
            slot.prefetched_result = Some(PrefetchedVerifyResult {
                verify_k: 5,
                expected_pos: 100,
                expected_tok: 42,
                accepted_tokens: accepted,
                new_drafts: None,
            });
            assert!(slot.take_verified(101, 42).is_err());
            assert_eq!(slot.q_profile.bins[0][1].rounds, 0);
            if consume {
                assert!(slot.take_verified(100, 42).unwrap().is_some());
                assert!(slot.take_verified(100, 42).unwrap().is_none());
                let s = &slot.q_profile.bins[0][1];
                assert_eq!((s.rounds, s.drained, s.cap), (1, 1, 3));
            }
            slot.clear();
            assert!(slot.q_profile.deferred.is_none());
            assert_eq!(slot.q_profile.bins[0][1].matched, 0);
        }
    }

    #[test]
    fn handshake_and_held_out_are_not_sparse_departures_and_windows_reset() {
        let mut p = Profile::default();
        let cold = Draw::capture(6, &[1; D], &[1; D], &[], false);
        p.record(&cold, 6, &[9], true, false);
        let s = &p.bins[1][0];
        assert_eq!((s.matched, s.matched_out, s.rounds), (1, 1, 0));
        let q = sparse_frame(5, 512).proposal_q;
        let short = Draw::capture(5, &[1; D], &[1, 1, 1, 1, 2], &q, false);
        for _ in 1..WINDOW {
            p.record(&short, 5, &[1, 1, 1, 1, 2], true, false);
        }
        let s = &p.bins[0][0];
        assert_eq!((s.rounds, s.departed, s.cap), (WINDOW - 1, 0, 0));
        p.record(&short, 5, &[9], true, false);
        assert_eq!(p.bins[0][0].rounds, 0);
        assert_eq!(p.bins[1][0].matched, 1);
        p.reset();
        assert_eq!(p.bins[1][0].matched, 0);
    }
}

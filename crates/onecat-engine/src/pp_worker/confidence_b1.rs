// SPDX-License-Identifier: Apache-2.0
//! PP0 only. Stratify the existing marginal-token estimate by the probability
//! of the *drawn* four-draft prefix under the actual sparse proposal law.
//! This is neither target acceptance nor a confidence for one-hot draft five.

use super::{
    B1_SHORT_K, DISCOUNT_BPS, DSPARK_VERIFY_K, HYSTERESIS_BPS, SpecSlotState, Trial, YIELD_WINDOW,
};
use crate::pp_worker::adaptive_verify::LOCAL_VERIFY;
use crate::pp_worker::q_layout::{STRIDE, WINNERS, WORDS};
use crate::pp_worker::sparse_q;
use crate::pp_worker::wire::PpStepWire;

const TICKETS: u128 = 1 << 23;
const PREFIX: usize = B1_SHORT_K - 1;
// A predeclared split, not a prediction: geometric mean Q(y_j | y_<j) >= 1/2.
const CUT: u128 = (TICKETS / 2).pow(PREFIX as u32);
const MIN_PER_BIN: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sample {
    Excluded,
    Missing,
    Low,
    High,
}

impl Sample {
    pub(super) fn for_source(step: &PpStepWire) -> Self {
        let x = &step.input;
        if x.is_pure_decode && x.num_seqs == 1 && x.num_tokens == 1 {
            Self::Missing
        } else {
            Self::Excluded
        }
    }
}

fn classify(q: &[u32], tokens: &[i32; DSPARK_VERIFY_K], vocab: usize) -> Option<Sample> {
    if q.len() != WORDS {
        return None;
    }
    // Also check the held-out ID against the point mass, even for K5. This
    // read-only check never replaces the mandatory producer/wire validation.
    sparse_q::validate(q, tokens, i32::try_from(vocab).ok()?).ok()?;
    let mut joint = 1u128;
    for (row, &id) in q.chunks_exact(STRIDE).zip(&tokens[1..]).take(PREFIX) {
        let &[_, mass] = row.as_chunks::<2>().0.iter().find(|p| p[0] == id as u32)?;
        // Four 23-bit ticket fractions fit exactly. A forced suffix is neutral.
        joint *= u128::from(mass);
    }
    Some(if joint >= CUT {
        Sample::High
    } else {
        Sample::Low
    })
}

impl Trial {
    pub(super) fn select_with_q(&mut self, slot: &SpecSlotState, q: &[u32], vocab: usize) {
        // Keep the cold K6 handshake and never let queueing or a projected
        // multi-client row change the calibration. The optional PP0-only
        // 5120 graph isn't a logical tier: skip its split, don't add a tier.
        if self.confidence == Sample::Excluded
            || !self.yield_only
            || slot.prelaunch_seed.is_some()
            || slot.b1.next != Some((self.position, self.horizon))
            || (cfg!(feature = "pp-local-b1")
                && self.horizon == 8192
                && self.position == LOCAL_VERIFY - B1_SHORT_K as i32)
        {
            self.confidence = Sample::Excluded;
            return;
        }
        let Some((pos, anchor, ids)) = slot.pending_drafts else {
            return;
        };
        if pos != self.position || q.is_empty() {
            return;
        }
        let mut tokens = [anchor; DSPARK_VERIFY_K];
        tokens[1..].copy_from_slice(&ids);
        let Some(sample) = classify(q, &tokens, vocab) else {
            return; // keep choose_yield, never infer Q from acceptance or IDs
        };
        self.confidence = sample;
        if slot.b1.confidence.active {
            // Both arms always verify proposals 1..4 with exactly the same Q.
            // Conditional on reaching 5, the K5 bonus samples p; K6 tests a
            // point mass and corrects to the same p. No look at a fifth draw.
            self.verify_k = if sample == Sample::High {
                DSPARK_VERIFY_K
            } else {
                B1_SHORT_K
            };
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Bin {
    rounds: u32,
    extra: u32,
    useful_six: u32,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Calibration {
    active: bool, // frozen for this window, fitted only on the preceding one
    low: Bin,
    high: Bin,
    excluded: u32,
}

impl Calibration {
    // Window::record has already checked continuity, the peer vote and the
    // producing reply. Use exactly its K5 held-out / K6 full-pass estimator.
    pub(super) fn record(&mut self, sample: Sample, extra: bool, useful_six: u32) {
        let bin = match sample {
            Sample::Excluded => {
                self.excluded += 1;
                return;
            }
            Sample::Missing => return,
            Sample::Low => &mut self.low,
            Sample::High => &mut self.high,
        };
        bin.rounds += 1;
        bin.extra += u32::from(extra);
        bin.useful_six += useful_six;
    }

    pub(super) fn rollover(&self, horizon: i32, base_short: bool, short_rounds: usize) -> Self {
        let low = &self.low;
        let high = &self.high;
        let observed = low.rounds + high.rounds;
        // Split only when the two empirical gains bracket the price of the
        // last row, including the original dead band. Sparse, flat, inverted
        // or mixed windows retain the unconditional yield policy.
        let active = observed == YIELD_WINDOW as u32
            && low.rounds.min(high.rounds) >= MIN_PER_BIN
            && low.extra * 10_000 < low.useful_six * (DISCOUNT_BPS - HYSTERESIS_BPS)
            && high.extra * 10_000 > high.useful_six * (DISCOUNT_BPS + HYSTERESIS_BPS);
        if self.excluded != YIELD_WINDOW as u32 {
            tracing::info!(
                horizon,
                winners = WINNERS,
                discount_bps = DISCOUNT_BPS,
                active = self.active,
                next_active = active,
                excluded = self.excluded,
                missing = YIELD_WINDOW as u32 - observed - self.excluded,
                low = low.rounds,
                low_extra = low.extra,
                low_u6 = low.useful_six,
                high = high.rounds,
                high_extra = high.extra,
                high_u6 = high.useful_six,
                base_short,
                k5_rounds = short_rounds,
                to_k5 = if base_short { 0 } else { short_rounds },
                to_k6 = if base_short {
                    YIELD_WINDOW - short_rounds
                } else {
                    0
                },
                "pp_confidence_b1"
            );
        }
        Self {
            active,
            ..Self::default()
        }
    }
}

#[cfg(test)]
#[path = "confidence_b1_tests.rs"]
mod tests;

// SPDX-License-Identifier: Apache-2.0
//! Read-only W4early calibration. No extra collective, logprobs, RNG or sampling
//! change. The dedicated probe seed selects diagnostics only; do not use those
//! requests for throughput. Do not log token IDs, supports, logits or seeds.

use anyhow::Result;
use onecat_models::DeepseekV41Rank;
use onecat_ops::{OnecatStream, PinnedBuf};

use super::proposal_stats::{Totals, observe};
use super::stage_sparse_state::{SPARSE_PACK_STRIDE, d2h};
use super::wire::{PpStepWire, PpWireFrame, STEP_MODE_VERIFY6_DSPARK};
use crate::engine::sampler::derive_seq_seed;

const CALIBRATION: u64 = 0x4453_5041_524b;
const HEADER: u32 = 0x5742_3401;
const PACKET: usize = 42; // header, anchor, then 5 steps x 4 ranks x (score, ID)
const CAP: usize = PACKET + 4 * 6 * SPARSE_PACK_STRIDE;

#[derive(Clone, Copy)]
struct Chain {
    generated: u64,
    rounds: u64,
    slot: i32,
    pos: i32,
    anchor: i32,
}

impl Chain {
    // The first verify establishes ownership. Never inspect its predecessor:
    // a prefill, padded draft or an intervening frame may own that scratch.
    fn arrive(prior: Option<Self>, seed: u64, slot: i32, pos: i32, anchor: i32) -> Option<Self> {
        if seed == derive_seq_seed(CALIBRATION, 1) {
            return Some(Self {
                generated: 1,
                rounds: 0,
                slot,
                pos,
                anchor,
            });
        }
        prior.filter(|p| {
            (p.slot, p.pos, p.anchor) == (slot, pos, anchor)
                && seed == derive_seq_seed(CALIBRATION, p.generated)
        })
    }

    fn advance(self, pos: i32, anchor: i32, k: i32) -> Option<Self> {
        let emitted = pos.checked_sub(self.pos)?;
        if !(1..=k).contains(&emitted) {
            return None;
        }
        Some(Self {
            generated: self.generated.checked_add(emitted as u64)?,
            rounds: self.rounds.checked_add(1)?,
            pos,
            anchor,
            ..self
        })
    }
}

pub(super) struct Shadow {
    chain: Option<Chain>,
    host: Option<PinnedBuf<u32>>,
    totals: Totals,
}

impl Shadow {
    pub(super) fn new(enabled: bool) -> Self {
        let host = enabled
            .then(|| PinnedBuf::zeroed(CAP))
            .transpose()
            .unwrap_or_else(|e| {
                tracing::warn!(error = %e, "proposal diagnostic disabled: no pinned scratch");
                None
            });
        Self {
            chain: None,
            host,
            totals: Totals::default(),
        }
    }

    pub(super) fn enter(&mut self, f: &PpWireFrame) {
        let prior = self.chain.take();
        let s = &f.step;
        if self.host.is_none()
            || f.mode != STEP_MODE_VERIFY6_DSPARK
            || !matches!(s.input.max_q_len, 5 | 6)
            || s.graph_bucket != Some(1)
            || !s.b1_sampling()
            || s.top_ks != [64]
            || s.top_ps != [1.0]
            || s.min_ps != [0.0]
            || s.step_offset != 0
            || !s.input.reset_state_slots.is_empty()
        {
            return;
        }
        if let ([seed], [slot], [pos, ..], [anchor, ..]) = (
            s.seeds.as_slice(),
            s.input.state_slots.as_slice(),
            s.input.positions.as_slice(),
            s.input.token_ids.as_slice(),
        ) {
            self.chain = Chain::arrive(prior, *seed, *slot, *pos, *anchor);
        }
    }

    pub(super) fn drafted(&mut self, positions: &[i32], tokens: &[i32], k: usize) {
        self.chain = self.chain.take().and_then(|p| match (positions, tokens) {
            ([pos], [anchor]) => p.advance(*pos, *anchor, k as i32),
            _ => None,
        });
    }

    /// B1 only. Caller has already enqueued the normal TP4 gather + sampler;
    /// the usual D2H fence guards both asynchronous copies and packet reuse.
    pub(super) fn enqueue(
        &mut self,
        runner: &DeepseekV41Rank,
        k: usize,
        gathered: *const u32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.chain.is_none_or(|p| p.rounds % 8 != 1) || !matches!(k, 5 | 6) {
            return Ok(false);
        }
        let Some(dst) = &mut self.host else {
            return Ok(false);
        };
        let (markov, target) = dst.as_mut_slice().split_at_mut(PACKET);
        if !runner.dspark_read_proposal_sample(markov, stream)? {
            return Ok(false);
        }
        d2h(
            &mut target[..4 * k * SPARSE_PACK_STRIDE],
            gathered.cast(),
            stream,
        )?;
        Ok(true)
    }

    pub(super) fn after_sync(&mut self, step: &PpStepWire, vocab: i32) {
        let Some(dst) = &mut self.host else { return };
        let k = step.input.max_q_len as usize;
        let buf = dst.as_mut_slice();
        let (markov, gathered) = buf[..PACKET + 4 * k * SPARSE_PACK_STRIDE].split_at(PACKET);
        let row = &step.input.token_ids;
        let observation = if markov[0] == HEADER && row.first() == Some(&(markov[1] as i32)) {
            observe(gathered, &markov[2..], row, vocab)
        } else {
            None
        };
        buf.fill(0);
        self.totals.add(observation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_adjacent_probe_frames_can_read_the_last_draft() {
        let seed = |n| derive_seq_seed(CALIBRATION, n);
        let first = Chain::arrive(None, seed(1), 2, 65_531, 90).unwrap();
        assert_eq!(first.rounds, 0);
        assert!(first.advance(65_537, 11, 5).is_none());
        let next = first.advance(65_537, 11, 6);
        let at = |s, slot, pos, tok| Chain::arrive(next, s, slot, pos, tok);
        assert_eq!(at(seed(7), 2, 65_537, 11).unwrap().rounds, 1);
        assert!(at(seed(6), 2, 65_537, 11).is_none());
        assert!(at(seed(7), 1, 65_537, 11).is_none());
        assert!(at(seed(7), 2, 65_536, 11).is_none());
        assert!(at(seed(7), 2, 65_537, 12).is_none());
        assert!(Chain::arrive(None, seed(7), 2, 65_537, 11).is_none());
        assert!(Chain::arrive(None, 0, 2, 65_531, 90).is_none());
    }
}

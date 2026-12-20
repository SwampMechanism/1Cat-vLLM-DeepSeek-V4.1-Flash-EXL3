// SPDX-License-Identifier: Apache-2.0
//! Interleave isolated PP2 work at the existing prompt boundaries. No changes
//! to prefill cuts, page reservations or the number of tokens in a verify.
use super::{ActiveSequence, ContinuousScheduler, ScheduledStep};
use std::time::Duration;

#[derive(Default)]
pub(super) struct DecodeTurn {
    owner: Option<u64>,
    first: bool,
    left: Duration,
    steps: u8,
}
impl DecodeTurn {
    pub(super) fn single(step: &ScheduledStep) -> Self {
        Self {
            owner: step.seqs.first().map(|s| s.seq_id),
            first: true,
            ..Self::default()
        }
    }

    pub(super) fn cancel_extra(&mut self) {
        self.left = Duration::ZERO;
        self.steps = 0;
    }

    fn grant(&mut self, cost: Duration, left: usize, prompt: usize, near: bool) {
        self.cancel_extra();
        // The near-verify profile tightens the common 1100 ms ceiling and
        // budgets a short turn even between a tiny prompt and its replay.
        let (tenths, ms) = match left {
            1..1024 if near && prompt < 2048 => (3, 120),
            0..1024 => return,
            1024..8192 => (4, 440),
            8192..16384 => (6, 630),
            16384..24576 => (10, 880),
            _ => (16, 1100),
        };
        let cap = Duration::from_millis(if near { ms } else { 1100 });
        self.left = (cost.saturating_mul(tenths) / 10).min(cap);
        self.steps = 48;
    }

    pub(super) fn take(&mut self, running: &[ActiveSequence]) -> bool {
        // The mandatory yield belongs to the decoders, even if the last
        // prompt just finished. Only the extra steps belong to its owner.
        if std::mem::take(&mut self.first) {
            return true;
        }
        if self.left.is_zero()
            || self.steps == 0
            || !running
                .iter()
                .any(|s| Some(s.req.id) == self.owner && s.is_prefilling())
        {
            return false;
        }
        self.steps -= 1;
        true
    }
}

impl ContinuousScheduler {
    pub(super) fn pp_fair_turns(&self) -> bool {
        cfg!(feature = "pp-fair-turns")
            && self.isolated_pp_prefill()
            && self.policy.pp_stages() == 2
    }

    // Charge only successfully executed work, once per drained physical turn,
    // regardless of draft width, acceptance or how many FIFO replies it used.
    pub(crate) fn observe_pp_turn(&mut self, step: &ScheduledStep, elapsed: Duration) {
        if !self.pp_fair_turns() || self.running.len() < 2 {
            return;
        }
        if step.input.is_pure_decode {
            self.pp_turn.left = self.pp_turn.left.saturating_sub(elapsed);
            return;
        }
        let near = cfg!(feature = "pp-near-verify");
        if !self.pp_turn.first || !self.waiting.is_empty() || (near && self.running.len() != 2) {
            return;
        }
        let [meta] = step.seqs.as_slice() else {
            return;
        };
        if Some(meta.seq_id) != self.pp_turn.owner {
            return;
        }
        // The submitted cursor includes the drained frame. In a wider mixed
        // batch the shortest remaining prompt limits all decoders' shared turn.
        let remaining = |s: &ActiveSequence| s.req.prompt_tokens.len().saturating_sub(s.kv_len);
        if let Some(seq) = self
            .running
            .iter()
            .filter(|s| s.is_prefilling())
            .min_by_key(|s| remaining(s))
            && (!near || seq.req.vision_images.is_empty())
        {
            self.pp_turn
                .grant(elapsed, remaining(seq), seq.req.prompt_tokens.len(), near);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_quanta_for_tiny_bodies_and_long_drains() {
        for (remaining, prompt, fair_ms, near_ms) in [
            (0, 512, 0, 0),
            (128, 512, 0, 120),
            (128, 8192, 0, 0),
            (4096, 8192, 800, 440),
            (8192, 16384, 1100, 630),
            (16384, 24576, 1100, 880),
            (64000, 65536, 1100, 1100),
        ] {
            let mut t = DecodeTurn::default();
            for (near, ms) in [(true, near_ms), (false, fair_ms)] {
                t.grant(Duration::from_secs(2), remaining, prompt, near);
                assert_eq!(t.left, Duration::from_millis(ms));
            }
        }
    }
}

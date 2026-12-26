// SPDX-License-Identifier: Apache-2.0
//! Host-only C1 turnaround. The previous PP1 reply and the next dispatch
//! share a coordinator clock. Never infer this gap from GPU subsamples.

use std::time::Instant;

use super::wire::PpWireFrame;
use crate::scheduler::ScheduledStep;

#[derive(Default)]
pub(super) struct Probe {
    entry: Option<(u64, Instant)>,
    current: Option<Submission>,
    reply: Option<(Instant, usize)>,
    previous: Option<Turn>,
}

pub(super) struct Launch {
    seq: u64,
    owner: u64,
    slot: i32,
    position: i32,
    k: i32,
    entry: Instant,
    dispatch: Instant,
}

struct Submission {
    launch: Launch,
    sent: Instant,
    submitted: Instant,
}

struct Turn {
    submission: Submission,
    reply: Instant,
    accepted: usize,
    exit: Instant,
}

impl Probe {
    pub(super) fn enter(&mut self, step: &ScheduledStep, drained_pp2: bool) {
        let now = Instant::now();
        let x = &step.input;
        if drained_pp2
            && x.is_pure_decode
            && x.reset_state_slots.is_empty()
            && let [row] = step.seqs.as_slice()
        {
            self.entry = Some((row.seq_id, now));
        } else {
            *self = Self::default();
        }
    }

    pub(super) fn launch(&mut self, frame: &PpWireFrame, seq: u64) -> Option<Launch> {
        let (owner, entry) = self.entry.take()?;
        let x = &frame.step.input;
        if !frame.b1_trial() || !matches!(x.max_q_len, 5 | 6) {
            return None;
        }
        Some(Launch {
            seq,
            owner,
            slot: *x.state_slots.first()?,
            position: *x.positions.first()?,
            k: x.max_q_len,
            entry,
            dispatch: Instant::now(),
        })
    }

    pub(super) fn submitted(&mut self, launch: Option<Launch>, sent: Instant) {
        let submitted = Instant::now();
        let Some(launch) = launch else { return };
        // Report only after the next PP0 enqueue, not on the path to it.
        if let Some(prev) = self.previous.take()
            && prev.consecutive(&launch)
        {
            prev.report(&launch);
        }
        self.current = Some(Submission {
            launch,
            sent,
            submitted,
        });
    }

    pub(super) fn reply(&mut self, paired: bool, accepted: usize) {
        if paired && self.current.is_some() {
            self.reply = Some((Instant::now(), accepted));
        }
    }

    // Only reached after ID, acceptance and trial-prefix validation.
    pub(super) fn exit(&mut self) {
        self.previous = match (self.current.take(), self.reply.take()) {
            (Some(submission), Some((reply, accepted))) => Some(Turn {
                submission,
                reply,
                accepted,
                exit: Instant::now(),
            }),
            _ => None,
        };
    }
}

impl Turn {
    fn consecutive(&self, next: &Launch) -> bool {
        let prev = &self.submission.launch;
        prev.seq.checked_add(1) == Some(next.seq)
            && prev.owner == next.owner
            && prev.slot == next.slot
            && prev.position.checked_add(self.accepted as i32) == Some(next.position)
    }

    fn report(&self, next: &Launch) {
        let us = |a: Instant, b: Instant| b.duration_since(a).as_secs_f64() * 1e6;
        let s = &self.submission;
        let p = &s.launch;
        tracing::info!(
            step_seq = p.seq,
            next_step_seq = next.seq,
            position = p.position,
            k = p.k,
            next_k = next.k,
            accepted = self.accepted,
            encode_send_us = us(p.dispatch, s.sent),
            pp0_submit_us = us(s.sent, s.submitted),
            reply_wait_us = us(s.submitted, self.reply),
            retire_us = us(self.reply, self.exit),
            outside_us = us(self.exit, next.entry),
            prepare_us = us(next.entry, next.dispatch),
            turnaround_us = us(self.reply, next.dispatch),
            cycle_us = us(p.dispatch, next.dispatch),
            "pp_c1_turn"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch(seq: u64, position: i32, k: i32) -> Launch {
        let entry = Instant::now();
        Launch {
            seq,
            owner: 42,
            slot: 1,
            position,
            k,
            entry,
            dispatch: entry,
        }
    }

    #[test]
    fn joins_across_width_and_page_but_not_intervening_work_or_reuse() {
        let mut probe = Probe::default();
        let start = launch(11, 13, 6);
        let sent = start.dispatch;
        probe.submitted(Some(start), sent);
        probe.reply(true, 4);
        probe.exit();
        let turn = probe.previous.unwrap();
        assert!(turn.consecutive(&launch(12, 17, 5)));
        assert!(!turn.consecutive(&launch(13, 17, 5)));
        assert!(!turn.consecutive(&launch(12, 18, 5)));
        assert!(!turn.consecutive(&Launch {
            owner: 43,
            ..launch(12, 17, 5)
        }));
        assert!(!turn.consecutive(&Launch {
            slot: 2,
            ..launch(12, 17, 5)
        }));
    }

    #[test]
    fn unpaired_or_missing_submission_cannot_bridge_a_gap() {
        let mut probe = Probe::default();
        for (seq, paired, expected) in [(0, true, true), (1, false, false), (2, true, true)] {
            probe.submitted(Some(launch(seq, 5, 5)), Instant::now());
            probe.reply(paired, 1);
            probe.exit();
            assert_eq!(probe.previous.is_some(), expected);
        }
        probe.exit();
        assert!(probe.previous.is_none());
    }
}

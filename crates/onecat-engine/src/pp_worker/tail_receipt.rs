// SPDX-License-Identifier: Apache-2.0
//! A conservative frontier for an isolated DSpark reply. An issued verify is
//! not a receipt. Never use positions from the final K-wide write itself.

use super::adaptive_verify::SpecSlotState;
use super::coordinator::PpCoordinator;
use crate::scheduler::ScheduledStep;

/// Only the first count-1 outputs were verify inputs. The final output is
/// a correction or bonus, and must be the *next* anchor, never a cached row.
#[derive(Clone, Debug)]
pub(super) struct Issued {
    pub(super) pos: i32,
    pub(super) tok: i32,
    pub(super) k: usize,
    pub(super) drafts: [i32; 5],
}

impl Issued {
    fn matches(&self, pos: i32, anchor: &[i32], width: usize, ids: &[i32]) -> bool {
        let Some((_, matched)) = ids.split_last() else {
            return false;
        };
        self.pos == pos
            && anchor == [self.tok]
            && matches!(width, 4 | 5)
            && self.k == width + 1
            && matched.len() <= width
            && self.drafts.starts_with(matched)
    }
}

/// The receipt is a host ownership proof, NOT an asynchronous write fence.
/// Before any rank reuses its resident window, retire all prior compute and
/// staging copies locally and rendezvous with the other three peer readers.
/// Stage-local KV does not cross the IB link. Both stages negotiate this guard.
#[cfg(feature = "pp-tail-reuse")]
pub(super) fn acquire_window(
    frame: &super::wire::PpWireFrame,
    gate: &super::step_gate::StepGate,
    stream: onecat_ops::OnecatStream,
) -> anyhow::Result<()> {
    let step = &frame.step;
    let x = &step.input;
    if !x.is_pure_decode
        && !x.reset_state_slots.is_empty()
        && step.restore_gdn_copies.is_empty()
        && x.positions.first().is_some_and(|&p| p > 0)
    {
        onecat_ops::stream_sync(stream)?;
        gate.wait()?;
    }
    Ok(())
}

impl PpCoordinator {
    pub(crate) fn begin_tail_issue(&mut self, step: &ScheduledStep) -> bool {
        let ([row], &[slot]) = (step.seqs.as_slice(), step.input.state_slots.as_slice()) else {
            return false;
        };
        if !step.input.is_pure_decode
            || !self.in_flight.is_empty()
            || !step.released_gdn_slots.is_empty()
            || !self.pending_kv_copy_src.is_empty()
            || !self.pending_kv_copy_dst.is_empty()
        {
            return false;
        }
        let Some(st) = self.spec_slots.get_mut(slot as usize) else {
            return false;
        };
        st.issued_tail = None;
        st.owner == Some(row.seq_id)
            && st.prefetched_result.is_none()
            && st.prelaunch_seed.is_none()
            && st.pending_drafts.is_some()
    }

    pub(crate) fn tail_receipt(
        &mut self,
        step: &ScheduledStep,
        widths: &[usize],
        accepted: &[Vec<i32>],
    ) -> Option<(u64, i32, usize)> {
        let ([row], &[slot], &[pos], &[width], [ids]) = (
            step.seqs.as_slice(),
            step.input.state_slots.as_slice(),
            step.input.positions.as_slice(),
            widths,
            accepted,
        ) else {
            return None;
        };
        if !self.is_two_stage()
            || !self.dspark_enabled
            || !self.spec_dynamic
            || self.block_size != 16
            || !self.in_flight.is_empty()
            || !step.input.is_pure_decode
            || step.input.num_tokens != 1
            || step.input.num_seqs != 1
            || !step.input.reset_state_slots.is_empty()
            || !row.jump_forward_tokens.is_empty()
            || !matches!(width, 4 | 5)
            || !(1..=width + 1).contains(&ids.len())
            || self.pending_commit_slots != [slot]
            || self.pending_commit_accept_idx != [(ids.len() - 1) as i32]
            || !self.pending_kv_copy_src.is_empty()
            || !self.pending_kv_copy_dst.is_empty()
        {
            return None;
        }
        let state = self.spec_slots.get_mut(usize::try_from(slot).ok()?)?;
        if !state
            .issued_tail
            .take()?
            .matches(pos, &step.input.token_ids, width, ids)
        {
            return None;
        }
        let pos = usize::try_from(pos).ok()?;
        let end = aligned_frontier(state, row.seq_id, pos, ids)?;
        Some((row.seq_id, slot, end))
    }
}

fn aligned_frontier(st: &SpecSlotState, id: u64, pos: usize, ids: &[i32]) -> Option<usize> {
    let (p, t, _) = st.pending_drafts.as_ref()?;
    if st.owner != Some(id)
        || st.prelaunch_seed.is_some()
        || st.prefetched_result.is_some()
        || usize::try_from(*p).ok()? != pos.checked_add(ids.len())?
        || Some(t) != ids.last()
    {
        return None;
    }
    // One further whole block behind the input position. Drop, rather than
    // transferring, any staged or awaiting-copy pages on final slot release.
    let end = pos.checked_sub(16)? / 16 * 16;
    (end > 0
        && st
            .staged_blocks
            .iter()
            .all(|&(logical, _)| logical >= end / 16))
    .then_some(end)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_dispatch_owns_the_reply_not_the_pre_resampling_offer() {
        for k in [5, 6] {
            let mut st = SpecSlotState {
                pending_drafts: Some((119, 42, [1, 2, 3, 4, 5])),
                ..Default::default()
            };
            let mut ids = Vec::new();
            st.append_verify_row(119, 42, k, &mut ids, &mut Vec::new())
                .unwrap();
            let sent = st.issued_tail.as_ref().unwrap();
            for n in 1..=k {
                let mut accepted = ids[1..n].to_vec();
                accepted.push(99);
                assert!(sent.matches(119, &[42], k - 1, &accepted));
                assert!(!sent.matches(119, &[42], if k == 5 { 5 } else { 4 }, &accepted));
                assert!(!sent.matches(119, &[24], k - 1, &accepted));
                assert!(!sent.matches(120, &[42], k - 1, &accepted));
                if n > 1 {
                    accepted[n - 2] = 7;
                    assert!(!sent.matches(119, &[42], k - 1, &accepted));
                }
            }
            st.clear();
            assert!(st.issued_tail.is_none());
        }
    }
    #[test]
    fn frontier_excludes_final_verify_and_undelivered_pages() {
        for pos in 128..160 {
            for n in 1..=6 {
                let ids = vec![42; n];
                let mut s = SpecSlotState {
                    owner: Some(9),
                    pending_drafts: Some(((pos + n) as i32, 42, [0; 5])),
                    ..Default::default()
                };
                let end = aligned_frontier(&s, 9, pos, &ids).unwrap();
                assert_eq!(end % 16, 0);
                assert!((16..32).contains(&(pos - end)));
                assert_eq!(aligned_frontier(&s, 10, pos, &ids), None);
                assert_eq!(aligned_frontier(&s, 9, pos + 1, &ids), None);
                s.staged_blocks.push((end / 16, 1));
                assert_eq!(aligned_frontier(&s, 9, pos, &ids), Some(end));
                s.staged_blocks.push((end / 16 - 1, 2));
                assert_eq!(aligned_frontier(&s, 9, pos, &ids), None);
                s.staged_blocks.clear();
                s.prelaunch_seed = Some(10);
                assert_eq!(aligned_frontier(&s, 9, pos, &ids), None);
            }
        }
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Only an anchor-checked, slot-owned B1 trial can spend an offer.
//! Conditional drafts are already drawn; only legacy scores need a CPU draw.
//! The full support travels with the actual verify frame, never in a mutable
//! GPU cache keyed by a slot that could have been retired or preempted.

use anyhow::{Result, ensure};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
use onecat_ops::{DeviceBuffer, OnecatStream, PinnedBuf, Session};

use super::adaptive_verify::SpecSlotState;
use super::q_layout::{PACKET, WORDS};
use super::sparse_q;
use super::wire::{PpStepWire, PpWireFrame};

const VOCAB: i32 = 129_280;

pub(super) fn eligible(s: &PpStepWire) -> bool {
    s.b1_sampling()
        && s.top_ks == [64]
        && s.top_ps == [1.0]
        && s.min_ps == [0.0]
        && s.step_offset == 0
        && s.seeds.len() == 1
        && s.input.reset_state_slots.is_empty()
}

pub(super) fn paired(frame: &PpWireFrame) -> bool {
    frame.b1_trial() && eligible(&frame.step) && matches!(frame.step.input.max_q_len, 5 | 6)
}

pub(super) fn check_frame(frame: &PpWireFrame) -> Result<()> {
    ensure!(
        paired(frame),
        "proposal outside synchronous sparse verification"
    );
    sparse_q::validate(&frame.proposal_q, &frame.step.input.token_ids, VOCAB)
}

#[derive(Debug, Clone)]
pub(super) struct Offer {
    owner: u64,
    anchor: (i32, i32, [i32; DSPARK_BLOCK_SIZE]),
    packet: Vec<u32>,
}

impl SpecSlotState {
    pub(super) fn save_groups(&mut self, packet: Vec<u32>) {
        self.save_groups_at(self.pending_drafts, packet);
    }

    /// Drained results become pending only on the scheduler's next matching
    /// anchor. The offer must be bound to that deferred anchor, not the old one.
    pub(super) fn save_groups_at(
        &mut self,
        anchor: Option<(i32, i32, [i32; DSPARK_BLOCK_SIZE])>,
        packet: Vec<u32>,
    ) {
        self.groups = match (self.owner, anchor) {
            (Some(owner), Some(anchor)) if !packet.is_empty() => Some(Offer {
                owner,
                anchor,
                packet,
            }),
            _ => None,
        };
    }

    pub(super) fn draw_groups(&mut self, s: &PpStepWire, vocab: usize) -> Result<Vec<u32>> {
        let Some(offer) = self.groups.take() else {
            return Ok(Vec::new());
        };
        if !eligible(s)
            || vocab != VOCAB as usize
            || self.owner != Some(offer.owner)
            || self.pending_drafts != Some(offer.anchor)
        {
            return Ok(Vec::new());
        }
        let (pos, token, original) = offer.anchor;
        ensure!(
            s.input.positions == [pos] && s.input.token_ids == [token],
            "proposal anchor mismatch"
        );
        let (draw, q) = sparse_q::sample(&offer.packet, token, original, VOCAB, s.seeds[0])?;
        // After sampling there is no legal fallback to a one-hot verifier.
        self.pending_drafts = Some((pos, token, draw));
        Ok(q)
    }
}

pub(super) struct Scratch {
    pub(super) packet: PinnedBuf<u32>,
    pub(super) q: DeviceBuffer,
}

impl Scratch {
    pub(super) fn new(sess: &Session, stream: OnecatStream) -> Result<Self> {
        ensure!(
            onecat_models::DeepseekV41Rank::DSPARK_GROUP_PACKET_WORDS == PACKET,
            "engine and drafter proposal widths differ"
        );
        Ok(Self {
            packet: PinnedBuf::zeroed(PACKET)?,
            q: sess.alloc_zeroed(WORDS * size_of::<u32>(), stream)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame;

    #[test]
    fn drained_and_immediate_offers_replay_once_across_prelaunch() -> Result<()> {
        let (packet, ids) = sparse_q::test_packet(1234, 42);
        sparse_q::check_generation(&packet, sparse_q::branch_tickets(1234), 42, &ids)?;
        let pending = Some((101, 42, ids));
        let mut s = sparse_frame(1, 102).step;
        s.input.is_pure_decode = true;
        s.seeds[0] = 1237;
        let mut slot = SpecSlotState {
            owner: Some(23),
            ..Default::default()
        };
        for drained in [false, true] {
            if drained {
                slot.save_groups_at(pending, packet.clone());
                slot.pending_drafts = pending;
            } else {
                slot.pending_drafts = pending;
                slot.save_groups(packet.clone());
            }
            slot.prelaunch_seed = Some(s.seeds[0]);
            let q = slot.draw_groups(&s, VOCAB as usize)?;
            assert_eq!(q.len(), WORDS);
            if cfg!(feature = "pp-branch-q") {
                assert_eq!(q, packet[2..]);
            }
            assert_eq!(slot.pending_drafts, pending);
            assert!(slot.draw_groups(&s, VOCAB as usize)?.is_empty());
            slot.confirm_prelaunch_seed(&s, 0)?;
            let mut tokens = Vec::new();
            slot.append_verify_row(101, 42, 5, &mut tokens, &mut Vec::new())?;
            sparse_q::validate(&q, &tokens, VOCAB)?;
        }
        Ok(())
    }

    #[test]
    fn clearing_a_slot_drops_unspent_proposals() {
        let mut slot = SpecSlotState {
            owner: Some(23),
            pending_drafts: Some((33, 12, [1; 5])),
            ..Default::default()
        };
        slot.save_groups(vec![1; PACKET]);
        assert!(slot.groups.is_some());
        slot.clear();
        assert!(slot.groups.is_none());
        slot.save_groups(vec![1; PACKET]);
        assert!(slot.groups.is_none());
    }
}

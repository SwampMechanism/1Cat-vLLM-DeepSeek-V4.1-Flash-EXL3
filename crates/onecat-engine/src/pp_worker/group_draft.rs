// SPDX-License-Identifier: Apache-2.0
//! Only an anchor-checked, slot-owned B1 trial may draw an
//! alternative. Until then the ordinary five argmax IDs are authoritative.
//! The full support travels with the actual verify frame, never in a mutable
//! GPU cache keyed by a slot that could have been retired or preempted.

use anyhow::{Result, ensure};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
use onecat_ops::{DeviceBuffer, OnecatStream, PinnedBuf, Session};

use super::adaptive_verify::SpecSlotState;
use super::sparse_q::{self, PACKET, WORDS};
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
        Ok(Self {
            packet: PinnedBuf::zeroed(PACKET)?,
            q: sess.alloc_zeroed(WORDS * size_of::<u32>(), stream)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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

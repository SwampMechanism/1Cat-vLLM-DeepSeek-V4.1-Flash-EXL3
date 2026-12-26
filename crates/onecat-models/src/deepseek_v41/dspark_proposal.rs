// SPDX-License-Identifier: Apache-2.0
//! Additional inputs for the B1 graph. Never reuse a previous row's tickets,
//! including on the first draft after prefill, cancellation or slot replacement.
use super::{DSPARK_BLOCK_SIZE, DeepseekV41Rank};
use anyhow::{Result, ensure};
use onecat_ops::{Comm, DevicePtr, Event, OnecatStream, Session, mem};

const GROUP_OFFSET: usize = 13 * 1024;
const CONTROL_OFFSET: usize = 16 * 1024;
const BINS: usize = if cfg!(feature = "wide-q") { 32 } else { 16 };
const _: () = assert!(
    GROUP_OFFSET + DeepseekV41Rank::DSPARK_GROUP_PACKET_WORDS * size_of::<u32>() <= CONTROL_OFFSET
);
// The allocation size selects the CUDA ABI. Both versions transfer only eight
// control words; the extra 32 bytes in the wide workspace are reserved.
pub(super) const WORKSPACE_BYTES: usize = CONTROL_OFFSET
    + if cfg!(feature = "wide-q") {
        64
    } else if cfg!(feature = "branch-q") {
        32
    } else {
        0
    };
#[cfg(feature = "branch-q")]
pub(super) const CONTROL_WORDS: usize = 8;
#[cfg(feature = "branch-q")]
const ENABLE: u32 = if cfg!(feature = "wide-q") {
    0x5142_4e33 // Y1: same workspace as the old wide kernel, different grouping.
} else {
    0x5142_4e31
};

#[cfg(feature = "branch-q")]
fn control(tickets: Option<[u32; 4]>) -> Result<[u32; CONTROL_WORDS]> {
    let mut words = [0; CONTROL_WORDS];
    if let Some(t) = tickets {
        ensure!(
            t.into_iter().all(|x| x < (1 << 23)),
            "invalid Markov ticket"
        );
        words[0] = ENABLE;
        words[1..=4].copy_from_slice(&t);
    }
    Ok(words)
}

impl DeepseekV41Rank {
    /// Rank-zero observation, including the two-word header.
    pub const DSPARK_GROUP_PACKET_WORDS: usize = 2 + DSPARK_BLOCK_SIZE * BINS * 2;

    fn supports_markov_groups(&self, bucket: Option<usize>) -> bool {
        bucket == Some(1)
            && self.tp_size == 4
            && self.pp_size == 2
            && self.is_last_stage()
            && self.vocab_size == 129_280
            && self.lm_head.p2p_ll_handle().is_some()
            && (!cfg!(feature = "wide-q")
                || (self.lm_head.is_sharded() && self.lm_head.vocab_local == 32_320))
    }

    /// Optional diagnostic scratch left by the previous B1 Markov replay.
    /// Enqueue only on rank zero's compute stream before the next draft;
    /// the caller owns the pinned destination through the normal sample fence.
    #[cfg(feature = "dspark-proposal-shadow")]
    pub fn dspark_read_proposal_sample(
        &self,
        dst: &mut [u32],
        stream: OnecatStream,
    ) -> Result<bool> {
        const OFFSET: usize = 12 * 1024; // kShadowOffset in v41_markov_5step.cu
        if self.rank != 0
            || self.tp_size != 4
            || self.pp_size != 2
            || !self.is_last_stage()
            || self.lm_head.p2p_ll_handle().is_none()
            || self.dspark_draft_graph_bucket(1) != Some(1)
            || dst.len() != 42
        {
            return Ok(false);
        }
        let ws = &self.dspark_ref()?.d_markov_state_ws;
        if ws.len() < OFFSET + std::mem::size_of_val(dst) {
            return Ok(false);
        }
        mem::memcpy_d2h_slice_async(dst, DevicePtr::from_buf_offset(ws, OFFSET), stream)?;
        Ok(true)
    }

    /// Immediately after the B1 replay, before the usual rank-zero draft
    /// fence. The caller keeps `dst` pinned and alive through that fence.
    pub fn dspark_read_groups(&self, dst: &mut [u32], stream: OnecatStream) -> Result<bool> {
        if self.rank != 0
            || dst.len() != Self::DSPARK_GROUP_PACKET_WORDS
            || !self.supports_markov_groups(self.dspark_draft_graph_bucket(1))
        {
            return Ok(false);
        }
        let ds = self.dspark_ref()?;
        // Disarmed wide replays publish only a legacy 16-way score packet.
        // Never copy its stale tail into a conditional offer.
        #[cfg(feature = "wide-q")]
        if ds.h_branch.as_slice().first() != Some(&ENABLE) {
            return Ok(false);
        }
        let ws = &ds.d_markov_state_ws;
        ensure!(ws.len() == WORKSPACE_BYTES, "wrong Markov workspace");
        mem::memcpy_d2h_slice_async(dst, DevicePtr::from_buf_offset(ws, GROUP_OFFSET), stream)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dspark_enqueue_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<usize> {
        self.dspark_enqueue_proposal_5(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            stream,
            ev_meta_done,
            None,
        )
    }

    #[cfg(feature = "branch-q")]
    pub(super) fn stage_markov_tickets(
        &mut self,
        tickets: Option<[u32; 4]>,
        bucket: Option<usize>,
        stream: OnecatStream,
    ) -> Result<()> {
        use onecat_ops::DeviceMutPtr;
        ensure!(
            tickets.is_none() || self.supports_markov_groups(bucket),
            "unsupported conditional draft"
        );
        // Eager B1 also sees this workspace. An ordinary call always disarms
        // it. Copy on compute before ev_meta_done: h_branch has exactly the
        // same lifetime and reuse fence as the other pinned draft metadata.
        let ds = self.dspark_mut()?;
        let src = ds.h_branch.as_mut_slice();
        ensure!(
            src.len() == CONTROL_WORDS && ds.d_markov_state_ws.len() == WORKSPACE_BYTES,
            "wrong conditional workspace"
        );
        src.copy_from_slice(&control(tickets)?);
        mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&ds.d_markov_state_ws, CONTROL_OFFSET),
            src,
            stream,
        )
    }

    #[cfg(not(feature = "branch-q"))]
    pub(super) fn stage_markov_tickets(
        &mut self,
        tickets: Option<[u32; 4]>,
        _: Option<usize>,
        _: OnecatStream,
    ) -> Result<()> {
        ensure!(tickets.is_none(), "conditional draft disabled");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markov_workspace_matches_the_selected_abi() {
        let expected = if cfg!(feature = "wide-q") {
            (16_448, 322)
        } else if cfg!(feature = "branch-q") {
            (16_416, 162)
        } else {
            (16_384, 162)
        };
        let words = DeepseekV41Rank::DSPARK_GROUP_PACKET_WORDS;
        assert_eq!((WORKSPACE_BYTES, words), expected);
        assert_eq!((GROUP_OFFSET, CONTROL_OFFSET), (13_312, 16_384));
    }

    #[cfg(feature = "branch-q")]
    #[test]
    fn control_is_replaced_in_full_on_every_replay() -> Result<()> {
        let magic = if cfg!(feature = "wide-q") {
            0x5142_4e33
        } else {
            0x5142_4e31
        };
        let max = (1 << 23) - 1;
        assert_eq!(
            control(Some([0, 1, 2, max]))?,
            [magic, 0, 1, 2, max, 0, 0, 0]
        );
        assert_eq!(control(None)?, [0; 8]);
        for j in 0..4 {
            let mut bad = [0; 4];
            bad[j] = max + 1;
            assert!(control(Some(bad)).is_err());
        }
        Ok(())
    }
}

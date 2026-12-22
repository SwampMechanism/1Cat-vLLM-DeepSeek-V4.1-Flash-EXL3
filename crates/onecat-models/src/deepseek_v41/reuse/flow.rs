// SPDX-License-Identifier: Apache-2.0
//! Short routed projection. The extra stream lives as long as the rank, not
//! the recording pass. A veto never changes reuse, LL, or the TP schedule.

use super::super::DeepseekV41Rank;
use super::super::types::{RoutedExperts, is_qpn8_direct};
use super::{MAX_M, Pass, fits};
use anyhow::Result;
use onecat_ops::{
    DevicePtr, Event, OnecatMoeExl3ForwardDesc, OnecatMoeRouterSqrtSpDesc, OnecatStream, Session,
    Stream, moe,
};

pub(super) struct Tail {
    stream: Stream,
    fork: Event,
    done: Event,
    enabled: bool,
}

impl Tail {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            stream: Stream::new(sess, false)?,
            fork: Event::new(sess, false)?,
            done: Event::new(sess, false)?,
            enabled: false,
        })
    }
}

fn approved(reuse: bool, votes: [bool; 4]) -> bool {
    reuse && votes == [true; 4]
}

// Stage::begin already checked full PP, the compute stream and the frame.
// Only this pass knows whether it came from verify capture preparation.
pub(super) fn eligible(pass: Option<&Pass>, text: bool, enabled: bool) -> bool {
    pass.is_some_and(|p| p.verify_capture) && text && enabled
}

impl DeepseekV41Rank {
    pub(in super::super) fn flow_vote(&self) -> bool {
        let Some(tail) = &self.reuse.flow else {
            return false;
        };
        let aligned = |p: DevicePtr| !p.is_null() && p.as_u64().is_multiple_of(16);
        // 36 slots, full-width input and gate scratch, inline plan + alignment,
        // then disjoint activation, down, and two i16 owner masks. The native
        // entry checks its actual byte layout again before submitting work.
        const SLOTS: usize = MAX_M * 6;
        const WORK: usize = SLOTS * (40980 + 2 * 640 + 4 * 5120 + 4) + 16;
        let main = self.reuse.stream;
        self.can_capture_short_decode()
            && self.hidden_size == 5120
            && tail.stream.raw() != main
            && tail.stream.raw() != self.shared_stream.raw()
            && self.shared_stream.raw() != main
            && fits(&self.d_block_in, MAX_M * 5120 * 2)
            && fits(&self.d_block_out_fp32, MAX_M * 5120 * 4)
            && fits(&self.d_router_logits, MAX_M * 384 * 8)
            && fits(&self.d_expert_ids, SLOTS * 4)
            && fits(&self.d_expert_weights, SLOTS * 4)
            && fits(&self.d_shared_gate_up, MAX_M * 1152 * 2)
            && fits(&self.d_shared_mid, MAX_M * 576 * 2)
            && fits(&self.d_shared_out_fp16, MAX_M * 5120 * 2)
            && fits(&self.d_workspace, WORK)
            && self.d_workspace.owns_compute_stream(main)
            && self.layers.iter().all(|layer| {
                let m = &layer.moe;
                let RoutedExperts::Exl3(ex) = &m.routed else {
                    return false;
                };
                aligned(m.gate_weight)
                    && aligned(m.gate_bias)
                    && aligned(ex.codes)
                    && aligned(ex.meta)
                    && aligned(ex.scales)
                    && ex.codes_bytes > 0
                    && ex.codes_bytes.is_multiple_of(4)
                    && m.shared_gate_up.out_features() == 1152
                    && m.shared_down.in_features() == 576
                    && is_qpn8_direct(&m.shared_gate_up, MAX_M as i32)
                    && is_qpn8_direct(&m.shared_down, MAX_M as i32)
            })
    }

    pub(in super::super) fn bind_flow(&mut self, votes: [bool; 4]) {
        let ready = approved(self.reuse.first.is_some(), votes);
        if let Some(tail) = &mut self.reuse.flow {
            tail.enabled = ready;
        }
        if self.rank == 0 {
            tracing::info!(stage = self.pp_stage, ?votes, ready, "EXL3 route preflight");
        }
    }

    pub(in super::super) fn flow_frame(&self, pass: Option<&Pass>) -> bool {
        eligible(
            pass,
            self.step_image_runs.is_empty(),
            self.reuse.flow.as_ref().is_some_and(|tail| tail.enabled),
        )
    }

    pub(in super::super) fn try_flow(
        &self,
        router: &OnecatMoeRouterSqrtSpDesc,
        desc: &OnecatMoeExl3ForwardDesc,
        stream: OnecatStream,
        counts: &mut [usize; 2],
    ) -> Result<bool> {
        let Some(tail) = self.reuse.flow.as_ref().filter(|t| t.enabled) else {
            return Ok(false);
        };
        let ran = moe::try_moe_exl3_route_fp32(
            router,
            desc,
            stream,
            &tail.stream,
            &tail.fork,
            &tail.done,
            &self.ev_shared_done,
        )?;
        if ran {
            counts[usize::from(desc.intermediate_size == 640)] += 1;
        }
        Ok(ran)
    }
}

#[test]
fn every_peer_must_qualify_separately_from_reuse() {
    for mask in 0..16 {
        let votes = std::array::from_fn(|q| mask & (1 << q) != 0);
        assert_eq!(approved(true, votes), mask == 15);
        assert!(!approved(false, votes));
    }
}

// SPDX-License-Identifier: Apache-2.0
//! One optional control frame ahead of the real reply. Never a pipeline
//! credit, a token result, a speculative input or a request to commit state.

use std::io::Read;
use std::sync::Arc;

use anyhow::{Result, ensure};
use onecat_plan::model_config::ModelSources;

use super::coordinator::{PpCoordinator, is_dsv41_eos};
use super::wire::{
    PpWireFrame, STEP_MODE_VERIFY6_DSPARK, StageStepReply, TAG_TOKENS, WireReader, WireWriter,
    read_frame,
};
use super::wire_codec::VerifySend;
use crate::scheduler::{ContinuousScheduler, ScheduledStep};

pub(super) const REQUEST: u8 = 9;
pub(super) const HINT: u8 = 10;
pub(super) const BYTES: usize = 20;
pub(super) const VOCAB: i32 = 129_280;
pub(super) type Tx = std::sync::mpsc::Sender<super::stage_worker::RankDone>;

#[cfg(test)]
#[path = "early_anchor_tests.rs"]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Hint {
    seq: u64,
    slot: i32,
    position: i32,
    token: i32,
}

pub(super) fn eligible(f: &PpWireFrame) -> bool {
    let x = &f.step.input;
    f.mode == STEP_MODE_VERIFY6_DSPARK
        && f.step.graph_bucket == Some(1)
        // Do not perturb a window controller that measures host latency.
        && ((cfg!(feature = "pp-yield-b1") && f.b1_trial()) || f.micro_batch_id == 0)
        && !f.step.has_penalties_bias_or_mask()
        && !f.step.requests_logprobs()
        && f.step.penalty_csr.is_none()
        && x.num_seqs == 1
        && !x.is_pure_decode
        && matches!(x.max_q_len, 5 | 6)
        && x.num_tokens == x.max_q_len
        && x.token_ids.len() == x.num_tokens as usize
        && matches!(&x.state_slots[..], [slot] if *slot >= 0)
        && x.positions.first().is_some_and(|&pos| pos > 0)
        && x.reset_state_slots.is_empty()
        && x.engram_prefix_seeds.is_empty()
        && x.vision_inputs.is_empty()
        && x.logit_token_indices.is_empty()
}

pub(super) fn notify(tx: Option<&Tx>, seq: u64, frame: &PpWireFrame, counts: &[i32], raw: &[i32]) {
    if let Some(tx) = tx
        && let Some(h) = Hint::verified(seq, frame, counts, raw)
        && tx.send(super::stage_worker::RankDone::Anchor(h)).is_ok()
    {
        tracing::debug!(step_seq = seq, "engram_early_hint");
    }
}

impl Hint {
    // Before the draft readback. Never use pack_verify_accepts' clamped
    // count, and never serialize the proposals, even their accepted prefix.
    pub(super) fn verified(seq: u64, f: &PpWireFrame, counts: &[i32], raw: &[i32]) -> Option<Self> {
        let &[count] = counts else { return None };
        let x = &f.step.input;
        if !eligible(f) || !(1..=x.max_q_len).contains(&count) {
            return None;
        }
        let n = count as usize;
        let (&token, prefix) = raw.get(..n)?.split_last()?;
        if prefix != &x.token_ids[1..n]
            || raw[..n]
                .iter()
                .any(|&t| !(0..VOCAB).contains(&t) || is_dsv41_eos(t))
        {
            return None;
        }
        Some(Self {
            seq,
            slot: x.state_slots[0],
            position: x.positions[0].checked_add(count)?,
            token,
        })
    }

    pub(super) fn encode(self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(BYTES);
        w.u64(self.seq);
        w.i32(self.slot);
        w.i32(self.position);
        w.i32(self.token);
        w.buf
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() == BYTES, "invalid early anchor size");
        let mut r = WireReader::new(bytes);
        Ok(Self {
            seq: r.u64()?,
            slot: r.i32()?,
            position: r.i32()?,
            token: r.i32()?,
        })
    }
}

struct Request {
    seq: u64,
    owner: u64,
    frame: Arc<PpWireFrame>,
}

pub(super) struct Early {
    sources: Option<Arc<ModelSources>>,
    pending: Option<Request>,
    lease: Option<(i32, Arc<()>)>,
}

impl Early {
    pub(super) fn new(sources: Option<Arc<ModelSources>>) -> Self {
        Self {
            sources,
            pending: None,
            lease: None,
        }
    }

    pub(super) fn retire(&mut self, slot: i32) {
        self.lease.take_if(|(s, _)| *s == slot);
    }

    pub(super) fn mark(&self, frame: &Arc<PpWireFrame>, mut send: VerifySend) -> (u8, VerifySend) {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(&p.frame, frame))
        {
            if let VerifySend::B1Frame(bytes) = &mut send {
                bytes[0] = REQUEST;
            }
            return (REQUEST, send);
        }
        (super::wire::TAG_STEP, send)
    }
}

impl PpCoordinator {
    pub(super) fn request_anchor(
        &mut self,
        frame: &Arc<PpWireFrame>,
        step: &ScheduledStep,
        scheduler: &ContinuousScheduler,
    ) {
        let [meta] = step.seqs.as_slice() else { return };
        if meta.cancel.is_cancelled() {
            self.early.lease = None;
            return;
        }
        if self.early.sources.is_none()
            || !eligible(frame)
            || !step.input.is_pure_decode
            || scheduler.running_count() != 1
            || scheduler.waiting_count() != 0
            || !meta.produces_output
            || step.needs_sync_detok()
            || !step.input.reset_state_slots.is_empty()
            || !step.input.engram_prefix_seeds.is_empty()
            || !step.input.lora_adapter_ids.is_empty()
            || !step.input.rope_pos_deltas.is_empty()
        {
            return;
        }
        let x = &frame.step.input;
        if step.input.state_slots != x.state_slots
            || step.input.positions != [x.positions[0]]
            || step.input.token_ids != [x.token_ids[0]]
            || self
                .spec_slots
                .get(x.state_slots[0] as usize)
                .and_then(|s| s.owner)
                != Some(meta.seq_id)
        {
            return;
        }
        self.early.pending = Some(Request {
            seq: self.stage0_pool.next_step_seq(),
            owner: meta.seq_id,
            frame: Arc::clone(frame),
        });
    }
}

impl Request {
    fn confirmed(
        &self,
        hint: Hint,
        step: &ScheduledStep,
        scheduler: &ContinuousScheduler,
    ) -> Option<&[i32]> {
        let [meta] = step.seqs.as_slice() else {
            return None;
        };
        let x = &self.frame.step.input;
        let n = hint.position.checked_sub(x.positions[0])?;
        if self.seq != hint.seq
            || self.owner != meta.seq_id
            || x.state_slots != [hint.slot]
            || !(1..=x.max_q_len).contains(&n)
            || !(0..VOCAB).contains(&hint.token)
            || is_dsv41_eos(hint.token)
        {
            return None;
        }
        let n = n as usize;
        let mut accepted = [0; 6];
        accepted[..n - 1].copy_from_slice(&x.token_ids[1..n]);
        accepted[n - 1] = hint.token;
        scheduler
            .pp_may_continue(meta, &accepted[..n])
            .then_some(&x.token_ids[..n])
    }

    fn warm(
        &self,
        hint: Hint,
        step: &ScheduledStep,
        scheduler: &ContinuousScheduler,
        sources: &Arc<ModelSources>,
    ) -> Option<Arc<()>> {
        let confirmed = self.confirmed(hint, step, scheduler)?;
        let lease = Arc::new(());
        let tables = onecat_models::deepseek_v41::prefetch_verified_anchor(
            sources,
            &lease,
            hint.slot,
            hint.position,
            confirmed,
            hint.token,
        );
        tracing::debug!(
            step_seq = self.seq,
            tables,
            accepted = confirmed.len(),
            "engram_early_post"
        );
        (tables > 0).then_some(lease)
    }
}

// No extra read when the producer declined. A hint may never eat an ACK or
// another row's reply. Existing decode, trial validation and commit still run.
impl Early {
    pub(super) fn receive(
        &mut self,
        sock: &mut impl Read,
        live: Option<(&ScheduledStep, &ContinuousScheduler)>,
    ) -> Result<(u32, StageStepReply)> {
        let pending = self.pending.take();
        let (mut tag, mut bytes) = read_frame(sock)?;
        let mut started = None;
        if tag == HINT {
            let Some(p) = &pending else {
                anyhow::bail!("unsolicited early anchor")
            };
            let hint = Hint::decode(&bytes)?;
            if let Some((step, scheduler)) = live
                && let Some(src) = &self.sources
                && let Some(lease) = p.warm(hint, step, scheduler, src)
            {
                started = Some((hint, lease, std::time::Instant::now()));
            }
            (tag, bytes) = read_frame(sock)?;
        }
        ensure!(tag == TAG_TOKENS, "missing final verify reply");
        let (id, reply) = StageStepReply::decode_tagged(&bytes)?;
        if let (Some(p), Some((hint, lease, start))) = (pending, started)
            && let StageStepReply::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                ..
            } = &reply
            && id == p.frame.micro_batch_id
            && live.is_some_and(|(step, _)| !step.seqs[0].cancel.is_cancelled())
            && Hint::verified(p.seq, &p.frame, accepted_counts, accepted_tokens) == Some(hint)
        {
            self.lease = Some((hint.slot, lease));
            tracing::debug!(
                step_seq = p.seq,
                lead_us = start.elapsed().as_micros() as u64,
                "engram_early_reply"
            );
        }
        Ok((id, reply))
    }
}

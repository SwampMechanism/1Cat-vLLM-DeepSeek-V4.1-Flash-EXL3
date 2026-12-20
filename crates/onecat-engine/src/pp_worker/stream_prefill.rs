// SPDX-License-Identifier: Apache-2.0
//! PP2, one ordinary physical prompt block per stage. No speculative cache
//! publication: read ACK(n) after submitting n+1, before reserving n+2.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use tracing::info;

use super::coordinator::PpCoordinator;
use super::wire::{
    PpStepWire, PpWireFrame, STEP_MODE_STANDARD, StageStepReply, TAG_STEP, TAG_TOKENS, read_frame,
    write_frame,
};
use crate::scheduler::{ContinuousScheduler, ScheduledStep};

/// Only submit_prompt tags a single prompt block with its positive end
/// position. Never advance a full receive into a draft tail or decode step.
pub(super) fn is_rolling_block(frame: &PpWireFrame) -> bool {
    frame.mode == STEP_MODE_STANDARD
        && frame.micro_batch_id == frame.step.input.max_kv_len as u32
        && rolling_input(&frame.step)
}

fn rolling_input(step: &PpStepWire) -> bool {
    let x = &step.input;
    step.graph_bucket.is_none()
        && !x.is_pure_decode
        && x.num_seqs == 1
        // Check on PP0 before submission; PP1's wire omits local tower inputs.
        && x.vision_inputs.is_empty()
        && x.mrope_positions.is_none()
        && x.num_tokens > 0
        && x.logit_token_indices.is_empty()
        && x.max_kv_len >= x.num_tokens
        && x.seq_lens == [x.max_kv_len]
}

fn check_ack(tag: u8, bytes: &[u8], expected: u32) -> Result<()> {
    ensure!(tag == TAG_TOKENS, "unexpected PP prefill tag {tag}");
    let (id, reply) = StageStepReply::decode_tagged(bytes)?;
    ensure!(
        id == expected,
        "PP prefill ACK expected end={expected}, got {id}"
    );
    ensure!(
        matches!(reply, StageStepReply::Standard { tokens, logprobs }
        if tokens.is_empty() && logprobs.is_empty()),
        "nonempty PP prompt-only reply"
    );
    Ok(())
}

impl PpCoordinator {
    pub(crate) fn is_two_stage(&self) -> bool {
        self.pp_size == 2 && self.peer_streams.len() == 1
    }

    pub(crate) fn can_stream_prompt(&self) -> bool {
        self.is_two_stage() && self.in_flight.is_empty()
    }

    fn submit_prompt(&mut self, scheduled: &ScheduledStep, step: PpStepWire) -> Result<u32> {
        let end = u32::try_from(step.input.max_kv_len)?;
        ensure!(
            rolling_input(&step) && scheduled.seqs.len() == 1 && !scheduled.seqs[0].produces_output,
            "invalid prompt-only reservation"
        );
        self.bind_spec_slots(scheduled)?;
        self.record_radix_step(&step);
        self.prepare_prompt_slots(&step)?;
        let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = self.take_maintenance();
        let frame = Arc::new(PpWireFrame {
            proposal_q: Vec::new(),
            step,
            mode: STEP_MODE_STANDARD,
            micro_batch_id: end,
            commit_slots,
            commit_accept_idx,
            kv_copy_src,
            kv_copy_dst,
            prefix_deltas: self.take_prefix_deltas(),
        });
        let peer = self.peer_streams.first_mut().context("missing PP1")?;
        write_frame(peer, TAG_STEP, &frame.encode()).context("submitting PP1 prefill")?;
        self.stage0_pool.submit_local_step(frame)
    }

    /// The coordinator is the sole owner of these two ordered FIFOs. On any
    /// error callers abort the PP session, never retry a partially submitted step.
    pub(crate) fn stream_prefill(
        &mut self,
        mut current: ScheduledStep,
        scheduler: &mut ContinuousScheduler,
        wire: impl Fn(&ScheduledStep) -> PpStepWire,
        should_yield: impl Fn() -> bool,
        mut publish: impl FnMut(&ContinuousScheduler, usize, f64),
    ) -> Result<()> {
        ensure!(
            self.can_stream_prompt(),
            "PP prefill requires an empty PP2 queue"
        );
        // Bound ownership of the pipe when another cold row is waiting.
        // Stop earlier for admission, cancellation or a checkpoint hazard.
        let frame_limit = scheduler.pp_prompt_frame_limit();
        let mixed = frame_limit == 2;
        let started = Instant::now();
        let mut last = started;
        let mut expected = self.submit_prompt(&current, wire(&current))?;
        let mut frames = 0usize;
        let mut tokens = 0usize;
        let mut pp0_wait = 0.0;
        let mut ack_wait = 0.0;
        loop {
            // PP0 has retired n's compute and checkpoint writes. A deferred
            // send owns only the egress buffer until the next pack fence;
            // advancement still requires PP1's matching FIFO reply.
            let t = Instant::now();
            ensure!(
                matches!(
                    self.stage0_pool.collect_local_step()?,
                    StageStepReply::Empty
                ),
                "unexpected PP0 prefill result"
            );
            pp0_wait += t.elapsed().as_secs_f64();
            // This is a backoff, not a deadline: PP1 may take longer than PP0.
            let slow = mixed && started.elapsed() > std::time::Duration::from_millis(375);
            let ahead = if frames + 1 >= frame_limit || slow || should_yield() {
                None
            } else {
                scheduler.reserve_pp_successor(&current)
            };
            // PP0 starts n+1 while PP1 is computing n. Its input size, slot and
            // physical block table come from the scheduler, not synthetic slicing.
            let pending = if let Some(next) = ahead {
                let id = self.submit_prompt(&next, wire(&next))?;
                Some((next, id))
            } else {
                None
            };
            let t = Instant::now();
            let peer = self.peer_streams.first_mut().context("missing PP1")?;
            let (tag, reply) = read_frame(peer).context("receiving PP1 prefill ACK")?;
            check_ack(tag, &reply, expected)?;
            ack_wait += t.elapsed().as_secs_f64();
            let n = if let Some((next, _)) = &pending {
                scheduler.ack_pp_predecessor(&current, next)?
            } else {
                // Charge a complete drained pair once, never sum overlapped stages.
                if mixed && !should_yield() {
                    scheduler.observe_pp_turn(&current, started.elapsed());
                }
                // Only a drain may canonicalize KV pages or release the active slot.
                let (stats, emissions) = scheduler.commit_step_fast(&current, &[]);
                ensure!(emissions.is_empty(), "prompt-only commit produced output");
                for (&slot, meta) in current.input.state_slots.iter().zip(&current.seqs) {
                    if slot >= 0 && scheduler.active_generated_len(meta.seq_id).is_none() {
                        self.release_finished_slot(slot);
                    }
                }
                stats.prefill_tokens
            };
            frames += 1;
            tokens += n;
            let now = Instant::now();
            let elapsed = now.duration_since(last);
            scheduler.observe_step_timing(false, elapsed.as_micros() as u64);
            scheduler.observe_prefill(n, elapsed.as_secs_f64());
            publish(scheduler, n, elapsed.as_secs_f64());
            last = now;
            let Some((next, id)) = pending else { break };
            current = next;
            expected = id;
        }
        info!(
            frames,
            tokens,
            depth = frames.min(2),
            mixed,
            wall_s = started.elapsed().as_secs_f64(),
            pp0_wait_s = pp0_wait,
            pp1_ack_wait_s = ack_wait,
            "PP rolling prefill drained"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_expected_prompt_ack_retires_pages() {
        let reply = |tokens| {
            StageStepReply::Standard {
                tokens,
                logprobs: Vec::new(),
            }
            .encode_tagged(2048)
        };
        let bytes = reply(Vec::new());
        assert!(check_ack(TAG_TOKENS, &bytes, 2048).is_ok());
        assert!(check_ack(TAG_STEP, &bytes, 2048).is_err());
        assert!(check_ack(TAG_TOKENS, &bytes, 1024).is_err());
        assert!(check_ack(TAG_TOKENS, &reply(vec![3]), 2048).is_err());
        assert!(check_ack(TAG_TOKENS, &bytes[..bytes.len() - 1], 2048).is_err());
    }
}

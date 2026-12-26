// SPDX-License-Identifier: Apache-2.0
//! PP2, one ordinary physical prompt block per stage. No speculative cache
//! publication: read ACK(n) after submitting n+1, before reserving n+2.

use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use tracing::info;

use super::coordinator::PpCoordinator;
use super::wire::{
    PpStepWire, PpWireFrame, REPLY_STATUS_ERR, REPLY_STATUS_OK, STEP_MODE_STANDARD, StageStepReply,
    TAG_STEP, TAG_TOKENS, read_frame, write_frame,
};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, StepCommitStats};
use crate::tokenizer::TokenizerDecode;

/// A single ring verify fits between two full-buffer prompt frames. There
/// are still only two prompt reservations. Neither endpoint may read the
/// verify reply until the older prompt ACK has been checked. No retry after
/// submission: the caller aborts the session on any FIFO or worker error.
pub(crate) struct PromptBridge<'a> {
    first_end: u32,
    second: &'a ScheduledStep,
    wire: Option<PpStepWire>,
    receipt: Option<(u32, Duration, Instant)>,
}

impl PromptBridge<'_> {
    pub(super) fn forward(&mut self, co: &mut PpCoordinator) -> Result<()> {
        let wire = self
            .wire
            .take()
            .context("prompt successor already issued")?;
        // PP0 has submitted the verify. Its ring transfer can run while PP1
        // processes the previous prompt. PP0 now starts the next full frame.
        let next_end = co.submit_prompt(self.second, wire, false)?;
        let waited = co.prompt_ack(self.first_end, false)?;
        self.receipt = Some((next_end, waited, Instant::now()));
        Ok(())
    }
}

/// Every real frame passes here before copies, input preparation or replay.
#[cfg(feature = "pp-prefill-loan")]
pub(super) fn observe_pages(
    runner: &mut onecat_models::DeepseekV41Rank,
    frame: &PpWireFrame,
    gate: &super::step_gate::StepGate,
    stream: onecat_ops::OnecatStream,
) -> Result<()> {
    runner.observe_prefill_loan(
        &frame.step.input,
        &frame.kv_copy_src,
        &frame.kv_copy_dst,
        stream,
        || gate.wait(),
    )
}

// Negotiated in Admission before NCCL init. Same payload and ACK as a full
// rolling frame; the receiver must not infer the mode from its own cursor.
const HISTORY_ONLY: u8 = 4;

pub(super) fn history_slot(frame: &PpWireFrame, last: bool) -> Option<i32> {
    if last && frame.mode == HISTORY_ONLY {
        frame.step.input.state_slots.first().copied()
    } else {
        None
    }
}

pub(super) fn validate_history(frame: &PpWireFrame, slots: usize) -> Result<()> {
    if frame.mode == HISTORY_ONLY {
        let x = &frame.step.input;
        ensure!(
            cfg!(feature = "pp-history-prefill")
                && is_rolling_block(frame)
                && x.num_tokens == 1024
                && x.max_q_len == x.num_tokens
                && x.query_start_loc == [0, x.num_tokens]
                && x.positions
                    .iter()
                    .copied()
                    .eq(x.max_kv_len - x.num_tokens..x.max_kv_len)
                && matches!(x.state_slots.as_slice(), [s] if (*s as usize) < slots)
                && frame.proposal_q.is_empty()
                && frame.step.save_gdn_copies.is_empty()
                && frame.step.restore_gdn_copies.is_empty(),
            "invalid PP1 history prefill"
        );
    }
    Ok(())
}

/// Only submit_prompt tags a single prompt block with its positive end
/// position. Never advance a full receive into a draft tail or decode step.
pub(super) fn is_rolling_block(frame: &PpWireFrame) -> bool {
    matches!(frame.mode, STEP_MODE_STANDARD | HISTORY_ONLY)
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

/// A marked save consumes the stage's aux metadata before the usual
/// no-logits ACK. Ordinary saves must not consume or replay that metadata.
pub(super) fn save_prompt_windows(
    runner: &mut onecat_models::DeepseekV41Rank,
    step: &PpStepWire,
    sess: &onecat_ops::Session,
    ctx: &mut Option<(Vec<i32>, Vec<i32>)>,
    stream: onecat_ops::OnecatStream,
) -> Result<()> {
    #[cfg(feature = "pp-dspark-tail")]
    return runner.save_pp_windows(&step.save_gdn_copies, &step.input, sess, ctx, stream);
    #[cfg(not(feature = "pp-dspark-tail"))]
    {
        let _ = (sess, ctx);
        runner.save_mla_windows(&step.save_gdn_copies, &step.input, stream)
    }
}

// A framing error is fatal: never drain a claimed length or retry this FIFO.
fn read_restore_ack(peer: &mut impl Read, expected: u32) -> Result<()> {
    let mut header = [0; 5];
    peer.read_exact(&mut header)?;
    let [tag, len @ ..] = header;
    ensure!(tag == TAG_TOKENS, "unexpected PP prefill tag {tag}");
    let len = u32::from_le_bytes(len);
    // Empty Standard: status, end, zero tokens. Empty logprobs add no bytes.
    let mut ack = [0; 9];
    ensure!(
        len == ack.len() as u32,
        "invalid PP restore ACK length {len}"
    );
    peer.read_exact(&mut ack)?;
    // Reject ERR outright, even when its variable-length body happens to fit.
    ensure!(ack[0] != REPLY_STATUS_ERR, "PP1 restore prefill failed");
    ensure!(
        ack[0] == REPLY_STATUS_OK && ack[5..] == [0; 4],
        "malformed PP restore ACK"
    );
    ensure!(
        ack[1..5] == expected.to_le_bytes(),
        "PP restore ACK expected end={expected}"
    );
    Ok(())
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

    fn submit_prompt(
        &mut self,
        scheduled: &ScheduledStep,
        step: PpStepWire,
        history: bool,
    ) -> Result<u32> {
        let end = u32::try_from(step.input.max_kv_len)?;
        let history = history && self.dspark_enabled;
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
            mode: if history {
                HISTORY_ONLY
            } else {
                STEP_MODE_STANDARD
            },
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

    fn prompt_ack(&mut self, expected: u32, restore_pipe: bool) -> Result<Duration> {
        let start = Instant::now();
        let peer = self.peer_streams.first_mut().context("missing PP1")?;
        if restore_pipe {
            read_restore_ack(peer, expected).context("receiving PP1 restore ACK")?;
        } else {
            let (tag, reply) = read_frame(peer).context("receiving PP1 prefill ACK")?;
            check_ack(tag, &reply, expected)?;
        }
        Ok(start.elapsed())
    }

    fn mixed_verify(
        &self,
        scheduler: &mut ContinuousScheduler,
        next: &ScheduledStep,
    ) -> Option<ScheduledStep> {
        if !cfg!(feature = "pp-mixed-bridge")
            || !self.can_stream_prompt()
            || !self.dspark_enabled
            || !self.spec_dynamic
            || self.block_size != 16
            || !self.captured_verify_shapes.contains(&(1, 5))
            || !self.captured_verify_shapes.contains(&(1, 6))
        {
            return None;
        }
        scheduler.reserve_pp_bridge(next, |id, slot, pos, tok, blocks| {
            self.spec_slots.get(slot as usize).is_some_and(|st| {
                st.owner == Some(id)
                    && st.prefetched_result.is_none()
                    && st.prelaunch_seed.is_none()
                    && st
                        .pending_drafts
                        .is_some_and(|(p, t, _)| (p, t) == (pos, tok))
                    && self.can_prelaunch_seq(slot, pos, 6, &[], blocks)
            })
        })
    }

    /// The coordinator is the sole owner of these two ordered FIFOs. On any
    /// error callers abort the PP session, never retry a partially submitted step.
    pub(crate) fn stream_prefill(
        &mut self,
        mut current: ScheduledStep,
        scheduler: &mut ContinuousScheduler,
        tokenizer: &impl TokenizerDecode,
        wire: impl Fn(&ScheduledStep) -> PpStepWire,
        should_yield: impl Fn() -> bool,
        mut publish: impl FnMut(
            &ContinuousScheduler,
            usize,
            f64,
            Option<(StepCommitStats, Duration, Duration)>,
        ),
    ) -> Result<()> {
        ensure!(
            self.can_stream_prompt(),
            "PP prefill requires an empty PP2 queue"
        );
        // Bound ownership of the pipe when another cold row is waiting.
        // Stop earlier for admission, cancellation or a checkpoint hazard.
        let frame_limit = scheduler.pp_prompt_frame_limit();
        let mixed = frame_limit == 2;
        // Keep the same strict ACK contract through the successor's drain.
        let restore_pipe =
            cfg!(feature = "pp-restore-pipe") && !current.restore_gdn_copies.is_empty();
        let started = Instant::now();
        let mut last = started;
        let mut expected = self.submit_prompt(
            &current,
            wire(&current),
            scheduler.pp_history_only(&current),
        )?;
        let mut frames = 0usize;
        let mut tokens = 0usize;
        let mut pp0_wait = 0.0;
        let mut ack_wait = 0.0;
        let mut bridge_time = Duration::ZERO;
        let mut bridge_tokens = 0;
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
            let mut decoded = None;
            let pending = if let Some(next) = ahead {
                let id = if mixed && let Some(d) = self.mixed_verify(scheduler, &next) {
                    let step = wire(&d);
                    ensure!(step.b1_sampling(), "invalid mixed verify row");
                    let mut bridge = PromptBridge {
                        first_end: expected,
                        second: &next,
                        wire: Some(wire(&next)),
                        receipt: None,
                    };
                    let dispatch = Instant::now();
                    let out =
                        self.execute_step_multi(step, true, &d, scheduler, Some(&mut bridge))?;
                    let (id, waited, ack) = bridge.receipt.context("missing first prompt ACK")?;
                    ensure!(
                        self.can_stream_prompt()
                            && matches!(out.draft_widths.as_slice(), [4 | 5])
                            && out.accepted_per_seq.len() == 1
                            && out.logprobs.is_none(),
                        "unexpected mixed verify result"
                    );
                    ack_wait += waited.as_secs_f64();
                    // Only the exposed tail between replies, not the overlapped
                    // first prompt, belongs to decode telemetry.
                    bridge_time = ack.elapsed();
                    decoded = Some((d, out, dispatch.elapsed()));
                    id
                } else {
                    self.submit_prompt(&next, wire(&next), scheduler.pp_history_only(&next))?
                };
                Some((next, id))
            } else {
                None
            };
            if decoded.is_none() {
                ack_wait += self.prompt_ack(expected, restore_pipe)?.as_secs_f64();
            }
            let n = if let Some((next, _)) = &pending {
                scheduler.ack_pp_predecessor(&current, next)?
            } else {
                // Charge a complete drained pair once, never sum overlapped stages.
                if mixed && !should_yield() {
                    scheduler
                        .observe_pp_turn(&current, started.elapsed().saturating_sub(bridge_time));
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
            // Publish the independent decoder now, not after PP1 finishes the
            // second frame. The first ACK has already retired its reservation;
            // the second prompt's pages and checkpoint stay private until drain.
            let charged = if decoded.is_some() {
                bridge_time
            } else {
                Duration::ZERO
            };
            let verified = decoded.and_then(|(d, out, latency)| {
                let delivered = scheduler.finish_pp_bridge(
                    &d,
                    &out.accepted_per_seq,
                    &out.draft_widths,
                    tokenizer,
                    charged,
                );
                if scheduler.active_generated_len(d.seqs[0].seq_id).is_none() {
                    self.release_finished_slot(d.input.state_slots[0]);
                }
                let stats = delivered?;
                bridge_tokens = stats.decode_tokens;
                Some((stats, charged, latency))
            });
            frames += 1;
            tokens += n;
            let now = Instant::now();
            let elapsed = now.duration_since(last).saturating_sub(charged);
            scheduler.observe_step_timing(false, elapsed.as_micros() as u64);
            scheduler.observe_prefill(n, elapsed.as_secs_f64());
            publish(scheduler, n, elapsed.as_secs_f64(), verified);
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
            bridge_tokens,
            bridge_tail_us = bridge_time.as_micros() as u64,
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

    #[cfg(feature = "pp-restore-pipe")]
    fn restore_frame(end: u32) -> Vec<u8> {
        let reply = StageStepReply::Standard {
            tokens: Vec::new(),
            logprobs: Vec::new(),
        }
        .encode_tagged(end);
        let mut frame = vec![TAG_TOKENS];
        frame.extend_from_slice(&(reply.len() as u32).to_le_bytes());
        frame.extend_from_slice(&reply);
        frame
    }

    #[cfg(feature = "pp-restore-pipe")]
    #[test]
    fn restore_ack_rejects_bad_headers_without_reading_payload() {
        let mut frame = restore_frame(1280);
        for (tag, len) in [
            (TAG_STEP, 9),
            (TAG_TOKENS, 0),
            (TAG_TOKENS, 8),
            (TAG_TOKENS, 10),
            (TAG_TOKENS, u32::MAX),
        ] {
            frame[0] = tag;
            frame[1..5].copy_from_slice(&len.to_le_bytes());
            let mut input = frame.as_slice();
            assert!(read_restore_ack(&mut input, 1280).is_err());
            assert_eq!(input, &frame[5..]);
        }
    }

    #[cfg(feature = "pp-restore-pipe")]
    #[test]
    fn restore_ack_consumes_exactly_one_empty_standard_reply() {
        let mut frame = restore_frame(1280);
        let pair = [frame.clone(), restore_frame(2304)].concat();
        let mut input = pair.as_slice();
        read_restore_ack(&mut input, 1280).unwrap();
        read_restore_ack(&mut input, 2304).unwrap();
        assert!(input.is_empty());
        assert!(read_restore_ack(&mut frame.as_slice(), 1296).is_err());
        for n in 0..frame.len() {
            assert!(read_restore_ack(&mut &frame[..n], 1280).is_err());
        }
        frame[5] = REPLY_STATUS_ERR;
        assert!(read_restore_ack(&mut frame.as_slice(), 1280).is_err());
        frame[5] = REPLY_STATUS_OK;
        frame[10..].fill(0xff);
        assert!(read_restore_ack(&mut frame.as_slice(), 1280).is_err());
    }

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

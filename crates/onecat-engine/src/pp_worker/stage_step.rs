// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Stage Rank Step Execution (Full-Duplex IB Ring, CUDA Graph & Zero-Sync Stage 3).

use anyhow::Result;
use onecat_models::deepseek_v41::{DSPARK_VERIFY_K, PpForwardOptions};
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::{
    Comm, DeviceBuffer, Event, GraphCache, OnecatStream, Session, stream_sync, stream_wait_event,
};

use super::adaptive_verify::{
    B1_SHORT_K, resolve_step_graph_and_xfer, sampled_horizon, sampled_verify_graph_key,
    verify_graph_key,
};
use super::ib_ring::PpIbRecvShared;
use super::stage_step_spec::{
    StagedSample, can_stage_sample, record_output_tokens_tls, record_prompt_tokens_tls,
    reset_sparse_slots_tls, run_standard_sample, run_verify6_sparse_rejection, stage_sample,
};
use super::stage_worker::timing::Mark;
use super::stage_worker::{PinnedI32Buf, StageAsyncState, StageSamplerBufs};
use super::step_gate::StepGate;
use super::wire::{
    PpWireFrame, STEP_MODE_PREFILL_DSPARK, STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    STEP_MODE_VERIFY6_DSPARK, StageStepReply, pack_verify_accepts,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_pp_rank_step(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut DeepseekV41Rank,
    graph_cache: &GraphCache,
    sb: &mut StageSamplerBufs,
    async_state: &mut StageAsyncState,
    gate: &StepGate,
    step_seq: u64,
    async_recv_gen: Option<u64>,
    ib_recv_shared: Option<&PpIbRecvShared>,
    frame: &PpWireFrame,
    vocab_size: i32,
    stream: OnecatStream,
    pp_send_stream: Option<OnecatStream>,
) -> Result<StageStepReply> {
    #[cfg(feature = "pp-proposal-shadow")]
    sb.proposals.enter(frame);
    let timing = &mut async_state.timings;
    timing.enter();
    // Ensure previous GPU-async step's host pinned H2D metadata copies (`h_kv_copy_*`, `h_pad_*`,
    // `h_token_to_seq`, `h_ctx_*`, `h_draft_meta`, Engram rows) finished reading host memory
    // before CPU overwrites them. Recorded right after prep/draft-meta H2D, so this returns
    // immediately while GPU executes the previous micro-batch and bounds queued depth to <= 2.
    if async_state.prep_pending {
        async_state.ev_prep_done.sync()?;
        timing.prep_synced();
        async_state.prep_pending = false;
    }

    #[cfg(feature = "pp-tail-reuse")]
    super::tail_receipt::acquire_window(frame, gate, stream)?;
    // 0. Apply any piggybacked Distributed RadixCache deltas (zero extra RTT) & post-verify commits!
    if rank == 0 && !frame.prefix_deltas.is_empty() {
        async_state
            .radix_replica
            .apply_deltas(&frame.prefix_deltas)?;
    }
    if !frame.commit_slots.is_empty() {
        // This is the physical slot stride, NOT the incoming query width.
        // A K5 frame can commit index 5 from a validated K6 reply.
        runner.commit_verify_accept(
            &frame.commit_slots,
            &frame.commit_accept_idx,
            DSPARK_VERIFY_K as i32,
            stream,
        )?;
        // Rank 0 rolls back the shared host history before any rank starts fetching rows.
        if runner.has_stage_engram() {
            gate.wait()?;
        }
    }
    if !frame.kv_copy_src.is_empty() {
        runner.copy_kv_blocks(&frame.kv_copy_src, &frame.kv_copy_dst, stream)?;
    }

    let step = &frame.step;
    let is_verify = frame.mode == STEP_MODE_VERIFY6_DSPARK;
    let is_prefill_dspark = frame.mode == STEP_MODE_PREFILL_DSPARK;
    let is_prefill_dspark_ctx = frame.mode == STEP_MODE_PREFILL_DSPARK_CTX_ONLY;
    let verify_k = if is_verify {
        (step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K)
    } else {
        1
    };

    let (use_graph_key, xfer_tokens, is_async_xfer) = resolve_step_graph_and_xfer(
        frame,
        |b| graph_cache.has(b as u64),
        |vb, vk| graph_cache.has(verify_graph_key(vb, vk)),
    );
    let horizons = if verify_k == B1_SHORT_K {
        sb.sampled_k5_horizons
    } else {
        sb.sampled_horizons
    };
    let paired = frame.micro_batch_id == super::paired_rows::PAIR_ID;
    let short = if paired {
        anyhow::ensure!(
            use_graph_key == Some((verify_graph_key(2, verify_k), 2)),
            "missing paired base shape"
        );
        let tier = super::paired_rows::TIERS
            .into_iter()
            .find(|&h| step.input.max_kv_len <= h);
        anyhow::ensure!(
            tier.is_some_and(|h| graph_cache.has(super::paired_rows::key(h, verify_k))),
            "missing negotiated C4 graph"
        );
        tier
    } else {
        sampled_horizon(frame, use_graph_key, horizons)
    };
    let physical = super::adaptive_verify::local_verify_horizon(
        short,
        step.input.max_kv_len,
        sb.local_verify_ready && frame.b1_trial(),
    );
    let decode_h = super::decode_b1::resolve(frame, use_graph_key, sb.short_decode_ready);
    let is_prefill = !is_verify && !step.input.is_pure_decode;
    let handoff = async_state.prefill_handoff
        && super::stream_prefill::is_rolling_block(frame)
        && use_graph_key.is_none()
        && !is_async_xfer
        && async_recv_gen.is_none();
    let defer_send = handoff && runner.is_first_stage();
    let previous = async_state.full_send_pending;
    let transition = (previous != defer_send).then(std::time::Instant::now);
    if previous && !defer_send {
        // Graphs also pack into d_pp_send. Drain before entering any other path.
        async_state
            .full_send_done
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("missing PP send fence"))?
            .sync()?;
        async_state.full_send_pending = false;
        timing.drained();
    } else if defer_send && !previous {
        // Retire a preceding ring sample before lending the event bank to an
        // eager send. Never drain the transfer stream between prompt blocks.
        if let Some(tx) = pp_send_stream {
            stream_sync(tx)?;
        }
        timing.drained();
    }
    let drain = transition.map(|start| start.elapsed());
    timing.begin(
        step_seq,
        frame,
        use_graph_key.map(|_| {
            physical
                .or(decode_h)
                .unwrap_or_else(|| runner.graph_max_kv_len())
        }),
        xfer_tokens,
        stream,
        handoff,
    );
    if let Some(elapsed) = drain {
        timing.phase_drain(elapsed);
    }

    // 1. Prepare step metadata, CPU Engram pread + H2D, & Stage-3 pre-staged verify ctx metadata
    //    (overlaps 100% with upstream stage compute and IB transfer!).
    let mut prefill_ctx_meta: Option<(Vec<i32>, Vec<i32>)> = None;
    let mut staged_ctx_count = 0usize;
    if is_verify {
        match use_graph_key {
            Some((_, vb)) => {
                runner.prepare_verify_replay(sess, &step.input, vb, verify_k, stream)?;
            }
            None => {
                runner.prepare_step(sess, &step.input, stream)?;
                runner.set_verify_save_c2(true);
                runner.dspark_set_direct_aux_capture(step.input.num_tokens);
            }
        }
        if runner.is_last_stage() && runner.has_dspark() && !paired {
            staged_ctx_count =
                runner.dspark_stage_verify_ctx_meta(&step.input, verify_k, stream)?;
        }
    } else {
        runner.set_verify_save_c2(false);
        match use_graph_key {
            Some((_, bucket)) => {
                runner.dspark_clear_aux_capture();
                runner.prepare_graph_replay(sess, &step.input, bucket, stream)?;
            }
            None => {
                runner.prepare_step(sess, &step.input, stream)?;
                if (is_prefill_dspark || is_prefill_dspark_ctx)
                    && runner.is_last_stage()
                    && runner.has_dspark()
                {
                    prefill_ctx_meta =
                        Some(runner.dspark_prepare_prefill_aux(&step.input, stream)?);
                } else {
                    runner.dspark_clear_aux_capture();
                }
            }
        }
    }

    // Stage the sampler on the same stream as its consumer, before waiting for PP0.
    // A nonzero staged count implies a last-stage, unpaired DSpark verify.
    let fast_sample = staged_ctx_count == verify_k
        && !runner.is_first_stage()
        && runner.lm_head_is_sharded()
        && can_stage_sample(frame, sb.h_out_tokens.len);
    if fast_sample {
        stage_sample(sess, world_size, step, stream)?;
    }
    #[cfg(feature = "pp-sparse-q")]
    let proposal = if is_verify && runner.is_last_stage() && !paired && !frame.proposal_q.is_empty()
    {
        anyhow::ensure!(
            world_size == 4 && runner.lm_head_is_sharded() && vocab_size == 129_280,
            "proposal target mismatch"
        );
        let q = &sb.group_draft.q;
        if fast_sample {
            q.copy_from_host_slice(&frame.proposal_q, stream)?;
        }
        Some(q)
    } else {
        None
    };

    // Preparation resets the logical C2/Engram slot. Restore the rank-local window
    // afterwards on the same compute stream, before any stage enters forward.
    if is_prefill && !step.restore_gdn_copies.is_empty() {
        runner.restore_mla_windows(&step.restore_gdn_copies, &step.input, stream)?;
    }

    // Record completion of pinned host->device metadata copies BEFORE forward so the next
    // micro-batch can safely overwrite host pinned buffers while this micro-batch computes.
    if !runner.is_last_stage() && use_graph_key.is_some() {
        async_state.ev_prep_done.record(stream)?;
        timing.prep_recorded();
        async_state.prep_pending = true;
    }
    timing.mark(Mark::Prepared, stream);

    // In the singleton PP2 pipeline, rank 0 alone also runs IB. Do not
    // let the other TP ranks start peer polling on a merely posted receive.
    let fenced_row = cfg!(feature = "pp-isolated-rows")
        && runner.is_last_stage()
        && is_verify
        && !step.is_pure_greedy()
        && (step.input.num_seqs == 1 || paired);
    // 2. Upstream IB recv via Rank-0 non-blocking `PpIbRecvWorker` (`pp_recv_stream` + double-
    //    buffered `d_pp_recv_ring[2]`) -> NVLink P2P broadcast (`compute_stream`).
    //    Graph steps use events to order the ring copy and release each slot for reuse.
    //    Isolated verification also waits on the host before peers enter the broadcast.
    if !runner.is_first_stage() && rank == 0 {
        let shared = ib_recv_shared.ok_or_else(|| {
            anyhow::anyhow!("rank 0 missing PpIbRecvShared on non-first PP stage")
        })?;
        if let Some(agen) = async_recv_gen {
            let slot = (agen as usize) & 1;
            shared.wait_recv_posted(step_seq)?;
            shared.wait_recv_event_on_compute(slot, stream)?;
            runner.pp_stage_recv_slot_to_graph(slot, xfer_tokens, stream)?;
            shared.record_consumed_on_compute(slot, agen, stream)?;
            if fenced_row {
                stream_sync(stream)?;
            }
        } else {
            // Large/eager step receiving directly into full `d_pp_recv`: drain prior
            // reads of `d_pp_recv` on `compute_stream`, unblock IB receiver, then wait.
            stream_sync(stream)?;
            shared.mark_full_buf_free(step_seq);
            timing.full_receive(shared.wait_recv_posted(step_seq)?);
        }
        timing.mark(Mark::Received, stream);
    }
    // Include the first stage: a failed prefix delta, Engram read or H2D must
    // not leave peers entering a captured AllReduce without this rank.
    timing.gate_start();
    gate.wait()?;
    timing.gate_done();
    if !runner.is_first_stage() {
        timing.mark(Mark::Broadcast, stream);
        runner.pp_broadcast_recv_tp(tp_comm, xfer_tokens, stream)?;
    }
    timing.mark(Mark::Target, stream);

    // 3. Local stage forward pass (CUDA Graph replay or eager prefill/decode/verify).
    match use_graph_key {
        Some((gkey, _)) => {
            let key = decode_h.map_or_else(
                || {
                    physical.map_or(gkey, |h| {
                        if paired {
                            super::paired_rows::key(h, verify_k)
                        } else {
                            sampled_verify_graph_key(h, verify_k)
                        }
                    })
                },
                super::decode_b1::key,
            );
            graph_cache.launch(timing.graph_key(key, &sb.profiles), stream)?;
        }
        None => {
            let logit_indices = if step.input.is_pure_decode || is_verify {
                None
            } else {
                Some(step.input.logit_token_indices.as_slice())
            };
            let release = |s| {
                // Root has already passed the gate. A failed optimization must
                // not strand the other TP ranks inside the next collective.
                // No permit was published: the receiver waits for the normal
                // compute drain on the next step. Normal CUDA checks still apply.
                if let Some(shared) = ib_recv_shared
                    && let Err(error) = shared.release_next_full(step_seq, s)
                {
                    tracing::warn!(step_seq, %error, "skipping early PP receive; using host fence");
                }
            };
            let options = PpForwardOptions {
                layers: timing.layers(),
                release_ingress: if handoff && runner.is_last_stage() {
                    Some(&release)
                } else {
                    None
                },
                reuse_egress: if defer_send && previous {
                    async_state.full_send_done.as_ref()
                } else {
                    None
                },
                ..Default::default()
            };
            let _ = runner.forward_prepared_pp(
                sess,
                tp_comm,
                step.input.forward_dims(),
                logit_indices,
                None,
                stream,
                options,
            )?;
            if is_verify {
                runner.set_verify_save_c2(false);
                runner.dspark_clear_aux_capture();
            }
        }
    }

    timing.mark(Mark::ForwardDone, stream);

    // Every TP rank on every stage saves before send, sampling or a no-logits return.
    if is_prefill && !step.save_gdn_copies.is_empty() {
        runner.save_mla_windows(&step.save_gdn_copies, &step.input, stream)?;
    }

    // 4. Downstream full-duplex IB send on dedicated `pp_send_stream` + double-buffered
    //    `d_pp_send_ring[2]` (Stages `0..PP-2`) OR sampling + DSpark5 (last stage).
    if !runner.is_last_stage() {
        let mut used_send_ring = false;
        if rank == 0 {
            let send_stream = pp_send_stream.ok_or_else(|| {
                anyhow::anyhow!("rank 0 missing dedicated pp_send_stream on non-last PP stage")
            })?;
            if is_async_xfer && runner.pp_send_nbytes(xfer_tokens) > 0 {
                let (slot, wait_prev) = async_state.ring_tracker.next_send_slot();
                if wait_prev {
                    stream_wait_event(stream, &async_state.ev_send_done[slot])?;
                    timing.slot_waited(slot);
                }
                if runner.pp_stage_graph_to_send_slot(slot, xfer_tokens, stream)? {
                    async_state.ev_compute_done[slot].record(stream)?;
                    stream_wait_event(send_stream, &async_state.ev_compute_done[slot])?;
                    timing.mark(Mark::Send, send_stream);
                    runner.pp_send_ib_rank0_slot(slot, xfer_tokens, send_stream)?;
                    timing.mark(Mark::Sent, send_stream);
                    async_state.ev_send_done[slot].record(send_stream)?;
                    timing.ring_sent(slot);
                    used_send_ring = true;
                }
            }
            if !used_send_ring {
                async_state.ev_compute_done[0].record(stream)?;
                stream_wait_event(send_stream, &async_state.ev_compute_done[0])?;
                timing.mark(Mark::Send, send_stream);
                runner.pp_send_after_forward(xfer_tokens, send_stream)?;
                timing.mark(Mark::Sent, send_stream);
                if defer_send {
                    async_state
                        .full_send_done
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("missing PP send fence"))?
                        .record(send_stream)?;
                    async_state.full_send_pending = true;
                    timing.full_sent();
                }
            }
        }
        // Snapshot per-batch C2 verify history into per-slot buffers so pipelined micro-batches
        // never overwrite each other's rollback state (overlapped with IB send on `pp_send_stream`).
        if is_verify && runner.has_c2_states() {
            runner.snapshot_verify_c2_by_slot(&step.input.state_slots, verify_k, stream)?;
        }
        if !is_async_xfer
            || (rank == 0 && !used_send_ring && runner.pp_send_nbytes(xfer_tokens) > 0)
        {
            // Always retire compute (including DMA, KV and checkpoint writes).
            // A deferred send only reads d_pp_send. Its successor waits just
            // before overwrite, and PP1 still ACKs only after consuming it.
            if !defer_send
                && rank == 0
                && let Some(send_stream) = pp_send_stream
            {
                stream_sync(send_stream)?;
            }
            stream_sync(stream)?;
            timing.drained();
            async_state.prep_pending = false;
        }
        return Ok(StageStepReply::Empty);
    }

    // Last stage (Stage PP-1): snapshot C2 if any (no-op on Stage 3), then sample / DSpark5.
    if is_verify && runner.has_c2_states() {
        runner.snapshot_verify_c2_by_slot(&step.input.state_slots, verify_k, stream)?;
    }
    if step.penalty_csr.is_none() && !step.input.reset_state_slots.is_empty() {
        reset_sparse_slots_tls(&step.input.reset_state_slots);
    }

    let b = step.input.num_seqs as usize;
    if is_verify {
        #[cfg(feature = "pp-c4-target")]
        if paired {
            let reply = super::paired_tail::run(
                rank, world_size, sess, tp_comm, runner, frame, verify_k, vocab_size, stream, sb,
                gate,
            )?;
            async_state.prep_pending = false;
            return Ok(reply);
        }
        let total_verify = b * verify_k;
        let (raw_counts, raw_tokens, raw_logprobs, ctx_already_launched) = if step.is_pure_greedy()
        {
            let has_fused = (xfer_tokens as usize) <= 64
                && total_verify <= 64
                && runner.verify_tokens_buf().is_some();
            if !has_fused {
                runner.greedy_argmax_prepared(
                    tp_comm,
                    total_verify as i32,
                    sb.d_out_tokens.as_mut_ptr() as *mut i32,
                    stream,
                )?;
            }
            // Eliminate double hard CPU sync on Stage 3: launch pre-staged `ctx_commit` on
            // `compute_stream` IMMEDIATELY after verify forward while `copy_stream` asynchronously
            // transfers `d_verify_tokens` to pinned host RAM and CPU prepares draft anchors!
            async_state.ev_verify_done.record(stream)?;
            let launched_ctx = if staged_ctx_count > 0 {
                runner.dspark_launch_staged_ctx_commit(sess, staged_ctx_count, stream)?;
                true
            } else {
                false
            };
            let tok_src_buf = if has_fused {
                runner
                    .verify_tokens_buf()
                    .ok_or_else(|| anyhow::anyhow!("verify_tokens_buf unavailable"))?
            } else {
                &sb.d_out_tokens
            };
            let copy_stream = sess.copy_stream();
            stream_wait_event(copy_stream, &async_state.ev_verify_done)?;
            let vtoks = read_dev_i32_event(
                tok_src_buf,
                &mut sb.h_out_tokens,
                total_verify,
                copy_stream,
                &async_state.ev_vtoks_ready,
            )?;
            let counts = (0..b)
                .map(|s| {
                    let base = s * verify_k;
                    let mut acc = 1usize;
                    while acc < verify_k
                        && vtoks[base + acc - 1] == step.input.token_ids[base + acc]
                    {
                        acc += 1;
                    }
                    acc as i32
                })
                .collect();
            (counts, vtoks, Vec::new(), launched_ctx)
        } else {
            #[cfg(feature = "pp-sparse-q")]
            if !fast_sample && let Some(q) = proposal {
                q.copy_from_host_slice(&frame.proposal_q, stream)?;
            }
            #[cfg(not(feature = "pp-sparse-q"))]
            let proposal = None;
            let (counts, tokens, logprobs) = run_verify6_sparse_rejection(
                rank,
                world_size,
                sess,
                tp_comm,
                runner,
                step,
                verify_k,
                vocab_size,
                stream,
                proposal,
                0,
                fast_sample.then_some(StagedSample {
                    ctx_count: staged_ctx_count,
                    pinned: &mut sb.h_out_tokens,
                    verify_done: &async_state.ev_verify_done,
                    ready: &async_state.ev_vtoks_ready,
                }),
                #[cfg(feature = "pp-proposal-shadow")]
                &mut sb.proposals,
            )?;
            (counts, tokens, logprobs, fast_sample)
        };

        let (acc_counts, acc_tokens, anc_toks, anc_pos, anc_slots, ctx_slots, ctx_pos) =
            pack_verify_accepts(step, &raw_counts, &raw_tokens, b, verify_k);
        let paired_horizon =
            frame.b1_trial() && short.is_some_and(|h| sb.sampled_k5_horizons.contains(&h));
        #[cfg(feature = "pp-sparse-q")]
        let mut groups = Vec::new();
        #[cfg(not(feature = "pp-sparse-q"))]
        let groups = Vec::new();
        let new_drafts = if runner.has_dspark() {
            if !ctx_already_launched {
                if staged_ctx_count > 0 {
                    runner.dspark_launch_staged_ctx_commit(sess, staged_ctx_count, stream)?;
                } else {
                    runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_pos, stream)?;
                }
            }
            // All ranks must have completed the target/rejection readback
            // before any enters the persistent TP4 proposal collective.
            if fenced_row {
                gate.wait()?;
            }
            timing.draft(runner, anc_toks.len(), stream);
            #[cfg(feature = "pp-sparse-q")]
            let tickets = if paired_horizon && super::group_draft::paired(frame) {
                super::sparse_q::branch_tickets(step.seeds[0])
            } else {
                None
            };
            #[cfg(not(feature = "pp-sparse-q"))]
            let tickets = None;
            let out_n = runner.dspark_enqueue_proposal_5(
                sess,
                tp_comm,
                &anc_toks,
                &anc_pos,
                &anc_slots,
                stream,
                Some(&async_state.ev_prep_done),
                tickets,
            )?;
            timing.mark(Mark::DraftDone, stream);
            if rank == 0 {
                #[cfg(feature = "pp-sparse-q")]
                let pending_groups = paired_horizon
                    && super::group_draft::paired(frame)
                    && (!cfg!(feature = "pp-wide-q") || tickets.is_some())
                    && out_n == 5
                    && runner.lm_head_is_sharded()
                    && runner.dspark_read_groups(sb.group_draft.packet.as_mut_slice(), stream)?;
                let drafts = runner.dspark_finish_draft_5_rank0(out_n, stream)?;
                #[cfg(feature = "pp-sparse-q")]
                anyhow::ensure!(
                    tickets.is_none() || pending_groups,
                    "missing conditional draft"
                );
                #[cfg(feature = "pp-sparse-q")]
                if pending_groups {
                    let packet = sb.group_draft.packet.as_slice();
                    super::sparse_q::check_generation(packet, tickets, anc_toks[0], &drafts)?;
                    groups = packet.to_vec();
                }
                #[cfg(feature = "pp-proposal-shadow")]
                sb.proposals.drafted(&anc_pos, &anc_toks, verify_k);
                async_state.prep_pending = false;
                drafts
            } else if fenced_row {
                // A metadata fence alone does not imply that all peers have
                // consumed the proposal. Do not advance to the next row yet.
                stream_sync(stream)?;
                async_state.prep_pending = false;
                Vec::new()
            } else {
                // Zero tail `stream_sync` on Ranks 1..3: `ev_prep_done` guards `h_draft_meta`,
                // `h_ctx_*`, and `step_io` pinned host buffers at entry to the next micro-batch!
                async_state.prep_pending = true;
                Vec::new()
            }
        } else {
            Vec::new()
        };
        if fenced_row {
            gate.wait()?;
        }
        return Ok(if rank == 0 {
            StageStepReply::Verify6Dspark {
                // PP1 votes only for a real paired horizon, not a full fallback.
                paired_horizon,
                groups,
                accepted_counts: acc_counts,
                accepted_tokens: acc_tokens,
                new_drafts,
                logprobs: raw_logprobs,
            }
        } else {
            StageStepReply::Empty
        });
    }

    // Only legacy penalty frames need local recording and all-rank token readback.
    let record_history = step.penalty_csr.is_none() && step.has_penalties();
    if is_prefill && record_history {
        record_prompt_tokens_tls(sess, world_size, step)?;
    }
    // Context-only means no *draft*. Mixed masked/logprob batches may still
    // have ordinary target outputs for rows that reached the end of prompt.
    let no_logits = is_prefill && step.input.logit_token_indices.is_empty();
    if is_prefill_dspark_ctx || no_logits {
        if let Some((ctx_slots, ctx_positions)) = prefill_ctx_meta.take() {
            runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_positions, stream)?;
        }
        runner.dspark_clear_aux_capture();
    }
    if no_logits {
        stream_sync(stream)?;
        return Ok(if rank == 0 {
            StageStepReply::Standard {
                tokens: Vec::new(),
                logprobs: Vec::new(),
            }
        } else {
            StageStepReply::Empty
        });
    }

    // Standard or PrefillWithDspark sampling
    let b_i32 = step.input.num_seqs;
    let is_dspark_prefill = is_prefill_dspark && runner.has_dspark();
    let need_all_ranks_tokens = is_dspark_prefill || record_history;
    let step_logprobs = if step.is_pure_greedy() {
        runner.greedy_argmax_prepared(
            tp_comm,
            b_i32,
            sb.d_out_tokens.as_mut_ptr() as *mut i32,
            stream,
        )?;
        Vec::new()
    } else {
        run_standard_sample(
            rank,
            world_size,
            sess,
            tp_comm,
            runner,
            sb,
            step,
            vocab_size,
            need_all_ranks_tokens,
            stream,
        )?
    };

    if is_dspark_prefill {
        let host_tokens = read_dev_i32(&sb.d_out_tokens, &mut sb.h_out_tokens, b, stream)?;
        if record_history {
            record_output_tokens_tls(&step.input.state_slots, &host_tokens);
        }
        if let Some((ctx_slots, ctx_positions)) = prefill_ctx_meta {
            runner.dspark_commit_context_kv(sess, &ctx_slots, &ctx_positions, stream)?;
        }
        let mut anc_pos = Vec::with_capacity(b);
        let mut anc_slots = Vec::with_capacity(b);
        for s in 0..b {
            let end = step.input.query_start_loc[s + 1] as usize;
            let last_pos = if end > 0 {
                step.input.positions[end - 1]
            } else {
                0
            };
            anc_pos.push(last_pos + 1);
            anc_slots.push(step.input.state_slots[s]);
        }
        let drafts = if b <= 16 && rank == 0 {
            // Record before the existing D2H fence, just as for verify.
            timing.draft(runner, b, stream);
            let n = runner.dspark_enqueue_draft_5(
                sess,
                tp_comm,
                &host_tokens,
                &anc_pos,
                &anc_slots,
                stream,
                None,
            )?;
            timing.mark(Mark::DraftDone, stream);
            runner.dspark_finish_draft_5_rank0(n, stream)?
        } else if b <= 16 {
            runner.dspark_draft_5(sess, tp_comm, &host_tokens, &anc_pos, &anc_slots, stream)?
        } else {
            Vec::new()
        };
        runner.dspark_clear_aux_capture();
        return Ok(if rank == 0 {
            StageStepReply::PrefillDspark {
                tokens: host_tokens,
                drafts,
                logprobs: step_logprobs,
            }
        } else {
            StageStepReply::Empty
        });
    }

    if rank == 0 || record_history {
        let host_tokens = read_dev_i32(&sb.d_out_tokens, &mut sb.h_out_tokens, b, stream)?;
        if record_history {
            record_output_tokens_tls(&step.input.state_slots, &host_tokens);
        }
        Ok(if rank == 0 {
            StageStepReply::Standard {
                tokens: host_tokens,
                logprobs: step_logprobs,
            }
        } else {
            StageStepReply::Empty
        })
    } else {
        async_state.ev_prep_done.record(stream)?;
        async_state.prep_pending = true;
        Ok(StageStepReply::Empty)
    }
}

fn read_dev_i32_event(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
    ev_ready: &Event,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        ev_ready.record(stream)?;
        ev_ready.sync()?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}

fn read_dev_i32(
    dev: &DeviceBuffer,
    pinned: &mut PinnedI32Buf,
    n: usize,
    stream: OnecatStream,
) -> Result<Vec<i32>> {
    let mut out = vec![0i32; n];
    if n <= pinned.len {
        let dst = &mut pinned.as_mut_slice()[..n];
        dev.copy_to_host_slice(dst, stream)?;
        stream_sync(stream)?;
        out.copy_from_slice(dst);
    } else {
        dev.copy_to_host_slice(&mut out, stream)?;
        stream_sync(stream)?;
    }
    Ok(out)
}

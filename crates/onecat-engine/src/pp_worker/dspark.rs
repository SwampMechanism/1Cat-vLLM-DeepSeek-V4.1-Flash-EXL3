// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Multi-Step Dispatch & DSpark5 Zero-Bubble Continuous Pipelining.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, resolve_dspark_verify_k};
use super::coordinator::{InFlightMb, InFlightSeq, PpCoordinator};
use super::dspark_launch::{SampledRound, verify_slices};
use super::wire::{
    PpStepResult, PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
    StageStepReply,
};

impl PpCoordinator {
    /// Executes one PP step and returns `PpStepResult` (`accepted_per_seq`, optional per-seq
    /// `logprobs`, and the actual per-sequence draft widths).
    /// DSpark5 normally balances micro-batches across stages. The isolated PP2 path
    /// gives each sampled row its own adaptive trial, even when two rows share a
    /// target forward. Return accepted tokens in scheduler order on both paths.
    /// Steps with active grammar masks or logprobs requests safely fall back to standard 1-token
    /// decode so bitmask enforcement and per-token logprobs stay exact.
    pub(crate) fn execute_step_multi(
        &mut self,
        step: PpStepWire,
        allow_dspark: bool,
        scheduled: &crate::scheduler::ScheduledStep,
        scheduler: &crate::scheduler::ContinuousScheduler,
        bridge: Option<&mut super::stream_prefill::PromptBridge<'_>>,
    ) -> Result<PpStepResult> {
        #[cfg(feature = "pp-c1-timing")]
        self.c1.enter(
            scheduled,
            self.pp_size == 2
                && self.in_flight.is_empty()
                && scheduler.running_count() == 1
                && scheduler.waiting_count() == 0,
        );
        self.bind_spec_slots(scheduled)?;
        // Observe KV/MLA block allocations, prefix hits, and evictions on Stage 0 (piggybacked
        // onto outgoing `PpWireFrame` with ZERO extra network RTT).
        self.record_radix_step(&step);

        let use_dspark = self.dspark_enabled
            && (step.input.num_seqs as usize) <= DSPARK_MAX_CONCURRENCY
            && allow_dspark
            && !step.has_token_masks()
            && !step.requests_logprobs()
            && (0..step.input.num_seqs as usize).any(|i| step.sparse_row(i));

        // 1. Prefill / Jump-Forward step: drain any speculatively pre-launched decode micro-batches
        // first so GPU/TCP state is 100% synchronized, then run pipelined long prefill untouched.
        if !step.input.is_pure_decode {
            self.prepare_prompt_slots(&step)?;
            // A prompt chunk followed by >=128 prompt tokens cannot contribute
            // to the first draft. Still retain short tails in a mixed batch
            // where a different row's mask/logprobs disallow drafting today.
            let draft_rows = if use_dspark {
                scheduled
                    .seqs
                    .iter()
                    .enumerate()
                    .fold(0u32, |mask, (i, meta)| {
                        mask | (u32::from(meta.produces_output && step.sparse_row(i)) << i)
                    })
            } else {
                0
            };
            let keep_ctx = self.dspark_enabled
                && scheduled.seqs.len() <= DSPARK_MAX_CONCURRENCY
                && scheduled
                    .seqs
                    .iter()
                    .any(|m| !m.produces_output && scheduler.pp_prompt_tail_visible(m));
            let reply =
                if step.input.num_seqs == 1 && step.input.num_tokens >= 2048 && self.pp_size >= 2 {
                    self.run_pipelined_prefill(
                        &step,
                        draft_rows != 0 || keep_ctx,
                        scheduler.pp_mla_windows,
                    )?
                } else {
                    let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) =
                        self.take_maintenance();
                    let prefix_deltas = self.take_prefix_deltas();
                    let mode = if draft_rows != 0 {
                        STEP_MODE_PREFILL_DSPARK
                    } else if keep_ctx {
                        STEP_MODE_PREFILL_DSPARK_CTX_ONLY
                    } else {
                        STEP_MODE_STANDARD
                    };
                    let frame = Arc::new(PpWireFrame {
                        proposal_q: Vec::new(),
                        step,
                        mode,
                        micro_batch_id: 0,
                        commit_slots,
                        commit_accept_idx,
                        kv_copy_src,
                        kv_copy_dst,
                        prefix_deltas,
                    });
                    self.dispatch_frame(frame)?
                };
            match reply {
                StageStepReply::Standard { tokens, logprobs } => {
                    return Ok(PpStepResult {
                        accepted_per_seq: tokens.into_iter().map(|t| vec![t]).collect(),
                        logprobs: (!logprobs.is_empty()).then_some(logprobs),
                        draft_widths: Vec::new(),
                    });
                }
                StageStepReply::PrefillDspark {
                    tokens,
                    drafts,
                    logprobs,
                } => {
                    let input = &scheduled.input;
                    let b = input.num_seqs as usize;
                    anyhow::ensure!(
                        tokens.len() == b
                            && drafts.len() == b * DSPARK_BLOCK_SIZE
                            && tokens
                                .iter()
                                .chain(&drafts)
                                .all(|&t| (t as usize) < self.vocab_size),
                        "invalid DSpark prefill reply"
                    );
                    for s in 0..b {
                        let slot = input.state_slots[s];
                        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
                            continue;
                        }
                        let end = input.query_start_loc[s + 1] as usize;
                        let last_pos = if end > 0 { input.positions[end - 1] } else { 0 };
                        let mut d = [0i32; DSPARK_BLOCK_SIZE];
                        d.copy_from_slice(
                            &drafts[s * DSPARK_BLOCK_SIZE..(s + 1) * DSPARK_BLOCK_SIZE],
                        );
                        if draft_rows & (1 << s) != 0 {
                            self.spec_slots[slot as usize].pending_drafts =
                                Some((last_pos + 1, tokens[s], d));
                        }
                    }
                    return Ok(PpStepResult {
                        accepted_per_seq: tokens.into_iter().map(|t| vec![t]).collect(),
                        logprobs: (!logprobs.is_empty()).then_some(logprobs),
                        draft_widths: Vec::new(),
                    });
                }
                other => bail!("unexpected reply {other:?} for prefill step"),
            }
        }

        // 2. Pure decode step: validate any speculatively pre-launched in-flight micro-batches.
        if !self.in_flight.is_empty() && (!use_dspark || !self.in_flight_matches_step(&step)) {
            self.drain_in_flight()?;
        }

        let b = step.input.num_seqs as usize;
        let mut draft_widths = vec![0; b];
        let mut results: Vec<Vec<i32>> = vec![Vec::new(); b];

        let mut in_flight_orig_mask = vec![false; b];
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                for (i, in_flight) in in_flight_orig_mask.iter_mut().enumerate() {
                    if step.input.state_slots[i] == seq.slot {
                        *in_flight = true;
                    }
                }
            }
        }

        // Drain staged KV block allocations ONLY for sequences NOT currently executing in flight.
        for (i, &in_flight) in in_flight_orig_mask.iter().enumerate() {
            let slot = step.input.state_slots[i];
            if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                // Applies both to FIFO matches and to results drained across a prefill.
                self.spec_slots[slot as usize].confirm_prelaunch_seed(&step, i)?;
                if in_flight {
                    continue;
                }
                let known = self.known_blocks_for_seq(&step, i);
                let st = &mut self.spec_slots[slot as usize];
                st.drain_ready_copies(
                    known,
                    &mut self.pending_kv_copy_src,
                    &mut self.pending_kv_copy_dst,
                );
            }
        }

        let mut resets_consumed = false;

        // 3. The last stage verifies greedy and eligible sampled rows.
        // Keep eligible neighbours on DSpark; unrestricted stochastic rows
        // go to the ordinary full-vocabulary sampler, never sparse rejection.
        if use_dspark {
            let isolated = cfg!(feature = "pp-isolated-rows")
                && self.pp_size == 2
                && self.spec_dynamic
                && scheduler.pp_mla_windows
                && (1..=4).contains(&b)
                && !step.all_greedy
                && step.seeds.len() == b
                && self.captured_verify_shapes.contains(&(1, 5))
                && self.captured_verify_shapes.contains(&(1, 6));
            let active_verify_k =
                resolve_dspark_verify_k(if isolated { 1 } else { b }, self.spec_dynamic);
            let active_draft_k = active_verify_k.saturating_sub(1);
            let mut verify_indices = Vec::with_capacity(b);
            let mut plain_indices = Vec::new();

            for i in 0..b {
                if in_flight_orig_mask[i] {
                    continue;
                }
                let slot = step.input.state_slots[i];
                let pos = step.input.positions[i];
                let tok = step.input.token_ids[i];

                // Consume any already-computed result from a previously drained in-flight micro-batch.
                if slot >= 0
                    && (slot as usize) < self.spec_slots.len()
                    && let Some(pr) = self.spec_slots[slot as usize].take_verified(pos, tok)?
                {
                    let acc_cnt = pr.accepted_tokens.len();
                    draft_widths[i] = pr.verify_k - 1;
                    self.pending_commit_slots.push(slot);
                    self.pending_commit_accept_idx.push((acc_cnt - 1) as i32);
                    let last_tok = pr.accepted_tokens[acc_cnt - 1];
                    results[i] = pr.accepted_tokens;
                    if let Some(d) = pr.new_drafts {
                        self.spec_slots[slot as usize].pending_drafts =
                            Some((pos + (acc_cnt as i32), last_tok, d));
                    }
                    self.dspark_rounds += 1;
                    self.dspark_accepted_tokens += acc_cnt as u64;
                    continue;
                }

                let known_blocks = self.known_blocks_for_seq(&step, i);
                let can_verify = step.sparse_row(i)
                    && slot >= 0
                    && (slot as usize) < self.spec_slots.len()
                    && pos + (active_draft_k as i32) < self.graph_max_kv_len
                    && matches!(
                        self.spec_slots[slot as usize].pending_drafts,
                        Some((ep, et, _)) if ep == pos && et == tok
                    )
                    && self.spec_slots[slot as usize].can_prelaunch_blocks(
                        pos as usize,
                        active_draft_k,
                        self.block_size,
                        self.staging_per_slot,
                        known_blocks,
                    );
                if can_verify {
                    verify_indices.push(i);
                } else {
                    if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                        self.spec_slots[slot as usize].pending_drafts = None;
                    }
                    plain_indices.push(i);
                }
            }

            // Timed B1 trials remain synchronous. Isolated rows use only yield
            // (not queue latency) and draw their own Q just before dispatch.
            #[cfg(feature = "pp-adaptive-b1")]
            let mut solo_trial = if isolated {
                None
            } else {
                self.begin_b1_trial(&step, scheduler, &verify_indices)
            };
            #[cfg(feature = "pp-sparse-q")]
            let mut solo_q = match &mut solo_trial {
                Some(t) => t.propose(&mut self.spec_slots, &step, self.vocab_size)?,
                None => Vec::new(),
            };

            // Collect already in-flight micro-batches in exact FIFO reply order.
            struct RunningMb {
                #[cfg(feature = "pp-adaptive-b1")]
                trial: Option<super::adaptive_b1::Trial>,
                micro_batch_id: u32,
                verify_k: usize,
                seqs: Vec<(usize, i32, i32, i32)>, // (orig_i, slot, pos, tok)
            }
            let pair_c4 = cfg!(feature = "pp-c4-target")
                && self.c4_ready
                && self.block_size == 16
                && isolated
                && b == 4
                && self.captured_verify_shapes.contains(&(2, 5))
                && self.captured_verify_shapes.contains(&(2, 6));
            let mut pipe = super::paired_rows::Feed::new(isolated, pair_c4, &self.in_flight)?;
            let mut running_mbs: Vec<RunningMb> = Vec::with_capacity(self.pp_size + 1);
            while let Some(mb) = self.in_flight.pop_front() {
                let mut seqs = Vec::with_capacity(mb.seqs.len());
                for seq in mb.seqs {
                    let orig_i = (0..b)
                        .find(|&i| step.input.state_slots[i] == seq.slot)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "in-flight PP micro-batch slot {} missing from decode step",
                                seq.slot
                            )
                        })?;
                    seqs.push((orig_i, seq.slot, seq.pos, seq.tok));
                }
                running_mbs.push(RunningMb {
                    #[cfg(feature = "pp-adaptive-b1")]
                    trial: mb.trial,
                    micro_batch_id: mb.micro_batch_id,
                    verify_k: mb.verify_k,
                    seqs,
                });
            }

            // The reserved B1 tag selects the graph and Q codec. The ordered
            // TCP FIFO, not that repeated tag, owns the per-row trial.
            if !verify_indices.is_empty() {
                let base_mb_id = running_mbs
                    .iter()
                    .filter(|m| m.micro_batch_id != super::wire::B1_TRIAL_ID)
                    .map(|m| m.micro_batch_id + 1)
                    .max()
                    .unwrap_or(0);
                let planned = verify_slices(&verify_indices, self.pp_size, isolated);
                for (mb_idx, mb_slice) in planned.iter().enumerate() {
                    let slice = &mb_slice.seq_indices;
                    let mb_id = if isolated {
                        mb_slice.micro_batch_id
                    } else {
                        base_mb_id + mb_slice.micro_batch_id
                    };
                    let verify_k = active_verify_k;
                    #[cfg(feature = "pp-adaptive-b1")]
                    let trial = solo_trial.take();
                    #[cfg(feature = "pp-sparse-q")]
                    let proposal_q = std::mem::take(&mut solo_q);
                    #[cfg(feature = "pp-isolated-rows")]
                    let (trial, proposal_q) = if isolated {
                        let i = slice[0];
                        self.prepare_isolated_trial(
                            &step,
                            i,
                            (step.input.positions[i], step.input.token_ids[i]),
                            step.seeds[i],
                            mb_idx == 0 && !resets_consumed,
                        )?
                    } else {
                        (trial, proposal_q)
                    };
                    #[cfg(feature = "pp-adaptive-b1")]
                    let (mb_id, verify_k) = trial.as_ref().map_or((mb_id, verify_k), |t| {
                        (super::wire::B1_TRIAL_ID, t.verify_k)
                    });

                    let mut specs = Vec::with_capacity(slice.len());
                    let mut seqs = Vec::with_capacity(slice.len());
                    for &orig_i in slice {
                        let slot = step.input.state_slots[orig_i];
                        let pos = step.input.positions[orig_i];
                        let tok = step.input.token_ids[orig_i];
                        let known_blocks = self.known_blocks_for_seq(&step, orig_i);
                        specs.push((orig_i, slot, pos, tok, known_blocks));
                        seqs.push((orig_i, slot, pos, tok));
                    }
                    let resets = if mb_idx == 0 && !resets_consumed {
                        resets_consumed = true;
                        step.input.reset_state_slots.clone()
                    } else {
                        Vec::new()
                    };
                    let verify_step = self.build_verify_from_specs(
                        &step,
                        &specs,
                        verify_k,
                        resets,
                        step.step_offset,
                    )?;
                    let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = if mb_idx == 0
                    {
                        self.take_maintenance()
                    } else {
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
                    };
                    let prefix_deltas = if mb_idx == 0 {
                        self.take_prefix_deltas()
                    } else {
                        Vec::new()
                    };
                    let frame = Arc::new(PpWireFrame {
                        #[cfg(feature = "pp-sparse-q")]
                        proposal_q,
                        #[cfg(not(feature = "pp-sparse-q"))]
                        proposal_q: Vec::new(),
                        step: verify_step,
                        mode: STEP_MODE_VERIFY6_DSPARK,
                        micro_batch_id: mb_id,
                        commit_slots,
                        commit_accept_idx,
                        kv_copy_src,
                        kv_copy_dst,
                        prefix_deltas,
                    });
                    pipe.offer(self, frame)?;
                    running_mbs.push(RunningMb {
                        #[cfg(feature = "pp-adaptive-b1")]
                        trial,
                        micro_batch_id: mb_id,
                        verify_k,
                        seqs,
                    });
                }
            }

            pipe.flush(self)?;
            if let Some(between) = bridge {
                anyhow::ensure!(
                    isolated && b == 1 && running_mbs.len() == 1,
                    "mixed prompt bridge lost its single verify"
                );
                between.forward(self)?;
            }
            if !running_mbs.is_empty() {
                // Keep all PP stages continuously saturated when `2..=pp_size` micro-batches are
                // active and no plain subset interrupts the pipeline.
                let prelaunch_limit = if isolated {
                    // Carry the leading pair at C4, otherwise at most one B1 row.
                    usize::from(b >= 2 && running_mbs.len() == b && plain_indices.is_empty())
                        * if pair_c4 { 2 } else { 1 }
                } else if self.pp_size >= 2
                    && (2..=self.pp_size).contains(&running_mbs.len())
                    && plain_indices.is_empty()
                {
                    running_mbs.len()
                } else {
                    0
                };

                let mut sampled = if isolated && prelaunch_limit > 0 && self.block_size == 16 {
                    SampledRound::admit_rows(
                        &step,
                        scheduled,
                        scheduler,
                        running_mbs
                            .iter()
                            .map(|m| (m.seqs[0].0, m.seqs.len(), m.verify_k)),
                    )
                } else if prelaunch_limit == 2
                    && self.pp_size == 2
                    && self.spec_dynamic
                    && self.block_size == 16
                    && !step.all_greedy
                    && cfg!(feature = "pp-stable-overlap")
                    && b == 4
                    && self.captured_verify_shapes.contains(&(2, active_verify_k))
                    // Don't extend a partial carry with a different row grouping.
                    && running_mbs.iter().flat_map(|m| m.seqs.iter().map(|s| s.0)).eq(0..4)
                {
                    SampledRound::admit(
                        &step,
                        scheduled,
                        scheduler,
                        active_verify_k,
                        running_mbs
                            .iter()
                            .map(|m| (m.micro_batch_id, m.seqs.len(), m.verify_k)),
                    )
                } else {
                    None
                };

                for (mb_idx, mb) in running_mbs.into_iter().enumerate() {
                    let (
                        reply_mb_id,
                        accepted_counts,
                        accepted_tokens,
                        new_drafts,
                        _paired,
                        _groups,
                    ) = self.read_verify_reply()?;
                    #[cfg(feature = "pp-c1-timing")]
                    self.c1.reply(_paired, accepted_tokens.len());
                    if reply_mb_id != mb.micro_batch_id {
                        bail!(
                            "verify micro_batch_id mismatch: expected {}, got {reply_mb_id}",
                            mb.micro_batch_id
                        );
                    }
                    let vb = mb.seqs.len();
                    super::verify_contract::validate_reply(
                        vb,
                        mb.verify_k,
                        &accepted_counts,
                        &accepted_tokens,
                        &new_drafts,
                        self.vocab_size,
                    )?;
                    #[cfg(feature = "pp-adaptive-b1")]
                    if let Some(trial) = &mb.trial {
                        anyhow::ensure!(
                            vb == 1 && trial.verify_k == mb.verify_k,
                            "invalid running B1 trial"
                        );
                        #[cfg(feature = "pp-wide-q")]
                        trial.check_offer(_paired, &_groups, &accepted_tokens, &new_drafts)?;
                        trial.finish(&mut self.spec_slots, _paired, &accepted_tokens)?;
                    }
                    // Issue the oldest queued frame after validating a real
                    // PP1 reply, not merely after the PP0 enqueue returns.
                    pipe.completed(self)?;
                    let mut tok_off = 0usize;
                    let mut mb_commit_slots = Vec::with_capacity(vb);
                    let mut mb_commit_accept_idx = Vec::with_capacity(vb);
                    let mut mb_kv_src = Vec::new();
                    let mut mb_kv_dst = Vec::new();
                    let mut next_specs = Vec::with_capacity(vb);
                    let mut next_in_flight_seqs = Vec::with_capacity(vb);
                    let mut can_prelaunch = mb_idx < prelaunch_limit
                        && (step.is_pure_greedy() || sampled.is_some())
                        && (!pair_c4 || mb_idx == 0 || pipe.awaiting_partner());

                    for (s_idx, &(orig_i, slot, pos, _)) in mb.seqs.iter().enumerate() {
                        draft_widths[orig_i] = mb.verify_k - 1;
                        let acc_cnt = accepted_counts[s_idx] as usize;
                        let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                        tok_off += acc_cnt;
                        results[orig_i] = acc_slice.to_vec();

                        let next_pos = pos + (acc_cnt as i32);
                        let next_tok = acc_slice[acc_cnt - 1];
                        let known_blocks = self.known_blocks_for_seq(&step, orig_i);

                        {
                            let st = &mut self.spec_slots[slot as usize];
                            st.prune_unreached((pos as usize) + acc_cnt - 1, self.block_size);
                            st.drain_ready_copies(known_blocks, &mut mb_kv_src, &mut mb_kv_dst);
                            {
                                let mut d = [0i32; DSPARK_BLOCK_SIZE];
                                d.copy_from_slice(
                                    &new_drafts[s_idx * DSPARK_BLOCK_SIZE
                                        ..(s_idx + 1) * DSPARK_BLOCK_SIZE],
                                );
                                st.pending_drafts = Some((next_pos, next_tok, d));
                                #[cfg(feature = "pp-sparse-q")]
                                if mb.trial.is_some() && vb == 1 && _paired {
                                    st.save_groups(_groups.clone());
                                }
                            }
                        }

                        mb_commit_slots.push(slot);
                        mb_commit_accept_idx.push((acc_cnt - 1) as i32);
                        self.dspark_rounds += 1;
                        self.dspark_accepted_tokens += acc_cnt as u64;

                        if can_prelaunch {
                            if scheduler.pp_may_continue(&scheduled.seqs[orig_i], acc_slice)
                                && self.can_prelaunch_seq(
                                    slot,
                                    next_pos,
                                    active_verify_k,
                                    acc_slice,
                                    known_blocks,
                                )
                            {
                                next_specs.push((orig_i, slot, next_pos, next_tok, known_blocks));
                                next_in_flight_seqs.push(InFlightSeq {
                                    retired: false,
                                    slot,
                                    pos: next_pos,
                                    tok: next_tok,
                                });
                            } else {
                                can_prelaunch = false;
                            }
                        }
                    }

                    if can_prelaunch && !next_specs.is_empty() {
                        let mut predicted = [0u64; 4];
                        if let Some(round) = &sampled {
                            for (j, &(orig_i, slot, ..)) in next_specs.iter().enumerate() {
                                predicted[j] = round.arm(
                                    &mut self.spec_slots[slot as usize],
                                    orig_i,
                                    accepted_counts[j] as usize,
                                );
                            }
                        }
                        #[cfg(feature = "pp-adaptive-b1")]
                        let next_trial = None;
                        let (next_k, next_id, next_q) =
                            (active_verify_k, mb.micro_batch_id, Vec::new());
                        #[cfg(feature = "pp-isolated-rows")]
                        let (next_trial, next_k, next_id, next_q) = if isolated {
                            let (i, _, pos, tok, _) = next_specs[0];
                            let (t, q) = self.prepare_isolated_trial(
                                &step,
                                i,
                                (pos, tok),
                                predicted[0],
                                false,
                            )?;
                            let (k, id) = t.as_ref().map_or((active_verify_k, i as u32), |t| {
                                (t.verify_k, super::wire::B1_TRIAL_ID)
                            });
                            (t, k, id, q)
                        } else {
                            (next_trial, next_k, next_id, next_q)
                        };
                        let mut next_step = self.build_verify_from_specs(
                            &step,
                            &next_specs,
                            next_k,
                            Vec::new(),
                            if sampled.is_some() {
                                0 // pp_loop uses per-sequence seeds, Philox indexes j within K.
                            } else {
                                step.step_offset.wrapping_add(1)
                            },
                        )?;
                        if sampled.is_some() {
                            next_step
                                .seeds
                                .copy_from_slice(&predicted[..next_specs.len()]);
                        }
                        let next_frame = Arc::new(PpWireFrame {
                            proposal_q: next_q,
                            step: next_step,
                            mode: STEP_MODE_VERIFY6_DSPARK,
                            micro_batch_id: next_id,
                            commit_slots: mb_commit_slots,
                            commit_accept_idx: mb_commit_accept_idx,
                            kv_copy_src: mb_kv_src,
                            kv_copy_dst: mb_kv_dst,
                            prefix_deltas: self.take_prefix_deltas(),
                        });
                        pipe.offer(self, next_frame)?;
                        if sampled.is_some() {
                            static SENT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
                            let count = SENT[b].fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                            if count == 1 || count.is_multiple_of(64) {
                                tracing::info!(
                                    batch = b,
                                    vb,
                                    k = next_k,
                                    isolated,
                                    mb_idx,
                                    count,
                                    "stable sampled PP2 prelaunch"
                                );
                            }
                        }
                        self.in_flight.push_back(InFlightMb {
                            paired_with_next: false,
                            #[cfg(feature = "pp-adaptive-b1")]
                            trial: next_trial,
                            micro_batch_id: next_id,
                            verify_k: next_k,
                            seqs: next_in_flight_seqs,
                        });
                    } else {
                        // A lone prelaunch must not wait for a cancelled partner.
                        pipe.flush(self)?;
                        // Don't carry a sampled suffix after an earlier MB stopped.
                        sampled = None;
                        self.pending_commit_slots.extend(mb_commit_slots);
                        self.pending_commit_accept_idx.extend(mb_commit_accept_idx);
                        self.pending_kv_copy_src.extend(mb_kv_src);
                        self.pending_kv_copy_dst.extend(mb_kv_dst);
                    }
                }
            }

            pipe.flush(self)?;
            pipe.finish(&mut self.in_flight)?;
            if !plain_indices.is_empty() {
                let toks = if plain_indices.len() >= 4 && self.pp_size > 1 {
                    self.run_pipelined_standard_decode(&step, &plain_indices, !resets_consumed)?
                        .0
                } else {
                    let sub =
                        self.build_decode_subset_step(&step, &plain_indices, !resets_consumed);
                    let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) =
                        self.take_maintenance();
                    let frame = Arc::new(PpWireFrame {
                        proposal_q: Vec::new(),
                        step: sub,
                        mode: STEP_MODE_STANDARD,
                        micro_batch_id: 0,
                        commit_slots,
                        commit_accept_idx,
                        kv_copy_src,
                        kv_copy_dst,
                        prefix_deltas: self.take_prefix_deltas(),
                    });
                    match self.dispatch_frame(frame)? {
                        StageStepReply::Standard { tokens, .. } => tokens,
                        other => bail!("unexpected reply {other:?} for plain decode subset"),
                    }
                };
                for (&orig_i, tok) in plain_indices.iter().zip(toks) {
                    results[orig_i] = vec![tok];
                }
            }
            #[cfg(feature = "pp-c1-timing")]
            self.c1.exit();
            return Ok(PpStepResult {
                accepted_per_seq: results,
                logprobs: None,
                draft_widths,
            });
        }

        // 4. Standard decode path (high concurrency C > 16, top_k > 64, grammar mask, or logprobs):
        // Consume any drained `prefetched_result` first, then pipeline remaining sequences.
        let mut standard_indices = Vec::with_capacity(b);
        for (i, result) in results.iter_mut().enumerate() {
            let slot = step.input.state_slots[i];
            let pos = step.input.positions[i];
            let tok = step.input.token_ids[i];
            if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                let prefetched = self.spec_slots[slot as usize].take_verified(pos, tok)?;
                self.spec_slots[slot as usize].pending_drafts = None;
                if let Some(pr) = prefetched {
                    draft_widths[i] = pr.verify_k - 1;
                    self.pending_commit_slots.push(slot);
                    self.pending_commit_accept_idx
                        .push((pr.accepted_tokens.len() - 1) as i32);
                    self.dspark_rounds += 1;
                    self.dspark_accepted_tokens += pr.accepted_tokens.len() as u64;
                    *result = pr.accepted_tokens;
                    continue;
                }
            }
            standard_indices.push(i);
        }
        let mut all_logprobs: Option<Vec<Option<TokenLogprobInfo>>> = None;
        if !standard_indices.is_empty() {
            let (decoded, sub_lps) = if standard_indices.len() >= 4 && self.pp_size >= 2 {
                self.run_pipelined_standard_decode(&step, &standard_indices, !resets_consumed)?
            } else {
                let sub = if standard_indices.len() == b {
                    step
                } else {
                    self.build_decode_subset_step(&step, &standard_indices, !resets_consumed)
                };
                let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) =
                    self.take_maintenance();
                let frame = Arc::new(PpWireFrame {
                    proposal_q: Vec::new(),
                    step: sub,
                    mode: STEP_MODE_STANDARD,
                    micro_batch_id: 0,
                    commit_slots,
                    commit_accept_idx,
                    kv_copy_src,
                    kv_copy_dst,
                    prefix_deltas: self.take_prefix_deltas(),
                });
                match self.dispatch_frame(frame)? {
                    StageStepReply::Standard { tokens, logprobs } => {
                        (tokens, (!logprobs.is_empty()).then_some(logprobs))
                    }
                    other => bail!("unexpected reply {other:?} for standard decode"),
                }
            };
            for (&orig_i, tok) in standard_indices.iter().zip(decoded) {
                results[orig_i] = vec![tok];
            }
            if let Some(sub_lps) = sub_lps {
                let mut merged = vec![None; b];
                for (&orig_i, lp) in standard_indices.iter().zip(sub_lps) {
                    merged[orig_i] = lp;
                }
                all_logprobs = Some(merged);
            }
        }
        Ok(PpStepResult {
            accepted_per_seq: results,
            logprobs: all_logprobs,
            draft_widths,
        })
    }
}

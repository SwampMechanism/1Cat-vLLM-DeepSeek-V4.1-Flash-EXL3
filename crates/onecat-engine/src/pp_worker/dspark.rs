// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Multi-Step Dispatch & DSpark5 Zero-Bubble Continuous Pipelining.

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, resolve_dspark_verify_k};
use super::coordinator::{InFlightMb, InFlightSeq, PpCoordinator};
use super::radix_sync::plan_micro_batches;
use super::wire::{
    PpStepResult, PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
    StageStepReply,
};

impl PpCoordinator {
    /// A prompt must not reuse a verification slot with a live rollback result.
    pub(super) fn prepare_prompt_slots(&mut self, step: &PpStepWire) -> Result<()> {
        if !self.in_flight.is_empty() {
            self.drain_in_flight()?;
        }
        for &slot in &step.input.state_slots {
            if let Some(st) = self.spec_slots.get_mut(slot as usize) {
                anyhow::ensure!(
                    st.prefetched_result.is_none(),
                    "cannot overwrite a live DSpark verification with prefill"
                );
                st.clear();
            }
        }
        Ok(())
    }

    /// Executes one PP step and returns `PpStepResult` (`accepted_per_seq`, optional per-seq
    /// `logprobs`, and the actual per-sequence draft widths).
    /// In DSpark5 mode (`C=1..16`), runs balanced micro-batches (`num_mb = c.min(pp_size.min(4))`)
    /// across all PP stages with zero-bubble continuous cross-round pipelining (`C >= 4`),
    /// `#1690` batch-adaptive verify widths (`spec_dynamic`), and zero-extra-RTT RadixCache sync,
    /// returning all `1..=verify_k` accepted tokens per sequence in strict original sequence order.
    /// Steps with active grammar masks or logprobs requests safely fall back to standard 1-token
    /// decode so bitmask enforcement and per-token logprobs stay exact.
    pub(crate) fn execute_step_multi(
        &mut self,
        step: PpStepWire,
        allow_dspark: bool,
        scheduled: &crate::scheduler::ScheduledStep,
        scheduler: &crate::scheduler::ContinuousScheduler,
    ) -> Result<PpStepResult> {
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
            if in_flight {
                continue;
            }
            let slot = step.input.state_slots[i];
            if slot >= 0 && (slot as usize) < self.spec_slots.len() {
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

        // 3. Synchronized DSpark5 speculative verify path (BOTH greedy AND non-greedy
        //    `temperature > 0` / penalties via GPU sparse Top-K rejection sampling on Stage 3,
        //    `C=1..16`) with zero-bubble continuous PP4 pipelining (`C=4 -> 4x B=1`,
        //    `C=8 -> 4x B=2`, `C=16 -> 4x B=4`) and `#1690` batch-adaptive verify widths.
        // Keep eligible neighbours on DSpark; unrestricted stochastic rows
        // go to the ordinary full-vocabulary sampler, never sparse rejection.
        if use_dspark {
            let active_verify_k = resolve_dspark_verify_k(b, self.spec_dynamic);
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

            // Only a fresh, single-row synchronous dispatch can be timed.
            // K6 eligibility above is unchanged; K5 consumes a prefix of the
            // very same pending drafts, never a re-draft or a slot reset.
            #[cfg(feature = "pp-adaptive-b1")]
            let trial = self.begin_b1_trial(&step, scheduler, &verify_indices);
            #[cfg(feature = "pp-sparse-q")]
            let (trial, mut proposal_q) = {
                let mut trial = trial;
                let q = match &mut trial {
                    Some(t) => t.propose(&mut self.spec_slots, &step, self.vocab_size)?,
                    None => Vec::new(),
                };
                (trial, q)
            };

            // Collect already in-flight micro-batches in exact FIFO reply order.
            struct RunningMb {
                micro_batch_id: u32,
                verify_k: usize,
                seqs: Vec<(usize, i32, i32, i32)>, // (orig_i, slot, pos, tok)
            }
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
                    micro_batch_id: mb.micro_batch_id,
                    verify_k: mb.verify_k,
                    seqs,
                });
            }

            // Launch any remaining `verify_indices` as balanced micro-batches:
            // for `C >= 4 && pp_size > 1`, splits into `C.min(pp_size.min(4))` micro-batches.
            if !verify_indices.is_empty() {
                let base_mb_id = running_mbs
                    .iter()
                    .map(|m| m.micro_batch_id + 1)
                    .max()
                    .unwrap_or(0);
                let planned = plan_micro_batches(&verify_indices, self.pp_size);
                for (mb_idx, mb_slice) in planned.iter().enumerate() {
                    let slice = &mb_slice.seq_indices;
                    let mb_id = base_mb_id + mb_slice.micro_batch_id;
                    let verify_k = active_verify_k;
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
                        proposal_q: std::mem::take(&mut proposal_q),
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
                    self.send_and_run_stage0(frame)?;
                    running_mbs.push(RunningMb {
                        micro_batch_id: mb_id,
                        verify_k,
                        seqs,
                    });
                }
            }

            if !running_mbs.is_empty() {
                // Keep all PP stages continuously saturated when `2..=pp_size` micro-batches are
                // active and no plain subset interrupts the pipeline.
                let prelaunch_limit = if self.pp_size >= 2
                    && (2..=self.pp_size).contains(&running_mbs.len())
                    && plain_indices.is_empty()
                {
                    running_mbs.len()
                } else {
                    0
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
                    if let Some(trial) = &trial {
                        trial.finish(&mut self.spec_slots, _paired, &accepted_tokens)?;
                    }
                    let mut tok_off = 0usize;
                    let mut mb_commit_slots = Vec::with_capacity(vb);
                    let mut mb_commit_accept_idx = Vec::with_capacity(vb);
                    let mut mb_kv_src = Vec::new();
                    let mut mb_kv_dst = Vec::new();
                    let mut next_specs = Vec::with_capacity(vb);
                    let mut next_in_flight_seqs = Vec::with_capacity(vb);
                    let mut can_prelaunch = step.is_pure_greedy() && mb_idx < prelaunch_limit;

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
                                if trial.is_some() && vb == 1 && _paired {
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
                        let next_step = self.build_verify_from_specs(
                            &step,
                            &next_specs,
                            active_verify_k,
                            Vec::new(),
                            step.step_offset.wrapping_add(1),
                        )?;
                        let next_frame = Arc::new(PpWireFrame {
                            proposal_q: Vec::new(),
                            step: next_step,
                            mode: STEP_MODE_VERIFY6_DSPARK,
                            micro_batch_id: mb.micro_batch_id,
                            commit_slots: mb_commit_slots,
                            commit_accept_idx: mb_commit_accept_idx,
                            kv_copy_src: mb_kv_src,
                            kv_copy_dst: mb_kv_dst,
                            prefix_deltas: self.take_prefix_deltas(),
                        });
                        self.send_and_run_stage0(next_frame)?;
                        self.in_flight.push_back(InFlightMb {
                            micro_batch_id: mb.micro_batch_id,
                            verify_k: active_verify_k,
                            seqs: next_in_flight_seqs,
                        });
                    } else {
                        self.pending_commit_slots.extend(mb_commit_slots);
                        self.pending_commit_accept_idx.extend(mb_commit_accept_idx);
                        self.pending_kv_copy_src.extend(mb_kv_src);
                        self.pending_kv_copy_dst.extend(mb_kv_dst);
                    }
                }
            }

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

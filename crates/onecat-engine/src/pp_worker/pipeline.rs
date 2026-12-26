// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Micro-Batch Pipelining, In-Flight State & Verify Frame Builders.

use std::io::Write;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_CONTEXT_WINDOW, DSPARK_VERIFY_K};
use onecat_models::{StepInput, VisionStepInput};

use super::adaptive_verify::{DSPARK_MAX_CONCURRENCY, PrefetchedVerifyResult};
use super::coordinator::PpCoordinator;
use super::radix_sync::{
    StandardReassembled, plan_micro_batches, reassemble_standard_with_logprobs,
};
use super::wire::{
    PpStepWire, PpWireFrame, STEP_MODE_PREFILL_DSPARK, STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    STEP_MODE_STANDARD, StageStepReply, TAG_STEP, TAG_TOKENS, read_frame, write_frame,
};
use super::wire_codec::VerifySend;

pub(super) type VerifyReplyTuple = (u32, Vec<i32>, Vec<i32>, Vec<i32>, bool, Vec<u32>);

impl PpCoordinator {
    pub(super) fn build_decode_subset_step(
        &self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> PpStepWire {
        let n = indices.len();
        let src_stride = base.input.max_blocks_per_seq as usize;
        let mut token_ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut block_table = Vec::with_capacity(n * src_stride);
        let mut seq_lens = Vec::with_capacity(n);
        let mut query_start_loc = Vec::with_capacity(n + 1);
        let mut state_slots = Vec::with_capacity(n);
        let mut logit_token_indices = Vec::with_capacity(n);
        let has_rope_deltas = !base.input.rope_pos_deltas.is_empty();
        let mut rope_pos_deltas = if has_rope_deltas {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let has_masks = base.has_token_masks();
        let has_lp = base.requests_logprobs();
        let mut logit_bias = Vec::new();
        let mut token_mask_bitmasks = Vec::new();
        let mut want_logprobs = Vec::new();
        let mut top_logprobs = Vec::new();
        let pure_greedy = base.is_pure_greedy();
        let mut max_kv_len = 0i32;

        for (k, &orig) in indices.iter().enumerate() {
            token_ids.push(base.input.token_ids[orig]);
            positions.push(base.input.positions[orig]);
            let sl = base.input.seq_lens[orig];
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push(k as i32);
            logit_token_indices.push(k as i32);
            state_slots.push(base.input.state_slots[orig]);
            if has_rope_deltas {
                rope_pos_deltas.push(base.input.rope_pos_deltas.get(orig).copied().unwrap_or(0));
            }
            block_table.extend_from_slice(
                &base.input.block_table[orig * src_stride..(orig + 1) * src_stride],
            );
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig).copied().unwrap_or(0.0));
                repetition_penalties
                    .push(base.repetition_penalties.get(orig).copied().unwrap_or(1.0));
                presence_penalties.push(base.presence_penalties.get(orig).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig).cloned().unwrap_or_default());
            }
            if has_masks {
                token_mask_bitmasks.push(base.token_mask_bitmasks.get(orig).cloned().flatten());
            }
            if has_lp {
                want_logprobs.push(base.want_logprobs.get(orig).copied().unwrap_or(false));
                top_logprobs.push(base.top_logprobs.get(orig).copied().unwrap_or(0));
            }
        }
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        if !token_mask_bitmasks.iter().any(Option::is_some) {
            token_mask_bitmasks.clear();
        }
        if !want_logprobs.iter().any(|&w| w) && !top_logprobs.iter().any(|&k| k > 0) {
            want_logprobs.clear();
            top_logprobs.clear();
        }
        query_start_loc.push(n as i32);
        let graph_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_buckets.iter().copied().find(|&cap| cap >= n)
        } else {
            None
        };
        let sub_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };
        PpStepWire {
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: base.input.max_blocks_per_seq,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: if include_resets {
                    base.input.reset_state_slots.clone()
                } else {
                    Vec::new()
                },
                logit_token_indices,
                num_seqs: n as i32,
                num_tokens: n as i32,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas,
            },
            graph_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            penalty_csr: base.penalty_subset(indices.iter().copied()),
            logit_bias,
            token_mask_bitmasks,
            want_logprobs,
            top_logprobs,
            all_greedy: sub_all_greedy,
            seeds: indices.iter().map(|&i| base.seeds[i]).collect(),
            step_offset: base.step_offset,
        }
    }

    /// Runs concurrent decode requests (`C >= 4`, `pp_size > 1`) as
    /// `num_mb = C.min(pp_size.min(4))` balanced pipelined micro-batches across all PP
    /// stages simultaneously, reassembling sampled tokens in strict original sequence order.
    pub(super) fn run_pipelined_standard_decode(
        &mut self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> Result<StandardReassembled> {
        let local_indices: Vec<usize> = (0..indices.len()).collect();
        let slices = plan_micro_batches(&local_indices, self.pp_size);
        let actual_mbs = slices.len();

        // Pipeline: launch micro-batch m+1 on Stage 0 right after sending micro-batch m to Stage 1.
        for slice in &slices {
            let mb_idx = slice.micro_batch_id as usize;
            let orig_subset: Vec<usize> = slice
                .seq_indices
                .iter()
                .map(|&local_i| indices[local_i])
                .collect();
            let sub =
                self.build_decode_subset_step(base, &orig_subset, include_resets && mb_idx == 0);
            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = if mb_idx == 0 {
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
                proposal_q: Vec::new(),
                step: sub,
                mode: STEP_MODE_STANDARD,
                micro_batch_id: slice.micro_batch_id,
                commit_slots,
                commit_accept_idx,
                kv_copy_src,
                kv_copy_dst,
                prefix_deltas,
            });
            let payload = frame.encode();
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined micro-batch {mb_idx}/{actual_mbs} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        // Collect tagged replies from final PP stage and reassemble in strict original seq order.
        let mut replies = Vec::with_capacity(actual_mbs);
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        for mb_idx in 0..actual_mbs {
            let (tag, reply) = read_frame(last_sock).with_context(|| {
                format!("failed reading pipelined TAG_TOKENS for micro-batch {mb_idx}")
            })?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let (reply_mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
            match decoded {
                StageStepReply::Standard { tokens, logprobs } => {
                    replies.push((reply_mb_id, tokens, logprobs));
                }
                other => bail!("unexpected reply variant {other:?} in pipelined standard decode"),
            }
        }
        reassemble_standard_with_logprobs(indices.len(), &slices, &replies)
    }

    /// Split a single scheduler prefill into (tokens still to come, causal substep).
    /// A checkpoint belongs to the scheduler boundary, not each PP micro-batch.
    pub(super) fn prefill_chunks(
        step: &PpStepWire,
        pp_size: usize,
        pair_aligned: bool,
    ) -> impl ExactSizeIterator<Item = (usize, PpStepWire)> + '_ {
        fn copy_if<T: Clone>(take: bool, values: &[T]) -> Vec<T> {
            if take { values.to_vec() } else { Vec::new() }
        }
        let total = step.input.num_tokens as usize;
        let num_chunks = pp_size.min(total / 1024).max(2);
        let chunk = total.div_ceil(num_chunks).max(1);
        let chunk = if pair_aligned {
            chunk.next_multiple_of(2)
        } else {
            chunk
        };
        (0..total).step_by(chunk).map(move |start| {
            let range = start..(start + chunk).min(total);
            let first = start == 0;
            let last = range.end == total;
            let len = range.end - range.start;
            let last_pos = step.input.positions[range.end - 1];
            let chunk_mrope = step
                .input
                .mrope_positions
                .as_ref()
                .and_then(|mp| mp.get(range.clone()).map(<[[i32; 3]]>::to_vec));
            let mut chunk_vision_inputs = Vec::new();
            for vi in &step.input.vision_inputs {
                let mut any_in_chunk = false;
                let mut rebased = Vec::with_capacity(vi.step_token_positions.len());
                for &pos in &vi.step_token_positions {
                    if pos >= range.start as i32 && pos < range.end as i32 {
                        rebased.push(pos - range.start as i32);
                        any_in_chunk = true;
                    } else {
                        rebased.push(-1);
                    }
                }
                if any_in_chunk {
                    chunk_vision_inputs.push(VisionStepInput {
                        image: Arc::clone(&vi.image),
                        video_frames: vi.video_frames.clone(),
                        content_hash: vi.content_hash,
                        grid_thw: vi.grid_thw,
                        step_token_positions: rebased,
                    });
                }
            }
            // Empty logit indices mean prompt-only, including when the scheduler itself
            // split the prompt and this entire step has no output yet.
            let produces_output = last && !step.input.logit_token_indices.is_empty();
            let sub = PpStepWire {
                restore_gdn_copies: copy_if(first, &step.restore_gdn_copies),
                save_gdn_copies: copy_if(last, &step.save_gdn_copies),
                input: StepInput {
                    lora_adapter_ids: Vec::new(),
                    token_ids: step.input.token_ids[range.clone()].to_vec(),
                    positions: step.input.positions[range.clone()].to_vec(),
                    slot_mapping: Vec::new(),
                    block_table: step.input.block_table.clone(),
                    max_blocks_per_seq: step.input.max_blocks_per_seq,
                    seq_lens: vec![last_pos + 1],
                    query_start_loc: vec![0, len as i32],
                    state_slots: step.input.state_slots.clone(),
                    reset_state_slots: copy_if(first, &step.input.reset_state_slots),
                    logit_token_indices: if produces_output {
                        vec![(len - 1) as i32]
                    } else {
                        Vec::new()
                    },
                    num_seqs: 1,
                    num_tokens: len as i32,
                    max_q_len: len as i32,
                    max_kv_len: last_pos + 1,
                    is_pure_decode: false,
                    mtp_shifted_tokens: Vec::new(),
                    mtp_seq_slots: Vec::new(),
                    mtp_produces_output: Vec::new(),
                    engram_prefix_seeds: copy_if(first, &step.input.engram_prefix_seeds),
                    vision_inputs: chunk_vision_inputs,
                    mrope_positions: chunk_mrope,
                    rope_pos_deltas: step.input.rope_pos_deltas.clone(),
                },
                graph_bucket: None,
                temperatures: step.temperatures.clone(),
                top_ps: step.top_ps.clone(),
                top_ks: step.top_ks.clone(),
                min_ps: step.min_ps.clone(),
                repetition_penalties: step.repetition_penalties.clone(),
                presence_penalties: step.presence_penalties.clone(),
                frequency_penalties: step.frequency_penalties.clone(),
                penalty_csr: step.penalty_csr.clone(),
                logit_bias: copy_if(produces_output, &step.logit_bias),
                token_mask_bitmasks: copy_if(produces_output, &step.token_mask_bitmasks),
                want_logprobs: copy_if(produces_output, &step.want_logprobs),
                top_logprobs: copy_if(produces_output, &step.top_logprobs),
                all_greedy: step.all_greedy,
                seeds: step.seeds.clone(),
                step_offset: step.step_offset,
            }
            .for_output_rows([produces_output]);
            (total - range.end, sub)
        })
    }

    /// Pipeline a single long prefill: stage 0 executes chunk c+1 while peers process c.
    pub(super) fn run_pipelined_prefill(
        &mut self,
        step: &PpStepWire,
        use_dspark: bool,
        pair_aligned: bool,
    ) -> Result<StageStepReply> {
        let chunks = Self::prefill_chunks(step, self.pp_size, pair_aligned);
        let actual_chunks = chunks.len();
        for (c_idx, (remaining, sub)) in chunks.enumerate() {
            let produces_output = !sub.input.logit_token_indices.is_empty();
            let (commit_slots, commit_accept_idx, kv_copy_src, kv_copy_dst) = if c_idx == 0 {
                self.take_maintenance()
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            // Only the trailing prompt window can be read by the first draft.
            let capture = use_dspark && remaining < DSPARK_CONTEXT_WINDOW;
            let mode = match (capture, produces_output) {
                (false, _) => STEP_MODE_STANDARD,
                (true, false) => STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
                (true, true) => STEP_MODE_PREFILL_DSPARK,
            };
            let prefix_deltas = if c_idx == 0 {
                self.take_prefix_deltas()
            } else {
                Vec::new()
            };
            let frame = Arc::new(PpWireFrame {
                proposal_q: Vec::new(),
                step: sub,
                mode,
                micro_batch_id: c_idx as u32,
                commit_slots,
                commit_accept_idx,
                kv_copy_src,
                kv_copy_dst,
                prefix_deltas,
            });
            let payload = frame.encode();
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined prefill chunk {c_idx}/{actual_chunks} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        for c_idx in 0..actual_chunks {
            let (tag, reply) = read_frame(last_sock).with_context(|| {
                format!("failed reading pipelined prefill reply {c_idx}/{actual_chunks}")
            })?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            let (mb_id, decoded) = StageStepReply::decode_tagged(&reply)?;
            if mb_id != c_idx as u32 {
                bail!("expected prefill chunk {c_idx}, got {mb_id}");
            }
            if c_idx + 1 == actual_chunks {
                return Ok(decoded);
            }
            if !matches!(
                decoded,
                StageStepReply::Standard { tokens, logprobs }
                    if tokens.is_empty() && logprobs.is_empty()
            ) {
                bail!("unexpected output from prompt-only prefill chunk {c_idx}");
            }
        }
        bail!("pipelined prefill returned no final reply")
    }

    pub(super) fn send_and_run_stage0(&mut self, frame: Arc<PpWireFrame>) -> Result<()> {
        #[cfg(feature = "pp-c1-timing")]
        let launch = self.c1.launch(&frame, self.stage0_pool.next_step_seq());
        let send = frame.encode_verify_send()?;
        #[cfg(feature = "engram-early-anchor")]
        let (tag, send) = self.early.mark(&frame, send);
        #[cfg(not(feature = "engram-early-anchor"))]
        let tag = TAG_STEP;
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            match &send {
                VerifySend::B1Frame(bytes) => sock.write_all(bytes).map_err(anyhow::Error::from),
                VerifySend::Payload(payload) => write_frame(sock, tag, payload),
            }
            .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1))?;
        }
        #[cfg(feature = "pp-c1-timing")]
        let sent = std::time::Instant::now();
        let _ = self.stage0_pool.execute_local_step(frame)?;
        #[cfg(feature = "pp-c1-timing")]
        self.c1.submitted(launch, sent);
        Ok(())
    }

    pub(super) fn read_verify_reply(
        &mut self,
        #[cfg(feature = "engram-early-anchor")] live: Option<(
            &crate::scheduler::ScheduledStep,
            &crate::scheduler::ContinuousScheduler,
        )>,
    ) -> Result<VerifyReplyTuple> {
        let last_sock = self
            .peer_streams
            .last_mut()
            .ok_or_else(|| anyhow::anyhow!("PP coordinator has no downstream stage"))?;
        #[cfg(feature = "engram-early-anchor")]
        let (mb_id, decoded) = self.early.receive(last_sock, live)?;
        #[cfg(not(feature = "engram-early-anchor"))]
        let (mb_id, decoded) = {
            let (tag, reply) = read_frame(last_sock)
                .context("failed reading DSpark5 verify reply from final stage")?;
            if tag != TAG_TOKENS {
                bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
            }
            StageStepReply::decode_tagged(&reply)?
        };
        match decoded {
            StageStepReply::Verify6Dspark {
                accepted_counts,
                accepted_tokens,
                new_drafts,
                paired_horizon,
                groups,
                ..
            } => Ok((
                mb_id,
                accepted_counts,
                accepted_tokens,
                new_drafts,
                paired_horizon,
                groups,
            )),
            other => bail!("unexpected reply {other:?} for DSpark5 verify step"),
        }
    }

    pub(super) fn drain_in_flight(&mut self) -> Result<()> {
        while let Some(mb) = self.in_flight.pop_front() {
            let (reply_mb_id, accepted_counts, accepted_tokens, new_drafts, _paired, _groups) =
                self.read_verify_reply(
                    #[cfg(feature = "engram-early-anchor")]
                    None,
                )?;
            if reply_mb_id != mb.micro_batch_id {
                bail!(
                    "in-flight verify micro_batch_id mismatch: expected {}, got {reply_mb_id}",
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
                    "invalid queued B1 trial"
                );
                #[cfg(feature = "pp-wide-q")]
                trial.check_offer(_paired, &_groups, &accepted_tokens, &new_drafts)?;
                if !mb.seqs[0].retired {
                    trial.finish(&mut self.spec_slots, _paired, &accepted_tokens)?;
                }
            }
            let mut tok_off = 0usize;
            for (s_idx, seq) in mb.seqs.iter().enumerate() {
                let acc_cnt = accepted_counts[s_idx] as usize;
                let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                tok_off += acc_cnt;
                if seq.retired {
                    continue;
                }
                let mut d = [0i32; DSPARK_BLOCK_SIZE];
                d.copy_from_slice(
                    &new_drafts[s_idx * DSPARK_BLOCK_SIZE..(s_idx + 1) * DSPARK_BLOCK_SIZE],
                );

                if seq.slot >= 0 && (seq.slot as usize) < self.spec_slots.len() {
                    let st = &mut self.spec_slots[seq.slot as usize];
                    st.prune_unreached((seq.pos as usize) + acc_cnt - 1, self.block_size);
                    st.pending_drafts = None;
                    #[cfg(feature = "pp-sparse-q")]
                    if mb.trial.is_some() && _paired {
                        st.save_groups_at(
                            Some((seq.pos + acc_cnt as i32, acc_slice[acc_cnt - 1], d)),
                            _groups.clone(),
                        );
                    }
                    st.prefetched_result = Some(PrefetchedVerifyResult {
                        verify_k: mb.verify_k,
                        expected_pos: seq.pos,
                        expected_tok: seq.tok,
                        accepted_tokens: acc_slice.to_vec(),
                        new_drafts: Some(d),
                    });
                }
                // Wait for the scheduler's matching anchor before committing.
            }
        }
        Ok(())
    }

    pub(super) fn in_flight_matches_step(&self, step: &PpStepWire) -> bool {
        let b = step.input.num_seqs as usize;
        if !self.dspark_enabled
            || !step.input.is_pure_decode
            || step.has_token_masks()
            || step.requests_logprobs()
            || b > DSPARK_MAX_CONCURRENCY
            || !step.input.reset_state_slots.is_empty()
        {
            return false;
        }
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                if seq.retired {
                    return false;
                }
                let matched = (0..b).any(|i| {
                    step.input.state_slots[i] == seq.slot
                        && step.sparse_row(i)
                        && step.input.positions[i] == seq.pos
                        && step.input.token_ids[i] == seq.tok
                });
                if !matched {
                    return false;
                }
            }
        }
        true
    }

    // Borrow the immutable scheduler row through eligibility, verify assembly
    // and prelaunch. Only the outgoing frame needs an owned block table.
    pub(super) fn known_blocks_for_seq<'a>(
        &self,
        step: &'a PpStepWire,
        orig_i: usize,
    ) -> &'a [i32] {
        let src_stride = step.input.max_blocks_per_seq as usize;
        let alloc_blks = (step.input.seq_lens[orig_i].max(0) as usize).div_ceil(self.block_size);
        let valid_blks = alloc_blks.min(src_stride);
        &step.input.block_table[orig_i * src_stride..orig_i * src_stride + valid_blks]
    }

    pub(super) fn build_verify_from_specs(
        &mut self,
        base: &PpStepWire,
        specs: &[(usize, i32, i32, i32, &[i32])],
        verify_k: usize,
        reset_state_slots: Vec<i32>,
        step_offset: u64,
    ) -> Result<PpStepWire> {
        let vb = specs.len();
        let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
        let draft_k = vk - 1;
        let total_toks = vb * vk;
        let pure_greedy = base.is_pure_greedy();
        let mut verify_stride = 1usize;
        for (_, _, pos, _, known_blocks) in specs {
            let end_lblk = ((*pos as usize) + draft_k) / self.block_size;
            verify_stride = verify_stride.max(known_blocks.len()).max(end_lblk + 1);
        }

        let mut token_ids = Vec::with_capacity(total_toks);
        let mut positions = Vec::with_capacity(total_toks);
        let mut block_table = vec![-1i32; vb * verify_stride];
        let mut seq_lens = Vec::with_capacity(vb);
        let mut query_start_loc = Vec::with_capacity(vb + 1);
        let mut state_slots = Vec::with_capacity(vb);
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let mut logit_bias = Vec::new();
        let mut max_kv_len = 0i32;

        for (s_idx, (orig_i, slot, pos, tok, known_blocks)) in specs.iter().enumerate() {
            let orig_i = *orig_i;
            let slot = *slot;
            let pos = *pos;
            let tok = *tok;
            let sl = self.spec_slots[slot as usize]
                .append_verify_row(pos, tok, vk, &mut token_ids, &mut positions)
                .with_context(|| format!("PP verify slot {slot}"))?;
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push((s_idx * vk) as i32);
            state_slots.push(slot);
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig_i).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig_i).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig_i).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig_i).copied().unwrap_or(0.0));
                repetition_penalties.push(
                    base.repetition_penalties
                        .get(orig_i)
                        .copied()
                        .unwrap_or(1.0),
                );
                presence_penalties
                    .push(base.presence_penalties.get(orig_i).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig_i).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig_i).cloned().unwrap_or_default());
            }

            let dst_row = &mut block_table[s_idx * verify_stride..(s_idx + 1) * verify_stride];
            dst_row[..known_blocks.len()].copy_from_slice(known_blocks);

            // Map every logical block touched by `[pos .. pos + draft_k]` to its real block,
            // an already-live staging block, or a freshly allocated staging block from the ring.
            let start_lblk = (pos as usize) / self.block_size;
            let end_lblk = ((pos as usize) + draft_k) / self.block_size;
            for lblk in start_lblk..=end_lblk {
                let st = &mut self.spec_slots[slot as usize];
                if let Some(sblk) = st.staged_block_for(lblk) {
                    dst_row[lblk] = sblk;
                    continue;
                }
                if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                    dst_row[lblk] = known_blocks[lblk];
                } else {
                    let sblk = st
                        .allocate_staging_block(
                            self.staging_base,
                            slot,
                            self.staging_per_slot,
                            lblk,
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "exhausted {} staging blocks for PP verify slot {slot} at lblk {lblk}",
                                self.staging_per_slot
                            )
                        })?;
                    dst_row[lblk] = sblk;
                }
            }
        }
        query_start_loc.push(total_toks as i32);

        let verify_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_verify_shapes
                .iter()
                .filter(|&&(_, cap_vk)| cap_vk == vk)
                .map(|&(cap_vb, _)| cap_vb)
                .filter(|&cap_vb| cap_vb >= vb)
                .min()
        } else {
            None
        };
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        let verify_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };

        Ok(PpStepWire {
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: verify_stride as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices: Vec::new(),
                num_seqs: vb as i32,
                num_tokens: total_toks as i32,
                max_q_len: vk as i32,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: verify_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            penalty_csr: base.penalty_subset(specs.iter().map(|s| s.0)),
            logit_bias,
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            all_greedy: verify_all_greedy,
            seeds: specs.iter().map(|s| base.seeds[s.0]).collect(),
            step_offset,
        })
    }
}

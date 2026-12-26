// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 DSpark5 speculative drafter: aux capture, ctx KV commit, & 5-token draft.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatRmsNormDesc, OnecatSpecDraftAttnDesc, OnecatSpecDraftPrepDesc, OnecatSpecMarkovDesc,
    OnecatStream, P2pLlHandle, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_META_OFF_ANCHORS,
    DSPARK_META_OFF_MARKOV_PREV, DSPARK_META_OFF_POSITIONS, DSPARK_META_OFF_SLOTS,
    DSPARK_META_OFF_TOKENS, DSPARK_NOISE_TOKEN_ID, DSPARK_NUM_EXPERTS, DSPARK_RING_LEN,
    DSPARK_TOP_K, DSV41_RMS_EPS, DSV41_SLIDING_WINDOW, linear_forward_fast,
};

#[cfg(feature = "dspark-ctx3")]
#[path = "dspark_ctx3.rs"]
mod ctx3;

impl DeepseekV41Rank {
    /// Configures target aux feature capture for an eager prefill chunk (last <=128 tokens/seq).
    /// Returns `(ctx_slots, ctx_positions)` to pass to `dspark_commit_context_kv` right after forward.
    pub fn dspark_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let Some(dspark) = &mut self.dspark else {
            return Ok((Vec::new(), Vec::new()));
        };
        let mut src_indices = Vec::new();
        let mut ctx_slots = Vec::new();
        let mut ctx_positions = Vec::new();
        let per_seq_cap = DSV41_SLIDING_WINDOW as usize;
        let capacity = dspark.h_ctx_slots.len();
        for s in 0..(input.num_seqs as usize) {
            let first = input.query_start_loc[s] as usize;
            let end = input.query_start_loc[s + 1] as usize;
            if end <= first {
                continue;
            }
            let slot = input
                .state_slots
                .get(s)
                .copied()
                .unwrap_or(self.dummy_state_slot);
            let keep_start = end.saturating_sub(per_seq_cap).max(first);
            for (tok, &pos) in input
                .positions
                .iter()
                .enumerate()
                .take(end)
                .skip(keep_start)
            {
                if src_indices.len() >= capacity {
                    bail!("DSpark prefill exceeds {capacity} aux rows");
                }
                src_indices.push(tok as i32);
                ctx_slots.push(slot);
                ctx_positions.push(pos);
            }
        }
        let count = src_indices.len();
        // Small prompts and chunk tails use the input rows in order. As on
        // verify, pass a null index pointer rather than uploading the identity.
        let direct = count > 0 && count == input.num_tokens as usize;
        if count > 0 && !direct {
            dspark
                .d_aux_src_idx
                .copy_from_host_slice(&src_indices, stream)?;
        }
        dspark.aux_capture_count = count as i32;
        dspark.aux_capture_direct = direct;
        Ok((ctx_slots, ctx_positions))
    }

    /// Disables target aux capture for standard non-speculative steps.
    pub fn dspark_clear_aux_capture(&mut self) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Enables direct aux capture of `[0..num_tokens]` for eager verify steps on Stage 3.
    pub fn dspark_set_direct_aux_capture(&mut self, num_tokens: i32) {
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = num_tokens.min(dspark.h_ctx_slots.len() as i32);
            dspark.aux_capture_direct = num_tokens > 0;
        }
    }

    pub(super) fn run_dspark_ctx_commit_raw(
        &self,
        sess: &Session,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        linear_forward_fast(
            &dspark.main_proj,
            sess,
            DevicePtr::from_buf(&dspark.d_aux_cat),
            DeviceMutPtr::from_buf(&self.d_block_in),
            count,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        self.finish_ctx_projection(sess, count, stream)
    }

    pub(super) fn normalize_ctx(
        &self,
        weight: DevicePtr,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_block_in.as_ptr(),
                weight: weight.as_ptr(),
                output: self.d_block_in.as_mut_ptr(),
                num_tokens: count,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )
    }

    /// Both the replicated projection and the reordered TP4 result are [M, H].
    pub(super) fn finish_ctx_projection(
        &self,
        sess: &Session,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let dspark = self.dspark_ref()?;
        #[cfg(feature = "dspark-ctx3")]
        if let Some(plan) = self.dspark_ctx3(dspark, count) {
            return plan.commit(self, dspark, sess, stream);
        }
        self.normalize_ctx(dspark.main_norm, count, stream)?;
        let rope_ptr = DevicePtr::from_buf(&self.window_rope_cache);
        for (li, layer) in dspark.layers.iter().enumerate() {
            linear_forward_fast(
                &layer.wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                count,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                stream,
            )?;
            ops_spec::spec_ctx_prep_ring_fp16(
                &OnecatSpecDraftPrepDesc {
                    kv_raw_fp16: self.d_kv_latent.as_ptr(),
                    kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                    out_kv_fp16: dspark.ctx_rings[li].as_mut_ptr(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    state_slots: DevicePtr::from_buf(&dspark.d_ctx_slots).as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&dspark.d_ctx_positions).as_typed_ptr::<i32>(),
                    count,
                    head_dim: self.head_dim,
                    ring_len: DSPARK_RING_LEN,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// After the first B1 context graph has consumed its rows, advance to
    /// the second K rows of a physical 2K target. Never change slot indices.
    #[cfg(feature = "pp-c4-target")]
    pub fn dspark_advance_verify_pair(&self, k: usize, stream: OnecatStream) -> Result<()> {
        let buf = &self.dspark_ref()?.d_aux_cat;
        anyhow::ensure!(
            matches!(k, 5 | 6) && self.hidden_size == 5120,
            "unsupported C4 aux shape"
        );
        let bytes = k * 3 * self.hidden_size as usize * 2;
        anyhow::ensure!(buf.len() >= 2 * bytes, "short C4 aux capture");
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(buf),
            DevicePtr::from_buf_offset(buf, bytes),
            bytes,
            stream,
        )
    }

    /// Pre-stages verify context KV metadata (`d_ctx_slots`, `d_ctx_positions`) BEFORE the
    /// Stage-3 verify forward graph runs (zero extra sync; overlapped with Stage 2).
    /// Writing all `verify_k <= 6` positions into the 256-entry ring is 100% bit-exact because
    /// draft attention only reads `[anchor_pos - 128 .. anchor_pos - 1]` and `128 + 5 < 256`.
    pub fn dspark_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let b = input.num_seqs.max(0) as usize;
        let count = b.saturating_mul(verify_k);
        if count > DSPARK_MAX_DRAFT_BATCH * super::types::DSPARK_VERIFY_K
            || count > self.step_io.max_step_tokens
            || count != input.num_tokens as usize
        {
            bail!("invalid DSpark verify extent {b} x {verify_k}");
        }
        if count == 0 || self.dspark.is_none() {
            return Ok(0);
        }
        let run_count = self
            .dspark_ref()?
            .ctx_runner
            .select_bucket(count)
            .unwrap_or(count);
        {
            let max_slot = self.dummy_state_slot;
            let dspark = self.dspark_mut()?;
            for s in 0..b {
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                if slot > max_slot {
                    bail!("invalid DSpark verify slot {slot}");
                }
                for i in s * verify_k..(s + 1) * verify_k {
                    dspark.h_ctx_slots[i] = slot;
                    dspark.h_ctx_positions[i] = input.positions.get(i).copied().unwrap_or(0);
                }
            }
            for i in count..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        Ok(count)
    }

    /// Only the staged B1 sampler supplies an admission fence for the extra collective.
    pub fn dspark_launch_sampled_ctx(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
        _admit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        #[cfg(feature = "dspark-main-tp4")]
        if let Some(main) = self.dspark.as_ref().and_then(|ds| ds.staged_main.as_ref())
            && main.has_exact(count)
        {
            _admit()?;
            return main.launch(count, stream);
        }
        self.dspark_launch_staged_ctx_commit(sess, count, stream)
    }

    /// Launches the pre-staged `ctx_commit` CUDA Graph immediately after the verify forward graph
    /// on `stream` with ZERO host sync, overlapping GPU context KV commit with `copy_stream`
    /// verify-token D2H + CPU greedy accept + draft metadata packing!
    pub fn dspark_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        let ds = self.dspark_ref()?;
        if count > ds.h_ctx_slots.len() || count > self.step_io.max_step_tokens {
            bail!("invalid staged DSpark commit size {count}");
        }
        if let Some(bucket) = ds.ctx_runner.select_bucket(count) {
            ds.ctx_runner.launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, count as i32, stream)?;
        }
        Ok(())
    }

    /// Projects captured `[count, 3 * 5120]` target aux features through `main_proj` -> `main_norm`
    /// -> 3x `(wkv -> kv_norm -> window_rope -> FP8 QDQ -> ctx_ring[slot, pos % 256])`.
    /// Entries with `state_slots[i] < 0` are cleanly skipped on GPU!
    pub fn dspark_commit_context_kv(
        &mut self,
        sess: &Session,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let count = state_slots.len();
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        if count != positions.len()
            || count > self.dspark_ref()?.h_ctx_slots.len()
            || count > self.step_io.max_step_tokens
            || state_slots.iter().any(|&s| s > self.dummy_state_slot)
        {
            bail!("invalid DSpark commit size {count}");
        }
        let use_bucket = self.dspark_ref()?.ctx_runner.select_bucket(count);
        let run_count = use_bucket.unwrap_or(count);
        {
            let dspark = self.dspark_mut()?;
            dspark.h_ctx_slots[..count].copy_from_slice(&state_slots[..count]);
            dspark.h_ctx_positions[..count].copy_from_slice(&positions[..count]);
            for i in count..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        if let Some(bucket) = use_bucket {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, count as i32, stream)?;
        }
        Ok(())
    }

    pub(super) fn run_dspark_draft_forward_raw(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        batch_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let dspark = self
            .dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))?;
        let b = batch_size as i32;
        let t = (batch_size * DSPARK_BLOCK_SIZE) as i32;
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let hidden_elems = (t as usize) * (self.hidden_size as usize);
        let softmax_scale = (self.head_dim as f32).sqrt().recip();
        let rope_ptr = DevicePtr::from_buf(&self.window_rope_cache);

        ops_tensor::embedding_lookup_fp16(
            dspark.draft_tokens_ptr(),
            dspark.embed_tokens,
            DeviceMutPtr::from_buf(&self.d_block_in),
            t,
            self.hidden_size,
            self.vocab_size,
            stream,
        )?;
        ops_mhc::hc_init_fp32(
            DevicePtr::from_buf(&self.d_block_in),
            DeviceMutPtr::from_buf(&self.d_hidden_fp32),
            DeviceMutPtr::from_buf(&self.d_pre_a),
            t,
            self.hidden_size,
            stream,
        )?;

        let mut attn_mhc_precomputed = false;
        for (li, layer) in dspark.layers.iter().enumerate() {
            if !attn_mhc_precomputed {
                self.run_mhc_mixes(
                    &layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    t,
                    stream,
                )?;
                ops_mhc::hc_collapse_norm_fp16(
                    &OnecatHcCollapseExpandDesc {
                        hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                        pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.attn_norm.as_ptr(),
                        out_fp16: self.d_block_in.as_mut_ptr(),
                        num_tokens: t,
                        hidden_size: self.hidden_size,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
            }

            self.run_mla_qkv_proj(
                sess,
                &layer.wq_a,
                layer.q_norm,
                &layer.wq_b,
                &layer.wkv,
                t,
                stream,
            )?;
            ops_spec::spec_draft_prep_fp16(
                &OnecatSpecDraftPrepDesc {
                    q_inout: self.d_q_full.as_mut_ptr(),
                    kv_raw_fp16: self.d_kv_latent.as_ptr(),
                    kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                    out_kv_fp16: dspark.d_draft_query_kv.as_mut_ptr(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    positions: dspark.draft_positions_ptr().as_typed_ptr::<i32>(),
                    count: t,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
            // Native H16/D512 selects split heads at B*5 <= 10. Its output is
            // still [2, B*5, 8, 512] for grouped wo_a, including graph padding.
            ops_spec::spec_draft_attn_invrope_fp16(
                sess,
                &OnecatSpecDraftAttnDesc {
                    q_fp16: self.d_q_full.as_ptr(),
                    ring_fp16: dspark.ctx_rings[li].as_ptr(),
                    query_kv_fp16: dspark.d_draft_query_kv.as_ptr(),
                    state_slots: dspark.draft_slots_ptr().as_typed_ptr::<i32>(),
                    anchor_positions: dspark.draft_anchors_ptr().as_typed_ptr::<i32>(),
                    attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    out_fp16: self.d_attn_out.as_mut_ptr(),
                    num_seqs: b,
                    block_size: DSPARK_BLOCK_SIZE as i32,
                    ring_len: DSPARK_RING_LEN,
                    num_q_heads: self.local_q_heads,
                    head_dim: self.head_dim,
                    max_position: self.max_rope_pos,
                    softmax_scale,
                },
                stream,
            )?;

            self.run_grouped_wo_a(sess, &layer.wo_a, t, stream)?;
            linear_forward_fast(
                &layer.wo_b,
                sess,
                DevicePtr::from_buf(&self.d_o_mid),
                DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                t,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            if self.tp_size > 1 {
                ops_comm::all_reduce(
                    require_comm(tp_comm, "DSpark5 attn all_reduce")?,
                    DevicePtr::from_buf(&self.d_block_out_fp16),
                    DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                    hidden_elems,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }

            self.run_mhc_transition(
                DevicePtr::from_buf(&self.d_block_out_fp16),
                DevicePtr::from_buf(&self.d_pre_b),
                layer.ffn_norm,
                &layer.hc_ffn,
                DeviceMutPtr::from_buf(&self.d_pre_a),
                t,
                false,
                stream,
            )?;

            // P0-2: Async-overlapped FP8 shared expert on `shared_stream` + QPN MXFP4 MoE!
            self.run_moe_block(
                sess,
                tp_comm,
                &layer.moe,
                DSPARK_NUM_EXPERTS,
                DSPARK_TOP_K,
                t,
                hidden_elems,
                stream,
                None,
            )?;

            if li + 1 < dspark.layers.len() {
                let next_layer = &dspark.layers[li + 1];
                self.run_mhc_transition(
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    next_layer.attn_norm,
                    &next_layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    t,
                    true,
                    stream,
                )?;
                attn_mhc_precomputed = true;
            } else {
                ops_mhc::hc_expand_fp32(
                    &OnecatHcCollapseExpandDesc {
                        block_out: self.d_block_out_fp32.as_ptr(),
                        hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                        comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                        num_tokens: t,
                        hidden_size: self.hidden_size,
                        block_out_fp32: true,
                        ..Default::default()
                    },
                    stream,
                )?;
                attn_mhc_precomputed = false;
            }
        }

        // Final collapse + reuse Stage 3's vocab-sharded lm_head -> [B*5, vocab_local] FP16
        // (P0-3: uses SM70 HMMA884 for 1 <= t <= 32, covering B=1..6!).
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: dspark.final_norm.as_ptr(),
                out_fp16: self.d_block_out_fp16.as_mut_ptr(),
                num_tokens: t,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        self.lm_head.project_logits_only(
            sess,
            DevicePtr::from_buf(&self.d_block_out_fp16),
            t,
            ws_ptr,
            ws_bytes,
            32,
            4096,
            stream,
        )?;

        // Five sequential Markov rank-256 transitions. The native proposal
        // build selects persistent or stream-ordered scans; both exchange
        // winners on the same TP4 LL handle, without per-step host reads.
        let p2p_ll = self.lm_head.p2p_ll_handle();
        if self.tp_size == 1 || p2p_ll.is_some() {
            let p2p_raw = if self.tp_size > 1 {
                p2p_ll.map_or(ptr::null_mut(), P2pLlHandle::raw)
            } else {
                ptr::null_mut()
            };
            ops_spec::spec_markov_multi_step_bf16(
                &OnecatSpecMarkovDesc {
                    base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                    markov_embed_fp16: dspark.markov_embed.as_ptr(),
                    markov_head_bf16: dspark.markov_head_bf16.as_ptr(),
                    prev_or_anchor_tokens: dspark.markov_prev_ptr().as_typed_ptr::<i32>(),
                    draft_out: DeviceMutPtr::from_buf(&dspark.d_draft_out)
                        .as_typed_mut_ptr::<i32>(),
                    workspace: dspark.d_markov_state_ws.as_mut_ptr(),
                    workspace_bytes: dspark.d_markov_state_ws.len(),
                    p2p_ll_handle: p2p_raw,
                    // The conditional selector also checks the explicit TP
                    // extent. The LL handle alone only selects the exchange.
                    tp_size: self.tp_size as i32,
                    num_seqs: b,
                    block_size: DSPARK_BLOCK_SIZE as i32,
                    local_vocab: self.lm_head.vocab_local,
                    full_vocab: self.vocab_size,
                    vocab_start: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
        } else {
            for step in 0..(DSPARK_BLOCK_SIZE as i32) {
                ops_spec::spec_markov_step_local_argmax_bf16(
                    &OnecatSpecMarkovDesc {
                        base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                        markov_embed_fp16: dspark.markov_embed.as_ptr(),
                        markov_head_bf16: dspark.markov_head_bf16.as_ptr(),
                        prev_or_anchor_tokens: dspark.markov_prev_ptr().as_typed_ptr::<i32>(),
                        out_pair_fp32: DeviceMutPtr::from_buf(&dspark.d_markov_local_pair)
                            .as_typed_mut_ptr::<f32>(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_seqs: b,
                        block_size: DSPARK_BLOCK_SIZE as i32,
                        step,
                        local_vocab: self.lm_head.vocab_local,
                        full_vocab: self.vocab_size,
                        vocab_start: self.lm_head.vocab_offset,
                        ..Default::default()
                    },
                    stream,
                )?;
                let gathered_ptr = if self.tp_size > 1 {
                    ops_comm::all_gather(
                        require_comm(tp_comm, "DSpark5 markov all_gather")?,
                        DevicePtr::from_buf(&dspark.d_markov_local_pair),
                        DeviceMutPtr::from_buf(&dspark.d_markov_gather_pair),
                        batch_size * 2,
                        OnecatDtype::ONECAT_DTYPE_FP32,
                        stream,
                    )?;
                    DevicePtr::from_buf(&dspark.d_markov_gather_pair)
                } else {
                    DevicePtr::from_buf(&dspark.d_markov_local_pair)
                };
                ops_spec::spec_markov_pick_global_argmax(
                    &OnecatSpecMarkovDesc {
                        gathered_pairs_fp32: gathered_ptr.as_typed_ptr::<f32>(),
                        prev_tokens_inout: dspark.markov_prev_mut_ptr().as_typed_mut_ptr::<i32>(),
                        draft_out: DeviceMutPtr::from_buf(&dspark.d_draft_out)
                            .as_typed_mut_ptr::<i32>(),
                        num_seqs: b,
                        tp_size: self.tp_size as i32,
                        block_size: DSPARK_BLOCK_SIZE as i32,
                        step,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Stages coalesced draft metadata, optionally records `ev_meta_done` right after H2D,
    /// launches the `DSpark5` draft CUDA Graph (or eager fallback), and enqueues rank-0 async D2H
    /// WITHOUT calling `stream_sync` (non-zero ranks return immediately to avoid TP4 wakeup skew).
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_enqueue_proposal_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
        tickets: Option<[u32; 4]>,
    ) -> Result<usize> {
        let actual_b = anchor_tokens.len();
        if actual_b == 0 || self.dspark.is_none() {
            return Ok(0);
        }
        if actual_b > DSPARK_MAX_DRAFT_BATCH {
            bail!(
                "dspark_draft_5 batch {actual_b} exceeds max {}",
                DSPARK_MAX_DRAFT_BATCH
            );
        }
        let dummy_slot = self.dummy_state_slot;
        if anchor_positions.len() < actual_b
            || state_slots.len() < actual_b
            || state_slots[..actual_b].iter().any(|&s| s > dummy_slot)
            || anchor_positions[..actual_b]
                .iter()
                .any(|&p| p > i32::MAX - (DSPARK_BLOCK_SIZE as i32 - 1))
        {
            bail!("invalid DSpark5 draft metadata");
        }
        let use_bucket = self.dspark_ref()?.draft_runner.select_bucket(actual_b);
        let run_b = use_bucket.unwrap_or(actual_b);
        self.stage_markov_tickets(tickets, use_bucket, stream)?;

        {
            let dspark = self.dspark_mut()?;
            for s in 0..actual_b {
                let tok = anchor_tokens[s];
                let pos = anchor_positions[s];
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = state_slots[s];
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = pos;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = tok;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { tok } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        pos + (j as i32);
                }
            }
            for s in actual_b..run_b {
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        1 + (j as i32);
                }
            }
            // Single coalesced 832B async H2D copy instead of 5 separate cudaMemcpyAsync calls.
            dspark
                .d_draft_meta
                .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
            if let Some(ev) = ev_meta_done {
                ev.record(stream)?;
            }
        }

        if let Some(bucket) = use_bucket {
            self.dspark_ref()?
                .draft_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_draft_forward_raw(sess, tp_comm, run_b, stream)?;
        }

        if self.rank == 0 {
            let out_n = actual_b * DSPARK_BLOCK_SIZE;
            let dspark = self.dspark_mut()?;
            dspark
                .d_draft_out
                .copy_to_host_slice(&mut dspark.h_draft_out[..out_n], stream)?;
            Ok(out_n)
        } else {
            Ok(0)
        }
    }

    /// Completes rank-0 DSpark5 draft D2H on `stream` with one single sync and returns `[out_n]`
    /// drafted token IDs.
    pub fn dspark_finish_draft_5_rank0(
        &self,
        out_n: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        if out_n == 0 || self.rank != 0 || self.dspark.is_none() {
            return Ok(Vec::new());
        }
        ops_mem::stream_sync(stream)?;
        Ok(self.dspark_ref()?.h_draft_out[..out_n].to_vec())
    }

    /// Runs `DSpark5` synchronously to draft 5 speculative tokens per sequence from
    /// `(anchor_tokens, anchor_positions, state_slots)`.
    /// Returns `[actual_b * 5]` drafted tokens on rank 0 (empty on ranks 1..tp-1).
    pub fn dspark_draft_5(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let out_n = self.dspark_enqueue_draft_5(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            stream,
            None,
        )?;
        if self.rank == 0 {
            self.dspark_finish_draft_5_rank0(out_n, stream)
        } else {
            ops_mem::stream_sync(stream)?;
            Ok(Vec::new())
        }
    }
}

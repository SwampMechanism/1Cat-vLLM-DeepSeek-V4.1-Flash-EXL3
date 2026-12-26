// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — ModelRunner implementation for DeepseekV41Rank (prepare, graph capture/replay, forward).

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;
use onecat_vision::deepseek_vit::DeepseekV41VisionWork;

use crate::blocks::UnifiedLmHead;
use crate::pp_timing::{Component, LayerTimer};
use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, ModelRunner, StepCancelContext, StepInput,
};

use super::DeepseekV41Rank;
use super::index_select::IndexPolicy;
use super::mla_proj::AttentionPass;
use super::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID, DSV41_RMS_EPS,
};
use super::verify::B1DecodePlan;

/// Per-call options; never leave a sampling or stream dependency on the runner.
/// Boundary fences apply to eager PP only. One-row decode specialization is
/// a capture option, never state carried into another forward.
#[derive(Default)]
pub struct PpForwardOptions<'a> {
    /// PP1 only, on an admitted rolling frame with no observable tail state.
    pub history_slot: Option<i32>,
    pub logits_only: bool,
    pub short_decode: bool,
    pub bounded_decode: Option<B1DecodePlan>,
    pub layers: Option<&'a mut LayerTimer>,
    pub reuse_egress: Option<&'a onecat_ops::Event>,
    /// Advisory only. Never exit one rank between TP collectives on a missed overlap.
    pub release_ingress: Option<&'a dyn Fn(OnecatStream)>,
}

impl DeepseekV41Rank {
    /// Warms up Stage 3's 1-hop TP4 NVLink P2P-LL top1x handle before any CUDA Graph capture
    /// so both standard decode and verify graphs use the lock-free 1-hop top1x fast path.
    pub fn ensure_lm_head_p2p_ll_ready(&self, comm: Option<&Comm>) -> Result<bool> {
        #[cfg(feature = "ll-pp-boundary")]
        self.reuse.preload_ll_pp_boundary(comm)?;
        if !self.is_last_stage() || !self.lm_head.is_sharded() || self.tp_size != 4 {
            return Ok(false);
        }
        Ok(self.lm_head.ensure_p2p_ll_ready(comm, false)?.is_some())
    }

    /// Returns the in-graph verify token buffer when Stage-3 Verify CUDA Graphs already fused
    /// `local_argmax_fp16 + p2p_ll_top1x_tp4` directly into `d_verify_tokens`.
    #[inline]
    pub fn verify_tokens_buf(&self) -> Option<&onecat_ops::DeviceBuffer> {
        if self.is_last_stage()
            && self.lm_head.is_sharded()
            && self.tp_size == 4
            && self.lm_head.p2p_ll_handle().is_some()
        {
            Some(&self.lm_head.d_verify_tokens)
        } else {
            None
        }
    }

    /// Final PP stage: delayed mHC collapse + RMSNorm -> optional row gather -> projection.
    fn run_final_stage_lm_head(
        &self,
        sess: &Session,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        logits_only: bool,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        // The last prompt token is usually the only requested row. Collapse
        // it in place in the output buffer, avoiding an all-row pass + D2D.
        let (first, rows, gather) = match logit_token_indices {
            Some([]) => return Ok(ptr::null()),
            Some([row]) => {
                anyhow::ensure!(
                    (0..num_tokens).contains(row),
                    "invalid PP logit index {row}"
                );
                (*row as usize, 1, None)
            }
            Some(indices) => {
                anyhow::ensure!(
                    indices.len() <= self.step_io.max_batch,
                    "too many PP logit rows"
                );
                (0, num_tokens, Some(indices))
            }
            None => (0, num_tokens, None),
        };
        let pre_offset = first * self.hc_count as usize * size_of::<f32>();
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf_offset(
                    &self.d_hidden_fp32,
                    pre_offset * self.hidden_size as usize,
                )
                .as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf_offset(&self.d_pre_a, pre_offset)
                    .as_typed_ptr::<f32>(),
                norm_w_fp16: self.final_norm.as_ptr(),
                out_fp16: self.d_block_out_fp16.as_mut_ptr(),
                num_tokens: rows,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;

        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, logit_rows) = self.lm_head.select_lm_input(
                &self.d_block_out_fp16,
                gather.map_or(rows, |indices| indices.len() as i32),
                rows,
                gather,
                true,
                stream,
            )?;
            // Keep the per-request HMMA reduction also at the vocabulary projection.
            #[cfg(feature = "pp-c4-target")]
            if logits_only
                && self.verify_save_c2
                && logit_token_indices.is_none()
                && super::pair_math::project_head(self, sess, lm_input, logit_rows, stream)?
            {
                return Ok(self.lm_head.logits_ptr());
            }
            // Sparse rejection reads the projected logits, never d_verify_tokens.
            let project = if logits_only {
                UnifiedLmHead::project_logits_only
            } else {
                UnifiedLmHead::project_and_local_argmax
            };
            project(
                &self.lm_head,
                sess,
                lm_input,
                logit_rows,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                32,
                4096,
                stream,
            )?;
            if self.verify_save_c2 && !logits_only {
                let _ = self
                    .lm_head
                    .try_fuse_p2p_ll_verify_top1x(logit_rows, stream)?;
            }
            Ok(self.lm_head.logits_ptr())
        } else {
            Ok(ptr::null())
        }
    }
}

impl ModelRunner for DeepseekV41Rank {
    fn has_vision_tower(&self) -> bool {
        self.dsv41_vision.is_some()
    }

    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        #[cfg(feature = "target12-reuse")]
        self.reuse.clear();
        self.validate_mla_step(input)?;
        // Only PP0 receives pixels. All stages see the same flattened token markers,
        // including image spans cut by a prefill chunk boundary.
        if !input.is_pure_decode && input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID) {
            anyhow::ensure!(
                input.token_ids.len() == input.num_tokens as usize,
                "image prefill token_ids length does not match num_tokens"
            );
            let mut start = 0;
            for run in input
                .token_ids
                .chunk_by(|&a, &b| (a == DSV41_IMAGE_TOKEN_ID) == (b == DSV41_IMAGE_TOKEN_ID))
            {
                let end = start + run.len();
                self.step_image_runs
                    .push((start..end, run[0] == DSV41_IMAGE_TOKEN_ID));
                start = end;
            }
        }
        if self.is_first_stage() {
            self.step_io
                .stage_vision_inputs(input.is_pure_decode, &input.vision_inputs);
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        // Overlap CPU Engram pread with Layer 0 GPU compute during eager prefill (M > 32)!
        let async_engram = input.num_tokens > 32;
        self.prepare_engram_rows(input, input.num_tokens as usize, async_engram, stream)?;
        self.step_io.upload_step(input, |s| s, stream)?;
        #[cfg(feature = "target12-reuse")]
        self.reuse
            .prepare(input.forward_dims(), input.is_pure_decode, false, stream);
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.step_image_runs.clear();
        #[cfg(feature = "target12-reuse")]
        self.reuse.clear();
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.mla_pad_slot(),
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.b1_graphs.prepare(dims);
        #[cfg(feature = "target12-reuse")]
        self.reuse.prepare(dims, true, true, stream);
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        #[cfg(feature = "target12-reuse")]
        self.reuse.replay(input, bucket_size, 1, stream)?;
        self.validate_mla_step(input)?;
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, false, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.mla_pad_slot(),
            |s| s,
            stream,
        )
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(ptr::null()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        self.forward_prepared_observed(sess, comm, dims, logit_token_indices, cancel, stream, None)
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.step_io.max_batch
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn warmup_comm(
        &mut self,
        _sess: &Session,
        comm: Option<&Comm>,
        _stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.ensure_lm_head_p2p_ll_ready(comm)?;
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Use the drafter's own replay decision, independently of target graphs.
    pub fn dspark_draft_graph_bucket(&self, batch: usize) -> Option<usize> {
        self.dspark.as_ref()?.draft_runner.select_bucket(batch)
    }

    /// Only a sampled, production eager PP call supplies a timer. All ordinary
    /// ModelRunner calls (including warmup and capture) explicitly pass None.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_observed(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
        timer: Option<&mut LayerTimer>,
    ) -> Result<ForwardOutcome> {
        self.forward_prepared_pp(
            sess,
            comm,
            dims,
            logit_token_indices,
            cancel,
            stream,
            PpForwardOptions {
                layers: timer,
                ..Default::default()
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_pp(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
        options: PpForwardOptions<'_>,
    ) -> Result<ForwardOutcome> {
        #[cfg(feature = "hc-row-prefill")]
        let hc = self.hc_frame(
            dims,
            logit_token_indices,
            &options,
            cancel.is_some(),
            comm,
            stream,
        )?;
        let PpForwardOptions {
            history_slot,
            layers: mut timer,
            logits_only,
            short_decode,
            bounded_decode,
            reuse_egress,
            release_ingress,
        } = options;
        if let Some(t) = &mut timer {
            t.reset();
        }
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_kv_len,
            max_blocks_per_seq,
            ..
        } = dims;
        let _paired =
            super::pair_math::enter(logits_only && self.verify_save_c2, num_seqs, num_tokens);
        anyhow::ensure!(
            self.step_image_runs
                .last()
                .is_none_or(|(rows, _)| rows.end == num_tokens as usize),
            "prepared image spans do not match forward rows"
        );
        anyhow::ensure!(
            !short_decode
                || (logits_only
                    && num_seqs == 1
                    && num_tokens == 1
                    && matches!(max_kv_len, 512 | 1024)
                    && !self.verify_save_c2
                    && self.can_capture_short_decode()),
            "invalid ordinary B1 graph capture"
        );
        let table_stride = self.step_io.max_blocks_per_seq_cap;
        anyhow::ensure!(
            bounded_decode.is_none()
                || (!logits_only
                    && !short_decode
                    && !self.verify_save_c2
                    && logit_token_indices.is_none()
                    && (num_seqs, num_tokens, dims.max_q_len) == (1, 1, 1)
                    && max_blocks_per_seq as usize == table_stride
                    && Self::B1_HORIZONS.contains(&max_kv_len)),
            "invalid bounded ordinary B1 graph capture"
        );
        // The new ordinary graphs change the indexer only. In particular,
        // keep normal MoE tuning and produce local argmax as well as logits.
        let verify_tile =
            logits_only && self.verify_save_c2 && num_seqs == 1 && matches!(num_tokens, 5 | 6);
        let index = IndexPolicy {
            sampled: logits_only,
            b1: bounded_decode.is_some() || verify_tile,
            compact: bounded_decode.is_some() || self.compact_verify,
            owner: bounded_decode.map_or_else(
                || verify_tile && self.owner_verify.enabled(dims, table_stride),
                |plan| plan.owner,
            ),
        };
        if self.max_rope_pos == onecat_ops::mla::ONECAT_MLA_ROPE_STEP {
            // Inside capture: replay reads this step's positions, never the
            // warmup's absolute positions or the previous tenant's table.
            onecat_ops::mla::rope_init_step(
                &self.window_rope_cache,
                &self.compressed_rope_cache,
                &self.step_io.d_positions,
                num_tokens,
                stream,
            )?;
        }
        // Cooperative abort is enabled ONLY for single-stage runs (never breaks PP stage lockstep).
        let single_stage = self.is_first_stage() && self.is_last_stage();
        #[cfg(feature = "target12-reuse")]
        let full_pp = self.pp_external_io && logit_token_indices.is_none() && cancel.is_none();
        let mut attention = AttentionPass {
            comm,
            index,
            #[cfg(feature = "hc-row-prefill")]
            hc,
            #[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
            rows: self.mla_collectives.rows.for_frame(
                dims,
                logit_token_indices.is_some(),
                logits_only,
                self.verify_save_c2,
                !self.step_image_runs.is_empty(),
            ),
            #[cfg(feature = "target12-reuse")]
            reuse: self.reuse.begin(dims, self.verify_save_c2, full_pp, stream),
            // The mailbox and output are fixed; only the device generation changes per layer.
            #[cfg(feature = "target12-fused")]
            push: self.target12_push(comm, num_tokens, stream)?,
            paths: Default::default(),
        };
        #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
        let ll_post_ffn = self
            .reuse
            .ll_post_ffn(dims, self.verify_save_c2, full_pp, &attention)?;
        #[cfg(feature = "exl3-flow-zip")]
        let flow = self.flow_frame(attention.reuse.as_ref());
        let mut pacer = LayerCancelPacer::new(single_stage.then_some(cancel).flatten(), num_tokens);
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let hidden_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let hidden_fp32_bytes =
            (num_tokens as usize) * (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let pre_bytes = (num_tokens as usize) * 4 * 4;

        // 1. Stage ingress: Stage 0 embeds into FP32 4-stream mHC + pre=[1,0,0,0];
        //    Stages > 0 unpack upstream PP transfer + ingest mirrored KV/index rows.
        if self.is_first_stage() {
            ops_tensor::embedding_lookup_fp16(
                DevicePtr::from_buf(&self.step_io.d_token_ids),
                self.embed_tokens,
                DeviceMutPtr::from_buf(&self.d_block_in),
                num_tokens,
                self.hidden_size,
                self.vocab_size,
                stream,
            )?;
            let embeds = DeviceMutPtr::from_buf(&self.d_block_in);
            if let Some(tower) = &mut self.dsv41_vision {
                let staged = self.step_io.take_staged_vision_inputs();
                if !staged.is_empty() {
                    let work: Vec<_> = staged
                        .iter()
                        .map(|vi| DeepseekV41VisionWork {
                            image: &vi.image,
                            content_hash: vi.content_hash,
                            step_token_positions: &vi.step_token_positions,
                        })
                        .collect();
                    tower.encode_and_scatter(sess, &work, embeds, num_tokens, stream)?;
                }
            } else {
                self.step_io
                    .encode_and_scatter_vision(sess, embeds, num_tokens, stream)?;
            }
            ops_mhc::hc_init_fp32(
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                DeviceMutPtr::from_buf(&self.d_pre_a),
                num_tokens,
                self.hidden_size,
                stream,
            )?;
        } else {
            self.unpack_pp_ingress(
                comm,
                num_tokens,
                max_blocks_per_seq,
                hidden_fp32_bytes,
                pre_bytes,
                stream,
            )?;
        }

        if let Some(slot) = history_slot {
            self.reset_unobserved_windows(slot, dims, logit_token_indices, stream)?;
        }
        // `d_pre_a` holds the delayed pre-mix entering each layer (initially [1,0,0,0] or received).
        let mut attn_mhc_precomputed = false;
        let num_layers = self.layers.len();
        for (li, layer) in self.layers.iter().enumerate() {
            // All root broadcast reads and unpack copies precede this point.
            // Only post the next full receive near the tail: a high-priority
            // receiver spinning through the whole forward competes with TP.
            if li == num_layers.saturating_sub(2)
                && let Some(release) = release_ingress
            {
                release(stream);
            }
            if pacer.before_layer(li)? {
                for ch in &self.engram_channels {
                    if let Ok(mut guard) = ch.pending.lock() {
                        let _ = guard.take();
                    }
                }
                return Ok(ForwardOutcome::Aborted);
            }
            // ---- Optional Engram Residual Gate (layers 1 & 14, BEFORE mHC) ----
            if let Some(engram) = &layer.engram {
                debug_assert!(!attn_mhc_precomputed);
                if let Some(t) = &mut timer {
                    t.begin(Component::Engram, stream);
                }
                self.run_engram(sess, comm, engram, num_tokens, stream)?;
                if let Some(t) = &mut timer {
                    t.end(stream);
                }
            }

            // ---- Optional DSpark5 Target Aux Feature Capture (BEFORE layers 37, 38, 39) ----
            if (37..=39).contains(&layer.global_id)
                && let Some(dspark) = &self.dspark
                && dspark.aux_capture_count > 0
            {
                let src_idx = if dspark.aux_capture_direct {
                    DevicePtr::null()
                } else {
                    DevicePtr::from_buf(&dspark.d_aux_src_idx)
                };
                ops_spec::tensor_aux_capture_fp16(
                    DevicePtr::from_buf(&self.d_hidden_fp32),
                    src_idx,
                    DeviceMutPtr::from_buf(&dspark.d_aux_cat),
                    dspark.aux_capture_count,
                    (layer.global_id - 37) as i32,
                    self.hidden_size,
                    stream,
                )?;
            }

            // ---- Pre-Attention Delayed mHC: mixes -> (d_pre_b, d_post, d_comb), collapse(d_pre_a) ----
            if !attn_mhc_precomputed {
                if history_slot.is_none() {
                    self.run_mhc_mixes(
                        &layer.hc_attn,
                        DeviceMutPtr::from_buf(&self.d_pre_b),
                        num_tokens,
                        stream,
                    )?;
                }
                ops_mhc::hc_collapse_norm_fp16(
                    &OnecatHcCollapseExpandDesc {
                        hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                        pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                        norm_w_fp16: layer.attn_norm.as_ptr(),
                        out_fp16: self.d_block_in.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.hidden_size,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
            }

            // PP-only: no successor or requested logits consume this row-wise
            // tail. Aux[39] was captured above. KV remains live on future steps.
            // Never shorten decode/verify graphs (None means *all* rows).
            let kv_only = history_slot.is_some()
                || self.is_last_stage()
                    && !single_stage
                    && li + 1 == num_layers
                    && layer.global_id == 39
                    && self.head_dim == 512
                    && layer.compressor.is_none()
                    && layer.indexer.is_none()
                    && matches!(logit_token_indices, Some([]));
            if let Some(t) = &mut timer {
                t.begin(Component::MlaIndexer, stream);
            }
            self.run_layer_attention(
                sess,
                &mut attention,
                layer,
                num_seqs,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                softmax_scale,
                hidden_elems,
                kv_only,
                stream,
                timer.as_deref_mut(),
            )?;
            if let Some(t) = &mut timer {
                t.end(stream);
            }
            if kv_only {
                self.mla_fence(comm, stream)?;
                if history_slot.is_some()
                    && let Some(release) = release_ingress
                {
                    release(stream);
                }
                return Ok(ForwardOutcome::Completed(ptr::null()));
            }

            // ---- Fused Post-Attention FP32 mHC Transition (Expand + Collapse + Pre-FFN Mixes) ----
            attention.transition_to_ffn(self, layer, num_tokens, stream)?;

            // Only a local non-Engram successor precomputes attention. A voted
            // stage end or pre-Engram edge consumes the partial in expand alone.
            let next_attn = self.layers.get(li + 1).filter(|l| l.engram.is_none());
            #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
            let ll_next = next_attn.filter(|_| ll_post_ffn);
            #[cfg(feature = "ll-pp-boundary")]
            let ll_next = self.ll_pp_target(ll_post_ffn, layer, ll_next)?;

            // ---- Routed MoE + async-overlapped FP8 shared expert + FP32 AllReduce ----
            if let Some(t) = &mut timer {
                t.begin(Component::Moe, stream);
            }
            self.run_target_moe_block(
                sess,
                comm,
                &layer.moe,
                self.num_experts,
                self.top_k,
                num_tokens,
                hidden_elems,
                short_decode,
                #[cfg(feature = "gate-row-prefill")]
                attention.rows.gate,
                #[cfg(feature = "exl3-flow-zip")]
                flow.then_some(&mut attention.paths.flow),
                #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
                ll_next,
                stream,
                timer.as_deref_mut(),
            )?;
            if let Some(t) = &mut timer {
                t.end(stream);
            }

            // ---- Post-FFN FP32 mHC Transition (fused with next layer's Attn mHC + collapse!) ----
            attn_mhc_precomputed = next_attn.is_some();
            match next_attn {
                // Already transitioned or expanded. d_block_out_fp32 is still rank-local.
                #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
                _ if ll_next.is_some() => attention.paths.ll_post_ffn += 1,
                Some(next) => attention.transition_to_attn(self, next, num_tokens, stream)?,
                None => attention.expand_ffn(self, layer, num_tokens, stream)?,
            }
            pacer.after_layer(li, stream)?;
        }
        if pacer.check_before_head(num_layers) {
            for ch in &self.engram_channels {
                if let Ok(mut guard) = ch.pending.lock() {
                    let _ = guard.take();
                }
            }
            return Ok(ForwardOutcome::Aborted);
        }

        // No peer may recycle a page while another rank is still reading it.
        self.mla_fence(comm, stream)?;
        self.b1_graphs.observe(dims, attention.paths);
        // 2. Stage egress: non-last PP stage packs boundary payload into `d_pp_send` (rank 0 sends).
        if !self.is_last_stage() {
            // This pack is the sole writer of the full PP send buffer. Do not
            // serialize the preceding layers behind the previous payload.
            if let Some(done) = reuse_egress {
                if let Some(t) = &mut timer {
                    t.begin(Component::EgressWait, stream);
                }
                onecat_ops::stream_wait_event(stream, done)?;
                if let Some(t) = &mut timer {
                    t.end(stream);
                }
            }
            self.pack_pp_egress(num_tokens, hidden_fp32_bytes, pre_bytes, stream)?;
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }

        // 3. Last PP stage: exact delayed collapse_hc(hidden, pre, norm.weight) -> lm_head.
        Ok(ForwardOutcome::Completed(self.run_final_stage_lm_head(
            sess,
            num_tokens,
            logit_token_indices,
            logits_only,
            stream,
        )?))
    }
}

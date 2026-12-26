// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Parallel Q/KV & Grouped `wo_a` Projections (Volta 80-SM Overlap).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatRmsNormDesc, OnecatSliceCopyDesc,
    OnecatStream, Session,
};

use crate::LinearWeight;

use super::DeepseekV41Rank;
use super::b1_graphs::Paths;
use super::index_select::IndexPolicy;
use super::types::{
    CompressorWeights, DSV41_RMS_EPS, DeepseekV41Layer, is_qpn8_direct, linear_forward_fast,
};

#[path = "mla_collectives.rs"]
mod collectives;
#[cfg(feature = "hc-row-prefill")]
#[path = "hc_rows.rs"]
mod hc_rows;
#[cfg(feature = "mla-compressor-overlap")]
#[path = "mla_overlap.rs"]
mod overlap;
#[cfg(feature = "tp4-projections")]
#[path = "mla_tp4.rs"]
mod tp4;

const PREFILL_M: usize = 1024;

/// Frozen at stage init, never inferred from a single rank's launch result.
#[derive(Default)]
pub(super) struct MlaCollectives {
    comm: usize,
    stream: OnecatStream,
    qkv: bool,
    c2: bool,
    qkv_rows: bool,
    #[cfg(feature = "hc-row-prefill")]
    hc_rows: bool,
    pub(super) index_rows: bool,
    #[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
    pub(super) rows: super::moe::prefill_rows::RowPlan,
}

impl MlaCollectives {
    pub(super) fn bound<'a>(
        &self,
        comm: Option<&'a Comm>,
        stream: OnecatStream,
    ) -> Result<&'a Comm> {
        let tp = crate::blocks::require_comm(comm, "MLA projection group")?;
        anyhow::ensure!(
            self.comm == tp.raw().addr() && self.stream == stream,
            "MLA collective changed group or stream after preflight"
        );
        Ok(tp)
    }
}

/// Only the local and row-sharded paths leave normalized Q in d_q_latent.
/// A short TP4 chain may omit index Q altogether; that is not a valid
/// invitation to run a separate projection on the raw latent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexQuery {
    NormalizedLatent,
    #[cfg(feature = "tp4-projections")]
    Projected,
    Unused,
}

#[cfg(feature = "tp4-projections")]
impl IndexQuery {
    fn sharded(has_index: bool, ratio: i32, max_kv_len: i32) -> Self {
        // The admitted index has topk=512. sampled_score_stride never
        // pads an all-visible stripe. Use the graph horizon, not a live row.
        if has_index && max_kv_len > 512 * ratio {
            Self::Projected
        } else {
            Self::Unused
        }
    }
}

#[cfg(feature = "tp4-projections")]
#[test]
fn sharded_index_query_respects_the_all_visible_boundary() {
    for ratio in [1, 2] {
        let last = 512 * ratio;
        assert_eq!(IndexQuery::sharded(true, ratio, last), IndexQuery::Unused);
        assert_eq!(
            IndexQuery::sharded(true, ratio, last + 1),
            IndexQuery::Projected
        );
        assert_eq!(
            IndexQuery::sharded(false, ratio, 262144),
            IndexQuery::Unused
        );
    }
}

#[cfg(feature = "mla-qkv-row-prefill")]
fn prefill_frame(seqs: i32, m: i32, sampled: bool, verify: bool, images: bool) -> bool {
    (seqs, m) == (1, PREFILL_M as i32) && !sampled && !verify && !images
}

#[cfg(feature = "mla-qkv-row-prefill")]
#[test]
fn qkv_row_shard_is_only_for_full_single_text_prefill() {
    assert!(prefill_frame(1, 1024, false, false, false));
    for m in [6, 24, 256, 512, 1023, 1025, 2048] {
        assert!(!prefill_frame(1, m, false, false, false));
    }
    assert!(!prefill_frame(2, 1024, false, false, false));
    assert!(!prefill_frame(1, 1024, true, false, false));
    assert!(!prefill_frame(1, 1024, false, true, false));
    assert!(!prefill_frame(1, 1024, false, false, true));
}

/// Per-forward decisions. Never carry a fill or mailbox binding into another pass.
pub(super) struct AttentionPass<'a> {
    pub comm: Option<&'a Comm>,
    pub index: IndexPolicy,
    #[cfg(feature = "hc-row-prefill")]
    pub hc: Option<hc_rows::Rows<'a>>,
    #[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
    pub rows: super::moe::prefill_rows::RowPlan,
    #[cfg(feature = "target12-reuse")]
    pub reuse: Option<super::reuse::Pass>,
    #[cfg(feature = "target12-fused")]
    pub push: Option<super::target12::WoBPush<'a>>,
    pub paths: Paths,
}

impl AttentionPass<'_> {
    // Both sums are complete before these hooks. The precomputed attention
    // belongs to the successor, while expand-only belongs to the current layer.
    pub(super) fn transition_to_ffn(
        &self,
        rank: &DeepseekV41Rank,
        layer: &DeepseekV41Layer,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "hc-row-prefill")]
        if let Some(rows) = self.hc.filter(|_| hc_rows::local(layer.global_id)) {
            return rows.to_ffn(rank, layer, stream);
        }
        rank.run_mhc_transition(
            DevicePtr::from_buf(&rank.d_block_out_fp16),
            DevicePtr::from_buf(&rank.d_pre_b),
            layer.ffn_norm,
            &layer.hc_ffn,
            DeviceMutPtr::from_buf(&rank.d_pre_a),
            m,
            false,
            stream,
        )
    }

    pub(super) fn transition_to_attn(
        &self,
        rank: &DeepseekV41Rank,
        next: &DeepseekV41Layer,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "hc-row-prefill")]
        if let Some(rows) = self.hc.filter(|_| hc_rows::local(next.global_id)) {
            return rows.to_attn(rank, next, stream);
        }
        onecat_ops::mhc::hc_transition_fp32(&rank.post_ffn_desc(next, m), stream)
    }

    pub(super) fn expand_ffn(
        &self,
        rank: &DeepseekV41Rank,
        _layer: &DeepseekV41Layer,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "hc-row-prefill")]
        if let Some(rows) = self.hc.filter(|_| hc_rows::local(_layer.global_id)) {
            return rows.expand_and_restore(rank, stream);
        }
        onecat_ops::mhc::hc_expand_fp32(&rank.post_ffn_expand_desc(m), stream)
    }
}

impl DeepseekV41Rank {
    /// Runs `wq_a -> q_norm -> wq_b` and `wkv` for both target MLA and DSpark5 layers.
    /// With direct SM70 QPN8 HMMA884 (`M <= 64`, no cuBLAS, disjoint scratch),
    /// fork `wkv` (`N=512`, 16 CTAs) onto `shared_stream` in parallel with
    /// `wq_a -> q_norm -> wq_b` on `stream` (100% disjoint outputs & CUDA-Graph capturable).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_qkv_proj(
        &self,
        sess: &Session,
        wq_a: &LinearWeight,
        q_norm: DevicePtr,
        wq_b: &LinearWeight,
        wkv: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let parallel_kv = is_qpn8_direct(wkv, num_tokens)
            && is_qpn8_direct(wq_a, num_tokens)
            && is_qpn8_direct(wq_b, num_tokens);

        if parallel_kv {
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
        }

        linear_forward_fast(
            wq_a,
            sess,
            DevicePtr::from_buf(&self.d_block_in),
            DeviceMutPtr::from_buf(&self.d_q_latent),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        self.project_normalized_q(sess, q_norm, wq_b, num_tokens, stream)?;

        if parallel_kv {
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
        } else {
            linear_forward_fast(
                wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        Ok(())
    }

    #[inline]
    fn normalize_q_latent(
        &self,
        q_norm: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_q_latent.as_ptr(),
                weight: q_norm.as_ptr(),
                output: self.d_q_latent.as_mut_ptr(),
                num_tokens,
                hidden_size: self.q_lora_rank,
                eps: DSV41_RMS_EPS,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )
    }

    #[inline]
    fn project_normalized_q(
        &self,
        sess: &Session,
        q_norm: DevicePtr,
        wq_b: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.normalize_q_latent(q_norm, num_tokens, stream)?;
        let x = DevicePtr::from_buf(&self.d_q_latent);
        let y = DeviceMutPtr::from_buf(&self.d_q_full);
        #[cfg(feature = "mla-prefill-loan")]
        if self.loan_projection(sess, wq_b, x, y, num_tokens, stream)? {
            return Ok(());
        }
        linear_forward_fast(
            wq_b,
            sess,
            x,
            y,
            num_tokens,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )
    }

    /// Target only. Projected means d_idx_q holds the *unrotated* index Q.
    /// The draft and all other users keep the original local projection API.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_target_qkv(
        &self,
        sess: &Session,
        pass: &AttentionPass<'_>,
        layer: &DeepseekV41Layer,
        seqs: i32,
        m: i32,
        max_kv_len: i32,
        kv_only: bool,
        stream: OnecatStream,
    ) -> Result<IndexQuery> {
        #[cfg(feature = "mla-qkv-row-prefill")]
        let row_projection = self.mla_collectives.qkv_rows
            && prefill_frame(
                seqs,
                m,
                pass.index.sampled,
                self.verify_save_c2,
                !self.step_image_runs.is_empty(),
            );
        #[cfg(feature = "hc-row-prefill")]
        if pass.hc.is_some() && hc_rows::local(layer.global_id) {
            anyhow::ensure!(
                row_projection && !kv_only && layer.compressor.is_none() && layer.indexer.is_none(),
                "local mHC input requires row QKV as its sole reader"
            );
        }
        if kv_only {
            // Prompt-only tail or history rebuild. No Q consumer and no QKV collective.
            linear_forward_fast(
                &layer.wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                m,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                stream,
            )?;
            return Ok(IndexQuery::Unused);
        }
        #[cfg(feature = "mla-qkv-row-prefill")]
        if row_projection {
            let tp = self.mla_collectives.bound(pass.comm, stream)?;
            self.project_prefill_rows(sess, tp, layer, stream)?;
            return Ok(IndexQuery::NormalizedLatent);
        }
        #[cfg(feature = "tp4-projections")]
        if self.mla_collectives.qkv && tp4::qkv_rows(m) {
            let tp = self.mla_collectives.bound(pass.comm, stream)?;
            let query = IndexQuery::sharded(layer.indexer.is_some(), layer.ratio, max_kv_len);
            self.project_tp4_qkv(sess, tp, layer, query == IndexQuery::Projected, m, stream)?;
            return Ok(query);
        }
        let _ = (pass, seqs, max_kv_len);
        self.run_mla_qkv_proj(
            sess,
            &layer.wq_a,
            layer.q_norm,
            &layer.wq_b,
            &layer.wkv,
            m,
            stream,
        )?;
        Ok(IndexQuery::NormalizedLatent)
    }

    #[cfg(feature = "mla-qkv-row-prefill")]
    fn project_prefill_rows(
        &self,
        sess: &Session,
        tp: &Comm,
        layer: &DeepseekV41Layer,
        stream: OnecatStream,
    ) -> Result<()> {
        use onecat_ops::{OnecatDtype, comm};

        // PP0: owned quarter (other rows may be stale with mHC). d_q_full is dead
        // until WQB. Each out-of-place gather consumes this private slice
        // before the next GEMM reuses it on the same stream. Keep the entire
        // normal GEMM workspace; M256 may dispatch differently from M1024.
        const ROWS: usize = PREFILL_M / 4;
        let x = DevicePtr::from_buf(&self.d_block_in).elem_add::<u16>(self.rank * ROWS * 5120);
        let local = DeviceMutPtr::from_buf(&self.d_q_full);
        for (w, dst, cols) in [
            (&layer.wq_a, &self.d_q_latent, 1280),
            (&layer.wkv, &self.d_kv_latent, 512),
        ] {
            linear_forward_fast(
                w,
                sess,
                x,
                local,
                ROWS as i32,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                stream,
            )?;
            comm::all_gather(
                tp,
                local.as_const(),
                DeviceMutPtr::from_buf(dst),
                ROWS * cols,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        // WQB is already head-sharded, and index Q needs every normalized row.
        self.project_normalized_q(sess, layer.q_norm, &layer.wq_b, PREFILL_M as i32, stream)
    }

    pub(super) fn project_c2(
        &self,
        sess: &Session,
        pass: &AttentionPass<'_>,
        comp: &CompressorWeights,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let comm = pass.comm;
        #[cfg(feature = "c2-row-prefill")]
        if pass.rows.c2 {
            let tp = self.mla_collectives.bound(comm, stream)?;
            return self.project_prefill_c2(sess, tp, comp, stream);
        }
        #[cfg(feature = "tp4-projections")]
        if self.mla_collectives.c2 && tp4::c2_rows(m) {
            let tp = self.mla_collectives.bound(comm, stream)?;
            return self.project_tp4_c2(sess, tp, comp, m, stream);
        }
        let _ = comm;
        let kv = OnecatGemmFp16Desc {
            a: self.d_block_in.as_ptr(),
            b: comp.wkv_weight.as_ptr(),
            bias: std::ptr::null(),
            c: self.d_c2_kv_fp32.as_mut_ptr(),
            m,
            n: 512,
            k: self.hidden_size,
            alpha: 1.0,
            beta: 0.0,
            out_fp32: true,
            accumulate_fp32: true,
        };
        super::pair_math::gemm_fp16(sess, &kv, stream)?;
        let gate = comp
            .wgate_weight
            .ok_or_else(|| anyhow::anyhow!("ratio-2 compressor requires wgate"))?;
        let score = OnecatGemmFp16Desc {
            b: gate.as_ptr(),
            c: self.d_c2_score_fp32.as_mut_ptr(),
            ..kv
        };
        super::pair_math::gemm_fp16(sess, &score, stream)
    }

    /// C16 reads the two contiguous groups directly. M1, paired C4, prefill
    /// and draft keep G3's projection and shared-stream join.
    pub(super) fn project_target_wo_a(
        &self,
        sess: &Session,
        #[cfg(feature = "chain13")] pass: &mut AttentionPass<'_>,
        wo_a: &LinearWeight,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "chain13")]
        if pass.reuse.is_some() && matches!(m, 5 | 6) {
            let LinearWeight::Fp8 { codes, scales, .. } = *wo_a else {
                anyhow::bail!("wo_a changed after preflight");
            };
            let input = &self.d_attn_out;
            onecat_ops::mla::grouped13(stream, input, codes, scales, &self.d_o_mid, m)?;
            pass.paths.grouped13 += 1;
            return Ok(());
        }
        self.run_grouped_wo_a(sess, wo_a, m, stream)
    }

    /// Runs grouped low-rank output projection `wo_a`.
    /// On standard TP4 geometry (`local_o_groups == 2`, `local_q_heads == 16`), attention writes
    /// `d_attn_out` in 2-group-major `[2, T, 8, 512]` layout (zero input slice copy!). When
    /// `wo_a` uses direct SM70 QPN8 (`M <= 64`), runs Group 0 (`stream`) and Group 1
    /// (`shared_stream`) concurrently across Volta's 80 SMs inside CUDA Graphs.
    pub(super) fn run_grouped_wo_a(
        &self,
        sess: &Session,
        wo_a: &LinearWeight,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        if self.local_o_groups <= 1 {
            return linear_forward_fast(
                wo_a,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }

        let g_out = self.o_lora_rank;
        let g_in = self.wo_a_in_dim;
        let full_in_cols = self.local_q_heads * self.head_dim;
        let full_out_cols = self.wo_a_out_dim;

        let slice_group_weight = |g: usize| -> LinearWeight {
            match *wo_a {
                LinearWeight::Fp8 {
                    codes,
                    scales,
                    layout,
                    block_n,
                    block_k,
                    k,
                    ..
                } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize);
                    let scale_row_off =
                        g * ((g_out / block_n) as usize) * ((k / block_k) as usize) * 4;
                    LinearWeight::Fp8 {
                        codes: codes.byte_add(row_byte_off),
                        scales: scales.byte_add(scale_row_off),
                        layout,
                        block_n,
                        block_k,
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Fp16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Fp16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Bf16 { weight, k, .. } => {
                    let row_byte_off = g * (g_out as usize) * (k as usize) * 2;
                    LinearWeight::Bf16 {
                        weight: weight.byte_add(row_byte_off),
                        n: g_out,
                        k,
                    }
                }
                LinearWeight::Nvfp4 { .. }
                | LinearWeight::Wna16 { .. }
                | LinearWeight::GgufNative { .. } => *wo_a,
            }
        };

        let parallel_groups = self.local_o_groups == 2 && is_qpn8_direct(wo_a, num_tokens);

        if num_tokens > 1
            && self.local_o_groups == 2
            && self.local_q_heads == 16
            && (g_out & 7) == 0
        {
            let in_group_bytes = (num_tokens as usize) * (g_in as usize) * 2;
            let out_group_bytes = (num_tokens as usize) * (g_out as usize) * 2;
            let w0 = slice_group_weight(0);
            let w1 = slice_group_weight(1);
            if parallel_groups {
                ops_mem::event_record(&self.ev_shared_start, stream)?;
                ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
                linear_forward_fast(
                    &w1,
                    sess,
                    DevicePtr::from_buf_offset(&self.d_attn_out, in_group_bytes),
                    DeviceMutPtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                    num_tokens,
                    DeviceMutPtr::from_buf(&self.d_shared_workspace),
                    self.d_shared_workspace.len(),
                    self.shared_stream.raw(),
                )?;
                ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
                linear_forward_fast(
                    &w0,
                    sess,
                    DevicePtr::from_buf(&self.d_attn_out),
                    DeviceMutPtr::from_buf(&self.d_q_full),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            } else {
                for (g, gw) in [(0usize, w0), (1usize, w1)] {
                    linear_forward_fast(
                        &gw,
                        sess,
                        DevicePtr::from_buf_offset(&self.d_attn_out, g * in_group_bytes),
                        DeviceMutPtr::from_buf_offset(&self.d_q_full, g * out_group_bytes),
                        num_tokens,
                        ws_ptr,
                        ws_bytes,
                        stream,
                    )?;
                }
            }
            ops_tensor::tensor_concat2_fp16(
                DevicePtr::from_buf(&self.d_q_full),
                DevicePtr::from_buf_offset(&self.d_q_full, out_group_bytes),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                num_tokens,
                g_out,
                stream,
            )?;
            return Ok(());
        }

        if num_tokens == 1 && parallel_groups {
            let w0 = slice_group_weight(0);
            let w1 = slice_group_weight(1);
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            linear_forward_fast(
                &w1,
                sess,
                DevicePtr::from_buf_offset(&self.d_attn_out, (g_in as usize) * 2),
                DeviceMutPtr::from_buf_offset(&self.d_o_mid, (g_out as usize) * 2),
                1,
                DeviceMutPtr::null(),
                0,
                self.shared_stream.raw(),
            )?;
            ops_mem::event_record(&self.ev_shared_done, self.shared_stream.raw())?;
            linear_forward_fast(
                &w0,
                sess,
                DevicePtr::from_buf(&self.d_attn_out),
                DeviceMutPtr::from_buf(&self.d_o_mid),
                1,
                DeviceMutPtr::null(),
                0,
                stream,
            )?;
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
            return Ok(());
        }

        for g in 0..(self.local_o_groups as usize) {
            let group_weight = slice_group_weight(g);
            if num_tokens == 1 {
                let in_ptr = DevicePtr::from_buf_offset(&self.d_attn_out, g * (g_in as usize) * 2);
                let out_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_o_mid, g * (g_out as usize) * 2);
                linear_forward_fast(
                    &group_weight,
                    sess,
                    in_ptr,
                    out_ptr,
                    1,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            } else {
                // Reuse dead post-attention scratch buffers `d_q_full` (8192>=4096) & `d_q_latent` (1280>=1024).
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_attn_out.as_ptr(),
                        dst: self.d_q_full.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_in,
                        src_stride: full_in_cols,
                        src_col_off: (g as i32) * g_in,
                        dst_stride: g_in,
                        dst_col_off: 0,
                    },
                    stream,
                )?;
                linear_forward_fast(
                    &group_weight,
                    sess,
                    DevicePtr::from_buf(&self.d_q_full),
                    DeviceMutPtr::from_buf(&self.d_q_latent),
                    num_tokens,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                ops_tensor::tensor_slice_copy_fp16(
                    &OnecatSliceCopyDesc {
                        src: self.d_q_latent.as_ptr(),
                        dst: self.d_o_mid.as_mut_ptr(),
                        num_rows: num_tokens,
                        copy_cols: g_out,
                        src_stride: g_out,
                        src_col_off: 0,
                        dst_stride: full_out_cols,
                        dst_col_off: (g as i32) * g_out,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

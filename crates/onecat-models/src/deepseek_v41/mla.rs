// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Multi-Head Latent Attention (MLA), C2 compressor, indexer, and grouped wo_a.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatC2PoolNormDesc, OnecatDtype, OnecatGemmFp16Desc,
    OnecatMlaAttnDesc, OnecatMlaIndexPartialDesc, OnecatMlaPrepDesc, OnecatMlaTopkCausalDesc,
    OnecatPagedLatentWriteDesc, OnecatRmsNormDesc, OnecatRopeTailDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::types::{
    CANDIDATE_WINDOW, CompressorWeights, DSV41_RMS_EPS, DSV41_SLIDING_WINDOW, DeepseekV41Layer,
    MlaIndexerWeights, linear_forward_fast,
};
use super::verify::{LongIndex, long_index};
use super::{DeepseekV41Rank, pair_math as ops_linear};
use crate::pp_timing::{Component, LayerTimer};

// Tile queries at the dispatch width. Graphs use static strides, never live host lengths.
fn score_rows(bytes: usize, columns: usize, half: bool, fp32_limit: usize) -> usize {
    let factor = if half { 2 } else { 1 };
    let rows = (bytes / (4 / factor)).checked_div(columns).unwrap_or(0);
    rows.min(fp32_limit * factor)
}

// A short sampled graph may skip scoring entirely. Otherwise pad only the
// score stripe, not the live KV or physical page table. Keep FP32 on the
// same vector TP4 (0+2)+(1+3) reduction as in the full graphs. At <=256 KiB
// LL would change the sum order; 12K columns are sufficient for K6, not K5
// or a single decode row. Padding is masked using the live device position.
fn sampled_score_stride(columns: i32, rows: i32) -> i32 {
    if columns <= 512 {
        return columns;
    }
    columns.max(match rows {
        1 => 65_536 + 256,
        5 => 16_384,
        6 => 12_288,
        _ => columns,
    })
}

#[test]
fn short_graph_stride_preserves_reduction_and_fits_pages() {
    for rows in [1, 5, 6] {
        for horizon in [
            512, 1024, 32_768, 65_536, 67_584, 98_304, 131_072, 163_840, 196_608, 229_376, 262_144,
        ] {
            for ratio in [1, 2] {
                let n = horizon / ratio;
                let stride = sampled_score_stride(n, rows);
                assert!(stride >= n && stride <= 262_144 / ratio);
                if n <= 512 {
                    assert_eq!(n, stride);
                } else {
                    assert!(rows * stride * 4 > 256 * 1024 && (rows * stride) % 16 == 0);
                }
                if rows > 1 && horizon >= 32_768 {
                    assert_eq!(stride, n);
                }
            }
        }
    }
}

#[test]
fn score_tile_covers_all_keys_and_expands_on_short_prefill() {
    let bytes = 64 << 20;
    for (cols, fp32, fp16) in [
        (0, 0, 0),
        (1024, 256, 512),
        (262144, 64, 128),
        (1048576, 16, 32),
    ] {
        assert_eq!(score_rows(bytes, cols, false, 256), fp32);
        assert_eq!(score_rows(bytes, cols, true, 256), fp16);
    }
    for cols in [65537, 262145, 1048575] {
        for half in [false, true] {
            let rows = score_rows(bytes, cols, half, 256);
            let stride = cols * if half { 2 } else { 4 };
            assert!(rows * stride <= bytes && (rows + 1) * stride > bytes);
        }
    }
}

impl DeepseekV41Rank {
    #[allow(clippy::too_many_arguments)]
    fn run_mla_compressor(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        comp: &CompressorWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        if layer.ratio == 2 {
            let wkv_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: comp.wkv_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_c2_kv_fp32.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wkv_desc, stream)?;
            let wgate_w = comp
                .wgate_weight
                .ok_or_else(|| anyhow::anyhow!("ratio-2 compressor requires wgate"))?;
            let wgate_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: wgate_w.as_ptr(),
                bias: ptr::null(),
                c: self.d_c2_score_fp32.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wgate_desc, stream)?;
            let c2_slot = comp
                .c2_state_slot
                .ok_or_else(|| anyhow::anyhow!("ratio-2 compressor requires C2 state"))?;
            if self.verify_save_c2 {
                ops_mla::attn_c2_save_verify_fp32(
                    DevicePtr::from_buf(&self.d_c2_kv_fp32),
                    DevicePtr::from_buf(&self.d_c2_score_fp32),
                    DeviceMutPtr::from_buf(&self.c2_verify_hists[c2_slot]),
                    num_tokens,
                    stream,
                )?;
            }
            ops_mla::attn_c2_pool_norm_fp16(
                &OnecatC2PoolNormDesc {
                    kv_fp32: DevicePtr::from_buf(&self.d_c2_kv_fp32).as_typed_ptr::<f32>(),
                    score_fp32: DevicePtr::from_buf(&self.d_c2_score_fp32).as_typed_ptr::<f32>(),
                    norm_w_fp16: comp.norm_weight.as_ptr(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                        .as_typed_ptr::<i32>(),
                    query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_ptr::<i32>(),
                    state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_ptr::<i32>(),
                    partial_state_fp32: DeviceMutPtr::from_buf(&self.c2_partial_states[c2_slot])
                        .as_typed_mut_ptr::<f32>(),
                    out_fp16: self.d_comp_latent.as_mut_ptr(),
                    num_seqs,
                    num_tokens,
                    eps: DSV41_RMS_EPS,
                },
                stream,
            )?;
        } else {
            let wkv_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: comp.wkv_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_comp_latent.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wkv_desc, stream)?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_comp_latent.as_ptr(),
                    weight: comp.norm_weight.as_ptr(),
                    output: self.d_comp_latent.as_mut_ptr(),
                    num_tokens,
                    hidden_size: 512,
                    eps: DSV41_RMS_EPS,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
        }

        // Indexer K projection uses unrotated `d_comp_latent` -> k_norm -> RoPE(pos - (ratio-1)).
        let pos_off = -(layer.ratio - 1);
        if let Some(idx) = &layer.indexer
            && let Some(wk) = &idx.wk
        {
            linear_forward_fast(
                wk,
                sess,
                DevicePtr::from_buf(&self.d_comp_latent),
                DeviceMutPtr::from_buf(&self.d_idx_k),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            if !idx.k_norm.is_null() {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: self.d_idx_k.as_ptr(),
                        weight: idx.k_norm.as_ptr(),
                        output: self.d_idx_k.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.idx_dim,
                        eps: DSV41_RMS_EPS,
                        gemma_style: false,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            ops_mla::rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.d_idx_k.as_mut_ptr(),
                    cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                        .as_typed_ptr::<f32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    num_heads: 1,
                    head_dim: self.idx_dim,
                    max_position: self.max_rope_pos,
                    pos_offset: pos_off,
                    inverse: false,
                },
                stream,
            )?;
            ops_mla::attn_paged_latent_write_fp16(
                &OnecatPagedLatentWriteDesc {
                    src_fp16: self.d_idx_k.as_ptr(),
                    kv_cache_fp16: self.k_idx_caches[idx.idx_cache_slot].as_mut_ptr(),
                    history: self.mla_history(idx.idx_cache_slot, true)?,
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    ratio: layer.ratio,
                    dim: self.idx_dim,
                },
                stream,
            )?;
        }

        // Rotate compressed latent at `pos - (ratio-1)` and insert into compressed cache.
        ops_mla::rope_apply_tail64_fp16(
            &OnecatRopeTailDesc {
                x_inout: self.d_comp_latent.as_mut_ptr(),
                cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                    .as_typed_ptr::<f32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_heads: 1,
                head_dim: 512,
                max_position: self.max_rope_pos,
                pos_offset: pos_off,
                inverse: false,
            },
            stream,
        )?;
        ops_mla::attn_paged_latent_write_fp16(
            &OnecatPagedLatentWriteDesc {
                src_fp16: self.d_comp_latent.as_ptr(),
                kv_cache_fp16: self.comp_kv_caches[comp.comp_cache_slot].as_mut_ptr(),
                history: self.mla_history(comp.comp_cache_slot, false)?,
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                max_blocks_per_seq,
                block_size: self.block_size,
                ratio: layer.ratio,
                dim: 512,
            },
            stream,
        )?;

        // Save exported KV/index rows if the next PP stage mirrors this source.
        if let Some((exp_layer, _)) = self.export_kv_source
            && exp_layer == layer.global_id
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_export_kv),
                DevicePtr::from_buf(&self.d_comp_latent),
                (num_tokens as usize) * 512 * 2,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_export_idx_k),
                DevicePtr::from_buf(&self.d_idx_k),
                (num_tokens as usize) * 128 * 2,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mla_indexer(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        idx: &MlaIndexerWeights,
        logits_only: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
        mut timer: Option<&mut LayerTimer>,
    ) -> Result<()> {
        let ratio = layer.ratio.max(1);
        let page_size_comp = self.block_size / ratio;
        let max_pages_cap = max_blocks_per_seq * page_size_comp;
        let columns = ((max_kv_len + ratio - 1) / ratio).min(max_pages_cap).max(1);
        let width = super::pair_math::width(num_tokens);
        let max_comp_len =
            if logits_only && (num_seqs == 1 || width != num_tokens) && self.idx_topk == 512 {
                sampled_score_stride(columns, width)
            } else {
                columns
            };
        anyhow::ensure!(
            max_comp_len <= max_pages_cap,
            "bounded index scores exceed page capacity"
        );
        // The compressor has already updated K. If *every* key qualifies, the
        // selector emits [0..visible) and -1 padding without reading scores.
        // Bound this by the whole graph horizon, never by a warmup position.
        if max_comp_len <= self.idx_topk {
            return ops_mla::attn_mla_index_topk_causal(
                &OnecatMlaTopkCausalDesc {
                    scores: ptr::null(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    out_topk_i32: DeviceMutPtr::from_buf(&self.d_idx_topk)
                        .as_typed_mut_ptr::<i32>(),
                    num_rows: num_tokens,
                    ratio,
                    max_comp_len,
                    max_pages_cap,
                    topk: self.idx_topk,
                },
                stream,
            );
        }
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        linear_forward_fast(
            &idx.wq_b,
            sess,
            DevicePtr::from_buf(&self.d_q_latent),
            DeviceMutPtr::from_buf(&self.d_idx_q),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        ops_mla::rope_apply_tail64_fp16(
            &OnecatRopeTailDesc {
                x_inout: self.d_idx_q.as_mut_ptr(),
                cos_sin_cache: DevicePtr::from_buf(&self.compressed_rope_cache)
                    .as_typed_ptr::<f32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_heads: self.local_idx_heads,
                head_dim: self.idx_dim,
                max_position: self.max_rope_pos,
                pos_offset: 0,
                inverse: false,
            },
            stream,
        )?;
        let wp_desc = OnecatGemmFp16Desc {
            a: self.d_block_in.as_ptr(),
            b: idx.weights_proj.as_ptr(),
            bias: ptr::null(),
            c: self.d_idx_q_weights.as_mut_ptr(),
            m: num_tokens,
            n: self.local_idx_heads,
            k: self.hidden_size,
            alpha: 1.0 / 64.0,
            beta: 0.0,
            out_fp32: true,
            accumulate_fp32: true,
        };
        ops_linear::gemm_fp16(sess, &wp_desc, stream)?;

        let use_fp16_idx = width > 8 && self.local_idx_heads == 8;
        // Producer, AllReduce and selector run in order on this stream, between
        // the last projection and attention. Only top-k and candidate IDs live
        // past this point. The parallel projection stream uses d_shared_workspace.
        let scores = self
            .standalone_idx_scores
            .as_ref()
            .unwrap_or(&self.d_workspace);
        // Only eager prefill can exceed the maximum DSpark verify width per
        // sequence. Do not infer this from a graph horizon or a tile's size.
        // L20 published the agreed lists on this stage, on this same stream.
        let compact_prefill = cfg!(feature = "mla-compact-prefill")
            && use_fp16_idx
            && matches!(layer.global_id, 24 | 28 | 32 | 36)
            && layer.ratio == 1
            && self.idx_topk == 512
            && self.tp_size == 4
            && self.mla_layout.is_some()
            && self.standalone_idx_scores.is_none()
            && !self.verify_save_c2
            && num_seqs > 0
            && num_tokens > num_seqs.saturating_mul(super::DSPARK_VERIFY_K as i32)
            && max_comp_len as usize > CANDIDATE_WINDOW;
        let total = num_tokens as usize;
        let chunk = score_rows(
            self.idx_score_bytes.min(scores.len()),
            max_comp_len as usize,
            use_fp16_idx,
            self.idx_score_chunk_rows,
        );
        anyhow::ensure!(
            chunk > 0,
            "MLA index scores exceed planned workspace: columns={max_comp_len}"
        );
        let b1 = logits_only && self.verify_save_c2 && num_seqs == 1;
        let id = layer.global_id;
        let path = long_index(b1, id, ratio, num_tokens, max_comp_len);
        let mut row_start = 0usize;
        while row_start < total {
            let rows = (total - row_start).min(chunk).min(width as usize);
            let q_ptr = DevicePtr::from_buf_offset(
                &self.d_idx_q,
                row_start * (self.local_idx_heads as usize) * (self.idx_dim as usize) * 2,
            );
            let w_ptr = DevicePtr::from_buf_offset(
                &self.d_idx_q_weights,
                row_start * (self.local_idx_heads as usize) * 4,
            );
            let t2s_ptr = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, row_start * 4);
            let pos_ptr = DevicePtr::from_buf_offset(&self.step_io.d_positions, row_start * 4);
            let tk_out = DeviceMutPtr::from_buf_offset(
                &self.d_idx_topk,
                row_start * (self.idx_topk as usize) * 4,
            );

            let score_desc = OnecatMlaIndexPartialDesc {
                q_idx_fp16: q_ptr.as_ptr(),
                k_idx_cache_fp16: self.k_idx_caches[idx.idx_cache_slot].as_ptr(),
                history: self.mla_history(idx.idx_cache_slot, true)?,
                q_weights_fp32: w_ptr.as_typed_ptr::<f32>(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: t2s_ptr.as_typed_ptr::<i32>(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                out_scores: scores.as_mut_ptr(),
                num_rows: rows as i32,
                idx_heads: self.local_idx_heads,
                page_size_comp,
                max_blocks_per_seq,
                ratio,
                max_comp_len,
            };
            let topk_desc = OnecatMlaTopkCausalDesc {
                scores: scores.as_ptr(),
                positions: pos_ptr.as_typed_ptr::<i32>(),
                out_topk_i32: tk_out.as_typed_mut_ptr::<i32>(),
                num_rows: rows as i32,
                ratio,
                max_comp_len,
                max_pages_cap,
                topk: self.idx_topk,
            };
            // L20 rebuilds its list on each replay. Never split a compact AR.
            if self.compact_verify && path == LongIndex::Consumer {
                anyhow::ensure!(rows == total, "compact verify needs a whole score tile");
                let blocks = self
                    .d_idx_candidates
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("compact verify missing candidate storage"))?;
                if let Some(t) = &mut timer {
                    t.begin(Component::IndexCompact, stream);
                }
                ops_mla::mla_index_verify_candidates_fp32(
                    require_comm(comm, "MLA compact verify all_reduce")?,
                    &score_desc,
                    &topk_desc,
                    blocks,
                    scores,
                    stream,
                )?;
                if let Some(t) = &mut timer {
                    t.end(stream);
                    t.compact_rows += rows;
                }
                return Ok(());
            }
            if let Some(t) = timer.as_deref_mut().filter(|_| b1) {
                t.begin(Component::IndexScoreExchange, stream);
            }
            if use_fp16_idx {
                ops_mla::attn_mla_index_score_partial_fp16(sess, &score_desc, stream)?;
                // Do not shrink the dense tile: that changes TP4 scalar tails.
                // Borrow only the workspace *after* the full score reservation,
                // dead between projection and attention. Both collectives must
                // stay above the LL/one-shot cutoff. Mixed short rows gather
                // [0, visible) on device without consulting uninitialized IDs.
                if compact_prefill
                    && rows > 8
                    && let Some(blocks) = &self.d_idx_candidates
                    && ops_mla::try_mla_index_reduce_candidates_fp16(
                        require_comm(comm, "MLA compact indexer all_reduce")?,
                        &topk_desc,
                        blocks,
                        row_start,
                        &self.d_workspace,
                        self.idx_score_bytes,
                        stream,
                    )?
                {
                    if let Some(t) = &mut timer {
                        t.compact_rows += rows;
                    }
                    row_start += rows;
                    continue;
                }
                if self.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "MLA FP16 indexer all_reduce")?,
                        DevicePtr::from_buf(scores),
                        DeviceMutPtr::from_buf(scores),
                        rows * (max_comp_len as usize),
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                }
            } else if self.owner_verify && path == LongIndex::Source {
                anyhow::ensure!(rows == total, "owner verify needs a whole score tile");
                ops_mla::mla_index_score_owner_fp32(
                    require_comm(comm, "MLA owner verify")?,
                    &score_desc,
                    scores,
                    stream,
                )?;
                if let Some(t) = &mut timer {
                    t.owner_rows += rows;
                }
            } else {
                ops_mla::attn_mla_index_score_partial(sess, &score_desc, stream)?;
                if self.tp_size > 1 {
                    ops_comm::all_reduce(
                        require_comm(comm, "MLA FP32 indexer all_reduce")?,
                        DevicePtr::from_buf(scores),
                        DeviceMutPtr::from_buf(scores),
                        rows * (max_comp_len as usize),
                        OnecatDtype::ONECAT_DTYPE_FP32,
                        stream,
                    )?;
                }
            }
            if let Some(t) = timer.as_deref_mut().filter(|_| b1) {
                t.end(stream);
                t.begin(Component::IndexSelect, stream);
            }
            self.select_index(
                &topk_desc,
                id,
                b1 && rows == total,
                use_fp16_idx,
                row_start,
                stream,
            )?;
            if let Some(t) = timer.as_deref_mut().filter(|_| b1) {
                t.end(stream);
            }
            row_start += rows;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        hidden_elems: usize,
        kv_only: bool,
        logits_only: bool,
        stream: OnecatStream,
        mut timer: Option<&mut LayerTimer>,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let rope_cache_ptr = if layer.ratio > 0 {
            DevicePtr::from_buf(&self.compressed_rope_cache)
        } else {
            DevicePtr::from_buf(&self.window_rope_cache)
        };

        if kv_only {
            // No Q consumers remain. Keep WKV's shape, layout and dispatch identical.
            linear_forward_fast(
                &layer.wkv,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_kv_latent),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        } else {
            self.run_mla_qkv_proj(
                sess,
                &layer.wq_a,
                layer.q_norm,
                &layer.wq_b,
                &layer.wkv,
                num_tokens,
                stream,
            )?;
        }
        // Fused 1-launch Attention Prep: Q RoPE + KV RMSNorm(512) + KV RoPE + paged win write!
        ops_mla::attn_mla_prep_fp16(
            &OnecatMlaPrepDesc {
                q_inout: if kv_only {
                    ptr::null_mut()
                } else {
                    self.d_q_full.as_mut_ptr()
                },
                kv_raw_fp16: self.d_kv_latent.as_ptr(),
                kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                win_cache_fp16: self.win_kv_caches[layer.win_cache_slot].as_mut_ptr(),
                window: self.mla_window(),
                cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_q_heads: if kv_only { 0 } else { self.local_q_heads },
                head_dim: self.head_dim,
                max_blocks_per_seq,
                block_size: self.block_size,
                max_position: self.max_rope_pos,
                norm_eps: DSV41_RMS_EPS,
            },
            stream,
        )?;

        if kv_only {
            return Ok(());
        }
        if let Some(comp) = &layer.compressor {
            self.run_mla_compressor(
                sess,
                layer,
                comp,
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                stream,
            )?;
            // Publish both stripes, including earlier DSpark page transfers.
            // Short contexts skip score AllReduce but still read remote rows.
            self.mla_fence(comm, stream)?;
        }
        if let Some(idx) = &layer.indexer {
            if let Some(t) = &mut timer {
                t.begin(Component::Indexer, stream);
            }
            self.run_mla_indexer(
                sess,
                comm,
                layer,
                idx,
                logits_only,
                num_seqs,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                stream,
                timer.as_deref_mut(),
            )?;
            if let Some(t) = &mut timer {
                t.end(stream);
            }
        }

        // ---- Exact MLA Window-128 + Compressed Top-512 + Attn-Sink Attention ----
        let (comp_ptr, topk_ptr, topk_k) = if layer.ratio > 0 {
            if let Some(cslot) = layer.comp_cache_slot {
                (
                    DevicePtr::from_buf(&self.comp_kv_caches[cslot]),
                    DevicePtr::from_buf(&self.d_idx_topk),
                    self.idx_topk,
                )
            } else {
                (DevicePtr::null(), DevicePtr::null(), 0)
            }
        } else {
            (DevicePtr::null(), DevicePtr::null(), 0)
        };

        // Volta HMMA884 MLA Attention + Fused Inverse Tail-64 RoPE!
        ops_mla::attn_mla_invrope_fp16(
            sess,
            &OnecatMlaAttnDesc {
                q_fp16: self.d_q_full.as_ptr(),
                win_cache_fp16: self.win_kv_caches[layer.win_cache_slot].as_ptr(),
                comp_cache_fp16: comp_ptr.as_ptr(),
                window: self.mla_window(),
                history: match layer.comp_cache_slot {
                    Some(slot) if layer.ratio > 0 => self.mla_history(slot, false)?,
                    _ => Default::default(),
                },
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                topk_indices: topk_ptr.as_typed_ptr::<i32>(),
                attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                max_position: self.max_rope_pos,
                out_fp16: self.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_tokens,
                num_q_heads: self.local_q_heads,
                head_dim: self.head_dim,
                max_blocks_per_seq,
                block_size: self.block_size,
                ratio: layer.ratio,
                window_size: DSV41_SLIDING_WINDOW,
                topk: topk_k,
                softmax_scale,
            },
            stream,
        )?;

        // Grouped low-rank output projection: wo_a -> wo_b + TP4 FP16 AllReduce.
        self.run_grouped_wo_a(sess, &layer.wo_a, num_tokens, stream)?;
        linear_forward_fast(
            &layer.wo_b,
            sess,
            DevicePtr::from_buf(&self.d_o_mid),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        if self.tp_size > 1 {
            if let Some(t) = &mut timer {
                t.begin(Component::AttentionReduce, stream);
            }
            ops_comm::all_reduce(
                require_comm(comm, "MLA output all_reduce")?,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            if let Some(t) = timer {
                t.end(stream);
            }
        }
        Ok(())
    }
}

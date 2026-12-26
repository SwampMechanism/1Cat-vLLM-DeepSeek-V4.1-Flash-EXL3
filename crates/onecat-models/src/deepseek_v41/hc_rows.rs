// SPDX-License-Identifier: Apache-2.0
//! PP0 eager prefill only. Keep the residual at its original row addresses;
//! non-owned rows are stale from FFN 8/14 -> attention 9/15 until the
//! expand-only edge at 13/19. Never narrow MLA, MoE or either reduction.

use anyhow::Result;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc, OnecatHcTransitionDesc,
    OnecatQuantLayout, OnecatStream, comm, mem, mhc,
};

use super::{DeepseekV41Layer, DeepseekV41Rank, PREFILL_M as M, prefill_frame};
use crate::GraphCaptureDims;
use crate::deepseek_v41::PpForwardOptions;
use crate::deepseek_v41::types::{MhcWeights, RoutedExperts};

#[cfg(test)]
#[path = "hc_rows_tests.rs"]
mod tests;

const H: usize = 5120;
const HC: usize = 4;
const ROWS: usize = M / 4;
const FP16: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
const FP32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP32;
// M256 and M1024 both use the 16-row SH5 transition, not small-M split80.
// One quarter of hidden fits exactly in the existing M x H FP32 scratch.
const _: () = assert!(ROWS == 256 && ROWS * HC == M && ROWS.is_multiple_of(16));

pub(super) fn local(id: usize) -> bool {
    matches!(id, 9..=13 | 15..=19)
}

fn schedule(id: usize, engram: bool, compressor: bool, indexer: bool, slot: Option<usize>) -> bool {
    let source = matches!(id, 2 | 8 | 14);
    let expected = match id {
        0..=1 => None,
        2..=7 => Some(0),
        8..=13 => Some(1),
        14..=19 => Some(2),
        _ => return false,
    };
    // These two Engram edges are also where forward suppresses lookahead.
    engram == matches!(id, 1 | 14)
        && compressor == source
        && indexer == source
        && slot == expected
        && (!local(id) || !(engram || compressor || indexer))
}

fn span(p: DevicePtr, capacity: usize, bytes: usize) -> bool {
    !p.is_null()
        && p.as_u64().is_multiple_of(16)
        && capacity >= bytes
        && p.as_u64().checked_add(bytes as u64).is_some()
}

// Check the original allocations, not the intentional in-place views of
// hidden, post and comb in the transition descriptor.
fn disjoint(planes: &[(DevicePtr, usize, usize)]) -> bool {
    planes
        .iter()
        .enumerate()
        .all(|(i, &(ptr, capacity, bytes))| {
            span(ptr, capacity, bytes)
                && planes[..i].iter().all(|&(other, _, n)| {
                    ptr.as_u64() + bytes as u64 <= other.as_u64()
                        || other.as_u64() + n as u64 <= ptr.as_u64()
                })
        })
}

fn workspace(cap: usize) -> Option<usize> {
    // post_ffn_desc places partials after max_step_tokens FP32 inverse RMSs.
    if cap < M || !cap.is_multiple_of(4) {
        return None;
    }
    cap.checked_add(M * 26 * 5)?.checked_mul(4)
}

impl DeepseekV41Rank {
    // Only evaluated at startup. Check both HC banks including the delayed
    // mixes consumed on entry, not just the next attention's projection.
    fn hc_weights_ready(&self, l: &DeepseekV41Layer) -> bool {
        let arena = &self._arena;
        let weight = |name: &str, ptr: DevicePtr, dtype, shape: &[i64]| {
            let key = format!("layers.{}.{name}", l.global_id);
            let bytes = shape.iter().product::<i64>() as usize * if dtype == FP16 { 2 } else { 4 };
            arena.tensors.get(&key).is_some_and(|t| {
                t.replicated
                    && t.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                    && t.dtype == dtype
                    && t.shape == shape
                    && t.nbytes == bytes as u64
                    && t.offset
                        .checked_add(t.nbytes)
                        .is_some_and(|end| end <= arena.arena_bytes() as u64)
                    && span(ptr, arena.arena_bytes() - t.offset as usize, bytes)
                    && arena.get_opt(&key).is_some_and(|(_, p)| ptr.as_ptr() == p)
            })
        };
        [
            ("attn", l.attn_norm, &l.hc_attn),
            ("ffn", l.ffn_norm, &l.hc_ffn),
        ]
        .into_iter()
        .all(|(name, norm, hc)| {
            weight(&format!("{name}_norm.weight"), norm, FP16, &[H as i64])
                && weight(
                    &format!("hc_{name}_fn.weight"),
                    hc.fn_weight,
                    FP16,
                    &[24, (HC * H) as i64],
                )
                && weight(&format!("hc_{name}_base"), hc.base, FP32, &[24])
                && weight(&format!("hc_{name}_scale"), hc.scale, FP32, &[3])
        })
    }

    // The caller also requires mla_group_ready (bound local NVLink TP4,
    // canonical PP split, unpacked history and exact layer IDs) and a
    // unanimous QKV storage/weight vote. No rank-local dispatch heuristics.
    pub(super) fn hc_rows_ready(&self, stream: OnecatStream) -> bool {
        let Some(ws) = workspace(self.step_io.max_step_tokens) else {
            return false;
        };
        !stream.is_null()
            && self.pp_stage == 0
            && (self.hidden_size, self.hc_count, self.block_size) == (H as i32, HC as i32, 16)
            && (self.num_experts, self.top_k) == (384, 6)
            && self.comp_cache_ratios == [2, 2, 2]
            && self.import_kv_source.is_none()
            && self.export_kv_source.is_none()
            && !self.import_topk && !self.export_topk
            && disjoint(&[
                (&self.d_hidden_fp32, M * HC * H * 4),
                (&self.d_pre_a, M * HC * 4),
                (&self.d_pre_b, M * HC * 4),
                (&self.d_post_fp32, M * HC * 4),
                (&self.d_comb_fp32, M * HC * HC * 4),
                (&self.d_block_in, M * H * 2),
                (&self.d_block_out_fp16, M * H * 2),
                (&self.d_block_out_fp32, M * H * 4),
                (&self.d_moe_out_fp32, M * H * 4),
                (&self.d_q_full, ROWS * H * 2),
                (&self.d_hc_mixes_ws, ws),
            ].map(|(buf, bytes)| {
                // Buffer/session introspection is exposed only with reuse11.
                let capacity = buf.len();
                #[cfg(feature = "target12-reuse")]
                let capacity = if buf.owns_compute_stream(stream) { capacity } else { 0 };
                (DevicePtr::from_buf(buf), capacity, bytes)
            }))
            && self.layers.iter().all(|l| {
                schedule(l.global_id, l.engram.is_some(), l.compressor.is_some(), l.indexer.is_some(), l.comp_cache_slot)
                    && matches!(&l.moe.routed, RoutedExperts::Exl3(ex) if ex.local_experts == 384 && matches!(ex.intermediate_size, 512 | 640))
                    && self.hc_weights_ready(l)
            })
    }

    pub(in crate::deepseek_v41) fn hc_frame<'a>(
        &self,
        dims: GraphCaptureDims,
        logits: Option<&[i32]>,
        options: &PpForwardOptions<'_>,
        cancelable: bool,
        comm: Option<&'a Comm>,
        stream: OnecatStream,
    ) -> Result<Option<Rows<'a>>> {
        if !self.mla_collectives.hc_rows
            || cancelable
            || !frame(
                dims,
                logits,
                options,
                self.verify_save_c2,
                !self.step_image_runs.is_empty(),
            )
        {
            return Ok(None);
        }
        // Binding drift after consensus is an error, never a local fallback.
        let tp = self.mla_collectives.bound(comm, stream)?;
        anyhow::ensure!(
            self.mla_collectives.qkv_rows && self.rank < 4 && tp.rank() == self.rank as i32,
            "mHC lost voted row QKV or TP rank"
        );
        Ok(Some(Rows {
            tp,
            stripe: Stripe(self.rank * ROWS),
        }))
    }
}

fn frame(
    d: GraphCaptureDims,
    logits: Option<&[i32]>,
    options: &PpForwardOptions<'_>,
    verify: bool,
    images: bool,
) -> bool {
    // PP worker passes Some([]) on intermediate prompt chunks and None on
    // decode, verify and graph warmup/capture. Never test root-only events.
    matches!(logits, Some([] | [1023]))
        && options.history_slot.is_none()
        && !options.short_decode
        && options.bounded_decode.is_none()
        && d.max_q_len == M as i32
        && d.max_kv_len >= d.max_q_len
        && i64::from(d.max_blocks_per_seq) * 16 >= i64::from(d.max_kv_len)
        && prefill_frame(
            d.num_seqs,
            d.num_tokens,
            options.logits_only,
            verify,
            images,
        )
}

#[derive(Clone, Copy)]
pub(in crate::deepseek_v41) struct Rows<'a> {
    tp: &'a Comm,
    stripe: Stripe,
}

#[derive(Clone, Copy)]
struct Stripe(usize); // first global row

impl Stripe {
    // All residual/mix fields stay at global offsets. Scratch (cbuf, inv,
    // partials) and the private FFN send start at zero. No offset on weights.
    fn transition(self, mut d: OnecatHcTransitionDesc) -> OnecatHcTransitionDesc {
        let first = self.0;
        let pre = first * HC;
        let width = if d.prev_block_out_fp32 { 4 } else { 2 };
        d.prev_block_out = DevicePtr::from_raw(d.prev_block_out)
            .byte_add(first * H * width)
            .as_ptr();
        d.hidden_inout_fp32 = d.hidden_inout_fp32.wrapping_add(pre * H);
        d.prev_post_fp32 = d.prev_post_fp32.wrapping_add(pre);
        d.prev_comb_fp32 = d.prev_comb_fp32.wrapping_add(pre * HC);
        d.collapse_pre_fp32 = d.collapse_pre_fp32.wrapping_add(pre);
        d.out_pre_fp32 = d.out_pre_fp32.wrapping_add(pre);
        d.out_post_fp32 = d.out_post_fp32.wrapping_add(pre);
        d.out_comb_fp32 = d.out_comb_fp32.wrapping_add(pre * HC);
        if d.prev_block_out_fp32 {
            // This is exactly the X offset read by project_prefill_rows.
            d.collapse_out_fp16 = DeviceMutPtr::from_raw(d.collapse_out_fp16)
                .elem_add::<u16>(first * H)
                .as_mut_ptr();
        }
        d.num_tokens = ROWS as i32;
        d
    }

    fn ffn(
        self,
        template: OnecatHcTransitionDesc,
        sum: DevicePtr,
        norm: DevicePtr,
        weights: &MhcWeights,
        pre_a: DeviceMutPtr,
        send: DeviceMutPtr,
    ) -> OnecatHcTransitionDesc {
        // post_ffn_desc is A -> B. Post-attention instead consumes B and publishes A.
        self.transition(OnecatHcTransitionDesc {
            prev_block_out: sum.as_ptr(),
            prev_block_out_fp32: false,
            collapse_pre_fp32: template.out_pre_fp32,
            collapse_norm_w_fp16: norm.as_ptr(),
            collapse_out_fp16: send.as_mut_ptr(),
            next_fn_weight_fp16: weights.fn_weight.as_ptr(),
            next_scale_fp32: weights.scale.as_typed_ptr(),
            next_base_fp32: weights.base.as_typed_ptr(),
            out_pre_fp32: pre_a.as_typed_mut_ptr(),
            ..template
        })
    }

    fn expand(self, mut d: OnecatHcCollapseExpandDesc) -> OnecatHcCollapseExpandDesc {
        d.block_out = DevicePtr::from_raw(d.block_out)
            .elem_add::<f32>(self.0 * H)
            .as_ptr();
        d.hidden_inout_fp32 = d.hidden_inout_fp32.wrapping_add(self.0 * HC * H);
        d.post_fp32 = d.post_fp32.wrapping_add(self.0 * HC);
        d.comb_fp32 = d.comb_fp32.wrapping_add(self.0 * HC * HC);
        d.num_tokens = ROWS as i32;
        d
    }

    fn restore(
        self,
        hidden: DeviceMutPtr,
        pre: DeviceMutPtr,
        scratch: DeviceMutPtr,
        mut copy: impl FnMut(DeviceMutPtr, DevicePtr, usize) -> Result<()>,
        mut gather: impl FnMut(DevicePtr, DeviceMutPtr, usize, OnecatDtype) -> Result<()>,
    ) -> Result<()> {
        // Fixed order on compute. No in-place/overlapping collective pointers.
        for (dst, cols) in [(hidden, HC * H), (pre, HC)] {
            let src = dst.as_const().elem_add::<f32>(self.0 * cols);
            copy(scratch, src, ROWS * cols * 4)?;
            gather(scratch.as_const(), dst, ROWS * cols, FP32)?;
        }
        Ok(())
    }
}

impl Rows<'_> {
    pub(super) fn to_attn(
        self,
        rank: &DeepseekV41Rank,
        next: &DeepseekV41Layer,
        stream: OnecatStream,
    ) -> Result<()> {
        // Full FP32 FFN sum -> local expand, collapse A, publish B.
        let desc = self
            .stripe
            .transition(rank.post_ffn_desc(next, ROWS as i32));
        mhc::hc_transition_fp32(&desc, stream)
    }

    pub(super) fn to_ffn(
        self,
        rank: &DeepseekV41Rank,
        layer: &DeepseekV41Layer,
        stream: OnecatStream,
    ) -> Result<()> {
        // Reverse the template's A/B rotation. d_q_full is dead after wo_b;
        // its private M256 output is gathered before router OR shared reads X.
        let send = DeviceMutPtr::from_buf(&rank.d_q_full);
        let desc = self.stripe.ffn(
            rank.post_ffn_desc(layer, ROWS as i32),
            (&rank.d_block_out_fp16).into(),
            layer.ffn_norm,
            &layer.hc_ffn,
            (&rank.d_pre_a).into(),
            send,
        );
        mhc::hc_transition_fp32(&desc, stream)?;
        comm::all_gather(
            self.tp,
            send.as_const(),
            (&rank.d_block_in).into(),
            ROWS * H,
            FP16,
            stream,
        )?;
        // The preflight alone does not show that an eligible chunk arrived.
        if rank.rank == 0 && layer.global_id == 9 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| tracing::info!(rows = ROWS, "mHC PP0 row gather enqueued"));
        }
        Ok(())
    }

    pub(super) fn expand_and_restore(
        self,
        rank: &DeepseekV41Rank,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = self.stripe.expand(rank.post_ffn_expand_desc(ROWS as i32));
        mhc::hc_expand_fp32(&desc, stream)?;
        // Expand does not rotate A. Neither post nor comb survives Engram/PP.
        self.stripe.restore(
            (&rank.d_hidden_fp32).into(),
            (&rank.d_pre_a).into(),
            (&rank.d_moe_out_fp32).into(),
            |dst, src, bytes| mem::memcpy_d2d_async(dst, src, bytes, stream),
            |src, dst, count, dtype| comm::all_gather(self.tp, src, dst, count, dtype, stream),
        )
    }
}

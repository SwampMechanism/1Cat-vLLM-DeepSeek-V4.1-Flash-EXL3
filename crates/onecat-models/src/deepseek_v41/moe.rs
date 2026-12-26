// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 FP32 mHC transitions & async-overlapped shared + routed MoE.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp16Desc, OnecatHcCollapseExpandDesc,
    OnecatHcMixesDesc, OnecatHcTransitionDesc, OnecatMoeExl3ForwardDesc, OnecatMoeFusedDesc,
    OnecatMoeMxfp4ForwardDesc, OnecatMoeRouterDesc, OnecatMoeRouterSqrtSpDesc, OnecatStream,
    Session,
};

use crate::LinearWeight;
use crate::blocks::require_comm;
use crate::pp_timing::{Component, LayerTimer};

use super::DeepseekV41Rank;
use super::types::{
    DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS, DSV41_ROUTED_SCALING_FACTOR,
    DSV41_SWIGLU_LIMIT, DeepseekV41Layer, MhcWeights, MoeWeights, RoutedExperts, is_qpn8_direct,
    linear_forward_fast,
};

#[cfg(feature = "ll-pp-boundary")]
#[path = "ll_post_ffn_boundary.rs"]
mod boundary;

#[cfg(all(test, feature = "ll-post-ffn"))]
#[path = "ll_post_ffn_tests.rs"]
mod ll_post_ffn_tests;

#[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
#[path = "prefill_rows.rs"]
pub(super) mod prefill_rows;

// Keep the ordinary router, its startup reference and its row shard on the
// same FP32 GEMM and sqrtsoftplus descriptors. Bias is selection-only.
fn fp32_projection(
    input: DevicePtr,
    weight: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    n: i32,
    k: i32,
) -> OnecatGemmFp16Desc {
    OnecatGemmFp16Desc {
        a: input.as_ptr(),
        b: weight.as_ptr(),
        bias: ptr::null(),
        c: output.as_mut_ptr(),
        m,
        n,
        k,
        alpha: 1.0,
        beta: 0.0,
        out_fp32: true,
        accumulate_fp32: true,
    }
}

fn topk_desc(
    logits: DevicePtr,
    bias: DevicePtr,
    ids: DeviceMutPtr,
    weights: DeviceMutPtr,
    num_tokens: i32,
    num_experts: i32,
    top_k: i32,
) -> OnecatMoeRouterSqrtSpDesc {
    OnecatMoeRouterSqrtSpDesc {
        logits_fp32: logits.as_typed_ptr(),
        bias_fp32: bias.as_typed_ptr(),
        out_ids: ids.as_typed_mut_ptr(),
        out_weights: weights.as_typed_mut_ptr(),
        num_tokens,
        num_experts,
        top_k,
        routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
        norm_topk_prob: true,
        ..Default::default()
    }
}

/// The auxiliary stream must admit the same single-slice FP8 GEMM as the
/// main workspace. The two projections reuse this storage in stream order.
fn fits_shared_prefill(w: &LinearWeight, bytes: usize) -> bool {
    matches!(
        w,
        LinearWeight::Fp8 {
            layout: onecat_ops::OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            ..
        }
    ) && w.out_features() > 0
        && w.in_features() > 0
        && w.out_features() % 32 == 0
        && (w.in_features() as usize).saturating_mul(w.out_features() as usize) <= bytes / 2
}

impl DeepseekV41Rank {
    pub fn can_capture_short_decode(&self) -> bool {
        self.can_bound_sampled_verify() && self.idx_topk == 512
            && self.num_experts == 384 && self.top_k == 6
            && self.accel.moe.policy == onecat_plan::MoeAccelPolicy::Exl3Mul1
            && self.layers.len() == 20 && self.layers.iter().all(|layer| {
                matches!(&layer.moe.routed, RoutedExperts::Exl3(ex)
                    if ex.local_experts == self.num_experts && matches!(ex.intermediate_size, 512 | 640))
            })
    }

    pub(super) fn run_mhc_mixes(
        &self,
        hc: &MhcWeights,
        out_pre: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mhc::hc_mixes_split80_fp32(
            &OnecatHcMixesDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                fn_weight_fp16: hc.fn_weight.as_ptr(),
                scale_fp32: hc.scale.as_typed_ptr::<f32>(),
                base_fp32: hc.base.as_typed_ptr::<f32>(),
                out_pre_fp32: out_pre.as_typed_mut_ptr::<f32>(),
                out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
                out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
                ws_mixes_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                hidden_size: self.hidden_size,
                norm_eps: DSV41_RMS_EPS,
                hc_eps: DSV41_HC_EPS,
                sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
            },
            stream,
        )
    }

    /// Fused mHC transition: expands `prev_block_out` into 4-stream `d_hidden_fp32`,
    /// collapses with `collapse_pre` + `collapse_norm_w` -> `d_block_in`, and computes
    /// next block's `(out_pre, d_post_fp32, d_comb_fp32)` mixes in one launch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mhc_transition(
        &self,
        prev_block_out: DevicePtr,
        collapse_pre: DevicePtr,
        collapse_norm_w: DevicePtr,
        next_hc: &MhcWeights,
        out_pre: DeviceMutPtr,
        num_tokens: i32,
        prev_block_out_fp32: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let desc = self.mhc_transition_desc(
            prev_block_out,
            collapse_pre,
            collapse_norm_w,
            next_hc,
            out_pre,
            num_tokens,
            prev_block_out_fp32,
        );
        ops_mhc::hc_transition_fp32(&desc, stream)
    }

    // Neither standalone nor LL expand may rotate the delayed pre or publish next mixes.
    pub(super) fn post_ffn_expand_desc(&self, num_tokens: i32) -> OnecatHcCollapseExpandDesc {
        OnecatHcCollapseExpandDesc {
            block_out: self.d_block_out_fp32.as_ptr(),
            hidden_inout_fp32: self.d_hidden_fp32.as_mut_ptr().cast(),
            post_fp32: self.d_post_fp32.as_ptr().cast(),
            comb_fp32: self.d_comb_fp32.as_ptr().cast(),
            num_tokens,
            hidden_size: self.hidden_size,
            block_out_fp32: true,
            ..Default::default()
        }
    }

    // Both post-FFN paths use the same pre A -> B rotation, in-place
    // post/comb, FP32 scratch and next attention weights.
    pub(super) fn post_ffn_desc(
        &self,
        next: &DeepseekV41Layer,
        num_tokens: i32,
    ) -> OnecatHcTransitionDesc {
        self.mhc_transition_desc(
            DevicePtr::from_buf(&self.d_block_out_fp32),
            DevicePtr::from_buf(&self.d_pre_a),
            next.attn_norm,
            &next.hc_attn,
            DeviceMutPtr::from_buf(&self.d_pre_b),
            num_tokens,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mhc_transition_desc(
        &self,
        prev_block_out: DevicePtr,
        collapse_pre: DevicePtr,
        collapse_norm_w: DevicePtr,
        next_hc: &MhcWeights,
        out_pre: DeviceMutPtr,
        num_tokens: i32,
        prev_block_out_fp32: bool,
    ) -> OnecatHcTransitionDesc {
        OnecatHcTransitionDesc {
            prev_block_out: prev_block_out.as_ptr(),
            hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                .as_typed_mut_ptr::<f32>(),
            prev_post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
            prev_comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
            collapse_pre_fp32: collapse_pre.as_typed_ptr::<f32>(),
            collapse_norm_w_fp16: collapse_norm_w.as_ptr(),
            collapse_out_fp16: self.d_block_in.as_mut_ptr(),
            collapse_cbuf_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_fp32)
                .as_typed_mut_ptr::<f32>(),
            collapse_inv_rms_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                .as_typed_mut_ptr::<f32>(),
            next_fn_weight_fp16: next_hc.fn_weight.as_ptr(),
            next_scale_fp32: next_hc.scale.as_typed_ptr::<f32>(),
            next_base_fp32: next_hc.base.as_typed_ptr::<f32>(),
            out_pre_fp32: out_pre.as_typed_mut_ptr::<f32>(),
            out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
            out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
            ws_mixes_fp32: DeviceMutPtr::from_buf_offset(
                &self.d_hc_mixes_ws,
                self.step_io.max_step_tokens * 4,
            )
            .as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size: self.hidden_size,
            prev_block_out_fp32,
            norm_eps: DSV41_RMS_EPS,
            hc_eps: DSV41_HC_EPS,
            sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
        }
    }

    /// Both target and DSpark share the router, optional FP8 overlap and FP32 AllReduce.
    /// Only the routed expert computation and its join with the shared branch vary.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_moe_block(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &MoeWeights,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        hidden_elems: usize,
        stream: OnecatStream,
        timer: Option<&mut LayerTimer>,
    ) -> Result<()> {
        // Preserve the drafter's entry point and dispatch unconditionally.
        self.run_target_moe_block(
            sess,
            comm,
            moe,
            num_experts,
            top_k,
            num_tokens,
            hidden_elems,
            false,
            #[cfg(feature = "gate-row-prefill")]
            false, // DSpark never participates in target router gathers.
            #[cfg(feature = "exl3-flow-zip")]
            None,
            #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
            None,
            stream,
            timer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_target_moe_block(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        moe: &MoeWeights,
        num_experts: i32,
        top_k: i32,
        num_tokens: i32,
        hidden_elems: usize,
        short_decode: bool,
        #[cfg(feature = "gate-row-prefill")] prefill_gate: bool,
        #[cfg(feature = "exl3-flow-zip")] flow: Option<&mut [usize; 2]>,
        #[cfg(all(
            feature = "ll-post-ffn",
            feature = "target12-reuse",
            not(feature = "ll-pp-boundary")
        ))]
        ll_next: Option<&DeepseekV41Layer>,
        #[cfg(feature = "ll-pp-boundary")] ll_next: Option<boundary::Target<&DeepseekV41Layer>>,
        stream: OnecatStream,
        mut timer: Option<&mut LayerTimer>,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        // Small direct projections can overlap the router. Large projections
        // need the session's cuBLAS workspace: fork only AFTER router GEMM.
        // Between that event and the join in EXL3's reduction, the main stream
        // runs custom kernels only. Neither branch touches the other's scratch.
        let overlap_prefill = num_tokens > 256
            && matches!(&moe.routed, RoutedExperts::Exl3(_))
            && fits_shared_prefill(&moe.shared_gate_up, self.d_shared_workspace.len())
            && fits_shared_prefill(&moe.shared_down, self.d_shared_workspace.len());
        let overlap_shared = overlap_prefill
            || (num_tokens >= 1
                && is_qpn8_direct(&moe.shared_gate_up, num_tokens)
                && is_qpn8_direct(&moe.shared_down, num_tokens));
        let run_shared = || -> Result<()> {
            let sh_stream = if overlap_shared {
                ops_mem::event_record(&self.ev_shared_start, stream)?;
                ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
                self.shared_stream.raw()
            } else {
                stream
            };
            let sh_ws_ptr = if overlap_shared {
                DeviceMutPtr::from_buf(&self.d_shared_workspace)
            } else {
                ws_ptr
            };
            let sh_ws_bytes = if overlap_shared {
                self.d_shared_workspace.len()
            } else {
                ws_bytes
            };

            linear_forward_fast(
                &moe.shared_gate_up,
                sess,
                DevicePtr::from_buf(&self.d_block_in),
                DeviceMutPtr::from_buf(&self.d_shared_gate_up),
                num_tokens,
                sh_ws_ptr,
                sh_ws_bytes,
                sh_stream,
            )?;
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_buf(&self.d_shared_gate_up),
                DeviceMutPtr::from_buf(&self.d_shared_mid),
                num_tokens,
                moe.shared_down.in_features(),
                DSV41_SWIGLU_LIMIT,
                sh_stream,
            )?;
            linear_forward_fast(
                &moe.shared_down,
                sess,
                DevicePtr::from_buf(&self.d_shared_mid),
                DeviceMutPtr::from_buf(&self.d_shared_out_fp16),
                num_tokens,
                sh_ws_ptr,
                sh_ws_bytes,
                sh_stream,
            )?;
            if overlap_shared {
                ops_mem::event_record(&self.ev_shared_done, sh_stream)?;
            }
            Ok(())
        };
        if !overlap_prefill {
            run_shared()?;
        }

        // Main stream: fused router GEMV+TopK (M<=64, covers all C=1..16 decode/verify batches
        // while keeping the 3.9 MiB router weight hot in V100's 6 MiB L2) or GEMM + 4-warp TopK.
        const V41_FUSED_ROUTER_MAX_TOKENS: i32 = 64;
        let is_fast_v41_router =
            (num_experts == 384 && top_k == 6) || (num_experts == 128 && top_k == 3);
        let router_pairs_bytes = (num_tokens as usize) * (num_experts as usize) * 8;
        // The fused GEMV has one bias for all rows. Only target image prefills
        // need a separate TopK per span; DSpark has no vision bias.
        let vl_bias = moe
            .gate_bias_vl
            .filter(|_| !self.step_image_runs.is_empty());
        // Only an overlapping Flow candidate can consume the router itself.
        // Otherwise submit here, including for ordinary decode and the drafter.
        #[cfg(feature = "exl3-flow-zip")]
        let defer_router =
            flow.is_some() && overlap_shared && matches!(&moe.routed, RoutedExperts::Exl3(_));
        #[cfg(not(feature = "exl3-flow-zip"))]
        let defer_router = false;
        #[cfg(not(feature = "gate-row-prefill"))]
        let prefill_gate = false;
        let pending = if prefill_gate {
            #[cfg(feature = "gate-row-prefill")]
            {
                anyhow::ensure!(
                    self.mla_collectives.rows.gate
                        && (num_tokens, num_experts, top_k) == (1024, 384, 6)
                        && self.step_image_runs.is_empty()
                        && !self.verify_save_c2,
                    "inconsistent PP0 router prefill frame"
                );
                let tp = self.mla_collectives.bound(comm, stream)?;
                self.route_prefill_rows(sess, tp, moe, stream)?;
            }
            None
        } else if vl_bias.is_none()
            && !overlap_prefill
            && num_tokens <= V41_FUSED_ROUTER_MAX_TOKENS
            && is_fast_v41_router
            && (self.hidden_size & 255) == 0
            && router_pairs_bytes <= self.d_router_logits.len()
        {
            let router = OnecatMoeRouterSqrtSpDesc {
                x_fp16: self.d_block_in.as_ptr(),
                w_fp16: moe.gate_weight.as_ptr(),
                bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                ws_scores_fp32: DeviceMutPtr::from_buf(&self.d_router_logits)
                    .as_typed_mut_ptr::<f32>(),
                out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids).as_typed_mut_ptr::<i32>(),
                out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                    .as_typed_mut_ptr::<f32>(),
                num_tokens,
                num_experts,
                hidden_size: self.hidden_size,
                top_k,
                routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                norm_topk_prob: true,
                ..Default::default()
            };
            if defer_router {
                Some(router)
            } else {
                ops_moe::moe_router_gemv_topk_sqrtsoftplus_fp32(&router, stream)?;
                None
            }
        } else {
            let gate_desc = fp32_projection(
                DevicePtr::from_buf(&self.d_block_in),
                moe.gate_weight,
                DeviceMutPtr::from_buf(&self.d_router_logits),
                num_tokens,
                num_experts,
                self.hidden_size,
            );
            ops_linear::gemm_fp16(sess, &gate_desc, stream)?;

            if is_fast_v41_router || vl_bias.is_some() {
                let route = |start: usize, rows: i32, bias: DevicePtr| {
                    let logits_off = start * num_experts as usize * size_of::<f32>();
                    let routes_off = start * top_k as usize * 4; // i32 IDs and FP32 weights
                    ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                        &topk_desc(
                            DevicePtr::from_buf_offset(&self.d_router_logits, logits_off),
                            bias,
                            DeviceMutPtr::from_buf_offset(&self.d_expert_ids, routes_off),
                            DeviceMutPtr::from_buf_offset(&self.d_expert_weights, routes_off),
                            rows,
                            num_experts,
                            top_k,
                        ),
                        stream,
                    )
                };
                if let Some(bias_vl) = vl_bias {
                    for (rows, image) in &self.step_image_runs {
                        let bias = if *image { bias_vl } else { moe.gate_bias };
                        route(rows.start, rows.len() as i32, bias)?;
                    }
                } else {
                    route(0, num_tokens, moe.gate_bias)?;
                }
            } else {
                let router_desc = OnecatMoeRouterDesc {
                    logits: self.d_router_logits.as_ptr(),
                    e_score_bias: moe.gate_bias.as_ptr(),
                    out_expert_ids: self.d_expert_ids.as_mut_ptr() as *mut i32,
                    out_expert_weights: self.d_expert_weights.as_mut_ptr() as *mut f32,
                    num_tokens,
                    num_experts,
                    top_k,
                    scoring_func: 2, // DeepSeek-V4.1 sqrtsoftplus
                    norm_topk_prob: true,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    logits_fp32: true,
                };
                ops_moe::moe_router_topk(&router_desc, stream)?;
            }
            None
        };

        if overlap_prefill {
            run_shared()?;
            if let Some(t) = &mut timer {
                t.shared_forks += 1;
            }
        }
        let expert_ids = DevicePtr::from_buf(&self.d_expert_ids).as_typed_ptr::<i32>();
        let expert_weights = DevicePtr::from_buf(&self.d_expert_weights).as_typed_ptr::<f32>();
        let shared_done_event = if overlap_shared {
            self.ev_shared_done.raw()
        } else {
            ptr::null_mut()
        };
        let output_fp32 = DeviceMutPtr::from_buf(&self.d_block_out_fp32).as_typed_mut_ptr::<f32>();
        match &moe.routed {
            // EXL3 joins the shared stream just before reduction, including for EP
            // tokens with no local routes. Do not wait here or add shared twice.
            RoutedExperts::Exl3(ex) => {
                let desc = OnecatMoeExl3ForwardDesc {
                    hidden_states: self.d_block_in.as_ptr(),
                    codes: ex.codes.as_ptr(),
                    scales: ex.scales.as_ptr(),
                    meta: ex.meta.as_typed_ptr::<u32>(),
                    expert_ids,
                    expert_weights,
                    shared_out_fp16: self.d_shared_out_fp16.as_ptr(),
                    shared_done_event,
                    output_fp32,
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    codes_bytes: ex.codes_bytes,
                    num_tokens,
                    num_experts,
                    top_k,
                    hidden_size: self.hidden_size,
                    intermediate_size: ex.intermediate_size,
                    local_experts: ex.local_experts,
                    swiglu_limit: DSV41_SWIGLU_LIMIT,
                    // At 10/12 rows the automatic split for I=512 would drop
                    // from four to two. Keep the singleton FP32 partial order.
                    tuning: if ex.intermediate_size == 512
                        && super::pair_math::width(num_tokens) != num_tokens
                    {
                        3
                    } else if self.accel.moe.policy == onecat_plan::MoeAccelPolicy::Exl3Mul1Warp {
                        14
                    } else if short_decode && num_tokens == 1 {
                        11
                    } else {
                        0
                    },
                };
                #[cfg(feature = "exl3-flow-zip")]
                let combined = match (&pending, flow) {
                    (Some(router), Some(counts)) => self.try_flow(router, &desc, stream, counts)?,
                    _ => false,
                };
                #[cfg(not(feature = "exl3-flow-zip"))]
                let combined = false;
                if !combined {
                    if let Some(router) = &pending {
                        ops_moe::moe_router_gemv_topk_sqrtsoftplus_fp32(router, stream)?;
                    }
                    ops_moe::moe_exl3_forward_fp32(&desc, stream)?;
                }
            }
            RoutedExperts::Mxfp4(mx) => {
                if let Some(qpn) = &mx.qpn {
                    let desc = OnecatMoeMxfp4ForwardDesc {
                        hidden_states: self.d_block_in.as_ptr(),
                        w13_qcodes: mx.w13_codes.as_ptr(),
                        w13_qscales: mx.w13_scales.as_ptr(),
                        w13_gscales: DevicePtr::from_buf(&qpn.w13).as_typed_ptr::<f32>(),
                        w2_qcodes: mx.w2_codes.as_ptr(),
                        w2_qscales: mx.w2_scales.as_ptr(),
                        w2_gscales: DevicePtr::from_buf(&qpn.w2).as_typed_ptr::<f32>(),
                        expert_ids,
                        expert_weights,
                        shared_out_fp16: self.d_shared_out_fp16.as_ptr(),
                        shared_done_event,
                        output_fp32,
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: self.hidden_size,
                        intermediate_size: mx.intermediate_size,
                        swiglu_limit: DSV41_SWIGLU_LIMIT,
                    };
                    if overlap_shared {
                        ops_moe::moe_mxfp4_qpn_forward_overlap_fp32(sess, &desc, stream)?;
                    } else {
                        ops_moe::moe_mxfp4_qpn_forward_fp32(sess, &desc, stream)?;
                    }
                } else {
                    let desc = OnecatMoeFusedDesc {
                        hidden_states: self.d_block_in.as_ptr(),
                        w13_codes: mx.w13_codes.as_ptr(),
                        w13_scales: mx.w13_scales.as_ptr(),
                        w2_codes: mx.w2_codes.as_ptr(),
                        w2_scales: mx.w2_scales.as_ptr(),
                        expert_ids,
                        expert_weights,
                        output: self.d_moe_out_fp32.as_mut_ptr(),
                        workspace: ws_ptr.as_mut_ptr(),
                        workspace_bytes: ws_bytes,
                        num_tokens,
                        num_experts,
                        top_k,
                        hidden_size: self.hidden_size,
                        intermediate_size: mx.intermediate_size,
                        swiglu_limit: DSV41_SWIGLU_LIMIT,
                        layout: mx.layout,
                        block_n: 1,
                        block_k: 32,
                        ..Default::default()
                    };
                    ops_moe::moe_fused_forward_fp32(sess, &desc, stream)?;
                    if overlap_shared {
                        ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
                    }
                    ops_mhc::tensor_add_fp32_fp16(
                        DevicePtr::from_buf(&self.d_moe_out_fp32),
                        DevicePtr::from_buf(&self.d_shared_out_fp16),
                        DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                        hidden_elems as i64,
                        stream,
                    )?;
                }
            }
        }

        // EXL3 has already joined the shared expert. This consumes the partial
        // directly and advances LL parity once; never retry a failed collective.
        #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
        if let Some(next) = ll_next {
            let tp = require_comm(comm, "DeepSeek-V4.1 LL post-FFN")?;
            #[cfg(feature = "ll-pp-boundary")]
            let next = match next {
                boundary::Target::Transition(layer) => layer,
                boundary::Target::ExpandOnly => {
                    return boundary::expand(tp, &self.post_ffn_expand_desc(num_tokens), stream);
                }
            };
            return ops_mhc::comm_ll_ar_mhc_transition_fp32(
                tp,
                &self.post_ffn_desc(next, num_tokens),
                stream,
            );
        }

        if self.tp_size > 1 {
            if let Some(t) = &mut timer {
                t.begin(Component::MoeReduce, stream);
            }
            ops_comm::all_reduce(
                require_comm(comm, "DeepSeek-V4.1 MoE all_reduce")?,
                DevicePtr::from_buf(&self.d_block_out_fp32),
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
            if let Some(t) = timer {
                t.end(stream);
            }
        }
        Ok(())
    }
}

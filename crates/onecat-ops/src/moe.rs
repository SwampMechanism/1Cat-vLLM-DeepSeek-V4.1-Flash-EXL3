// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for MoE routers and routed expert kernels.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4PrepackDesc,
    OnecatMoeRouterDesc, OnecatMoeRouterPlanDesc, OnecatMoeRouterSqrtSpDesc,
    OnecatMoeSkinnyPrefillDesc, OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc,
    OnecatStream,
};
use onecat_sys::{Event, Session, Stream, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use onecat_sys::ffi::{
    OnecatMoeActivation, OnecatMoeDenseDesc, OnecatMoeDenseSoftcapDesc, OnecatMoeExl3ForwardDesc,
    OnecatMoeMxfp4LatentDesc, OnecatMoeNvfp4GroupedDesc, OnecatMoeNvfp4PrepackDesc,
    OnecatMoeNvfp4SoftcapDesc, OnecatMoeSkinnyNvfp4W2Desc, OnecatMoeSkinnyNvfp4W13Desc,
};

// ============================================================================
// Descriptor-Based Routers & Fused MoE
// ============================================================================

#[inline]
pub fn moe_router_topk(desc: &OnecatMoeRouterDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fused_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fused_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_block128_prefill(
    sess: &Session,
    desc: &OnecatMoeFusedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_fp8_block128_prefill(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_wna16_forward(
    sess: &Session,
    desc: &OnecatMoeWna16Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_wna16_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_gguf_forward(
    sess: &Session,
    desc: &OnecatMoeGgufDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_gguf_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_qpn_prepack(desc: &OnecatMoeNvfp4PrepackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_qpn_prepack(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w13_swiglu(
    desc: &OnecatMoeSkinnyNvfp4W13Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w13_swiglu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_nvfp4_w2(desc: &OnecatMoeSkinnyNvfp4W2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_nvfp4_w2(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_grouped_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4GroupedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_grouped_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_fp16_geglu_forward(
    sess: &Session,
    desc: &OnecatMoeDenseDesc,
    per_expert_scale: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp16_geglu_forward(
            sess.raw(),
            desc,
            per_expert_scale.as_typed_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_nvfp4_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeNvfp4SoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_nvfp4_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_dense_softcap_forward(
    sess: &Session,
    desc: &OnecatMoeDenseSoftcapDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_dense_softcap_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Skinny FP8 QPN8 MoE & Fused Router+SharedUp Plan
// ============================================================================

#[inline]
pub fn moe_fp8_qpn8_prepack(
    src_qweight: DevicePtr,
    dst_qcodes: DeviceMutPtr,
    num_experts: i32,
    n: i32,
    k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_qpn8_prepack(
            src_qweight.as_ptr(),
            dst_qcodes.as_mut_ptr(),
            num_experts,
            n,
            k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_fp8_prescale_f32_to_f16(
    src_scale_inv: DevicePtr,
    dst_scale_f16: DeviceMutPtr,
    count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_fp8_prescale_f32_to_f16(
            src_scale_inv.as_typed_ptr::<f32>(),
            dst_scale_f16.as_mut_ptr(),
            count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w13_silu(desc: &OnecatMoeSkinnyW13Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w13_silu(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused(desc: &OnecatMoeSkinnyW2Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_w2_fused_hcx(
    desc: &OnecatMoeSkinnyW2Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_w2_fused_hcx(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_skinny_fp8_prefill(
    desc: &OnecatMoeSkinnyPrefillDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_skinny_fp8_prefill(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn router_pack_fp16_weights(
    src_rw: DevicePtr,
    dst_rw: DeviceMutPtr,
    src_sw: DevicePtr,
    dst_sw: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_router_pack_fp16_weights(
            src_rw.as_ptr(),
            dst_rw.as_mut_ptr(),
            src_sw.as_ptr(),
            dst_sw.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn moe_router_plan_shared_up(
    desc: &OnecatMoeRouterPlanDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_plan_shared_up(desc, stream) })?;
    Ok(())
}

// ============================================================================
// MXFP4 QPN MoE & SqrtSoftplus Routers
// ============================================================================

#[inline]
pub fn moe_mxfp4_qpn_prepack(
    sess: &Session,
    desc: &OnecatMoeMxfp4PrepackDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_prepack(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_forward_overlap_fp32(
    sess: &Session,
    desc: &OnecatMoeMxfp4ForwardDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_forward_overlap_fp32(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Issue router and experts together. `false` means nothing was enqueued.
/// Record `shared_done` after the shared projection. Keep the tail and all three
/// events alive through graph destruction.
#[inline]
pub fn try_moe_exl3_route_fp32(
    router: &OnecatMoeRouterSqrtSpDesc,
    desc: &OnecatMoeExl3ForwardDesc,
    stream: OnecatStream,
    tail: &Stream,
    fork: &Event,
    done: &Event,
    shared_done: &Event,
) -> Result<bool> {
    // Native edge validation reads this handle. A mismatch must not fall back
    // to the standalone launch with the same invalid descriptor.
    anyhow::ensure!(
        !desc.shared_done_event.is_null() && desc.shared_done_event == shared_done.raw(),
        "EXL3 route requires the borrowed shared completion event"
    );
    // The native entry may decline only before submitting the router. A failed
    // fork, projection or join must abort the call, never trigger a second launch.
    let status = unsafe {
        ffi::onecat_moe_exl3_route_fp32(router, desc, stream, tail.raw(), fork.raw(), done.raw())
    };
    if status == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(status)?;
    Ok(true)
}

/// The kernel joins the optional shared stream before reducing into `output_fp32`.
#[inline]
pub fn moe_exl3_forward_fp32(desc: &OnecatMoeExl3ForwardDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_forward_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_mxfp4_qpn_latent_forward(
    desc: &OnecatMoeMxfp4LatentDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_mxfp4_qpn_latent_forward(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn moe_router_gemv_topk_sqrtsoftplus_fp32(
    desc: &OnecatMoeRouterSqrtSpDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(desc, stream) })?;
    Ok(())
}

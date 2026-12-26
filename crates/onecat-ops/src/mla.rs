// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for MLA indexer, compressor (C2), latent KV cache, and MLA attention.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatC2PoolNormDesc, OnecatDcpMqaKvWriteDesc, OnecatDsaIndexerPrepDesc,
    OnecatKvBlockTransferDesc, OnecatLayerNormDesc, OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc,
    OnecatMlaDcpInt8AttnDesc, OnecatMlaIndexInt8Desc, OnecatMlaIndexPartialDesc,
    OnecatMlaIndexerDesc, OnecatMlaPrepDesc, OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc,
    OnecatMlaTopkCausalDesc, OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc,
    OnecatPagedLatentInt8WriteDesc, OnecatPagedLatentWriteDesc, OnecatRopeTailDesc, OnecatStream,
};
use onecat_sys::{Comm, DeviceBuffer, OnecatStatus, Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn mla_index_score(
    sess: &Session,
    desc: &OnecatMlaIndexerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_mla_index_score(sess.raw(), desc, stream) })?;
    Ok(())
}

pub use onecat_sys::ffi::ONECAT_MLA_ROPE_STEP;

/// Generate exact FP32 window[N,64] and compressed[2,N,64] tables on the
/// same stream as their consumers. The second plane is for C2 offset -1.
#[inline]
pub fn rope_init_step(
    window: &onecat_sys::DeviceBuffer,
    compressed: &onecat_sys::DeviceBuffer,
    positions: &onecat_sys::DeviceBuffer,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    let n = usize::try_from(num_tokens)?;
    anyhow::ensure!(
        n > 0
            && n <= window.len() / 256
            && n <= compressed.len() / 512
            && n <= positions.len() / 4
            && window.as_ptr() != compressed.as_ptr(),
        "invalid MLA step RoPE buffers"
    );
    check(unsafe {
        ffi::onecat_rope_init_step(
            DeviceMutPtr::from_buf(window).as_typed_mut_ptr(),
            DeviceMutPtr::from_buf(compressed).as_typed_mut_ptr(),
            DevicePtr::from_buf(positions).as_typed_ptr(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn rope_init_cache(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    compressed: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_init_cache(
            cos_sin_cache_fp32.as_typed_mut_ptr::<f32>(),
            max_position,
            compressed,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn rope_apply_tail64_fp16(desc: &OnecatRopeTailDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_rope_apply_tail64_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_c2_pool_norm_fp16(desc: &OnecatC2PoolNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_c2_pool_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_c2_save_verify_fp32(
    kv_fp32: DevicePtr,
    score_fp32: DevicePtr,
    hist_fp32: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_c2_save_verify_fp32(
            kv_fp32.as_typed_ptr::<f32>(),
            score_fp32.as_typed_ptr::<f32>(),
            hist_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_c2_commit_accept_fp32(
    hist_fp32: DevicePtr,
    state_slots: DevicePtr,
    accept_idx: DevicePtr,
    partial_state_fp32: DeviceMutPtr,
    num_seqs: i32,
    verify_k: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_c2_commit_accept_fp32(
            hist_fp32.as_typed_ptr::<f32>(),
            state_slots.as_typed_ptr::<i32>(),
            accept_idx.as_typed_ptr::<i32>(),
            partial_state_fp32.as_typed_mut_ptr::<f32>(),
            num_seqs,
            verify_k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_paged_latent_write_fp16(
    desc: &OnecatPagedLatentWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_paged_latent_write_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_score_partial(
    sess: &Session,
    desc: &OnecatMlaIndexPartialDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_partial(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_causal(
    desc: &OnecatMlaTopkCausalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_causal(desc, stream) })?;
    Ok(())
}

/// The source list is live after selection. Only the score arena's unused
/// tail can be borrowed; the preceding owner exchange has finished on stream.
pub fn try_mla_index_topk_parallel_fp32(
    d: &OnecatMlaTopkCausalDesc,
    blocks: Option<&DeviceBuffer>,
    workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<bool> {
    const SCRATCH: usize = 512 << 10;
    let horizon = d.max_comp_len.checked_mul(d.ratio);
    let eligible = matches!(
        horizon,
        Some(65536 | 67584 | 98304 | 131072 | 163840 | 196608 | 229376 | 262144)
    ) || (d.num_rows == 1 && horizon == Some(32768));
    if !matches!(d.num_rows, 1 | 5 | 6)
        || !matches!(d.ratio, 1 | 2)
        || !eligible
        || d.topk != 512
        || d.max_pages_cap < d.max_comp_len
    {
        return Ok(false);
    }
    let rows = d.num_rows as usize;
    let offset = rows * d.max_comp_len as usize * size_of::<f32>();
    if d.scores != workspace.as_ptr() || offset + SCRATCH > workspace.len() {
        return Ok(false);
    }
    let list = match (d.ratio, blocks) {
        (1, Some(buf)) if buf.len() >= rows * 2048 * size_of::<i32>() => {
            DeviceMutPtr::from_buf(buf).as_typed_mut_ptr()
        }
        (2, _) => std::ptr::null_mut(),
        _ => return Ok(false),
    };
    check(unsafe {
        ffi::onecat_attn_mla_index_topk_parallel_fp32(
            d,
            list,
            DeviceMutPtr::from_buf_offset(workspace, offset).as_mut_ptr(),
            SCRATCH,
            stream,
        )
    })?;
    Ok(true)
}

/// Source and subsequent indexers share one [rows,2048] candidate list.
#[inline]
pub fn attn_mla_index_topk_candidates(
    desc: &OnecatMlaTopkCausalDesc,
    blocks: DeviceMutPtr,
    source: bool,
    fp16: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_index_topk_candidates(
            desc,
            blocks.as_typed_mut_ptr::<i32>(),
            source,
            fp16,
            stream,
        )
    })?;
    Ok(())
}

// Reuse the FP32 score arena, not the candidate list. The selector reads
// only the dense prefix. The tail holds the Q exchange, a quarter-width
// local FP32 stripe, and a whole FP32 matrix in rank-major order.
fn owner_extents(rows: usize, width: usize) -> Option<(usize, usize)> {
    let n = rows.checked_mul(width)?;
    let dense = n.checked_mul(size_of::<f32>())?;
    let scratch = (64usize << 10).checked_add(n.checked_mul(5)?)?;
    Some((dense, dense.checked_add(scratch)?))
}

/// Host-only capability check. Vote once per TP group, not during replay.
pub fn mla_index_owner_available(rows: usize, width: usize, capacity: usize) -> bool {
    owner_extents(rows, width).is_some_and(|(_, end)| end <= capacity)
        && unsafe { ffi::onecat_attn_mla_index_owner_available() == 1 }
}

// The scratch base moves with both K and the compressed graph width.
fn owner_scratch(
    score: &OnecatMlaIndexPartialDesc,
    workspace: &DeviceBuffer,
) -> Result<(DeviceMutPtr, usize)> {
    let rows = usize::try_from(score.num_rows)?;
    let width = usize::try_from(score.max_comp_len)?;
    let (offset, end) = owner_extents(rows, width)
        .ok_or_else(|| anyhow::anyhow!("MLA owner workspace overflow"))?;
    anyhow::ensure!(
        matches!(rows, 1 | 5 | 6)
            && width > 0
            && offset.is_multiple_of(16)
            && end <= workspace.len()
            && score.out_scores == workspace.as_mut_ptr(),
        "invalid MLA owner tile or workspace"
    );
    let scratch = DeviceMutPtr::from_buf_offset(workspace, offset);
    Ok((scratch, end - offset))
}

/// Validate the exact launch arguments without enqueuing work. Include this
/// result in the stage's TP vote before any owner warmup.
pub fn mla_index_owner_check(
    comm: &Comm,
    score: &OnecatMlaIndexPartialDesc,
    workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<()> {
    let (scratch, bytes) = owner_scratch(score, workspace)?;
    check(unsafe {
        ffi::onecat_attn_mla_index_owner_check(
            comm.raw(),
            score,
            scratch.as_mut_ptr(),
            bytes,
            stream,
        )
    })?;
    Ok(())
}

/// All ranks have committed to the owner path. Never retry a failed
/// collective as a local score + AllReduce. Selection remains separate.
pub fn mla_index_score_owner_fp32(
    comm: &Comm,
    score: &OnecatMlaIndexPartialDesc,
    workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<()> {
    let (scratch, bytes) = owner_scratch(score, workspace)?;
    check(unsafe {
        ffi::onecat_attn_mla_index_score_owner_fp32(
            comm.raw(),
            score,
            scratch.as_mut_ptr(),
            bytes,
            stream,
        )
    })?;
    Ok(())
}

#[cfg(test)]
#[path = "mla_owner_tests.rs"]
mod owner_tests;

/// Score and reduce the selected FP32 columns of a whole decode or verify tile.
/// All TP ranks commit to this path before warmup. A local decline is fatal.
pub fn mla_index_verify_candidates_fp32(
    comm: &Comm,
    score: &OnecatMlaIndexPartialDesc,
    select: &OnecatMlaTopkCausalDesc,
    blocks: &DeviceBuffer,
    workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<()> {
    let rows = usize::try_from(score.num_rows)?;
    let width = usize::try_from(score.max_comp_len)?;
    anyhow::ensure!(
        select.scores == workspace.as_ptr()
            && score.out_scores == workspace.as_mut_ptr()
            && rows.saturating_mul(width) <= workspace.len() / size_of::<f32>()
            && (rows != 1 || width > 16_384)
            && rows <= blocks.len() / (2048 * size_of::<i32>()),
        "invalid MLA verify score or candidate extent"
    );
    let status = unsafe {
        ffi::onecat_attn_mla_index_verify_candidates_fp32(
            comm.raw(),
            score,
            select,
            DevicePtr::from_buf(blocks).as_typed_ptr(),
            stream,
        )
    };
    check(status)?;
    Ok(())
}

/// Consume an agreed list, reducing only its FP16 scores. `false` means no
/// collective was issued; the caller must run the original dense route.
#[inline]
pub fn try_mla_index_reduce_candidates_fp16(
    comm: &Comm,
    desc: &OnecatMlaTopkCausalDesc,
    blocks: &DeviceBuffer,
    row_start: usize,
    workspace: &DeviceBuffer,
    score_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    const BLOCK_ROW: usize = 2048 * size_of::<i32>();
    let rows = usize::try_from(desc.num_rows)?;
    let width = usize::try_from(desc.max_comp_len)?;
    anyhow::ensure!(
        desc.scores == workspace.as_ptr()
            && rows.saturating_mul(width) <= score_bytes / 2
            && row_start.saturating_add(rows) <= blocks.len() / BLOCK_ROW,
        "invalid MLA dense score or candidate extent"
    );
    let Some(offset) = score_bytes.checked_next_multiple_of(16) else {
        return Ok(false);
    };
    if offset >= workspace.len() {
        return Ok(false);
    }
    let status = unsafe {
        ffi::onecat_attn_mla_index_reduce_candidates_fp16(
            comm.raw(),
            desc,
            DevicePtr::from_buf_offset(blocks, row_start * BLOCK_ROW).as_typed_ptr(),
            DeviceMutPtr::from_buf_offset(workspace, offset).as_mut_ptr(),
            workspace.len() - offset,
            stream,
        )
    };
    if status == OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(status)?;
    Ok(true)
}

#[inline]
pub fn attn_mla_index_score_partial_fp16(
    sess: &Session,
    desc: &OnecatMlaIndexPartialDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_partial_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_causal_fp16(
    desc: &OnecatMlaTopkCausalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_causal_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_fp16(sess: &Session, desc: &OnecatMlaAttnDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Check the session's compute handle and output tail before TP voting and graph warmup.
#[cfg(feature = "mla-reuse11")]
pub fn preload_reuse11(stream: OnecatStream, device: i32, out: &DeviceBuffer) -> Result<bool> {
    onecat_sys::verify_mla_reuse_abi()?;
    if !out.owns_compute_stream(stream) {
        return Ok(false);
    }
    let mut available = false;
    check(unsafe {
        ffi::onecat_attn_mla_reuse_preload(
            out.as_ptr(),
            out.len(),
            device,
            cfg!(feature = "chain13"),
            &mut available,
            stream,
        )
    })?;
    Ok(available)
}

/// Each hit must follow a fill for the same selected history on this stream.
/// The output tail remains exclusive until the last hit, including during replay.
#[cfg(feature = "mla-reuse11")]
pub fn launch_reuse11(
    desc: &OnecatMlaAttnDesc,
    out: &DeviceBuffer,
    fill: bool,
    stream: OnecatStream,
) -> Result<()> {
    anyhow::ensure!(
        matches!(desc.num_tokens, 1 | 5 | 6)
            && desc.out_fp16 == out.as_mut_ptr()
            && out.owns_compute_stream(stream),
        "invalid MLA reuse tile, output or compute stream"
    );
    // The native guard checks all subranges against the actual allocation size.
    check(unsafe { ffi::onecat_attn_mla_reuse_invrope_fp16(desc, out.len(), fill, stream) })?;
    Ok(())
}

/// Project two contiguous QPN8 banks directly into interleaved token rows.
#[cfg(feature = "chain13")]
pub fn grouped13(
    stream: OnecatStream,
    input: &DeviceBuffer,
    codes: DevicePtr,
    scales: DevicePtr,
    out: &DeviceBuffer,
    m: i32,
) -> Result<()> {
    const K: i32 = 4096;
    const N: i32 = 2048;
    anyhow::ensure!(
        matches!(m, 5 | 6)
            && input.len() >= (2 * m * K) as usize * size_of::<u16>()
            && out.len() >= (m * N) as usize * size_of::<u16>()
            && input.as_ptr() != out.as_ptr()
            && input.owns_compute_stream(stream)
            && out.owns_compute_stream(stream),
        "invalid MLA grouped projection buffers or compute stream"
    );
    let desc = ffi::OnecatGemmFp8Desc {
        input: input.as_ptr(),
        weight_codes: codes.as_ptr(),
        weight_scales: scales.as_ptr(),
        output: out.as_mut_ptr(),
        m,
        n: N,
        k: K,
        block_n: 32,
        block_k: 32,
        layout: ffi::OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        ..Default::default()
    };
    // Model preflight checks the weight layout and retains both banks through replay.
    check(unsafe { ffi::onecat_attn_mla_grouped_qpn8(&desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_invrope_fp16(
    sess: &Session,
    desc: &OnecatMlaAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_invrope_fp16(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_prep_fp16(desc: &OnecatMlaPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn kv_block_copy_fp16(
    cache_fp16: DeviceMutPtr,
    src_blocks: DevicePtr,
    dst_blocks: DevicePtr,
    num_pairs: i32,
    elems_per_block: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_kv_block_copy_fp16(
            cache_fp16.as_mut_ptr(),
            src_blocks.as_typed_ptr::<i32>(),
            dst_blocks.as_typed_ptr::<i32>(),
            num_pairs,
            elems_per_block,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_prep_fp16(desc: &OnecatMlaRingPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_ring_prep_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_prep_dcp_ag_fp16(
    comm: &Comm,
    desc: &OnecatMlaRingPrepDesc,
    q_ag_out_fp16: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_ring_prep_dcp_ag_fp16(
            comm.raw(),
            desc,
            q_ag_out_fp16.as_mut_ptr(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_ring_commit_fp16(
    desc: &OnecatMlaRingCommitDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_ring_commit_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_paged_latent_write_int8(
    desc: &OnecatPagedLatentInt8WriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_paged_latent_write_int8(desc, stream) })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct KvBlockCopyBytesArgs {
    pub cache_bytes: DeviceMutPtr,
    pub src_vblocks: DevicePtr,
    pub dst_vblocks: DevicePtr,
    pub num_pairs: i32,
    pub bytes_per_block: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub phys_dummy_block: i32,
}

#[inline]
pub fn kv_block_copy_bytes(args: &KvBlockCopyBytesArgs, stream: OnecatStream) -> Result<()> {
    check(unsafe {
        ffi::onecat_kv_block_copy_bytes(
            args.cache_bytes.as_mut_ptr(),
            args.src_vblocks.as_typed_ptr::<i32>(),
            args.dst_vblocks.as_typed_ptr::<i32>(),
            args.num_pairs,
            args.bytes_per_block,
            args.dcp_size,
            args.dcp_rank,
            args.virtual_dummy_block,
            args.phys_dummy_block,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn kv_block_transfer_bytes(
    desc: &OnecatKvBlockTransferDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_kv_block_transfer_bytes(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_score_int8_dcp(
    sess: &Session,
    desc: &OnecatMlaIndexInt8Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_score_int8_dcp(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_local(
    desc: &OnecatMlaTopkLocalDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_local(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_local_pruned(
    desc: &OnecatMlaTopkLocalDesc,
    blk_max_fp16: DevicePtr,
    blk_max_stride: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_index_topk_local_pruned(
            desc,
            blk_max_fp16.as_ptr(),
            blk_max_stride,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_index_topk_merge(
    desc: &OnecatMlaTopkMergeDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_index_topk_merge(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8(
    sess: &Session,
    desc: &OnecatMlaDcpInt8AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_int8(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8_p2p(
    sess: &Session,
    comm: &Comm,
    desc: &OnecatMlaDcpInt8AttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_int8_p2p(sess.raw(), comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_combine_invrope(
    desc: &OnecatMlaDcpCombineDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_mla_dcp_combine_invrope(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_int8_ll_fused(
    sess: &Session,
    comm: &Comm,
    attn_desc: &OnecatMlaDcpInt8AttnDesc,
    combine_desc: &OnecatMlaDcpCombineDesc,
    precompact_cache_buf: DeviceMutPtr,
    reuse_precompact: bool,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_dcp_int8_ll_fused(
            sess.raw(),
            comm.raw(),
            attn_desc,
            combine_desc,
            precompact_cache_buf.as_mut_ptr(),
            i32::from(reuse_precompact),
            stream,
        )
    })?;
    Ok(())
}

#[derive(Copy, Clone)]
pub struct MlaIdxRopeQwDcpAgArgs {
    pub q_in_fp16: DevicePtr,
    pub x_hidden_fp16: DevicePtr,
    pub weights_proj_fp16: DevicePtr,
    pub cos_sin_cache: DevicePtr,
    pub positions: DevicePtr,
    pub q_ag_out_fp16: DeviceMutPtr,
    pub w_ag_out_fp32: DeviceMutPtr,
    pub num_tokens: i32,
    pub max_position: i32,
    pub weight_scale: f32,
}

#[inline]
pub fn attn_mla_idx_rope_qw_dcp_ag(
    comm: &Comm,
    args: &MlaIdxRopeQwDcpAgArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_idx_rope_qw_dcp_ag(
            comm.raw(),
            args.q_in_fp16.as_ptr(),
            args.x_hidden_fp16.as_ptr(),
            args.weights_proj_fp16.as_ptr(),
            args.cos_sin_cache.as_typed_ptr::<f32>(),
            args.positions.as_typed_ptr::<i32>(),
            args.q_ag_out_fp16.as_mut_ptr(),
            args.w_ag_out_fp32.as_typed_mut_ptr::<f32>(),
            args.num_tokens,
            args.max_position,
            args.weight_scale,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_mla_dcp_ll_all_gather_u64(
    comm: &Comm,
    src_u64: DevicePtr,
    dst_u64: DeviceMutPtr,
    count_u64: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_mla_dcp_ll_all_gather_u64(
            comm.raw(),
            src_u64.as_typed_ptr::<u64>(),
            dst_u64.as_typed_mut_ptr::<u64>(),
            count_u64,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn layernorm_fp16(desc: &OnecatLayerNormDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_layernorm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dsa_indexer_prep_int8(desc: &OnecatDsaIndexerPrepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_dsa_indexer_prep_int8(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn dcp_mqa_kv_write(desc: &OnecatDcpMqaKvWriteDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_dcp_mqa_kv_write(desc, stream) })?;
    Ok(())
}

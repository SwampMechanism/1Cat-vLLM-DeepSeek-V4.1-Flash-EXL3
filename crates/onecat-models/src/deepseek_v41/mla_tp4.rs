// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Target projections using the TP4 variants of the shared TP4/TP8 ABI.
//! The sharded LL sequence is shared by QKV and C2. Only rank-local P2 may
//! fork. No side-stream collective, retry or per-rank fallback after enqueue.

use anyhow::{Context, Result};
use onecat_ops::linear::{
    DenseFp8Qpn8QkvChainArgs, DenseFp16CompressorTp8Args, dense_fp8_qpn8_qkv_chain_tp8_m8,
    dense_fp16_compressor_tp8_m8,
};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::collectives::qpn8;
use super::{CompressorWeights, DSV41_RMS_EPS, DeepseekV41Layer, DeepseekV41Rank};
use crate::deepseek_v41::pair_math;

pub(super) const QKV_MAX: usize = 24;
pub(super) const C2_MAX: usize = 16;

pub(super) fn qkv_rows(m: i32) -> bool {
    (1..=QKV_MAX as i32).contains(&m)
}

pub(super) fn c2_rows(m: i32) -> bool {
    (1..=C2_MAX as i32).contains(&m)
}

// The ABI internally chunks M17..24 at 16, reusing the same scratch.
// Phase 1 has 5 splits of (320 + 128) columns, followed by normalized Q.
pub(super) const QKV_WS: usize =
    (5 * 16 * 448usize).next_multiple_of(64) * size_of::<f32>() + 16 * 1280 * size_of::<u16>();
pub(super) const C2_WS: usize = 5 * C2_MAX * 256 * size_of::<f32>();

#[derive(Default)]
struct Weights {
    qa: (DevicePtr, DevicePtr),
    kv: (DevicePtr, DevicePtr),
    qb: (DevicePtr, DevicePtr),
    norm: DevicePtr,
    index: Option<(DevicePtr, DevicePtr)>,
}

impl Weights {
    fn bind(layer: &DeepseekV41Layer, index: bool) -> Option<Self> {
        Some(Self {
            qa: qpn8(&layer.wq_a, 1280, 5120)?,
            kv: qpn8(&layer.wkv, 512, 5120)?,
            qb: qpn8(&layer.wq_b, 8192, 1280)?,
            norm: layer.q_norm,
            index: if index {
                Some(qpn8(&layer.indexer.as_ref()?.wq_b, 1024, 1280)?)
            } else {
                None
            },
        })
    }
}

// A sampled pair is one logical forward but two physical M5/M6 views. Do
// not change its reduction tree by silently feeding M10/M12 to the ABI.
fn views(m: i32) -> impl Iterator<Item = (usize, i32)> {
    let rows = pair_math::width(m);
    let count: usize = if rows == m { 1 } else { 2 };
    (0..count).map(move |i| (i * rows as usize, rows))
}

impl DeepseekV41Rank {
    fn chain_args(&self, w: &Weights, first: usize, m: i32) -> DenseFp8Qpn8QkvChainArgs {
        let (idx_codes, idx_scales, idx_out_fp16) = match w.index {
            Some((c, s)) => (
                c,
                s,
                DeviceMutPtr::from_buf(&self.d_idx_q).elem_add::<u16>(first * 1024),
            ),
            None => (DevicePtr::null(), DevicePtr::null(), DeviceMutPtr::null()),
        };
        DenseFp8Qpn8QkvChainArgs {
            x_fp16: DevicePtr::from_buf(&self.d_block_in).elem_add::<u16>(first * 5120),
            wqa_codes: w.qa.0,
            wqa_scales: w.qa.1,
            wkv_codes: w.kv.0,
            wkv_scales: w.kv.1,
            q_norm_w_fp16: w.norm,
            wqb_codes: w.qb.0,
            wqb_scales: w.qb.1,
            idx_codes,
            idx_scales,
            q_lat_fp16: DeviceMutPtr::from_buf(&self.d_q_latent).elem_add::<u16>(first * 1280),
            kv_lat_fp16: DeviceMutPtr::from_buf(&self.d_kv_latent).elem_add::<u16>(first * 512),
            q_out_fp16: DeviceMutPtr::from_buf(&self.d_q_full).elem_add::<u16>(first * 8192),
            idx_out_fp16,
            ws_part_fp32: DeviceMutPtr::from_buf(&self.d_workspace),
            ws_bytes: self.d_workspace.len(),
            m,
            block_n: 32,
            block_k: 32,
            norm_eps: DSV41_RMS_EPS,
        }
    }

    /// M0 resolves *both* families before graph capture. This is a module
    /// preload, not a substitute for checking the TP group and its weights.
    pub(super) fn preload_tp4(&self, sess: &Session, tp: &Comm) -> Result<bool> {
        let args = self.chain_args(&Weights::default(), 0, 0);
        match dense_fp8_qpn8_qkv_chain_tp8_m8(sess, tp, &args, sess.compute_stream()) {
            Err(e) if crate::blocks::is_unsupported(&e) => Ok(false),
            result => result.map(|()| true),
        }
    }

    pub(super) fn project_tp4_qkv(
        &self,
        sess: &Session,
        tp: &Comm,
        layer: &DeepseekV41Layer,
        index: bool,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let w = Weights::bind(layer, index).context("TP4 QKV changed after preflight")?;
        for (first, rows) in views(m) {
            let args = self.chain_args(&w, first, rows);
            dense_fp8_qpn8_qkv_chain_tp8_m8(sess, tp, &args, stream)?;
        }
        Ok(())
    }

    // Caller joins the side stream before the indexer or any other workspace
    // user. The only concurrent linear ops are C2 (first C2_WS bytes), C1
    // and index K (FP16, using only the session's own cuBLAS workspace).
    #[cfg(feature = "mla-compressor-overlap")]
    pub(super) fn fork_tp4_qkv(
        &self,
        sess: &Session,
        tp: &Comm,
        layer: &DeepseekV41Layer,
        index: bool,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let w = Weights::bind(layer, index).context("forked QKV changed after preflight")?;
        let mut args = self.chain_args(&w, 0, m);
        anyhow::ensure!(matches!(m, 5 | 6) && args.ws_bytes >= C2_WS + QKV_WS);
        args.ws_part_fp32 = args.ws_part_fp32.byte_add(C2_WS);
        args.ws_bytes = QKV_WS;
        onecat_ops::linear::dense_fp8_qpn8_qkv_chain_sharded_fork(
            sess,
            tp,
            &args,
            stream,
            &self.ev_shared_start,
            self.shared_stream.raw(),
        )
    }

    pub(super) fn project_tp4_c2(
        &self,
        sess: &Session,
        tp: &Comm,
        comp: &CompressorWeights,
        m: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let gate = comp
            .wgate_weight
            .context("TP4 C2 changed after preflight")?;
        for (first, rows) in views(m) {
            let args = DenseFp16CompressorTp8Args {
                x_fp16: DevicePtr::from_buf(&self.d_block_in).elem_add::<u16>(first * 5120),
                wkv_fp16: comp.wkv_weight,
                wgate_fp16: gate,
                out_kv_fp32: DeviceMutPtr::from_buf(&self.d_c2_kv_fp32)
                    .elem_add::<f32>(first * 512),
                out_score_fp32: DeviceMutPtr::from_buf(&self.d_c2_score_fp32)
                    .elem_add::<f32>(first * 512),
                ws_part_fp32: DeviceMutPtr::from_buf(&self.d_workspace),
                ws_bytes: self.d_workspace.len(),
                m: rows,
            };
            dense_fp16_compressor_tp8_m8(sess, tp, &args, stream)?;
        }
        Ok(())
    }
}

#[test]
fn physical_tp4_shapes_and_workspace_match_the_abi() {
    assert_eq!((QKV_WS, C2_WS), (184_320, 81_920));
    for m in [-1, 0, 1, 5, 6, 8, 9, 10, 12, 16, 17, 23, 24, 25, 1024] {
        assert_eq!(qkv_rows(m), (1..=24).contains(&m));
        assert_eq!(c2_rows(m), (1..=16).contains(&m));
        if qkv_rows(m) {
            assert!(views(m).eq([(0, m)]));
        }
    }
    #[cfg(feature = "pp-c4-target")]
    for m in [10, 12] {
        let _scope = pair_math::enter(true, 2, m);
        assert!(views(m).eq([(0, m / 2), (m as usize / 2, m / 2)]));
    }
}

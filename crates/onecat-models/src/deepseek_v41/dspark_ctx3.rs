// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// DSpark5 context-only adaptation of the multi-output QPN8 and three-ring path.
// Modified for Atlas: keep main_proj, TP admission and draft QKV independent.

use anyhow::Result;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatDenseLinearExDesc, OnecatDtype, OnecatQuantLayout, OnecatStream,
    Session, linear, spec,
};

use crate::LinearWeight;
use crate::deepseek_v41::types::{DSPARK_RING_LEN, DSV41_RMS_EPS, DsparkDrafter};
use crate::deepseek_v41::{DeepseekV41Rank, pair_math};

const H: i32 = 5120;
const D: i32 = 512;
static WIDTHS: [i32; 3] = [D; 3];

pub(in crate::deepseek_v41) struct Ctx3 {
    codes: [DevicePtr; 3],
    scales: [DevicePtr; 3],
    count: i32,
    layer_bytes: usize,
    fuse_norm: bool,
}

impl Ctx3 {
    // Admit the sidecar's actual FP8 block32 pack, not arbitrary FP8 weights.
    // All three slices are [M,512] FP16, hence already 256-byte aligned.
    fn new(weights: [LinearWeight; 3], count: i32, workspace: usize) -> Option<Self> {
        if !(1..=512).contains(&count) {
            return None;
        }
        let layer_bytes = count as usize * D as usize * size_of::<u16>();
        if 3 * layer_bytes >= workspace {
            return None;
        }
        let mut codes = [DevicePtr::null(); 3];
        let mut scales = [DevicePtr::null(); 3];
        for (i, weight) in weights.into_iter().enumerate() {
            let LinearWeight::Fp8 {
                codes: c,
                scales: s,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                block_n: 32,
                block_k: 32,
                n: D,
                k: H,
            } = weight
            else {
                return None;
            };
            if c.is_null() || s.is_null() || !(c.as_u64() | s.as_u64()).is_multiple_of(16) {
                return None;
            }
            codes[i] = c;
            scales[i] = s;
        }
        Some(Self {
            codes,
            scales,
            count,
            layer_bytes,
            fuse_norm: count <= 8,
        })
    }

    /// Only the fused RMS kernel leaves d_block_in unnormalized. At boot
    /// also check its three contiguous outputs against the replicated graph.
    #[cfg(feature = "dspark-main-tp4")]
    pub(in crate::deepseek_v41) fn fused_words(&self) -> usize {
        if self.fuse_norm {
            3 * self.layer_bytes / size_of::<u16>()
        } else {
            0
        }
    }

    pub(super) fn commit(
        &self,
        rank: &DeepseekV41Rank,
        ds: &DsparkDrafter,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<()> {
        // The optional TP4 gather has already been reordered into d_block_in
        // on this stream. Its scratch is dead. Reserve all outputs *before*
        // handing the disjoint tail to the dense dispatcher.
        let ws = &rank.d_workspace;
        let scratch = 3 * self.layer_bytes;
        let outputs = [0, 1, 2].map(|i| DeviceMutPtr::from_buf_offset(ws, i * self.layer_bytes));
        let desc = OnecatDenseLinearExDesc {
            a_fp16: rank.d_block_in.as_ptr(),
            w_codes: DevicePtr::slice_as_raw_ptrs(&self.codes),
            w_scales: DevicePtr::slice_as_raw_ptrs(&self.scales),
            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outputs),
            w_n_list: WIDTHS.as_ptr(),
            out_n_list: WIDTHS.as_ptr(),
            workspace: DeviceMutPtr::from_buf_offset(ws, scratch).as_mut_ptr(),
            workspace_bytes: ws.len() - scratch,
            num_weights: 3,
            num_outs: 3,
            m: self.count,
            k: H,
            block_n: 32,
            block_k: 32,
            weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            ..Default::default()
        };
        // Fallback is decided before submission. Never rerun a failed kernel
        // or normalize in place twice inside a partially recorded graph.
        if self.fuse_norm {
            linear::dense_linear_ex_rmsnorm(sess, &desc, ds.main_norm, DSV41_RMS_EPS, stream)?;
        } else {
            rank.normalize_ctx(ds.main_norm, self.count, stream)?;
            linear::dense_linear_ex(sess, &desc, stream)?;
        }
        spec::spec_ctx_prep_ring_3l_fp16(
            &spec::SpecCtxPrepRing3lArgs {
                kv_raw_ptrs: outputs.map(DeviceMutPtr::as_const),
                kv_norm_w_ptrs: [0, 1, 2].map(|i| ds.layers[i].kv_norm),
                ring_ptrs: [0, 1, 2].map(|i| DeviceMutPtr::from_buf(&ds.ctx_rings[i])),
                cos_sin_cache: DevicePtr::from_buf(&rank.window_rope_cache),
                state_slots: DevicePtr::from_buf(&ds.d_ctx_slots),
                positions: DevicePtr::from_buf(&ds.d_ctx_positions),
                count: self.count,
                ring_len: DSPARK_RING_LEN,
                max_position: rank.max_rope_pos,
                norm_eps: DSV41_RMS_EPS,
            },
            stream,
        )
    }
}

impl DeepseekV41Rank {
    pub(in crate::deepseek_v41) fn dspark_ctx3(
        &self,
        ds: &DsparkDrafter,
        count: i32,
    ) -> Option<Ctx3> {
        let [a, b, c] = ds.layers.as_slice() else {
            return None;
        };
        if ds.ctx_rings.len() != 3
            || (self.hidden_size, self.head_dim) != (H, D)
            || pair_math::width(count) != count
            || [
                ds.main_norm,
                DevicePtr::from_buf(&self.d_block_in),
                DevicePtr::from_buf(&self.d_workspace),
            ]
            .iter()
            .any(|p| p.is_null() || !p.as_u64().is_multiple_of(16))
        {
            return None;
        }
        Ctx3::new([a.wkv, b.wkv, c.wkv], count, self.d_workspace.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights() -> [LinearWeight; 3] {
        [0, 1, 2].map(|i| LinearWeight::Fp8 {
            codes: DevicePtr::from_raw_u64(0x1000_0000 + i * 0x400000),
            scales: DevicePtr::from_raw_u64(0x2000_0000 + i * 0x4000),
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            n: D,
            k: H,
            block_n: 32,
            block_k: 32,
        })
    }

    #[test]
    fn ctx3_boundaries_and_disjoint_workspace() {
        for count in [-1, 0, 513, 2048] {
            assert!(Ctx3::new(weights(), count, usize::MAX).is_none());
        }
        for count in [1, 5, 6, 8, 9, 10, 12, 48, 49, 128, 512] {
            let bytes = 3 * count as usize * 1024;
            assert!(Ctx3::new(weights(), count, bytes - 1).is_none());
            assert!(Ctx3::new(weights(), count, bytes).is_none());
            let plan = Ctx3::new(weights(), count, bytes + 256).expect("valid DSpark context");
            assert_eq!(plan.fuse_norm, count <= 8);
            assert_eq!(plan.layer_bytes * 3, bytes);
            assert_eq!(plan.layer_bytes % 256, 0);
            assert_eq!(plan.codes[2].as_u64(), 0x1080_0000);
            assert_eq!(plan.scales[1].as_u64(), 0x2000_4000);
        }
    }

    #[test]
    fn ctx3_requires_three_compatible_projections() {
        for i in 0..3 {
            let mut w = weights();
            if let LinearWeight::Fp8 { n, .. } = &mut w[i] {
                *n = 1024;
            }
            assert!(Ctx3::new(w, 5, usize::MAX).is_none());
            w = weights();
            if let LinearWeight::Fp8 { block_k, .. } = &mut w[i] {
                *block_k = 128;
            }
            assert!(Ctx3::new(w, 6, usize::MAX).is_none());
            w = weights();
            if let LinearWeight::Fp8 { layout, .. } = &mut w[i] {
                *layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32;
            }
            assert!(Ctx3::new(w, 9, usize::MAX).is_none());
        }
    }
}

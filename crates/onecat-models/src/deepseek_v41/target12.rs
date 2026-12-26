// SPDX-License-Identifier: Apache-2.0
//! Target-only PP2/TP4 wo_b. Keep the ordinary LL AllReduce's FP16 boundary
//! before mHC, but issue its three NVLink sends in the QPN8 GEMM epilogue.

use anyhow::{Context, Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommRmsNormDesc,
    OnecatQuantLayout, OnecatStream, Session,
};

use super::DeepseekV41Rank;
use crate::LinearWeight;
use crate::blocks::dense_ops::{DenseLinearExCall, try_forward_dense_linear_ex};
use crate::blocks::{is_unsupported, require_comm};
use crate::pp_timing::{Component, LayerTimer};

#[cfg(test)]
#[path = "target12_tests.rs"]
mod tests;

const H: i32 = 5120;
const K: i32 = 2048;
const MAX_M: usize = 6;

fn eligible_rows(m: i32) -> bool {
    matches!(m, 1 | 5 | 6)
}

// K/16=128 groups and N/32=160 tiles select <0,32,16> for BOTH
// launch_fp8_qpn8_small_m variants. Changing SplitK would change rounding.
fn eligible_weight(w: &LinearWeight) -> bool {
    matches!(
        *w,
        LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n: 32,
            block_k: 32,
            n: H,
            k: K,
        } if !codes.is_null() && codes.as_u64().is_multiple_of(16)
            && !scales.is_null() && scales.as_u64().is_multiple_of(4)
    )
}

fn fits(buf: &DeviceBuffer, cols: i32) -> bool {
    buf.len() >= MAX_M * cols as usize * size_of::<u16>()
        && !buf.as_ptr().is_null()
        && buf.as_ptr().addr().is_multiple_of(16)
}

fn eligible_mailbox(mb: &DirectPushMailbox, rank: usize) -> bool {
    mb.world_size == 4
        && rank < 4
        && mb.rank == rank as i32
        && mb.max_elems >= MAX_M as i64 * i64::from(H)
        && !mb.push_gen.is_null()
        && mb.push_gen.as_u64().is_multiple_of(4)
        && mb
            .slot0
            .iter()
            .chain(&mb.slot1)
            .all(|p| !p.is_null() && p.as_u64().is_multiple_of(16))
}

impl DeepseekV41Rank {
    pub(super) fn target12_push<'a>(
        &self,
        comm: Option<&'a Comm>,
        m: i32,
        stream: OnecatStream,
    ) -> Result<Option<WoBPush<'a>>> {
        // Only common plan and frame facts may bypass the vote. In particular,
        // never decline locally on a prepack miss or buffer capacity mismatch.
        let striped_tp4 = self.mla_layout.is_some() && self.tp_size == 4 && self.pp_size == 2;
        if !striped_tp4 || !eligible_rows(m) {
            return Ok(None);
        }
        let ready = self.hidden_size == H
            && self.wo_a_out_dim == K
            && self.layers.iter().all(|l| eligible_weight(&l.wo_b));
        WoBPush::prepare(
            require_comm(comm, "MLA DirectPush preflight")?,
            self.rank,
            &self.d_o_mid,
            &self.d_block_out_fp16,
            ready,
            m,
            stream,
        )
    }
}

pub(super) struct WoBPush<'a> {
    comm: &'a Comm,
    mailbox: DirectPushMailbox,
    input: DevicePtr,
    recv: OnecatCommRmsNormDesc,
    stream: OnecatStream,
}

impl<'a> WoBPush<'a> {
    // PP workers own one group per stage. Vote once for ALL layers and all
    // three M buckets during eager warmup; graph recording only reads that
    // immutable decision. A stale native library rejects the zero-row probe
    // before a single peer write. Never translate a post-launch error to None.
    fn prepare(
        comm: &'a Comm,
        rank: usize,
        input: &DeviceBuffer,
        output: &DeviceBuffer,
        stage_ready: bool,
        m: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        // The native query checks the whole group's immutable peer table,
        // including all four generation pointers, and the frozen group veto.
        let Some(mailbox) = DirectPushMailbox::query(comm) else {
            return Ok(None);
        };
        let buffers_ready = fits(input, K) && fits(output, H);
        let mailbox_ready = eligible_mailbox(&mailbox, rank);
        let ready = stage_ready && buffers_ready && mailbox_ready;
        let mut recv = OnecatCommRmsNormDesc {
            hidden_inout: if ready {
                output.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            hidden_size: H,
            recv_only: true,
            ..Default::default()
        };
        match ops_comm::push_1stage_rms_norm_fp16(comm, &recv, stream) {
            Err(err) if is_unsupported(&err) => {
                // Only the cold vote returns this status. Subsequent queries
                // see the group veto directly, including during capture.
                if rank == 0 || !ready {
                    tracing::warn!(
                        rank,
                        stage_ready,
                        buffers_ready,
                        mailbox_ready,
                        "wo_b DirectPush declined for TP group; retaining FP16 AllReduce"
                    );
                }
                return Ok(None);
            }
            result => result.context("ordered DirectPush preflight (check SM70 library)")?,
        }
        ensure!(
            ready && eligible_rows(m),
            "invalid admitted wo_b projection"
        );
        recv.num_tokens = m;
        Ok(Some(Self {
            comm,
            mailbox,
            input: DevicePtr::from_buf(input),
            recv,
            stream,
        }))
    }

    pub(super) fn project(
        &self,
        sess: &Session,
        w: &LinearWeight,
        mut timer: Option<&mut LayerTimer>,
    ) -> Result<()> {
        let call = DenseLinearExCall {
            a_fp16: self.input,
            a_k16: DevicePtr::null(),
            weights: &[w],
            outputs: &[(DeviceMutPtr::from_raw(self.recv.hidden_inout), H)],
            out_k16: DeviceMutPtr::null(),
            ba_tail: None,
            dp: Some(&self.mailbox),
            num_tokens: self.recv.num_tokens,
            fuse_silu_mul: false,
            ws_ptr: DeviceMutPtr::null(),
            ws_bytes: 0,
        };
        let (sent, _) = try_forward_dense_linear_ex(sess, &call, self.stream)?;
        ensure!(sent, "admitted wo_b DirectPush producer unavailable");
        if let Some(t) = &mut timer {
            t.begin(Component::AttentionReduce, self.stream);
        }
        let result = ops_comm::push_1stage_rms_norm_fp16(self.comm, &self.recv, self.stream);
        if let Some(t) = timer {
            t.end(self.stream);
        }
        result
    }
}

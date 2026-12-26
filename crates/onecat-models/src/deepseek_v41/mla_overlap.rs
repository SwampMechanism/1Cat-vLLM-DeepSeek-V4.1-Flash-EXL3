// SPDX-License-Identifier: Apache-2.0
//! Sampled B1 target graphs: keep the compressor (including possible FP32-output
//! cuBLAS with the session's compute-only workspace), publication and all TP
//! traffic on compute. Local QKV (or just the sharded chain's rank-local P2)
//! and the private ring may overlap the compressor.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMlaPrepDesc, OnecatStream, Session};
use onecat_ops::{mem, mla};

use super::collectives::qpn8;
use super::{AttentionPass, DeepseekV41Layer, DeepseekV41Rank, IndexQuery, LinearWeight};
use crate::deepseek_v41::types::{CANDIDATE_BLOCKS, linear_forward_fast};

fn source(stage: (usize, usize, usize), id: usize, ratio: i32) -> Option<usize> {
    match (stage, id, ratio) {
        ((0, 0, 20), 2 | 8 | 14, 2) => Some((id - 2) / 6),
        ((1, 20, 40), 20, 1) => Some(0),
        _ => None,
    }
}

fn frame(seqs: i32, m: i32, sampled: bool, verify: bool) -> bool {
    seqs == 1 && matches!(m, 5 | 6) && sampled && verify
}

// Check byte extents, not just pointer inequality. All allocations are fixed
// before warmup. No part of the score tile is borrowed, even on short graphs.
#[derive(Clone, Copy)]
struct Span {
    base: usize,
    end: usize,
}

impl Span {
    fn checked(base: usize, capacity: usize, bytes: usize) -> Option<Self> {
        let end = base.checked_add(bytes)?;
        (base != 0 && base.is_multiple_of(16) && bytes > 0 && bytes <= capacity)
            .then_some(Self { base, end })
    }

    fn of(buf: &DeviceBuffer, bytes: usize) -> Option<Self> {
        Self::checked(buf.as_ptr().addr(), buf.len(), bytes)
    }

    fn separate(self, other: Self) -> bool {
        self.end <= other.base || other.end <= self.base
    }
}

impl DeepseekV41Rank {
    fn overlap_storage(&self, l: &DeepseekV41Layer, rows: usize) -> Option<()> {
        let stage = (self.pp_stage, self.start_layer, self.end_layer);
        let slot = source(stage, l.global_id, l.ratio)?;
        let c = l.compressor.as_ref()?;
        let idx = l.indexer.as_ref()?;
        let layout = self.mla_layout?;
        let LinearWeight::Fp16 {
            weight,
            n: 128,
            k: 512,
        } = idx.wk.as_ref()?
        else {
            return None;
        };
        let aligned = |p: DevicePtr| !p.is_null() && p.as_u64().is_multiple_of(16);
        if layout.packed
            || l.comp_cache_slot != Some(slot)
            || c.comp_cache_slot != slot
            || idx.idx_cache_slot != slot
            || (idx.wq_b.in_features(), idx.wq_b.out_features()) != (1280, 1024)
            || !aligned(c.wkv_weight)
            || !aligned(c.norm_weight)
            || !aligned(*weight)
            || !aligned(l.q_norm)
            || !aligned(l.kv_norm)
        {
            return None;
        }
        qpn8(&l.wq_a, 1280, 5120)?;
        qpn8(&l.wq_b, 8192, 1280)?;
        qpn8(&l.wkv, 512, 5120)?;
        let kv = self.comp_kv_caches.get(slot)?;
        let keys = self.k_idx_caches.get(slot)?;
        // Before the final join, only normalized Q flows back from the side
        // stream. Its two readers (WQB and index Q) may run together.
        let side = [
            Span::of(&self.d_q_latent, rows * 1280 * 2)?,
            Span::of(&self.d_q_full, rows * 8192 * 2)?,
            Span::of(&self.d_kv_latent, rows * 512 * 2)?,
            Span::of(
                self.win_kv_caches.get(l.win_cache_slot)?,
                layout.window_layer_bytes(),
            )?,
        ];
        for (i, a) in side.iter().enumerate() {
            if !side[..i].iter().all(|b| a.separate(*b)) {
                return None;
            }
        }
        let check = |buf: &DeviceBuffer, bytes| {
            let other = Span::of(buf, bytes)?;
            side.iter().all(|s| s.separate(other)).then_some(())
        };
        check(&self.d_block_in, rows * 5120 * 2)?;
        check(&self.d_comp_latent, rows * 512 * 2)?;
        check(&self.d_idx_k, rows * 128 * 2)?;
        check(&self.d_idx_q, rows * 1024 * 2)?;
        check(&self.d_idx_q_weights, rows * 8 * 4)?;
        check(&self.d_idx_topk, rows * 512 * 4)?;
        check(&self.d_workspace, self.d_workspace.len())?;
        check(kv, kv.len())?;
        check(keys, keys.len())?;
        if let Some(buf) = &self.d_idx_candidates {
            check(buf, rows * CANDIDATE_BLOCKS * 4)?;
        }
        if l.ratio == 2 {
            if c.c2_state_slot != Some(slot) || !aligned(c.wgate_weight?) {
                return None;
            }
            check(&self.d_c2_kv_fp32, rows * 512 * 4)?;
            check(&self.d_c2_score_fp32, rows * 512 * 4)?;
            check(self.c2_verify_hists.get(slot)?, rows * 2 * 512 * 4)?;
            check(
                self.c2_partial_states.get(slot)?,
                layout.slots * 2 * 512 * 4,
            )?;
        }
        Some(())
    }

    /// A miss is legal only *before* the fork and changes no collective or
    /// arithmetic. In particular never substitute local QKV for a voted chain.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::deepseek_v41) fn try_overlap_mla(
        &self,
        sess: &Session,
        pass: &AttentionPass<'_>,
        layer: &DeepseekV41Layer,
        seqs: i32,
        max_kv_len: i32,
        prep: &OnecatMlaPrepDesc,
        stream: OnecatStream,
        publish: impl Fn() -> Result<()>,
        mut index: impl FnMut(IndexQuery) -> Result<()>,
    ) -> Result<bool> {
        let m = prep.num_tokens;
        // The voted reuse11 pass requires PP2/TP4, FP16, 20+20, Q=16x512,
        // index=8x128, bound peer stripes and an unpadded prepared B1 frame.
        // Sampled warmup and recording see the same M, never pair_math::width
        // or a live replay length. No new vote: a local miss changes no TP op.
        let sampled = pass.reuse.is_some() && pass.index.sampled && pass.index.b1;
        if layer.compressor.is_none() || !frame(seqs, m, sampled, self.verify_save_c2) {
            return Ok(false);
        }
        #[cfg(feature = "c2-row-prefill")]
        if pass.rows.c2 {
            return Ok(false);
        }
        let side = self.shared_stream.raw();
        let start = &self.ev_shared_start;
        let done = &self.ev_shared_done;
        if !self.step_image_runs.is_empty()
            || prep.max_blocks_per_seq as usize != self.step_io.max_blocks_per_seq_cap
            || !pass.comm.is_some_and(|tp| {
                tp.is_local_p2p()
                    && tp.has_nvlink_p2p()
                    && tp.world_size() == 4
                    && tp.rank() == self.rank as i32
            })
            || stream != sess.compute_stream()
            || !self.d_block_in.owns_compute_stream(stream)
            || side.is_null()
            || side == stream
            || start.raw().is_null()
            || done.raw().is_null()
            || start.raw() == done.raw()
            || self.overlap_storage(layer, m as usize).is_none()
        {
            return Ok(false);
        }

        #[cfg(feature = "tp4-projections")]
        if self.mla_collectives.qkv {
            if self.d_workspace.len() < super::tp4::C2_WS + super::tp4::QKV_WS {
                return Ok(false);
            }
            let tp = self.mla_collectives.bound(pass.comm, stream)?;
            let query = IndexQuery::sharded(layer.indexer.is_some(), layer.ratio, max_kv_len);
            // Same P1, C2 and publication as the serial pass, in exactly that
            // order on compute. P2 produces index Q too: rejoin BEFORE index.
            sharded_schedule(
                || self.fork_tp4_qkv(sess, tp, layer, query == IndexQuery::Projected, m, stream),
                || mla::attn_mla_prep_fp16(prep, side),
                publish,
                || {
                    mem::event_record(done, side)?;
                    mem::stream_wait_event(stream, done)
                },
                || index(query),
            )?;
            return Ok(true);
        }
        #[cfg(not(feature = "tp4-projections"))]
        let _ = max_kv_len;

        // M5/M6 direct QPN8 uses neither the session's cuBLAS scratch nor a
        // packing buffer. Do not call run_mla_qkv_proj here: it would fork WKV
        // onto this same stream and clobber our events. Both branches read X.
        let x = DevicePtr::from_buf(&self.d_block_in);
        let project = |w: &LinearWeight, input, dst: &DeviceBuffer| {
            linear_forward_fast(
                w,
                sess,
                input,
                DeviceMutPtr::from_buf(dst),
                m,
                DeviceMutPtr::null(),
                0,
                side,
            )
        };
        schedule(|step| match step {
            Step::Fork => {
                mem::event_record(start, stream)?;
                mem::stream_wait_event(side, start)
            }
            Step::Latent => {
                project(&layer.wq_a, x, &self.d_q_latent)?;
                self.normalize_q_latent(layer.q_norm, m, side)?;
                mem::event_record(done, side)
            }
            Step::Window => {
                project(
                    &layer.wq_b,
                    DevicePtr::from_buf(&self.d_q_latent),
                    &self.d_q_full,
                )?;
                project(&layer.wkv, x, &self.d_kv_latent)?;
                mla::attn_mla_prep_fp16(prep, side)
            }
            Step::Publish => publish(),
            Step::WaitLatent => mem::stream_wait_event(stream, done),
            Step::Index => index(IndexQuery::NormalizedLatent),
            Step::Join => {
                mem::event_record(done, side)?;
                mem::stream_wait_event(stream, done)
            }
        })?;
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Fork,
    Latent,
    Window,
    Publish,
    WaitLatent,
    Index,
    Join,
}

// Enqueue order, not a host synchronization. The first wait binds the current
// recording of `done` before Join re-records it. Only attention needs full Q
// and the rank-private ring. Always attempt to rejoin even a failed capture;
// neither a partial enqueue nor a failed join permits a retry.
fn schedule(mut submit: impl FnMut(Step) -> Result<()>) -> Result<()> {
    submit(Step::Fork)?;
    let work = (|| {
        submit(Step::Latent)?;
        submit(Step::Window)?;
        submit(Step::Publish)?;
        submit(Step::WaitLatent)?;
        submit(Step::Index)
    })();
    let join = submit(Step::Join);
    work.and(join)
}

#[cfg(feature = "tp4-projections")]
fn sharded_schedule(
    fork: impl FnOnce() -> Result<()>,
    window: impl FnOnce() -> Result<()>,
    publish: impl FnOnce() -> Result<()>,
    join: impl FnOnce() -> Result<()>,
    index: impl FnOnce() -> Result<()>,
) -> Result<()> {
    // The fork may report an error after enqueueing the event wait or P2.
    // Attempt to drain in all cases; never reuse scratch after a failed edge.
    let work = fork().and_then(|()| window()).and_then(|()| publish());
    work.and(join())?;
    index()
}

#[cfg(test)]
#[path = "mla_overlap_tests.rs"]
mod tests;

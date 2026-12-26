// SPDX-License-Identifier: Apache-2.0
//! A forward-local read-through of *selected* FP16 history. No hit state
//! survives the loop; in a graph it is the ordered kernels, not host state,
//! that publish new rows and validity bits on every replay.

use anyhow::{Result, ensure};
use onecat_ops::mla::{self, ONECAT_MLA_ROPE_STEP};
use onecat_ops::{DeviceBuffer, OnecatDtype, OnecatMlaAttnDesc, OnecatStream, Session};
use onecat_plan::{KvCodecKind, ModelFamily, SM70ExecutionPlan};

use super::DeepseekV41Rank;
use super::mla_proj::AttentionPass;
use super::types::{
    DSV41_SLIDING_WINDOW, DeepseekV41Layer, dsv41_is_index_source, dsv41_is_kv_source,
    is_qpn8_direct,
};
use crate::{GraphCaptureDims, LinearWeight, StepInput};

const MAX_M: usize = 6;
const CAP: i32 = 262_144;
const STRIDE: i32 = CAP / 16 + 1;
// The private split borrows the tail of the *dedicated* G3 attention output.
// Combine and both wo_a readers touch only [0, M * OUT_ROW). No other forward
// may use it until the last hit; prefill may overwrite all of it between passes.
const OUT_ROW: usize = 16 * 512 * size_of::<u16>();
const OUT_BYTES: usize = 1024 * OUT_ROW;
const _: () = {
    let rows = 12 << 20;
    let masks = rows + MAX_M * 512 * 512 * size_of::<u16>() + 256;
    assert!(MAX_M * OUT_ROW <= rows);
    assert!(masks + MAX_M * 20 * size_of::<u32>() <= OUT_BYTES);
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Frame {
    rows: i32,
    blocks: i32,
}

impl Frame {
    fn new(d: GraphCaptureDims, decode: bool) -> Option<Self> {
        let m = d.num_tokens;
        (d.num_seqs == 1
            && d.max_q_len == m
            && matches!((decode, m), (true, 1) | (false, 5 | 6))
            && (m..=CAP).contains(&d.max_kv_len)
            && (1..=STRIDE).contains(&d.max_blocks_per_seq)
            && d.max_kv_len <= d.max_blocks_per_seq * 16)
            .then_some(Self {
                rows: m,
                blocks: d.max_blocks_per_seq,
            })
    }
}

// Eager and recording are both single-use, but only recording belongs to a graph.
enum Preparation {
    Eager,
    Warmup,
    Recording,
}

pub(super) struct Stage {
    candidate: bool,
    device: i32,
    stream: OnecatStream,
    first: Option<usize>,
    // Identity only; never dereference or retain a borrow of the TP communicator.
    #[cfg(feature = "ll-post-ffn")]
    ll_post_ffn_comm: Option<usize>,
    #[cfg(feature = "exl3-flow-zip")]
    flow: Option<flow::Tail>,
    prepared: Option<(Frame, Preparation)>,
}

impl Stage {
    pub(super) fn new(plan: &SM70ExecutionPlan, sess: &Session) -> Result<Self> {
        let candidate = plan.model_family == ModelFamily::DeepseekV41
            && plan.tp_size == 4
            && plan.devices.len() == 4
            && plan.pp_size == 2
            && plan.dcp_size == 1
            && !plan.prefill_lane.enabled
            && plan.nvlink_full_mesh
            && plan.max_concurrency == 4
            && plan.prefill_chunk == 1024
            && plan.max_context == CAP as usize
            && plan.block_size == 16
            && plan.kv_codec == KvCodecKind::Fp16
            && plan
                .exl3_partition
                .as_ref()
                .is_some_and(|p| !p.ep && p.split == 20);
        Ok(Self {
            candidate,
            device: sess.device_id(),
            stream: sess.compute_stream(),
            first: None,
            #[cfg(feature = "ll-post-ffn")]
            ll_post_ffn_comm: None,
            #[cfg(feature = "exl3-flow-zip")]
            flow: candidate.then(|| flow::Tail::new(sess)).transpose()?,
            prepared: None,
        })
    }

    pub(super) fn clear(&mut self) {
        self.prepared = None;
    }

    // A graph preparation covers exactly two independent forwards: warmup
    // and recording. Only their horizon may differ from the prepared shape.
    pub(super) fn prepare(
        &mut self,
        dims: GraphCaptureDims,
        decode: bool,
        graph: bool,
        stream: OnecatStream,
    ) {
        let phase = if graph {
            Preparation::Warmup
        } else {
            Preparation::Eager
        };
        self.prepared = Frame::new(dims, decode)
            .filter(|_| stream == self.stream)
            .map(|f| (f, phase));
    }

    pub(super) fn begin(
        &mut self,
        dims: GraphCaptureDims,
        verify: bool,
        full_pp: bool,
        stream: OnecatStream,
    ) -> Option<Pass> {
        let (frame, phase) = self.prepared.take()?;
        let next = self.first?;
        if !full_pp || stream != self.stream || Frame::new(dims, !verify)? != frame {
            return None;
        }
        if matches!(phase, Preparation::Warmup) {
            self.prepared = Some((frame, Preparation::Recording));
        }
        Some(Pass {
            #[cfg(feature = "exl3-flow-zip")]
            verify_capture: verify && matches!(phase, Preparation::Warmup | Preparation::Recording),
            frame,
            next,
            stream,
            filled: None,
        })
    }

    #[cfg(feature = "ll-post-ffn")]
    pub(super) fn bind_ll_post_ffn(
        &mut self,
        stage: usize,
        rank: usize,
        votes: [Option<usize>; 4],
    ) {
        let ready = self.first.is_some() && votes.iter().all(Option::is_some);
        self.ll_post_ffn_comm = if ready { votes[rank] } else { None };
        if rank == 0 {
            let votes = votes.map(|v| v.is_some());
            tracing::info!(stage, ?votes, ready, "LL post-FFN TP4 preflight");
        }
    }

    // After bind_mla, before graph warmup on BOTH stages. M=0 preloads the
    // LL templates without submitting a collective or advancing its parity.
    // It is not an admission probe: warmup must still run the real M5/M6 path.
    #[cfg(feature = "ll-pp-boundary")]
    pub(super) fn preload_ll_pp_boundary(&self, comm: Option<&onecat_ops::Comm>) -> Result<()> {
        let Some(bound) = self.ll_post_ffn_comm else {
            return Ok(());
        };
        let tp = crate::blocks::require_comm(comm, "LL boundary preload")?;
        ensure!(
            tp.raw().addr() == bound
                && tp.is_local_p2p()
                && tp.world_size() == 4
                && tp.has_nvlink_p2p(),
            "LL boundary preload requires the voted TP4 group"
        );
        onecat_ops::mhc::comm_ll_ar_mhc_transition_fp32(tp, &Default::default(), self.stream)
    }

    #[cfg(feature = "ll-post-ffn")]
    pub(super) fn ll_post_ffn(
        &self,
        dims: GraphCaptureDims,
        verify: bool,
        full_pp: bool,
        attention: &AttentionPass<'_>,
    ) -> Result<bool> {
        let Some(bound) = self.ll_post_ffn_comm else {
            return Ok(false);
        };
        // Frame(false) requires one unpadded sequence, M == Q == 5 or 6.
        // Only common frame facts can decline. A changed local binding is an
        // error, never permission to enqueue a different collective on one GPU.
        if !verify || !full_pp || Frame::new(dims, false).is_none() {
            return Ok(false);
        }
        ensure!(
            attention.reuse.is_some() && attention.comm.is_some_and(|c| c.raw().addr() == bound),
            "LL post-FFN requires the prepared reuse11 pass and its voted TP group"
        );
        Ok(true)
    }

    pub(super) fn replay(
        &mut self,
        input: &StepInput,
        bucket: usize,
        width: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.clear();
        if self.first.is_some() && bucket == 1 && matches!(width, 1 | 5 | 6) {
            // There is no fallback *inside* an instantiated graph. Refuse a
            // malformed key/input pair before H2D or the existing PP gate.
            ensure!(
                stream == self.stream
                    && input.is_pure_decode == (width == 1)
                    && input.num_seqs == 1
                    && input.num_tokens == width as i32
                    && input.max_q_len == input.num_tokens,
                "reuse11 replay must be an unpadded B1 target"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Binding {
    ratio: i32,
    bank: Option<usize>,
    writer: Option<usize>,
    index: Option<usize>,
}

impl Binding {
    fn expected(id: usize) -> Option<Self> {
        let (ratio, bank) = match id {
            0 | 1 => (0, None),
            2..=7 => (2, Some(0)),
            8..=13 => (2, Some(1)),
            14..=19 => (2, Some(2)),
            20..=39 => (1, Some(0)),
            _ => return None,
        };
        Some(Self {
            ratio,
            bank,
            writer: bank.filter(|_| dsv41_is_kv_source(id)),
            index: bank.filter(|_| dsv41_is_index_source(id)),
        })
    }

    fn actual(layer: &DeepseekV41Layer) -> Self {
        Self {
            ratio: layer.ratio,
            bank: layer.comp_cache_slot,
            writer: layer.compressor.as_ref().map(|c| c.comp_cache_slot),
            index: layer.indexer.as_ref().map(|i| i.idx_cache_slot),
        }
    }
}

#[cfg(feature = "exl3-flow-zip")]
mod flow;

fn fits(b: &DeviceBuffer, bytes: usize) -> bool {
    b.len() >= bytes && !b.as_ptr().is_null() && b.as_ptr().addr().is_multiple_of(16)
}

impl DeepseekV41Rank {
    // Prepack changes the code layout in place. Validate both contiguous banks
    // and their FP32 scale extents, not just the derived block dimensions.
    fn reuse_wo_a_ready(&self, layer: &DeepseekV41Layer) -> bool {
        let LinearWeight::Fp8 {
            codes,
            scales,
            n: 2048,
            k: 4096,
            block_n: 32,
            block_k: 32,
            ..
        } = layer.wo_a
        else {
            return false;
        };
        let prefix = format!("layers.{}.attn.wo_a", layer.global_id);
        is_qpn8_direct(&layer.wo_a, MAX_M as i32)
            && !codes.is_null()
            && codes.as_u64().is_multiple_of(16)
            && !scales.is_null()
            && scales.as_u64().is_multiple_of(4)
            && self
                ._arena
                .get_opt(&format!("{prefix}.weight"))
                .is_some_and(|(t, p)| {
                    p == codes.as_ptr()
                        && t.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3
                        && t.shape == [2048, 4096]
                        && t.nbytes == 2048 * 4096
                })
            && self
                ._arena
                .get_opt(&format!("{prefix}.weight_scale_inv"))
                .is_some_and(|(t, p)| {
                    p == scales.as_ptr()
                        && t.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                        && t.shape == [64, 128]
                        && t.nbytes == 64 * 128 * 4
                })
    }

    // Executed after layer binding and prepack. A veto on any layer or any
    // rank disables the entire stage, before the first graph warmup.
    pub(super) fn reuse_vote(&self) -> Result<bool> {
        let Some(layout) = self.mla_layout else {
            return Ok(false);
        };
        let ratios: &[i32] = match (self.pp_stage, self.start_layer, self.end_layer) {
            (0, 0, 20) if self.max_rope_pos == ONECAT_MLA_ROPE_STEP => &[2, 2, 2],
            (1, 20, 40) if self.max_rope_pos == CAP => &[1],
            _ => return Ok(false),
        };
        let io = &self.step_io;
        // PP0 generates both the current and preceding compressed RoPE rows;
        // PP1 has the absolute table. Extra G3 checkpoints follow the active ring.
        let rope_rows = if self.max_rope_pos == ONECAT_MLA_ROPE_STEP {
            2 * MAX_M
        } else {
            CAP as usize
        };
        let ready = self.reuse.candidate
            && self.rank < 4
            && self.layers.len() == 20
            && self.pp_external_io
            && self.can_capture_short_decode()
            && !layout.packed
            && (layout.slots, layout.stride) == (5, 1152)
            && (io.max_batch, io.max_step_tokens) == (4, 1024)
            && io.max_blocks_per_seq_cap == STRIDE as usize
            && self.comp_cache_ratios == ratios
            && self.comp_kv_caches.len() == ratios.len()
            && self.k_idx_caches.len() == ratios.len()
            && self.import_kv_source.is_none()
            && self.export_kv_source.is_none()
            && !self.import_topk
            && !self.export_topk
            && (self.local_q_heads, self.head_dim, self.q_lora_rank) == (16, 512, 1280)
            && (self.local_idx_heads, self.idx_dim, self.idx_topk) == (8, 128, 512)
            && (self.local_o_groups, self.wo_a_in_dim, self.wo_a_out_dim) == (2, 4096, 2048)
            && (self.o_lora_rank, self.hc_count, DSV41_SLIDING_WINDOW) == (1024, 4, 128)
            && self.d_attn_out.len() == OUT_BYTES
            && fits(&self.d_attn_out, OUT_BYTES)
            && fits(&self.d_o_mid, MAX_M * 2048 * 2)
            && self.d_o_mid.owns_compute_stream(self.reuse.stream)
            && self.d_attn_out.as_ptr() != self.d_o_mid.as_ptr()
            && fits(&self.compressed_rope_cache, rope_rows * 256)
            && fits(&self.d_q_full, MAX_M * OUT_ROW)
            && fits(&self.d_idx_topk, MAX_M * 512 * 4)
            && fits(&self.d_workspace, MAX_M * 20 * 16 * (512 * 2 + 8))
            && fits(&io.d_positions, MAX_M * 4)
            && fits(&io.d_token_to_seq, MAX_M * 4)
            && fits(&io.d_state_slots, 4)
            && fits(&io.d_block_table, STRIDE as usize * 4)
            && self.win_kv_caches.len() == 20
            && self.layers.iter().enumerate().all(|(i, l)| {
                let key = format!("layers.{}.attn.attn_sink", l.global_id);
                l.global_id == self.start_layer + i
                    && Binding::expected(l.global_id) == Some(Binding::actual(l))
                    && l.win_cache_slot == i
                    && fits(&self.win_kv_caches[i], layout.window_layer_bytes())
                    && !l.attn_sink.is_null()
                    && l.attn_sink.as_u64().is_multiple_of(4)
                    && self._arena.get_opt(&key).is_some_and(|(t, p)| {
                        t.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                            && t.shape == [16]
                            && t.nbytes >= 64
                            && p == l.attn_sink.as_ptr()
                    })
                    && l.wq_b.out_features() == 8192
                    && l.wkv.out_features() == 512
                    && self.reuse_wo_a_ready(l)
                    && l.indexer.as_ref().is_none_or(|idx| {
                        idx.wq_b.out_features() == 1024
                            && (l.compressor.is_none() || idx.wk.is_some())
                    })
            });
        if !ready {
            return Ok(false);
        }
        mla::preload_reuse11(self.reuse.stream, self.reuse.device, &self.d_attn_out)
    }

    // publish_mla already checked local TP4 NVLink. reuse_vote covers the 20+20
    // T23 plan, EXL3, H=5120, HC=4 and can_bound_sampled_verify (FP32 LL input).
    // Vote separately on the transition storage and identical Engram schedule:
    // a veto must not change MLA or ordinary M1 on any rank.
    #[cfg(feature = "ll-post-ffn")]
    pub(super) fn ll_post_ffn_vote(&self) -> bool {
        const ELEMS: usize = MAX_M * 5120;
        let aligned = |p: onecat_ops::DevicePtr, n| !p.is_null() && p.as_u64().is_multiple_of(n);
        let offset = self.step_io.max_step_tokens * size_of::<f32>();
        fits(&self.d_block_out_fp32, ELEMS * 4)
            && self.d_block_out_fp32.owns_compute_stream(self.reuse.stream)
            && fits(&self.d_hidden_fp32, ELEMS * 4 * 4)
            && fits(&self.d_moe_out_fp32, ELEMS * 4)
            && fits(&self.d_block_in, ELEMS * 2)
            && fits(&self.d_pre_a, MAX_M * 4 * 4)
            && fits(&self.d_pre_b, MAX_M * 4 * 4)
            && fits(&self.d_post_fp32, MAX_M * 4 * 4)
            && fits(&self.d_comb_fp32, MAX_M * 16 * 4)
            && offset.is_multiple_of(16)
            && fits(&self.d_hc_mixes_ws, offset + MAX_M * 26 * 80 * 4)
            && self.layers.iter().all(|l| {
                l.engram.is_some() == super::types::dsv41_engram_channel(l.global_id).is_some()
                    && aligned(l.attn_norm, 16)
                    && aligned(l.hc_attn.fn_weight, 16)
                    && aligned(l.hc_attn.base, 4)
                    && aligned(l.hc_attn.scale, 4)
            })
    }

    pub(super) fn bind_reuse(&mut self, votes: [bool; 4]) -> Result<()> {
        // bind_mla has already validated the same peer arrays on every rank.
        let ready = votes == [true; 4];
        if ready {
            ensure!(
                self.mla_views.len() == self.comp_cache_ratios.len()
                    && self.mla_views.iter().enumerate().all(|(i, pair)| {
                        let banks = [&self.comp_kv_caches[i], &self.k_idx_caches[i]];
                        pair.iter().zip(banks).all(|(h, b)| {
                            h.shards == 4
                                && h.packed == 0
                                && h.rank == self.rank as i32
                                && h.blocks > 0
                                && h.blocks as usize == self.usable_kv_blocks
                                && h.peers[self.rank] == b.as_ptr().addr() as u64
                        })
                    }),
                "reuse11 inconsistent bound history"
            );
        }
        self.reuse.first = ready.then_some(self.start_layer);
        if self.rank == 0 {
            tracing::info!(
                stage = self.pp_stage,
                ?votes,
                ready,
                plan_eligible = self.reuse.candidate,
                attn_out_bytes = self.d_attn_out.len(),
                grouped13_k5_k6 = ready && cfg!(feature = "chain13"),
                "reuse11 TP4 preflight"
            );
        }
        Ok(())
    }
}

// Compare everything that determines an ordinal's validity and backing row.
// Q, sink and ring base are purposely different. The stable top-k pointer
// alone is never proof: the checked writer schedule supplies the generation.
fn same_history(a: &OnecatMlaAttnDesc, b: &OnecatMlaAttnDesc) -> bool {
    a.comp_cache_fp16 == b.comp_cache_fp16
        && a.history.peers == b.history.peers
        && a.history.shards == b.history.shards
        && a.history.rank == b.history.rank
        && a.history.blocks == b.history.blocks
        && a.history.packed == b.history.packed
        && a.window.state_slots == b.window.state_slots
        && a.window.slots == b.window.slots
        && a.window.stride == b.window.stride
        && a.positions == b.positions
        && a.token_to_seq == b.token_to_seq
        && a.block_table == b.block_table
        && a.topk_indices == b.topk_indices
        && a.max_position == b.max_position
        && a.num_q_heads == b.num_q_heads
        && a.head_dim == b.head_dim
        && a.max_blocks_per_seq == b.max_blocks_per_seq
        && a.block_size == b.block_size
        && a.num_tokens == b.num_tokens
        && a.ratio == b.ratio
        && a.window_size == b.window_size
        && a.topk == b.topk
        && a.out_fp16 == b.out_fp16
}

pub(super) struct Pass {
    #[cfg(feature = "exl3-flow-zip")]
    verify_capture: bool,
    frame: Frame,
    next: usize,
    stream: OnecatStream,
    filled: Option<(usize, OnecatMlaAttnDesc)>,
}

// In particular L24 cannot consume L20's rows even with identical pointers.
fn action(
    id: usize,
    index: bool,
    filled: Option<&(usize, OnecatMlaAttnDesc)>,
    d: &OnecatMlaAttnDesc,
) -> Result<bool> {
    let source = match id {
        2..=19 => id - (id - 2) % 6,
        20..=39 => id - (id - 20) % 4,
        _ => anyhow::bail!("invalid reuse11 layer {id}"),
    };
    ensure!(
        index == (id == source)
            && (index || filled.is_some_and(|(i, a)| *i == source && same_history(a, d))),
        "reuse11 missing matching fill at layer {id}"
    );
    Ok(index)
}

// This hook receives exactly the descriptor built for ordinary invrope, after
// the original compressor, publication fence and any successful indexer.
pub(super) fn attention(
    pass: &mut AttentionPass<'_>,
    layer: &DeepseekV41Layer,
    out: &DeviceBuffer,
) -> impl FnOnce(&Session, &OnecatMlaAttnDesc, OnecatStream) -> Result<()> {
    move |sess, d, stream| {
        let Some(p) = &mut pass.reuse else {
            return mla::attn_mla_invrope_fp16(sess, d, stream);
        };
        let id = layer.global_id;
        ensure!(
            id == p.next
                && stream == p.stream
                && p.frame.rows == d.num_tokens
                && p.frame.blocks == d.max_blocks_per_seq
                && Binding::expected(id) == Some(Binding::actual(layer)),
            "reuse11 schedule changed at layer {id}"
        );
        p.next += 1;
        if id < 2 {
            return mla::attn_mla_invrope_fp16(sess, d, stream);
        }
        let fill = action(id, layer.indexer.is_some(), p.filled.as_ref(), d)?;
        // No per-layer fallback, including after partial enqueue or capture failure.
        mla::launch_reuse11(d, out, fill, stream)?;
        if fill {
            p.filled = Some((id, *d));
            pass.paths.reuse11_fill += 1;
        } else {
            pass.paths.reuse11_hit += 1;
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "ll-pp-boundary"))]
#[test]
fn boundary_preload_obeys_the_stage_vote() {
    // No native call: the voted handle is an identity, not a usable Comm.
    for (stage, first) in [(0, 0), (1, 20)] {
        let mut s = Stage {
            candidate: true,
            device: 0,
            stream: OnecatStream::null(),
            first: Some(first),
            ll_post_ffn_comm: None,
            #[cfg(feature = "exl3-flow-zip")]
            flow: None,
            prepared: None,
        };
        let mut votes = [Some(1), Some(2), Some(3), Some(4)];
        s.bind_ll_post_ffn(stage, 0, votes);
        assert!(s.preload_ll_pp_boundary(None).is_err());
        votes[3] = None;
        s.bind_ll_post_ffn(stage, 0, votes);
        assert!(s.preload_ll_pp_boundary(None).is_ok());
    }
}

#[cfg(test)]
mod tests;

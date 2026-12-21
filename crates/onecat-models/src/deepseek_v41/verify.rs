// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 6-token speculative verify capture/replay, C2 rollback, & KV block copy.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatMlaIndexPartialDesc, OnecatStream, Session};

use crate::{GraphCaptureDims, StepInput};

use super::DeepseekV41Rank;
use super::types::{
    CANDIDATE_BLOCKS, CANDIDATE_SOURCE, DSPARK_VERIFY_K, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES,
};

const C2_ROW_BYTES: usize = 2 * 512 * size_of::<f32>();
const FIRST_LONG_OWNER: i32 = 131_072;

/// Only produced by the ordinary graph preflight. No persistent verify flags.
#[derive(Clone, Copy, Debug)]
pub struct B1DecodePlan {
    pub(super) owner: bool,
}

#[cfg(feature = "mla-medium-owner")]
#[path = "medium_owner.rs"]
mod medium_owner;

#[derive(Default)]
pub(super) struct VerifyOwner {
    long: bool,
    #[cfg(feature = "mla-medium-owner")]
    medium: medium_owner::Admission,
}

impl VerifyOwner {
    #[cfg(not(feature = "mla-medium-owner"))]
    pub(super) fn enabled(&self, _: GraphCaptureDims, _: usize) -> bool {
        self.long
    }

    #[cfg(feature = "mla-medium-owner")]
    pub(super) fn enabled(&self, d: GraphCaptureDims, table_stride: usize) -> bool {
        if d.max_kv_len >= FIRST_LONG_OWNER {
            self.long
        } else {
            self.medium.enabled(d, table_stride)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LongIndex {
    Dense,
    Source,
    Consumer,
}

/// Classify a whole tile, never an individual chunk or a replay position.
/// In particular, C2 columns are half the token horizon.
pub(super) fn long_index(
    bounded_b1: bool,
    layer: usize,
    ratio: i32,
    rows: i32,
    columns: i32,
    graph_horizon: i32,
) -> LongIndex {
    if !bounded_b1 || !matches!(rows, 1 | 5 | 6) {
        return LongIndex::Dense;
    }
    let horizon = columns.checked_mul(ratio);
    let medium = matches!(horizon, Some(32_768 | 65_536 | 67_584 | 98_304));
    let long = matches!(
        horizon,
        Some(FIRST_LONG_OWNER | 163_840 | 196_608 | 229_376 | 262_144)
    ) || (rows == 1 && medium);
    // A short M5 C2 stripe can be padded to 16384 columns. Only the actual
    // H=32768 graph, not that padded stripe, is a measured medium tile.
    let source = if cfg!(feature = "mla-medium-owner")
        && matches!(rows, 5 | 6)
        && graph_horizon < FIRST_LONG_OWNER
    {
        medium && horizon == Some(graph_horizon)
    } else {
        long
    };
    match (layer, ratio) {
        (2 | 8 | 14, 2) | (CANDIDATE_SOURCE, 1) if source => LongIndex::Source,
        (24 | 28 | 32 | 36, 1) if long || columns == 98_304 => LongIndex::Consumer,
        _ => LongIndex::Dense,
    }
}

// Preflight precisely the rows and widths this graph family can dispatch.
fn owner_tiles_ready(
    layer: usize,
    mut score: OnecatMlaIndexPartialDesc,
    horizons: &[i32],
    rows: &[i32],
    mut check: impl FnMut(&OnecatMlaIndexPartialDesc) -> Result<()>,
) -> bool {
    let mut checked = false;
    for &horizon in horizons {
        // Eligible tiers are unpadded and divisible by both source ratios.
        let Some(width) = horizon.checked_div(score.ratio) else {
            return false;
        };
        for &k in rows {
            if long_index(true, layer, score.ratio, k, width, horizon) != LongIndex::Source {
                continue;
            }
            score.num_rows = k;
            score.max_comp_len = width;
            if let Err(error) = check(&score) {
                tracing::warn!(
                    rank = score.history.rank,
                    layer,
                    k,
                    width,
                    %error,
                    "declining MLA owner scoring before warmup"
                );
                return false;
            }
            checked = true;
        }
    }
    checked
}

// Verify scratch is tightly packed at the producing K. Slot history always
// has six rows: a later commit can ride a frame of a different width.
fn c2_snapshot(row: usize, slot: usize, k: usize) -> (usize, usize, usize) {
    (
        row * k * C2_ROW_BYTES,
        slot * DSPARK_VERIFY_K * C2_ROW_BYTES,
        k.min(DSPARK_VERIFY_K) * C2_ROW_BYTES,
    )
}

impl DeepseekV41Rank {
    pub(super) fn reset_c2_slots(&self, slots: &[i32], stream: OnecatStream) -> Result<()> {
        if slots.is_empty() || (self.c2_partial_states.is_empty() && self.dspark.is_none()) {
            return Ok(());
        }
        let slot_bytes = 2 * 512 * 4;
        for &slot in slots {
            if slot < 0 || slot >= self.dummy_state_slot {
                continue;
            }
            // The draft-only PP stage may have no C2 buffers. Clear its
            // previous tenant even on a prefix hit or after preemption.
            if let Some(draft) = &self.dspark {
                let ring_bytes = super::types::DSPARK_RING_LEN as usize * 512 * 2;
                for ring in &draft.ctx_rings {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(ring, slot as usize * ring_bytes),
                        0,
                        ring_bytes,
                        stream,
                    )?;
                }
            }
            let off = (slot as usize) * slot_bytes;
            for buf in &self.c2_partial_states {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(buf, off),
                    0,
                    slot_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// B1 K5 and K6 must each fit one FP32 score tile, even at full horizon.
    /// The captured table stride is *not* the replay H2D prefix length. PP2
    /// establishes TP4 P2P before voting on this predicate on every rank.
    pub fn can_bound_sampled_verify(&self) -> bool {
        self.pp_size == 2
            && self.tp_size == 4
            && self.mla_layout.is_some()
            && self.standalone_idx_scores.is_none()
            && self.graph_max_kv_len == 262_144
            && self.block_size == 16
            && self.step_io.max_blocks_per_seq_cap >= 262_144 / 16
            && self.step_io.max_pad_tokens.min(self.step_io.max_step_tokens) >= DSPARK_VERIFY_K
            // MoE FP32 LL: 100/120 KiB, both complete uint4 packets.
            // The indexer's FP32 count is the exact score tile, also for B1.
            && self.hidden_size == 5120
            && self.d_block_out_fp32.as_ptr().addr().is_multiple_of(16)
            && self.d_block_out_fp32.len() >= DSPARK_VERIFY_K * 5120 * size_of::<f32>()
            && self.d_block_out_fp16.as_ptr().addr().is_multiple_of(16)
            && self.d_block_out_fp16.len() >= DSPARK_VERIFY_K * 5120 * size_of::<u16>()
            && self
                .layers
                .iter()
                .all(|l| l.indexer.is_none() || matches!(l.ratio, 1 | 2))
            && self.idx_score_chunk_rows >= DSPARK_VERIFY_K
            && self.idx_score_bytes.min(self.d_workspace.len())
                >= DSPARK_VERIFY_K * self.graph_max_kv_len as usize * size_of::<f32>()
            && self.d_workspace.as_ptr().addr().is_multiple_of(16)
    }

    // Mirror run_mla_indexer's whole-tile (row_start = 0) descriptor. Capture
    // shortens max_kv_len, never the allocated block-table stride or buffers.
    fn owner_source_score(&self, id: usize, ratio: i32) -> Option<OnecatMlaIndexPartialDesc> {
        let layer = self.layers.get(id.checked_sub(self.start_layer)?)?;
        let slot = layer.indexer.as_ref()?.idx_cache_slot;
        let history = self.mla_history(slot, true).ok()?;
        if layer.global_id != id
            || layer.ratio != ratio
            || history.shards != 4
            || history.rank != self.rank as i32
            || history.packed != 0
        {
            return None;
        }
        Some(OnecatMlaIndexPartialDesc {
            q_idx_fp16: self.d_idx_q.as_ptr(),
            k_idx_cache_fp16: self.k_idx_caches.get(slot)?.as_ptr(),
            history,
            q_weights_fp32: DevicePtr::from_buf(&self.d_idx_q_weights).as_typed_ptr(),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr(),
            token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq).as_typed_ptr(),
            positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr(),
            out_scores: self.d_workspace.as_mut_ptr(),
            idx_heads: self.local_idx_heads,
            page_size_comp: self.block_size / ratio,
            max_blocks_per_seq: self.step_io.max_blocks_per_seq_cap.try_into().ok()?,
            ratio,
            num_rows: 0,
            max_comp_len: 0,
        })
    }

    pub const B1_HORIZONS: &'static [i32] = &[
        512, 1024, 32_768, 65_536, 67_584, 98_304, 131_072, 163_840, 196_608, 229_376, 262_144,
    ];

    /// PP stage TP is local P2P. Check the dense fallback, parallel scratch,
    /// striped sources and compact list before the first optional collective.
    pub fn preflight_b1_decode(
        &self,
        comm: Option<&Comm>,
        stream: OnecatStream,
        request_owner: bool,
        mut all: impl FnMut(bool) -> bool,
    ) -> Option<B1DecodePlan> {
        let (sources, ratio) = self.owner_sources();
        let ready = comm.is_some_and(|c| {
            c.has_nvlink_p2p() && c.world_size() == 4 && c.rank() == self.rank as i32
        }) && self.mla_layout.is_some_and(|layout| !layout.packed)
            && self.can_bound_sampled_verify()
            && self.idx_topk == 512
            && self.local_idx_heads == 8
            && self.idx_dim == 128
            && !sources.is_empty()
            && sources
                .iter()
                .all(|&id| self.owner_source_score(id, ratio).is_some())
            && (self.pp_stage == 0 || self.compact_ready());
        if !all(ready) {
            return None;
        }
        let owner = request_owner && all(self.owner_ready(comm, stream, Self::B1_HORIZONS, &[1]));
        Some(B1DecodePlan { owner })
    }

    fn owner_sources(&self) -> (&'static [usize], i32) {
        match (self.pp_stage, self.stage_layer_range()) {
            (0, (0, CANDIDATE_SOURCE)) => (&[2, 8, 14], 2),
            (1, (CANDIDATE_SOURCE, 40)) => (&[CANDIDATE_SOURCE], 1),
            _ => (&[], 1),
        }
    }

    fn owner_ready(
        &self,
        comm: Option<&Comm>,
        stream: OnecatStream,
        horizons: &[i32],
        rows: &[i32],
    ) -> bool {
        let (sources, ratio) = self.owner_sources();
        !sources.is_empty()
            && self.can_bound_sampled_verify()
            && self.idx_topk == 512
            && self.local_idx_heads == 8
            && self.idx_dim == 128
            && ops_mla::mla_index_owner_available(
                rows.iter().copied().max().unwrap_or(0) as usize,
                (self.graph_max_kv_len / ratio) as usize,
                self.idx_score_bytes.min(self.d_workspace.len()),
            )
            && sources.iter().all(|&id| {
                let (Some(comm), Some(score)) = (comm, self.owner_source_score(id, ratio)) else {
                    return false;
                };
                owner_tiles_ready(id, score, horizons, rows, |tile| {
                    ops_mla::mla_index_owner_check(comm, tile, &self.d_workspace, stream)
                })
            })
    }

    /// Keep the original long vote independent of optional medium checks.
    /// All votes finish before any graph warmup, including on local failure.
    pub fn configure_owner_verify(
        &mut self,
        comm: Option<&Comm>,
        stream: OnecatStream,
        horizons: &[i32],
        #[cfg(not(feature = "mla-medium-owner"))] all: impl FnOnce(bool) -> bool,
        #[cfg(feature = "mla-medium-owner")] all: impl FnMut(bool) -> bool,
    ) -> bool {
        let ready = |tiers: &[i32]| self.owner_ready(comm, stream, tiers, &[5, 6]);
        #[cfg(not(feature = "mla-medium-owner"))]
        {
            self.owner_verify.long = all(ready(horizons));
        }
        #[cfg(feature = "mla-medium-owner")]
        {
            self.owner_verify = VerifyOwner::preflight(horizons, ready, all);
            if self.rank == 0 {
                tracing::info!(
                    stage = self.pp_stage,
                    horizons = ?self.owner_verify.medium,
                    "PP medium owner verify admission"
                );
            }
        }
        self.owner_verify.long
    }

    /// Only for PP1 after publish_mla/bind_mla with a local TP4 group. A rank
    /// must never independently fall back from one-shot to dense RS+AG.
    pub fn configure_compact_verify(&mut self, all: impl FnOnce(bool) -> bool) -> bool {
        self.compact_verify = all(self.compact_ready());
        self.compact_verify
    }

    fn compact_ready(&self) -> bool {
        self.can_bound_sampled_verify()
            && self.pp_stage == 1
            && (self.start_layer, self.end_layer) == (CANDIDATE_SOURCE, 40)
            && self.idx_topk == 512
            && self.local_idx_heads == 8
            && self.idx_dim == 128
            && self.d_idx_candidates.as_ref().is_some_and(|buf| {
                buf.len() >= DSPARK_VERIFY_K * CANDIDATE_BLOCKS * size_of::<i32>()
                    && buf.as_ptr().addr().is_multiple_of(16)
            })
            && [CANDIDATE_SOURCE, 24, 28, 32, 36].into_iter().all(|id| {
                self.layers.get(id - CANDIDATE_SOURCE).is_some_and(|layer| {
                    layer.global_id == id
                        && layer.ratio == 1
                        && layer.indexer.as_ref().is_some_and(|idx| {
                            self.mla_history(idx.idx_cache_slot, true).is_ok_and(|h| {
                                h.shards == 4 && h.rank == self.rank as i32 && h.packed == 0
                            })
                        })
                })
            })
    }

    /// Prepares fixed-shape `(batch_size, batch_size * verify_k)` dummy metadata for capturing
    /// a speculative verify CUDA Graph on each PP stage.
    pub fn prepare_verify_capture(
        &mut self,
        _sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.step_image_runs.clear();
        #[cfg(feature = "target12-reuse")]
        self.reuse.clear();
        let total_toks = batch_size * verify_k;
        let dims = self.step_io.prepare_verify_graph_capture(
            batch_size,
            verify_k,
            self.dummy_kv_block,
            self.block_size,
            self.mla_pad_slot(),
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                total_toks * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.verify_save_c2 = true;
        self.b1_graphs.prepare(dims);
        #[cfg(feature = "target12-reuse")]
        self.reuse.prepare(dims, false, true, stream);
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = total_toks as i32;
            dspark.aux_capture_direct = true;
        }
        Ok(dims)
    }

    pub fn end_verify_capture(&mut self) {
        #[cfg(feature = "target12-reuse")]
        self.reuse.clear();
        self.verify_save_c2 = false;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Uploads `actual_b * verify_k` verify tokens padded to `batch_bucket * verify_k` for
    /// graph replay, including Engram rows with a pre-verify history snapshot.
    pub fn prepare_verify_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        #[cfg(feature = "target12-reuse")]
        self.reuse.replay(input, batch_bucket, verify_k, stream)?;
        self.validate_mla_step(input)?;
        let total_toks = batch_bucket * verify_k;
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, total_toks, false, stream)?;
        self.step_io.prepare_verify_step_replay(
            input,
            batch_bucket,
            verify_k,
            self.dummy_kv_block,
            self.mla_pad_slot(),
            stream,
        )
    }

    /// Snapshots per-batch C2 verify history (`c2_verify_hists[0..vb*verify_k]`) into per-slot
    /// history (`c2_slot_hists[slot * DSPARK_VERIFY_K ..]`) right after verify forward so concurrent
    /// pipelined PP4 micro-batches never overwrite each other's rollback state, even when `verify_k`
    /// varies dynamically across rounds (`#1690` adaptive widths).
    pub fn snapshot_verify_c2_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.c2_slot_hists.is_empty() || state_slots.is_empty() || verify_k == 0 {
            return Ok(());
        }
        let max_slot = self.dummy_state_slot as usize;
        for c2_idx in 0..self.c2_slot_hists.len() {
            let src_buf = &self.c2_verify_hists[c2_idx];
            let dst_buf = &self.c2_slot_hists[c2_idx];
            for (s, &slot) in state_slots.iter().enumerate() {
                if slot < 0 || (slot as usize) > max_slot {
                    continue;
                }
                let (src_off, dst_off, copy_bytes) = c2_snapshot(s, slot as usize, verify_k);
                if src_off + copy_bytes <= src_buf.len() && dst_off + copy_bytes <= dst_buf.len() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(dst_buf, dst_off),
                        DevicePtr::from_buf_offset(src_buf, src_off),
                        copy_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Commits exact post-verify C2 partial compressor states and Engram 3-token histories
    /// after `accept_idx[s] in 0..verify_k` (`accept_len = accept_idx + 1`) tokens were accepted.
    pub fn commit_verify_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = state_slots.len().min(accept_idx.len());
        if n == 0 || verify_k <= 0 {
            return Ok(());
        }
        if !self.c2_partial_states.is_empty() {
            let max_slot = self.dummy_state_slot as usize;
            let max_acc = (verify_k as usize).min(DSPARK_VERIFY_K);
            let state_bytes = C2_ROW_BYTES;
            for c2_idx in 0..self.c2_partial_states.len() {
                let hist_buf = &self.c2_slot_hists[c2_idx];
                let ps_buf = &self.c2_partial_states[c2_idx];
                for i in 0..n {
                    let slot = state_slots[i];
                    let acc = accept_idx[i];
                    if slot < 0
                        || (slot as usize) > max_slot
                        || acc < 0
                        || (acc as usize) >= max_acc
                    {
                        continue;
                    }
                    let src_off =
                        ((slot as usize) * DSPARK_VERIFY_K + (acc as usize)) * state_bytes;
                    let dst_off = (slot as usize) * state_bytes;
                    if src_off + state_bytes <= hist_buf.len()
                        && dst_off + state_bytes <= ps_buf.len()
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(ps_buf, dst_off),
                            DevicePtr::from_buf_offset(hist_buf, src_off),
                            state_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }
        // Only rank 0 updates the shared per-node Engram channel history to avoid redundant work.
        if self.rank == 0 && !self.engram_channels.is_empty() {
            let acc_lens: Vec<usize> = accept_idx[..n]
                .iter()
                .map(|&a| (a.max(0) as usize) + 1)
                .collect();
            for channel in &self.engram_channels {
                channel
                    .host
                    .commit_verify_accept(&state_slots[..n], &acc_lens);
            }
        }
        Ok(())
    }

    /// Copies full pages in the local history stripes and legacy paged windows.
    /// Slot-owned rings already contain the accepted tail (used when speculative verify
    /// crosses a 16-token page boundary into a reserved staging block before scheduler allocation).
    pub fn copy_kv_blocks(
        &mut self,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        anyhow::ensure!(
            src_blocks.len() == dst_blocks.len()
                && src_blocks
                    .iter()
                    .chain(dst_blocks)
                    .all(|&p| (p as usize) < self.usable_kv_blocks),
            "invalid MLA staging page copy"
        );
        let n = src_blocks.len();
        if n == 0 {
            return Ok(());
        }
        let max_pairs = (self.d_kv_copy_src.len() / std::mem::size_of::<i32>())
            .min(self.d_kv_copy_dst.len() / std::mem::size_of::<i32>());
        if max_pairs == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < n {
            let chunk = (n - off).min(max_pairs);
            // Copy directly from the pageable caller slices: CUDA synchronously stages pageable
            // H2D copies before returning, preventing chunk `i+1` or back-to-back calls from
            // overwriting a shared pinned staging buffer while chunk `i`'s DMA is still in flight.
            self.d_kv_copy_src
                .copy_from_host_slice(&src_blocks[off..off + chunk], stream)?;
            self.d_kv_copy_dst
                .copy_from_host_slice(&dst_blocks[off..off + chunk], stream)?;
            let win_elems = self.block_size * 512;
            for buf in self
                .win_kv_caches
                .iter()
                .filter(|_| self.mla_layout.is_none())
            {
                ops_mla::kv_block_copy_fp16(
                    DeviceMutPtr::from_buf(buf),
                    DevicePtr::from_buf(&self.d_kv_copy_src),
                    DevicePtr::from_buf(&self.d_kv_copy_dst),
                    chunk as i32,
                    win_elems,
                    stream,
                )?;
            }
            for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
                let rows = (self.block_size / ratio.max(1)) as usize;
                let (latent, index) = self
                    .mla_layout
                    .map_or((rows * 1024, rows * 256), |l| l.page_bytes(ratio as usize));
                for (cache, bytes) in [
                    (&self.comp_kv_caches[i], latent),
                    (&self.k_idx_caches[i], index),
                ] {
                    if bytes.is_multiple_of(16) {
                        // This kernel copies uint4 vectors verbatim, even for packed data.
                        ops_mla::kv_block_copy_fp16(
                            DeviceMutPtr::from_buf(cache),
                            DevicePtr::from_buf(&self.d_kv_copy_src),
                            DevicePtr::from_buf(&self.d_kv_copy_dst),
                            chunk as i32,
                            i32::try_from(bytes / 2)?,
                            stream,
                        )?;
                    } else {
                        // C2 index has two 68-byte FP4 rows/site. Never round a
                        // 136-byte stripe up to a uint4 or lose its scale tail.
                        for p in off..off + chunk {
                            if src_blocks[p] != dst_blocks[p] {
                                ops_mem::memcpy_d2d_async(
                                    DeviceMutPtr::from_buf_offset(
                                        cache,
                                        dst_blocks[p] as usize * bytes,
                                    ),
                                    DevicePtr::from_buf_offset(
                                        cache,
                                        src_blocks[p] as usize * bytes,
                                    ),
                                    bytes,
                                    stream,
                                )?;
                            }
                        }
                    }
                }
            }
            off += chunk;
        }
        Ok(())
    }

    /// Sets `verify_save_c2` flag (used for eager verify steps outside CUDA Graphs).
    pub fn set_verify_save_c2(&mut self, enabled: bool) {
        // Eager PP verify uses prepare_step with is_pure_decode=false before this call.
        if enabled {
            self.step_image_runs.clear();
        }
        self.verify_save_c2 = enabled;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_verify_only_scores_sources_at_the_stage_ratio() {
        use LongIndex::{Consumer, Dense, Source};
        for k in [5, 6] {
            for h in [131_072, 163_840, 196_608, 229_376, 262_144] {
                for layer in [2, 8, 14] {
                    assert_eq!(long_index(true, layer, 2, k, h / 2, h), Source);
                    assert_eq!(long_index(true, layer, 1, k, h, h), Dense);
                }
                assert_eq!(long_index(true, 20, 1, k, h, h), Source);
                for layer in [24, 28, 32, 36] {
                    assert_eq!(long_index(true, layer, 1, k, h, h), Consumer);
                }
                for id in [2, 20, 24] {
                    let r = if id == 2 { 2 } else { 1 };
                    for width in [67_584 / r, h / r - 1, h / r + 1, i32::MAX] {
                        assert_eq!(long_index(true, id, r, k, width, h), Dense);
                    }
                    assert_eq!(long_index(false, id, r, k, h / r, h), Dense);
                    for other in [2, 4, 7, 10, 12] {
                        assert_eq!(long_index(true, id, r, other, h / r, h), Dense);
                    }
                }
            }
        }
    }

    #[test]
    fn medium_verify_does_not_expand_consumers_or_admit_pairs_and_padded_aliases() {
        use LongIndex::{Consumer, Dense, Source};
        let enabled = cfg!(feature = "mla-medium-owner");
        for h in [32_768, 65_536, 67_584, 98_304] {
            for layer in 0..40 {
                for r in [1, 2] {
                    let w = h / r;
                    for k in [2, 4, 5, 6, 7, 10, 12] {
                        let expected = match (layer, r, k) {
                            (24 | 28 | 32 | 36, 1, 5 | 6) if h == 98_304 => Consumer,
                            (2 | 8 | 14, 2, 5 | 6) | (20, 1, 5 | 6) if enabled => Source,
                            _ => Dense,
                        };
                        assert_eq!(long_index(true, layer, r, k, w, h), expected);
                        assert_eq!(long_index(false, layer, r, k, w, h), Dense);
                        for other in [w - 1, w + 1] {
                            assert_eq!(long_index(true, layer, r, k, other, h), Dense);
                        }
                    }
                }
            }
        }
        for h in [1024, 5120, 8192, 32_767, 32_769] {
            assert_eq!(long_index(true, 2, 2, 5, 16_384, h), Dense);
        }
        // An uncompressed C2 width could otherwise alias a legacy long tier.
        #[cfg(feature = "mla-medium-owner")]
        for h in [65_536, 98_304] {
            assert_eq!(long_index(true, 14, 2, 6, h, h), Dense);
        }
    }

    #[test]
    fn owner_preflight_checks_each_compressed_tile_and_declines_on_one_failure() {
        let horizons = [98_304, 131_072, 163_840, 196_608, 229_376, 262_144];
        for (layer, ratio) in [(2, 2), (8, 2), (14, 2), (20, 1)] {
            let score = OnecatMlaIndexPartialDesc {
                ratio,
                page_size_comp: 16 / ratio,
                max_blocks_per_seq: 16_385,
                ..Default::default()
            };
            let mut seen = Vec::new();
            assert!(owner_tiles_ready(layer, score, &horizons, &[5, 6], |d| {
                assert_eq!(d.max_blocks_per_seq, 16_385);
                seen.push((d.num_rows, d.max_comp_len));
                Ok(())
            }));
            let first = usize::from(!cfg!(feature = "mla-medium-owner"));
            assert_eq!(seen.len(), (horizons.len() - first) * 2);
            for &h in &horizons[first..] {
                for k in [5, 6] {
                    assert!(seen.contains(&(k, h / ratio)));
                }
            }
            let verify = &[5, 6];
            let near_ready = owner_tiles_ready(layer, score, &[8192], verify, |_| Ok(()));
            assert!(!near_ready);
            assert!(!owner_tiles_ready(layer, score, &horizons, verify, |d| {
                anyhow::ensure!(d.num_rows != 5 || d.max_comp_len != 196_608 / ratio);
                Ok(())
            }));
        }
    }

    #[test]
    fn b1_decode_preflight_uses_actual_widths_and_no_verify_rows() {
        use LongIndex::{Consumer, Dense, Source};
        let tiers = DeepseekV41Rank::B1_HORIZONS;
        for (id, ratio) in [(2, 2), (8, 2), (14, 2), (20, 1)] {
            let score = OnecatMlaIndexPartialDesc {
                ratio,
                max_blocks_per_seq: 16_385,
                ..Default::default()
            };
            let mut checked = Vec::new();
            assert!(owner_tiles_ready(id, score, tiers, &[1], |d| {
                assert_eq!((d.num_rows, d.max_blocks_per_seq), (1, 16_385));
                checked.push(d.max_comp_len * ratio);
                Ok(())
            }));
            assert_eq!(checked, &tiers[2..]);
            assert!(!owner_tiles_ready(id, score, tiers, &[1], |d| {
                anyhow::ensure!(d.max_comp_len != 67_584 / ratio);
                Ok(())
            }));
            for &h in tiers {
                let w = h / ratio;
                let path = if h > 1024 { Source } else { Dense };
                assert_eq!(long_index(true, id, ratio, 1, w, h), path);
                assert_eq!(long_index(false, id, ratio, 1, w, h), Dense);
                assert_eq!(long_index(true, id, ratio, 1, w - 1, h), Dense);
                for layer in [24, 28, 32, 36] {
                    let path = if h > 1024 { Consumer } else { Dense };
                    assert_eq!(long_index(true, layer, 1, 1, h, h), path);
                    assert_eq!(long_index(false, layer, 1, 1, h, h), Dense);
                }
            }
        }
    }

    #[test]
    fn packed_snapshot_keeps_six_row_slot_stride_across_width_changes() {
        for k in [5, 6] {
            let (src, dst, bytes) = c2_snapshot(1, 3, k);
            assert_eq!(src, k * 4096);
            assert_eq!(dst, 18 * 4096);
            assert_eq!(bytes, k * 4096);
            for accepted in 1..=k {
                let commit = (3 * DSPARK_VERIFY_K + accepted - 1) * C2_ROW_BYTES;
                assert_eq!(commit, dst + (accepted - 1) * 4096);
                assert!(commit + C2_ROW_BYTES <= dst + bytes);
            }
        }
    }
}

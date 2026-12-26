// SPDX-License-Identifier: Apache-2.0
//! PP2 MLA cache lifetime, graph-stable views and prefix checkpoint transfers.
//! Only normal Radix pages own compressed history. Active windows use stable
//! scheduler state slots, never batch row numbers, physical pages or draft slots.

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMlaHistory, OnecatMlaWindow, OnecatStream,
    Session, device_query,
};
use onecat_plan::SM70ExecutionPlan;
use onecat_plan::exl3::{MlaLayout, WINDOW_ROW_BYTES, WINDOW_TOKENS};

use super::DeepseekV41Rank;
use crate::StepInput;
use crate::blocks::require_comm;

#[cfg(feature = "dspark-tail")]
#[path = "dspark_tail.rs"]
pub(super) mod draft_tail;

const TP: usize = 4;

pub(super) fn allocate_windows(
    sess: &Session,
    plan: &SM70ExecutionPlan,
    layout: Option<MlaLayout>,
    layers: usize,
    headroom: u64,
) -> Result<(Option<MlaLayout>, Vec<DeviceBuffer>)> {
    let mut caches = Vec::with_capacity(layers);
    let Some(mut layout) = layout else {
        return Ok((None, caches));
    };
    if let Some(extra) = plan
        .exl3_partition
        .as_ref()
        .and_then(|p| p.extra_window_slots)
    {
        let free = device_query(sess.device_id())?.free_vram_bytes;
        layout = layout.with_agent_windows(
            layers,
            extra,
            free.saturating_sub(headroom),
            plan.vram.kv_cache_bytes,
        );
    }
    for _ in 0..layers {
        caches.push(sess.alloc_zeroed(layout.window_layer_bytes(), sess.compute_stream())?);
    }
    Ok((Some(layout), caches))
}

/// Owned by one local stage, never global or serialized over PP. Addresses are
/// published once after stream-synced initialization. The worker pool drains all
/// four streams and drops the graphs before allowing any rank owner to leave.
#[derive(Default)]
pub struct MlaPeers([OnceLock<Shard>; TP]);

struct Shard {
    layout: MlaLayout,
    layers: (usize, usize),
    ratios: Vec<i32>,
    pages: usize,
    bases: Vec<[u64; 2]>,
    #[cfg(feature = "target12-reuse")]
    reuse: bool,
    #[cfg(feature = "exl3-flow-zip")]
    flow: bool,
    #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
    ll_post_ffn: Option<usize>,
}

impl DeepseekV41Rank {
    /// Only called with a same-process create_local_p2p group. The caller votes
    /// across ranks between publication and binding, before any graph warmup.
    pub fn publish_mla(&self, peers: &MlaPeers, comm: Option<&Comm>) -> Result<()> {
        let layout = self.mla_layout.context("missing striped MLA layout")?;
        let comm = require_comm(comm, "MLA shard exchange")?;
        ensure!(
            self.rank < TP
                && comm.rank() == self.rank as i32
                && comm.world_size() == TP as i32
                && comm.has_nvlink_p2p(),
            "MLA requires local TP4 peer access"
        );
        let mut bases = Vec::with_capacity(self.comp_cache_ratios.len());
        for (i, &r) in self.comp_cache_ratios.iter().enumerate() {
            let kv = &self.comp_kv_caches[i];
            let idx = &self.k_idx_caches[i];
            let (k, j) = layout.page_bytes(r as usize);
            let blocks = self.usable_kv_blocks + 1;
            ensure!(
                kv.len() == k * blocks && idx.len() == j * blocks,
                "invalid MLA stripe size at source {i}"
            );
            bases.push([
                DevicePtr::from_buf(kv).as_u64(),
                DevicePtr::from_buf(idx).as_u64(),
            ]);
        }
        let shard = Shard {
            layout,
            layers: (self.start_layer, self.end_layer),
            ratios: self.comp_cache_ratios.clone(),
            pages: self.usable_kv_blocks,
            bases,
            #[cfg(feature = "target12-reuse")]
            reuse: self.reuse_vote()?,
            #[cfg(feature = "exl3-flow-zip")]
            flow: self.flow_vote(),
            #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
            ll_post_ffn: self.ll_post_ffn_vote().then_some(comm.raw().addr()),
        };
        ensure!(
            peers.0[self.rank].set(shard).is_ok(),
            "MLA rank published twice"
        );
        Ok(())
    }

    /// Prefix tails are rank-local and never addressed through peer views.
    pub fn mla_window_slots(&self) -> usize {
        self.window_boundaries.len()
    }

    pub fn bind_mla(&mut self, peers: &MlaPeers) -> Result<()> {
        let layout = self.mla_layout.context("missing MLA layout")?;
        let mut pages = self.usable_kv_blocks;
        let mut views = vec![[OnecatMlaHistory::default(); 2]; self.comp_cache_ratios.len()];
        for (rank, cell) in peers.0.iter().enumerate() {
            let shard = cell.get().context("missing MLA peer")?;
            ensure!(
                shard.layout.stride == layout.stride
                    && shard.layout.slots == layout.slots
                    && shard.layout.packed == layout.packed
                    && shard.layers == (self.start_layer, self.end_layer)
                    && shard.ratios == self.comp_cache_ratios
                    && shard.bases.len() == views.len(),
                "MLA peer geometry mismatch at TP{rank}"
            );
            pages = pages.min(shard.pages);
            for (pair, bases) in views.iter_mut().zip(&shard.bases) {
                for (view, &base) in pair.iter_mut().zip(bases) {
                    ensure!(
                        base != 0 && base.is_multiple_of(16) && !view.peers[..rank].contains(&base),
                        "missing, unaligned or duplicate MLA peer base"
                    );
                    view.peers[rank] = base;
                }
            }
        }
        for view in views.iter_mut().flatten() {
            view.rank = i32::try_from(self.rank)?;
            view.shards = TP as i32;
            view.blocks = i32::try_from(pages)?;
            view.packed = i32::from(layout.packed);
        }
        self.usable_kv_blocks = pages;
        self.mla_views = views;
        #[cfg(feature = "target12-reuse")]
        {
            let votes = peers.0.each_ref().map(|p| p.get().is_some_and(|s| s.reuse));
            self.bind_reuse(votes)?;
            #[cfg(feature = "exl3-flow-zip")]
            self.bind_flow(peers.0.each_ref().map(|p| p.get().is_some_and(|s| s.flow)));
            #[cfg(feature = "ll-post-ffn")]
            self.reuse.bind_ll_post_ffn(
                self.pp_stage,
                self.rank,
                peers
                    .0
                    .each_ref()
                    .map(|p| p.get().and_then(|s| s.ll_post_ffn)),
            );
        }
        Ok(())
    }

    /// C2 stores skip negative slots; padded rows must not concurrently write
    /// one partial state. DSpark's independent context buffers retain their own
    /// positive dummy slot and never consume this target-only sentinel.
    pub(super) fn mla_pad_slot(&self) -> i32 {
        if self.mla_layout.is_some() {
            -1
        } else {
            self.dummy_state_slot
        }
    }

    pub(super) fn mla_window(&self) -> OnecatMlaWindow {
        match self.mla_layout {
            Some(layout) => OnecatMlaWindow {
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr(),
                stride: layout.stride as i32,
                slots: layout.slots as i32,
            },
            None => OnecatMlaWindow::default(),
        }
    }

    pub(super) fn mla_history(&self, slot: usize, index: bool) -> Result<OnecatMlaHistory> {
        if self.mla_layout.is_none() {
            return Ok(OnecatMlaHistory::default());
        }
        let pair = self.mla_views.get(slot).context("unbound MLA peer view")?;
        Ok(pair[usize::from(index)])
    }

    /// The existing TP4 GPU barrier advances the generation on device on every
    /// replay. A host preparation gate cannot publish writes to peer readers.
    pub(super) fn mla_fence(&self, comm: Option<&Comm>, stream: OnecatStream) -> Result<()> {
        if self.mla_layout.is_some() && !self.comp_cache_ratios.is_empty() {
            onecat_ops::comm::barrier(require_comm(comm, "MLA history fence")?, stream)?;
        }
        Ok(())
    }

    pub(super) fn validate_mla_step(&self, x: &StepInput) -> Result<()> {
        self.step_io.validate_step(x)?;
        if self.mla_layout.is_none() {
            return Ok(());
        }
        let batch = usize::try_from(x.num_seqs)?;
        let tokens = usize::try_from(x.num_tokens)?;
        let stride = usize::try_from(x.max_blocks_per_seq)?;
        ensure!(
            batch > 0
                && tokens > 0
                && x.positions.len() == tokens
                && x.token_ids.len() == tokens
                && x.seq_lens.len() == batch
                && x.state_slots.len() == batch
                && x.query_start_loc.len() == batch + 1
                && x.query_start_loc[0] == 0
                && x.query_start_loc[batch] == x.num_tokens
                && stride > 0
                && stride <= self.step_io.max_blocks_per_seq_cap
                && stride.checked_mul(batch) == Some(x.block_table.len())
                && (1..=self.graph_max_kv_len).contains(&x.max_kv_len)
                && (!x.is_pure_decode || tokens == batch)
                && x.reset_state_slots
                    .iter()
                    .all(|&s| (0..self.dummy_state_slot).contains(&s)),
            "invalid MLA step dimensions or reset slot"
        );
        for (i, &slot) in x.state_slots.iter().enumerate() {
            let a = usize::try_from(x.query_start_loc[i])?;
            let b = usize::try_from(x.query_start_loc[i + 1])?;
            let len = usize::try_from(x.seq_lens[i])?;
            let pages = len.div_ceil(self.block_size as usize);
            ensure!(
                (0..self.dummy_state_slot).contains(&slot)
                    && !x.state_slots[..i].contains(&slot)
                    && a < b
                    && b <= tokens
                    && len >= b - a
                    && len <= x.max_kv_len as usize
                    && x.positions[a..b]
                        .iter()
                        .enumerate()
                        .all(|(j, &p)| p as usize == len - (b - a) + j)
                    && pages <= stride
                    && x.block_table[i * stride..i * stride + pages]
                        .iter()
                        .all(|&p| (p as usize) < self.usable_kv_blocks),
                "invalid MLA pages, positions or state slot at row {i}"
            );
        }
        Ok(())
    }

    /// Save only full, committed prefill boundaries chosen by the scheduler.
    /// Each checkpoint has a separate address space outside the active rings.
    pub fn save_mla_windows(
        &mut self,
        copies: &[(i32, i32)],
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        for &(active, snapshot) in copies {
            self.transfer_window(active, snapshot, input, false, stream)?;
        }
        Ok(())
    }

    pub fn restore_mla_windows(
        &mut self,
        copies: &[(i32, i32)],
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "dspark-tail")]
        if let &[(ticket, active)] = copies
            && draft_tail::tagged(ticket)
        {
            return self.restore_draft_endpoint(ticket, active, input, stream);
        }
        for &(snapshot, active) in copies {
            self.transfer_window(active, snapshot, input, true, stream)?;
        }
        Ok(())
    }

    fn transfer_window(
        &mut self,
        active: i32,
        snapshot: i32,
        x: &StepInput,
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let layout = self
            .mla_layout
            .context("window checkpoint on legacy rank")?;
        let cp = usize::try_from(snapshot)?;
        let row = x
            .state_slots
            .iter()
            .position(|&s| s == active)
            .context("missing MLA checkpoint row")?;
        ensure!(
            cp < layout.checkpoints
                && (0..self.dummy_state_slot).contains(&active)
                && !x.is_pure_decode,
            "invalid MLA checkpoint slots"
        );
        let boundary = if restore {
            let first = usize::try_from(x.query_start_loc[row])?;
            usize::try_from(x.positions[first])?
        } else {
            usize::try_from(x.seq_lens[row])?
        };
        ensure!(
            boundary > 0
                && boundary.is_multiple_of(self.block_size as usize)
                && (!restore || self.window_boundaries[cp] == Some(boundary)),
            "missing or misaligned MLA checkpoint {cp} at {boundary}"
        );
        // A plain target save also supersedes the previous draft generation,
        // even if it lands at exactly the same logical position.
        #[cfg(feature = "dspark-tail")]
        if !restore
            && let Some(ds) = &mut self.dspark
            && let Some(bank) = &mut ds.draft_tail
        {
            bank.invalidate(cp);
        }
        let ring = active as usize * layout.stride;
        let tail = layout.slots * layout.stride + cp * WINDOW_TOKENS;
        for (offset, dst, rows) in window_segments(boundary, layout.stride) {
            if rows == 0 {
                continue;
            }
            let (mut src, mut dest) = (ring + offset, tail + dst);
            if restore {
                std::mem::swap(&mut src, &mut dest);
            }
            for cache in &self.win_kv_caches {
                onecat_ops::mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(cache, dest * WINDOW_ROW_BYTES),
                    DevicePtr::from_buf_offset(cache, src * WINDOW_ROW_BYTES),
                    rows * WINDOW_ROW_BYTES,
                    stream,
                )?;
            }
        }
        // Copies and every consumer are ordered on the same compute stream.
        self.window_boundaries[cp] = Some(boundary);
        Ok(())
    }
}

fn window_segments(boundary: usize, stride: usize) -> [(usize, usize, usize); 2] {
    let rows = boundary.min(WINDOW_TOKENS);
    let start = (boundary - rows) % stride;
    let first = rows.min(stride - start);
    [(start, 0, first), (0, first, rows - first)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_prefix_restore_includes_the_last_causal_window() {
        for stride in [384, 640, 1152] {
            for boundary in (16..=4 * stride).step_by(16).chain([262144, 1048576]) {
                let mut count = 0;
                for (offset, tail, rows) in window_segments(boundary, stride) {
                    assert_eq!(tail, count);
                    assert!(offset + rows <= stride);
                    for j in 0..rows {
                        assert_eq!(
                            offset + j,
                            (boundary.saturating_sub(128) + tail + j) % stride
                        );
                    }
                    count += rows;
                }
                assert_eq!(count, boundary.min(128));
            }
        }
    }

    #[test]
    fn speculative_overwrite_cannot_destroy_accepted_tail() {
        let stride = 128 + 256;
        for pos in [127, 128, stride - 1, 262143, 1048575] {
            for width in 1..=6 {
                for accepted in 1..=width {
                    let next = pos + accepted;
                    for p in next - 127..next {
                        assert!((next..next + 256).all(|q| p % stride != q % stride));
                        assert!((next..pos + width).all(|q| p % stride != q % stride));
                    }
                }
            }
        }
    }
}

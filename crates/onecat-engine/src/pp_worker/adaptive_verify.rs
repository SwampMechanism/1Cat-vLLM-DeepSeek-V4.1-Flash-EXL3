// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 #1690 Batch-Adaptive Verify Widths & Multi-Block Staging Ring.

use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K, PP_ASYNC_MAX_TOKENS};

use super::wire::{
    B1_TRIAL_ID, PpStepWire, PpWireFrame, STEP_MODE_VERIFY6_DSPARK, VERIFY_GRAPH_KEY_BASE,
};

/// Maximum decode concurrency eligible for DSpark5 PP4 pipelined speculative verify (`C=1..16`).
pub(super) const DSPARK_MAX_CONCURRENCY: usize = 16;

/// Number of reserved physical staging blocks per sequence slot so cross-round prelaunch
/// NEVER aborts when crossing 16-token KV block boundaries while prior blocks drain.
pub(super) const STAGING_BLOCKS_PER_SLOT: usize = onecat_plan::exl3::STAGING_BLOCKS_PER_SLOT;

/// `#1690` batch-adaptive draft-width breakpoints `(min_total_batch, draft_k)`:
/// `B=1: 5, B=2: 5, B=4: 4, B=8: 3, B=16: 2` (`verify_k = 1 + draft_k`).
pub(super) const ADAPTIVE_DSPARK_WIDTHS: [(usize, usize); 5] =
    [(1, 5), (2, 5), (4, 4), (8, 3), (16, 2)];

/// Resolves the active speculative draft width `k_draft` in `1..=DSPARK_BLOCK_SIZE`:
/// - Track A (`spec_dynamic == false`, `--no-spec-dynamic`): exact Fixed-K (`5`).
/// - Track B (`spec_dynamic == true`): `#1690` breakpoints `1:5, 2:5, 4:4, 8:3, 16:2`.
#[inline]
pub(super) fn resolve_dspark_draft_width(total_batch: usize, spec_dynamic: bool) -> usize {
    if !spec_dynamic {
        return DSPARK_BLOCK_SIZE;
    }
    let b = total_batch.max(1);
    let mut chosen = ADAPTIVE_DSPARK_WIDTHS[0].1;
    for &(min_b, width) in &ADAPTIVE_DSPARK_WIDTHS {
        if b >= min_b {
            chosen = width;
        } else {
            break;
        }
    }
    chosen.clamp(1, DSPARK_BLOCK_SIZE)
}

/// Resolves the target verify query length `verify_k = 1 + draft_width` (`2..=DSPARK_VERIFY_K`).
#[inline]
pub(super) fn resolve_dspark_verify_k(total_batch: usize, spec_dynamic: bool) -> usize {
    resolve_dspark_draft_width(total_batch, spec_dynamic) + 1
}

/// Returns all `(verify_batch, verify_k)` CUDA Graph shapes to capture across PP stages.
/// Covers `C=1, 2, 4, 8, 16` with micro-batch sizes `1, 2, 4` (plus `8` for `PP=2` fallback)
/// for both Track A Fixed-K (`verify_k=6`) and Track B `#1690` adaptive widths (`3, 4, 5, 6`).
pub(super) fn verify_capture_shapes(spec_dynamic: bool) -> Vec<(usize, usize)> {
    let mut shapes = vec![
        (1, DSPARK_VERIFY_K),
        (2, DSPARK_VERIFY_K),
        (4, DSPARK_VERIFY_K),
        (8, DSPARK_VERIFY_K),
    ];
    if spec_dynamic {
        shapes.extend_from_slice(&[(1, 5), (2, 5), (2, 4), (4, 4), (4, 3)]);
    }
    shapes
}

/// PP2 has larger verify slices than PP4: C5..7 needs up to 4x5, C9..15
/// up to 8x4 and C16 needs 8x3. Cover the smaller tails too, without
/// capturing buckets that cannot be reached at this concurrency cap.
pub(super) fn stage_verify_shapes(pp: usize, cap: usize, dynamic: bool) -> Vec<(usize, usize)> {
    if pp != 2 {
        return verify_capture_shapes(dynamic);
    }
    let mut shapes = Vec::new();
    for c in 1..=cap.min(DSPARK_MAX_CONCURRENCY) {
        let k = resolve_dspark_verify_k(c, dynamic);
        // Only a subset may be eligible. Three or fewer run unsplit.
        let max_vb = if c < 4 { c } else { c.div_ceil(2).max(3) };
        for vb in [1, 2, 3, 4, 8] {
            if vb > cap || shapes.contains(&(vb, k)) {
                continue;
            }
            if vb <= max_vb || (vb == 8 && max_vb > 4) {
                shapes.push((vb, k));
            }
        }
    }
    shapes
}

pub(super) const B1_SHORT_K: usize = DSPARK_VERIFY_K - 1;

/// PP2 caps below four never request K5 in the batch policy. Append it only
/// for admitted trials, before deriving the final stage's context buckets.
pub(super) fn add_b1_shape(shapes: &mut Vec<(usize, usize)>, enabled: bool) -> bool {
    if enabled && shapes.contains(&(1, DSPARK_VERIFY_K)) && !shapes.contains(&(1, B1_SHORT_K)) {
        shapes.push((1, B1_SHORT_K));
        return true;
    }
    false
}

/// Deterministic `GraphCache` key for `(verify_batch, verify_k)` verify CUDA Graphs.
#[inline]
pub(super) const fn verify_graph_key(vb: usize, verify_k: usize) -> u64 {
    VERIFY_GRAPH_KEY_BASE + ((verify_k as u64) * 1024) + (vb as u64)
}

// The full-length sampled graph is still logits-only. Keep its key distinct
// from the base graph, which must remain available for greedy verification.
#[cfg(feature = "pp-near-verify")]
const B1_TIERS: &[i32] = &[
    512, 1024, 8_192, 32_768, 65_536, 67_584, 98_304, 131_072, 163_840, 196_608, 229_376, 262_144,
];
#[cfg(not(feature = "pp-near-verify"))]
const B1_TIERS: &[i32] = onecat_models::DeepseekV41Rank::B1_HORIZONS;
const SHORT_TIERS: &[i32] = B1_TIERS
    .split_at(6 + cfg!(feature = "pp-near-verify") as usize)
    .0;
pub(super) const SAMPLED_HORIZONS: &[i32] = if cfg!(feature = "pp-long-verify") {
    B1_TIERS
} else if cfg!(feature = "pp-yield-b1") {
    SHORT_TIERS
} else {
    &[32_768, 65_536, 98_304]
};

/// Only publish paired tiers from the successfully captured K6 prefix.
/// The graph-only arm keeps the existing K5 and group-proposal cutoff.
pub(super) fn k5_targets(captured_k6: &[i32]) -> &[i32] {
    if cfg!(feature = "pp-long-verify") && !cfg!(feature = "pp-long-paired") {
        &captured_k6[..captured_k6.len().min(SHORT_TIERS.len())]
    } else {
        captured_k6
    }
}

pub(super) const fn sampled_verify_graph_key(horizon: i32, verify_k: usize) -> u64 {
    ((horizon as u64) << 32) | verify_graph_key(1, verify_k)
}

#[cfg(test)]
pub(super) const fn sampled_graph_key(horizon: i32) -> u64 {
    sampled_verify_graph_key(horizon, DSPARK_VERIFY_K)
}

impl PpStepWire {
    // The sparse sampler must have a real truncation bound; top_k=1 is greedy
    // even at T=1. Keep the initial experiment off all history/mask extensions.
    pub(super) fn b1_sampling(&self) -> bool {
        self.input.num_seqs == 1
            && !self.all_greedy
            && self.temperatures == [1.0]
            && matches!(self.top_ks.as_slice(), [k] if *k > 1)
            && self.sparse_row(0)
            && !self.has_penalties_bias_or_mask()
            && !self.requests_logprobs()
    }
}

impl PpWireFrame {
    pub(super) fn b1_trial(&self) -> bool {
        cfg!(feature = "pp-adaptive-b1")
            && self.mode == STEP_MODE_VERIFY6_DSPARK
            && self.micro_batch_id == B1_TRIAL_ID
            && self.step.graph_bucket == Some(1)
            && !self.step.input.is_pure_decode
            && self.step.b1_sampling()
    }
}

/// Refine the *local* graph only after resolving the identical wire shape.
/// max_kv_len includes the anchor and **all** proposals, not just accepted
/// drafts. validate_frame and validate_mla_step also check the backing pages.
pub(super) fn sampled_horizon(
    frame: &PpWireFrame,
    graph: Option<(u64, usize)>,
    captured: &[i32],
) -> Option<i32> {
    let step = &frame.step;
    let x = &step.input;
    let k = x.max_q_len as usize;
    if captured.is_empty()
        || frame.mode != STEP_MODE_VERIFY6_DSPARK
        || !(k == DSPARK_VERIFY_K || (k == B1_SHORT_K && frame.b1_trial()))
        || graph != Some((verify_graph_key(1, k), 1))
        || x.num_seqs != 1
        || x.num_tokens != x.max_q_len
        || x.max_kv_len < x.max_q_len
        || x.seq_lens != [x.max_kv_len]
        || x.positions.first()?.checked_add(x.max_q_len)? != x.max_kv_len
        || (x.max_kv_len > 98_304 && !step.b1_sampling())
        || step.is_pure_greedy()
    {
        return None;
    }
    captured.iter().copied().find(|&h| x.max_kv_len <= h)
}

// A local capture only. Never insert this into B1_TIERS: doing so would
// reset the adaptive yield window and change the proposal policy at 5120.
pub(super) const LOCAL_VERIFY: i32 = 5120;

pub(super) fn local_verify_horizon(
    logical: Option<i32>,
    max_kv_len: i32,
    ready: bool,
) -> Option<i32> {
    if ready && logical == Some(8192) && (1025..=LOCAL_VERIFY).contains(&max_kv_len) {
        Some(LOCAL_VERIFY)
    } else {
        logical
    }
}

#[test]
fn local_capture_does_not_change_adaptive_boundaries() {
    for (end, physical) in [(1025, 5120), (5119, 5120), (5120, 5120), (5121, 8192)] {
        assert_eq!(local_verify_horizon(Some(8192), end, true), Some(physical));
        assert_eq!(local_verify_horizon(Some(8192), end, false), Some(8192));
        assert_eq!(local_verify_horizon(None, end, true), None);
    }
    assert_eq!(local_verify_horizon(Some(1024), 1024, true), Some(1024));
    assert!(!B1_TIERS.contains(&LOCAL_VERIFY));
}

/// Shared deterministic resolver used by BOTH the non-blocking IB receiver queue and TP rank
/// workers so both sides agree on `(base_graph_key, xfer_tokens, is_async_ring)`.
pub(super) fn resolve_step_graph_and_xfer<FD, FV>(
    frame: &PpWireFrame,
    has_decode: FD,
    has_verify: FV,
) -> (Option<(u64, usize)>, i32, bool)
where
    FD: Fn(usize) -> bool,
    FV: Fn(usize, usize) -> bool,
{
    let step = &frame.step;
    if frame.mode == STEP_MODE_VERIFY6_DSPARK {
        let verify_k = (step.input.max_q_len as usize).clamp(1, DSPARK_VERIFY_K);
        if let Some(vb) = step.graph_bucket
            && has_verify(vb, verify_k)
        {
            let xfer = (vb * verify_k) as i32;
            let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
            return (Some((verify_graph_key(vb, verify_k), vb)), xfer, is_async);
        }
        return (None, step.input.num_tokens, false);
    }

    if let Some(b) = step.graph_bucket
        && has_decode(b)
    {
        let xfer = b as i32;
        let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (Some((b as u64, b)), xfer, is_async);
    }
    (None, step.input.num_tokens, false)
}

#[derive(Debug, Clone)]
pub(super) struct PrefetchedVerifyResult {
    pub(super) verify_k: usize,
    pub(super) expected_pos: i32,
    pub(super) expected_tok: i32,
    pub(super) accepted_tokens: Vec<i32>,
    pub(super) new_drafts: Option<[i32; DSPARK_BLOCK_SIZE]>,
}

#[derive(Debug, Default, Clone)]
pub(super) struct SpecSlotState {
    pub(super) owner: Option<u64>,
    #[cfg(feature = "pp-tail-shadow")]
    pub(super) issued_tail: Option<super::tail_receipt::Issued>,
    #[cfg(feature = "pp-adaptive-b1")]
    pub(super) b1: super::adaptive_b1::Window,
    #[cfg(feature = "pp-sparse-q")]
    pub(super) groups: Option<super::group_draft::Offer>,
    #[cfg(feature = "pp-q-profile")]
    pub(super) q_profile: super::q_profile::Profile,
    /// Next 5 drafted tokens `[d1..d5]` anchored at `(expected_anchor_pos, expected_anchor_tok)`.
    pub(super) pending_drafts: Option<(i32, i32, [i32; DSPARK_BLOCK_SIZE])>,
    /// Live `(logical_blk, phys_staging_blk)` mappings holding speculative KV for logical blocks
    /// crossed ahead of scheduler allocation (up to `staging_per_slot` concurrent blocks).
    pub(super) staged_blocks: Vec<(usize, i32)>,
    pub(super) staging_parity: usize,
    /// Cached verified output when a speculatively pre-launched PP micro-batch was drained
    /// ahead of a prefill / batch-shape transition.
    pub(super) prefetched_result: Option<PrefetchedVerifyResult>,
    /// Bound to this slot generation, not the FIFO: a drain can precede the next decode.
    pub(super) prelaunch_seed: Option<u64>,
}

impl SpecSlotState {
    pub(super) fn confirm_prelaunch_seed(
        &mut self,
        step: &PpStepWire,
        row: usize,
    ) -> anyhow::Result<()> {
        if let Some(seed) = self.prelaunch_seed {
            // A live verify has already written rollback state. Never resample on mismatch.
            anyhow::ensure!(
                step.step_offset == 0 && step.seeds.get(row) == Some(&seed),
                "sampled PP prelaunch disagrees with scheduler RNG"
            );
            self.prelaunch_seed = None;
        }
        Ok(())
    }

    pub(super) fn take_verified(
        &mut self,
        pos: i32,
        tok: i32,
    ) -> anyhow::Result<Option<PrefetchedVerifyResult>> {
        if let Some(pr) = &self.prefetched_result {
            anyhow::ensure!(
                (pr.expected_pos, pr.expected_tok) == (pos, tok),
                "live DSpark anchor changed; re-prefill required before reusing the slot"
            );
        }
        #[cfg(feature = "pp-q-profile")]
        if self.prefetched_result.is_some() {
            self.q_profile.consume_drained();
        }
        Ok(self.prefetched_result.take())
    }

    pub(super) fn clear(&mut self) {
        #[cfg(feature = "pp-q-profile")]
        self.q_profile.reset();
        #[cfg(feature = "pp-adaptive-b1")]
        self.b1.reset();
        #[cfg(feature = "pp-sparse-q")]
        {
            self.groups = None;
        }
        self.pending_drafts = None;
        #[cfg(feature = "pp-tail-shadow")]
        {
            self.issued_tail = None;
        }
        self.staged_blocks.clear();
        self.prefetched_result = None;
        self.prelaunch_seed = None;
    }

    #[inline]
    pub(super) fn staged_block_for(&self, lblk: usize) -> Option<i32> {
        self.staged_blocks
            .iter()
            .find(|&&(l, _)| l == lblk)
            .map(|&(_, sblk)| sblk)
    }

    #[inline]
    pub(super) fn free_staging_blocks(&self, cap: usize) -> usize {
        cap.saturating_sub(self.staged_blocks.len())
    }

    /// Allocates an unused physical staging block from `[staging_base + slot * cap .. + cap]`
    /// in round-robin order without evicting still-live staged logical blocks.
    pub(super) fn allocate_staging_block(
        &mut self,
        staging_base: i32,
        slot: i32,
        cap: usize,
        lblk: usize,
    ) -> Option<i32> {
        if let Some(existing) = self.staged_block_for(lblk) {
            return Some(existing);
        }
        if cap == 0 || self.staged_blocks.len() >= cap {
            return None;
        }
        let base = staging_base + slot * (cap as i32);
        for off in 0..cap {
            let idx = (self.staging_parity + off) % cap;
            let cand = base + (idx as i32);
            if !self.staged_blocks.iter().any(|&(_, sb)| sb == cand) {
                self.staging_parity = (idx + 1) % cap;
                self.staged_blocks.push((lblk, cand));
                return Some(cand);
            }
        }
        None
    }

    /// Drops staged entries for logical blocks beyond `last_accepted_pos` (never committed).
    pub(super) fn prune_unreached(&mut self, last_accepted_pos: usize, block_size: usize) {
        let bs = block_size.max(1);
        self.staged_blocks
            .retain(|&(lblk, _)| last_accepted_pos >= lblk * bs);
    }

    /// Emits GPU KV block copies (`sblk -> real_blk`) for every staged logical block that now has
    /// a real physical block in `known_blocks`, immediately releasing the staging block.
    pub(super) fn drain_ready_copies(
        &mut self,
        known_blocks: &[i32],
        src_out: &mut Vec<i32>,
        dst_out: &mut Vec<i32>,
    ) {
        self.staged_blocks.retain(|&(lblk, sblk)| {
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                let real_blk = known_blocks[lblk];
                if real_blk != sblk {
                    src_out.push(sblk);
                    dst_out.push(real_blk);
                }
                false
            } else {
                true
            }
        });
    }

    /// Returns `true` when enough free staging blocks exist to prelaunch `[next_pos .. next_pos + draft_k]`
    /// across any 16-token KV block boundary without stalling the PP4 pipeline.
    pub(super) fn can_prelaunch_blocks(
        &self,
        next_pos: usize,
        draft_k: usize,
        block_size: usize,
        cap: usize,
        known_blocks: &[i32],
    ) -> bool {
        let bs = block_size.max(1);
        let start_lblk = next_pos / bs;
        let end_lblk = (next_pos + draft_k) / bs;
        let mut needed = 0usize;
        for lblk in start_lblk..=end_lblk {
            if self.staged_block_for(lblk).is_some() {
                continue;
            }
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                continue;
            }
            needed += 1;
        }
        self.free_staging_blocks(cap) >= needed
    }
}

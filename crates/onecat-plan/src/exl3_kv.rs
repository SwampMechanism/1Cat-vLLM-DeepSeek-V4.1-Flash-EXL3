// SPDX-License-Identifier: Apache-2.0
//! Physical MLA layout for PP2 x TP4. A logical Radix page always spans 16
//! target tokens; only the compressed and index rows use the physical page ID.

use crate::KvCodecKind;

pub const MLA_MAX_CONTEXT: usize = 1 << 20;
pub const WINDOW_TOKENS: usize = 128;
pub const WINDOW_CHECKPOINTS: usize = 16;
pub const WINDOW_ROW_BYTES: usize = 512 * 2;
const SCORE_LIMIT: usize = 64 << 20;

/// Inputs are bounded at EXL3 admission (batch <= 256, step <= 65535,
/// context <= 1M). Graph buckets never exceed the planned active batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaLayout {
    pub stride: usize,
    pub slots: usize,
    pub checkpoints: usize,
    pub packed: bool,
}

impl MlaLayout {
    pub fn new(batch: usize, step: usize, prefix: bool, codec: KvCodecKind) -> Self {
        Self {
            // All rows of a prefill/verify are written before its first query
            // reads. Keep the previous window intact even on complete rejection.
            stride: WINDOW_TOKENS + step,
            slots: batch + 1,
            checkpoints: if prefix { WINDOW_CHECKPOINTS } else { 0 },
            packed: codec == KvCodecKind::Nvfp4Planar,
        }
    }

    /// A separate tail area per checkpoint. Neither part grows with context.
    pub fn window_layer_bytes(self) -> usize {
        (self.slots * self.stride + self.checkpoints * WINDOW_TOKENS) * WINDOW_ROW_BYTES
    }

    /// Rows within each page are striped across four TP owners. The packed
    /// format is internal to MLA: E2M1 plus E4M3/16 (KV) or E8M0/32 (index).
    pub fn page_bytes(self, ratio: usize) -> (usize, usize) {
        let local_rows = if ratio == 2 { 2 } else { 4 };
        let (latent, index) = if self.packed { (288, 68) } else { (1024, 256) };
        (latent * local_rows, index * local_rows)
    }

    /// Include an imported mirror if a PP cut is interior to a sharing group.
    /// The first two layers have only local attention (zero history bytes).
    pub fn history_bytes(self, layers: std::ops::Range<usize>) -> usize {
        [(2, 8, 2), (8, 14, 2), (14, 20, 2), (20, 40, 1)]
            .into_iter()
            .filter(|&(lo, hi, _)| layers.start < hi && lo < layers.end)
            .map(|(_, _, ratio)| {
                let (kv, idx) = self.page_bytes(ratio);
                kv + idx
            })
            .sum()
    }
}

/// Stage zero has no draft. Generate both frequency sets and C2's preceding
/// row once per step. Stage one retains absolute tables for the independent
/// draft/context streams, which can outlive the current target token batch.
pub fn rope_rows(first: bool, context: usize, step: usize) -> (usize, usize) {
    if first {
        (step, 2 * step)
    } else {
        (context.max(16384), context.max(16384))
    }
}

/// Keep the *byte* bound monotone for the auto-context search. Never cut the
/// history axis; split queries instead. One full 1M FP32 row needs 4 MiB.
pub fn index_score_bytes(columns: usize) -> usize {
    columns.saturating_mul(256 * 4).min(SCORE_LIMIT)
}

/// Reserve the same post-load space as the pre-load plan, including the
/// sidecar and its graph-stable scratch which have not been allocated yet.
pub fn draft_scratch_bytes(rows: usize, tokens: usize) -> u64 {
    (tokens.clamp(512, 2048) * (3 * 5120 * 2 + 12) + (rows + 1) * 3 * 256 * 512 * 2 + (1 << 20))
        as u64
}

pub fn kv_headroom(last: bool, draft: u64, rows: usize, tokens: usize) -> u64 {
    let scratch = if draft == 0 {
        0
    } else {
        draft_scratch_bytes(rows, tokens)
    };
    let floor = if last { 5 * super::GIB } else { 2 * super::GIB };
    floor.max(2 * super::GIB + draft) + scratch
}

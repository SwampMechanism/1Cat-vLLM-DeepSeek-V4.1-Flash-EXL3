// SPDX-License-Identifier: Apache-2.0
//! Startup evidence only. Count successful dispatches, not feature flags or
//! predicted layer schedules. Only the PP graph owner can confirm end_capture.

use super::DeepseekV41Rank;
use crate::GraphCaptureDims;

const ENABLED: bool = cfg!(any(feature = "target12-reuse", feature = "target12-fused"));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Paths {
    pub reuse11_fill: usize,
    pub reuse11_hit: usize,
    pub grouped13: usize,
    pub direct_push: usize,
    #[cfg(feature = "mla-compressor-overlap")]
    pub compressor_overlap: usize,
    #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
    pub ll_post_ffn: usize,
    #[cfg(feature = "exl3-flow-zip")]
    pub flow: [usize; 2], // Successful narrow, wide local routes.
}

#[derive(Default)]
enum Phase {
    #[default]
    Idle,
    Warmup,
    Recording,
    Complete(i32, i32, Paths),
}

#[derive(Debug)]
struct Group {
    rows: i32,
    paths: Paths,
    key_horizons: Vec<(u64, i32)>,
}

#[derive(Default)]
pub(super) struct Recordings {
    phase: Phase,
    groups: Vec<Group>,
}

impl Recordings {
    // A new preparation discards any unconfirmed (failed) optional capture.
    pub(super) fn prepare(&mut self, d: GraphCaptureDims) {
        self.phase = if ENABLED && d.num_seqs == 1 && matches!(d.num_tokens, 1 | 5 | 6) {
            Phase::Warmup
        } else {
            Phase::Idle
        };
    }

    pub(super) fn observe(&mut self, d: GraphCaptureDims, paths: Paths) {
        if ENABLED {
            self.phase = match self.phase {
                Phase::Warmup => Phase::Recording,
                Phase::Recording => Phase::Complete(d.num_tokens, d.max_kv_len, paths),
                _ => Phase::Idle,
            };
        }
    }

    fn confirm(&mut self, key: u64) {
        let Phase::Complete(rows, horizon, paths) = std::mem::take(&mut self.phase) else {
            return;
        };
        // Outside capture. Split the group if any tier took a different path.
        let entry = (key, horizon);
        if let Some(g) = self
            .groups
            .iter_mut()
            .find(|g| g.rows == rows && g.paths == paths)
        {
            g.key_horizons.push(entry);
        } else {
            self.groups.push(Group {
                rows,
                paths,
                key_horizons: vec![entry],
            });
        }
    }
}

impl DeepseekV41Rank {
    /// Call after the TP-wide successful capture vote, never for a warmup or replay.
    pub fn note_b1_graph_captured(&mut self, key: u64) {
        let per_rank = cfg!(feature = "exl3-flow-zip") || cfg!(feature = "mla-compressor-overlap");
        if ENABLED && (self.rank == 0 || per_rank) {
            self.b1_graphs.confirm(key);
        }
    }

    /// Once at the end of PP startup. Recording is not evidence of later graph use.
    pub fn report_b1_graphs(&mut self) {
        if ENABLED && self.rank == 0 {
            tracing::info!(
                stage = self.pp_stage,
                reuse_enabled = cfg!(feature = "target12-reuse"),
                grouped_enabled = cfg!(feature = "chain13"),
                push_enabled = cfg!(feature = "target12-fused"),
                groups = ?self.b1_graphs.groups,
                "PP B1 graph recordings (per-graph layer counts)"
            );
        }
        #[cfg(feature = "mla-compressor-overlap")]
        for group in &self.b1_graphs.groups {
            tracing::info!(
                stage = self.pp_stage,
                rank = self.rank,
                rows = group.rows,
                compressor_overlap = group.paths.compressor_overlap,
                key_horizons = ?group.key_horizons,
                "MLA compressor overlap recordings"
            );
        }
        #[cfg(feature = "exl3-flow-zip")]
        for group in &self.b1_graphs.groups {
            tracing::info!(
                stage = self.pp_stage,
                rank = self.rank,
                rows = group.rows,
                narrow = group.paths.flow[0],
                wide = group.paths.flow[1],
                captures = group.key_horizons.len(),
                "EXL3 route recordings"
            );
        }
        self.b1_graphs = Recordings::default();
    }
}

#[cfg(any(feature = "target12-reuse", feature = "target12-fused"))]
#[test]
fn count_confirmed_b1_recordings_only() {
    let mut log = Recordings::default();
    let mut d = GraphCaptureDims {
        num_seqs: 1,
        num_tokens: 5,
        max_q_len: 5,
        max_kv_len: 5120,
        max_blocks_per_seq: 16_385,
    };
    let paths = Paths {
        reuse11_fill: 3,
        reuse11_hit: 15,
        grouped13: 20,
        direct_push: 20,
        #[cfg(feature = "mla-compressor-overlap")]
        compressor_overlap: 3,
        #[cfg(all(feature = "ll-post-ffn", feature = "target12-reuse"))]
        ll_post_ffn: 17,
        #[cfg(feature = "exl3-flow-zip")]
        flow: [10, 10],
    };
    log.prepare(d);
    log.observe(d, paths);
    log.confirm(1); // warmup alone
    log.prepare(d);
    log.observe(d, paths);
    log.observe(d, paths); // failed end_capture, no confirmation
    for (key, horizon) in [(2, 5120), (3, 8192)] {
        log.prepare(d);
        d.max_kv_len = horizon;
        log.observe(d, Paths::default());
        log.observe(d, paths);
        log.confirm(key);
    }
    d.num_seqs = 2;
    d.num_tokens = 10;
    log.prepare(d);
    log.observe(d, paths);
    log.observe(d, paths);
    log.confirm(4);
    assert_eq!(log.groups.len(), 1);
    assert_eq!(log.groups[0].paths, paths);
    assert_eq!(log.groups[0].key_horizons, [(2, 5120), (3, 8192)]);
}

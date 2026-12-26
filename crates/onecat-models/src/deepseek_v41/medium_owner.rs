// SPDX-License-Identifier: Apache-2.0
//! Startup admission for measured B1 verify envelopes, independent of decode.

use super::{FIRST_LONG_OWNER, GraphCaptureDims, VerifyOwner};

// (graph horizon, lowest measured live end including anchor and all drafts).
// These are token counts, not compressed columns. Both M5 and M6 passed on
// both TP4 groups at each ratio. H=8192 failed; it is only a lower boundary.
const WINDOWS: [(i32, i32); 4] = [
    (32_768, 8_193),
    (65_536, 32_769),
    (67_584, 65_537),
    (98_304, 67_585),
];

#[derive(Debug, Default)]
pub(super) struct Admission([Option<i32>; WINDOWS.len()]);

impl VerifyOwner {
    pub(super) fn preflight(
        tiers: &[i32],
        mut ready: impl FnMut(&[i32]) -> bool,
        mut all: impl FnMut(bool) -> bool,
    ) -> Self {
        // Preserve the original decision even if the native library declines
        // a medium width. Never mix a failed collective with a local retry.
        let first_long = tiers.partition_point(|&h| h < FIRST_LONG_OWNER);
        let long = all(ready(&tiers[first_long..]));
        // The engine publishes only successfully captured prefixes for each
        // K and replays the first H >= max_kv_len. Without the 8192 tier the
        // 32768 graph starts at 1025, outside the measured envelope.
        let ordered = tiers.windows(2).all(|w| w[0] < w[1]);
        let medium = WINDOWS.map(|(h, low)| {
            let covered = ordered && tiers.windows(2).any(|w| w[1] == h && w[0] >= low - 1);
            // Fixed vote order even on descriptor failure or missing tiers.
            // Check every source and both exact row counts before this vote.
            all(long && covered && ready(&[h])).then_some(h)
        });
        Self {
            long,
            medium: Admission(medium),
        }
    }
}

impl Admission {
    pub(super) fn enabled(&self, d: GraphCaptureDims, table_stride: usize) -> bool {
        d.num_seqs == 1
            && matches!(d.num_tokens, 5 | 6)
            && d.max_q_len == d.num_tokens
            && d.max_blocks_per_seq as usize == table_stride
            && self.0.contains(&Some(d.max_kv_len))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{DeepseekV41Rank, LongIndex, long_index, owner_tiles_ready};
    use super::*;
    use crate::deepseek_v41::mla::sampled_score_stride;
    use onecat_ops::OnecatMlaIndexPartialDesc;

    const STRIDE: usize = 16_385;

    fn graph(h: i32, k: i32) -> GraphCaptureDims {
        GraphCaptureDims {
            num_seqs: 1,
            num_tokens: k,
            max_q_len: k,
            max_kv_len: h,
            max_blocks_per_seq: STRIDE as i32,
        }
    }

    #[test]
    fn actual_verify_tiers_drive_both_preflight_and_dispatch() {
        for near in [false, true] {
            let mut tiers = DeepseekV41Rank::B1_HORIZONS.to_vec();
            if near {
                tiers.insert(2, 8192);
            }
            for (id, ratio) in [(2, 2), (8, 2), (14, 2), (20, 1)] {
                let score = OnecatMlaIndexPartialDesc {
                    ratio,
                    page_size_comp: 16 / ratio,
                    max_blocks_per_seq: STRIDE as i32,
                    ..Default::default()
                };
                let mut checked = Vec::new();
                let plan = VerifyOwner::preflight(
                    &tiers,
                    |hs| {
                        owner_tiles_ready(id, score, hs, &[5, 6], |d| {
                            assert_eq!(d.max_blocks_per_seq, STRIDE as i32);
                            checked.push((d.num_rows, d.max_comp_len));
                            Ok(())
                        })
                    },
                    |ok| ok,
                );
                assert_eq!(checked.len(), if near { 18 } else { 16 });
                for k in [5, 6] {
                    for &h in &tiers {
                        let w = sampled_score_stride(h / ratio, k);
                        let want = h >= 65_536 || (h == 32_768 && near);
                        if want {
                            assert_eq!(w * ratio, h);
                        }
                        assert_eq!(checked.contains(&(k, h / ratio)), want);
                        let owner = plan.enabled(graph(h, k), STRIDE)
                            && long_index(true, id, ratio, k, w, h) == LongIndex::Source;
                        assert_eq!(owner, want, "near={near} L{id} M{k} H{h}");
                    }
                }
            }
        }
    }

    #[test]
    fn reject_unmeasured_lower_ends_missing_tiers_and_non_graph_shapes() {
        for (h, boundary) in [
            (32_768, 8192),
            (65_536, 32_768),
            (67_584, 65_536),
            (98_304, 67_584),
        ] {
            for (prev, admitted) in [(boundary - 1, false), (boundary, true)] {
                let plan = VerifyOwner::preflight(&[prev, h, 131_072], |_| true, |ok| ok);
                assert_eq!(plan.enabled(graph(h, 5), STRIDE), admitted);
                assert_eq!(plan.enabled(graph(h, 6), STRIDE), admitted);
                assert!(plan.enabled(graph(131_072, 6), STRIDE));
            }
        }
        // 98304 now starts at 65537, not 67585. Never extrapolate across a gap.
        let tiers = [1024, 8192, 32_768, 65_536, 98_304, 131_072];
        let plan = VerifyOwner::preflight(&tiers, |_| true, |ok| ok);
        for h in [5120, 8192, 32_767, 65_537, 67_584, 98_304, 114_688] {
            assert!(!plan.enabled(graph(h, 5), STRIDE));
        }
        for k in [1, 2, 4, 7, 10, 12] {
            assert!(!plan.enabled(graph(32_768, k), STRIDE));
        }
        let mut d = graph(32_768, 5);
        assert!(plan.enabled(d, STRIDE));
        assert!(!plan.enabled(d, STRIDE - 1));
        d.num_seqs = 2;
        assert!(!plan.enabled(d, STRIDE));
        d.num_seqs = 1;
        d.max_q_len = 6;
        assert!(!plan.enabled(d, STRIDE));
    }

    #[test]
    fn native_and_peer_declines_cannot_change_the_long_vote_or_skip_a_barrier() {
        let tiers = [8192, 32_768, 65_536, 67_584, 98_304, 131_072];
        let mut votes = Vec::new();
        let plan = VerifyOwner::preflight(
            &tiers,
            |hs| {
                let score = OnecatMlaIndexPartialDesc {
                    ratio: 2,
                    ..Default::default()
                };
                owner_tiles_ready(14, score, hs, &[5, 6], |d| {
                    anyhow::ensure!((d.num_rows, d.max_comp_len) != (6, 32_768));
                    Ok(())
                })
            },
            |ok| {
                votes.push(ok);
                ok && votes.len() != 4 // A peer declined H=67584.
            },
        );
        assert_eq!(votes, [true, true, false, true, true]);
        for k in [5, 6] {
            for h in [32_768, 98_304, 131_072] {
                assert!(plan.enabled(graph(h, k), STRIDE));
            }
            for h in [65_536, 67_584] {
                assert!(!plan.enabled(graph(h, k), STRIDE));
            }
        }
        votes.clear();
        let plan = VerifyOwner::preflight(
            &tiers,
            |_| false,
            |ok| {
                votes.push(ok);
                ok
            },
        );
        assert_eq!(votes, [false; 5]);
        assert!(tiers.iter().all(|&h| !plan.enabled(graph(h, 6), STRIDE)));
    }
}

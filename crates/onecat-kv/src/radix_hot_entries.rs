// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Deterministic hot-block ordering and bounded digests of the resident radix tree.

use super::{NodeId, ROOT_ID, UnifiedRadixCache};

impl UnifiedRadixCache {
    /// Returns `(block_hash, lock_ref, last_access_tick, hit_count)` for every resident L1 block,
    /// ordered hottest-first (pinned blocks first, then most recent tick, refcount, and hit count).
    pub fn hot_entries(&self) -> Vec<(u64, u32, u64, u64)> {
        let mut entries = Vec::with_capacity(self.total_blocks);
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            let Some(node) = slot else {
                continue;
            };
            for &h in &node.keys {
                entries.push((h, node.lock_ref, node.last_access_tick, node.hit_count));
            }
        }
        entries.sort_unstable_by(|a, b| {
            (b.1 > 0)
                .cmp(&(a.1 > 0))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        entries
    }

    /// Returns up to `max_entries` hottest `(block_hash, lock_ref, last_access_tick, hit_count)`
    /// tuples in the exact same order as [`Self::hot_entries`] without allocating or sorting all
    /// `total_blocks` entries (sorts only compressed RadixTree nodes + bounded `<= max_entries`
    /// tie-break heap on the boundary group -> O(nodes log nodes + boundary_len * log k)).
    pub fn hot_entries_top_k(&self, max_entries: usize) -> Vec<(u64, u32, u64, u64)> {
        if max_entries == 0 || self.total_blocks == 0 {
            return Vec::new();
        }
        let mut nodes: Vec<(bool, u64, u32, u64, NodeId)> = Vec::with_capacity(self.live_nodes);
        for (nid, slot) in self.nodes.iter().enumerate() {
            if nid == ROOT_ID {
                continue;
            }
            let Some(node) = slot else {
                continue;
            };
            if node.keys.is_empty() {
                continue;
            }
            nodes.push((
                node.lock_ref > 0,
                node.last_access_tick,
                node.lock_ref,
                node.hit_count,
                nid,
            ));
        }
        nodes.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
        });

        let mut out = Vec::with_capacity(max_entries.min(self.total_blocks));
        let mut idx = 0usize;
        while idx < nodes.len() && out.len() < max_entries {
            let (pinned, tick, lock_ref, hit_count, _) = nodes[idx];
            let mut end = idx + 1;
            let mut group_blocks = self.nodes[nodes[idx].4]
                .as_ref()
                .map_or(0, |n| n.keys.len());
            while end < nodes.len()
                && nodes[end].0 == pinned
                && nodes[end].1 == tick
                && nodes[end].2 == lock_ref
                && nodes[end].3 == hit_count
            {
                group_blocks += self.nodes[nodes[end].4]
                    .as_ref()
                    .map_or(0, |n| n.keys.len());
                end += 1;
            }
            let rem = max_entries - out.len();
            if group_blocks <= rem {
                let mut hashes = Vec::with_capacity(group_blocks);
                for &(_, _, _, _, nid) in &nodes[idx..end] {
                    if let Some(node) = self.node(nid) {
                        hashes.extend_from_slice(&node.keys);
                    }
                }
                hashes.sort_unstable();
                for h in hashes {
                    out.push((h, lock_ref, tick, hit_count));
                }
            } else {
                let mut heap: std::collections::BinaryHeap<u64> =
                    std::collections::BinaryHeap::with_capacity(rem + 1);
                for &(_, _, _, _, nid) in &nodes[idx..end] {
                    if let Some(node) = self.node(nid) {
                        for &h in &node.keys {
                            if heap.len() < rem {
                                heap.push(h);
                            } else if let Some(&worst) = heap.peek()
                                && h < worst
                            {
                                let _ = heap.pop();
                                heap.push(h);
                            }
                        }
                    }
                }
                let mut hashes = heap.into_vec();
                hashes.sort_unstable();
                for h in hashes {
                    out.push((h, lock_ref, tick, hit_count));
                }
            }
            idx = end;
        }
        out
    }

    /// Returns up to `max_hashes` hottest L1-resident prefix block hashes ordered by recency/refcount.
    pub fn radix_digest(&self, max_hashes: usize) -> Vec<u64> {
        if max_hashes == 0 || self.total_blocks == 0 {
            return Vec::new();
        }
        self.hot_entries_top_k(max_hashes)
            .into_iter()
            .map(|(h, _, _, _)| h)
            .collect()
    }
}

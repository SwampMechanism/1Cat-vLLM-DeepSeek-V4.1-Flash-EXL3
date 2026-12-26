// SPDX-License-Identifier: Apache-2.0
//! Offline whole-expert placement. Only a validated, explicit Top6 profile
//! enables this policy. Neither the width plan nor routing decisions change.

use std::cmp::Reverse;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use super::{Geometry, Plan, Shard, build_shards, expert_bytes, scale_row_bytes};
use crate::st_reader::UniqueMap;

/// Trusted pack inputs, separate from the histogram. The byte limits are what
/// remains on each rank for *all* routed banks after reserving everything else.
pub(crate) struct EpProfile<'a> {
    pub json: &'a [u8],
    pub pp_partition: &'a [usize],
    pub rank_bank_bytes: &'a [u64],
    pub slots_per_layer: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Histogram {
    format: String,
    version: u32,
    top_k: u32,
    tokens: u64,
    widths_fnv64: Vec<u64>,
    layers: UniqueMap<Vec<u64>>,
}

impl EpProfile<'_> {
    /// Validate the entire capture, even when only the second PP stage is being
    /// planned. All layers must cover the same cohort of real token rows.
    fn frequencies(&self, plan: &Plan) -> Result<Vec<Vec<u64>>> {
        ensure!(
            self.json.len() <= super::EXL3_TOP6_MAX_BYTES
                && self.json.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{'),
            "expected an EXL3 Top6 JSON object of at most 1 MiB"
        );
        let mut hist: Histogram =
            serde_json::from_slice(self.json).context("invalid EXL3 Top6 profile")?;
        let g = plan.geometry;
        ensure!(
            hist.format == "onecat_exl3_top6"
                && hist.version == 1
                && hist.top_k == 6
                && hist.tokens > 0,
            "expected onecat_exl3_top6 v1 with top_k=6 and positive tokens"
        );
        ensure!(
            hist.widths_fnv64 == plan.width_hashes(self.pp_partition)?,
            "EXL3 Top6 precision schedule or PP partition mismatch"
        );
        ensure!(
            hist.layers.0.len() == g.layers,
            "incomplete or extra EXL3 Top6 layers"
        );
        let expected = hist
            .tokens
            .checked_mul(6)
            .context("EXL3 Top6 total overflow")?;
        let mut result = Vec::with_capacity(g.layers);
        for layer in 0..g.layers {
            let hits = hist
                .layers
                .0
                .remove(&layer.to_string())
                .with_context(|| format!("missing EXL3 Top6 layer {layer}"))?;
            ensure!(
                hits.len() == g.experts
                    && hits.iter().all(|&n| n <= hist.tokens)
                    && hits.iter().try_fold(0u64, |s, &n| s.checked_add(n)) == Some(expected),
                "EXL3 Top6 layer {layer}: expected {} counts <= {} summing to {expected}",
                g.experts,
                hist.tokens
            );
            result.push(hits);
        }
        Ok(result)
    }
}

#[derive(Clone, Default)]
struct Rank {
    payload: u64,
    // Logical bytes times selections, not measured traffic, time or VRAM.
    demand: u128,
    arena: u64,
}

struct Expert {
    id: usize,
    bytes: u64,
    hits: u64,
}

fn assign(g: Geometry, widths: &[u8], hits: &[u64], ranks: &mut [Rank]) -> Result<Vec<usize>> {
    ensure!(
        widths.len() == g.experts && hits.len() == g.experts && !ranks.is_empty(),
        "invalid EXL3 Top6 geometry"
    );
    let scales = scale_row_bytes(g.hidden, g.inter)?;
    let mut order = Vec::with_capacity(g.experts);
    for (id, (&width, &hits)) in widths.iter().zip(hits).enumerate() {
        let bytes = expert_bytes(g.hidden, g.inter, width)?
            .checked_add(scales)
            .context("EXL3 expert size overflow")?;
        order.push(Expert { id, bytes, hits });
    }
    order.sort_unstable_by_key(|e| (Reverse(e.bytes), Reverse(e.hits), e.id));
    let mut owners = vec![0; g.experts];
    let mut cards: Vec<_> = (0..ranks.len()).collect();
    for group in order.chunks(ranks.len()) {
        // One slot per rank per group. Match larger records to lighter banks;
        // within an equal-size run, swapping owners costs no residual bytes.
        cards.sort_unstable_by_key(|&r| (ranks[r].payload, ranks[r].demand, r));
        let mut remaining = cards.as_mut_slice();
        for run in group.chunk_by(|a, b| a.bytes == b.bytes) {
            let (chosen, rest) = remaining.split_at_mut(run.len());
            remaining = rest;
            chosen.sort_unstable_by_key(|&r| (ranks[r].demand, ranks[r].payload, r));
            for (e, &r) in run.iter().zip(chosen.iter()) {
                let rank = &mut ranks[r];
                rank.payload = rank
                    .payload
                    .checked_add(e.bytes)
                    .context("EXL3 stage size overflow")?;
                rank.demand = rank
                    .demand
                    .checked_add(u128::from(e.hits) * u128::from(e.bytes))
                    .context("EXL3 stage demand overflow")?;
                owners[e.id] = r;
            }
        }
    }
    Ok(owners)
}

/// Freeze only the small descriptors, not any code or scale payloads.
pub(super) struct StagePlacement {
    pub(super) range: Range<usize>,
    layers: Vec<Vec<Shard>>,
}

impl StagePlacement {
    pub(super) fn prepare(plan: &Plan, range: Range<usize>, input: EpProfile<'_>) -> Result<Self> {
        let g = plan.geometry;
        let tp = input.rank_bank_bytes.len();
        ensure!(
            plan.ep && matches!(tp, 2 | 4 | 8) && g.experts >= tp,
            "invalid EXL3 Top6 EP group"
        );
        ensure!(
            input.slots_per_layer >= g.experts.div_ceil(tp),
            "insufficient EXL3 Top6 slots per layer for {} experts on {tp} ranks",
            g.experts
        );
        ensure!(
            plan.rows.len() == g.layers
                && input.pp_partition.len() <= g.layers
                && !input.pp_partition.contains(&0),
            "invalid EXL3 Top6 partition"
        );
        let hits = input.frequencies(plan)?;
        // width_hashes checked the partition sum and overflow above.
        let mut start = 0;
        ensure!(
            input.pp_partition.iter().any(|&count| {
                let first = start;
                start += count;
                range == (first..start)
            }),
            "EXL3 Top6 requires one complete PP stage"
        );

        let mut ranks = vec![Rank::default(); tp];
        let mut layers = Vec::with_capacity(range.len());
        for layer in range.clone() {
            let widths = &plan.rows[layer];
            let owners = assign(g, widths, &hits[layer], &mut ranks)?;
            let parts = build_shards(g, widths, tp, layer, Some(&owners))?;
            for (r, part) in parts.iter().enumerate() {
                ensure!(
                    (1..=input.slots_per_layer).contains(&part.rows),
                    "EXL3 Top6 slot violation at layer {layer}, rank {r}"
                );
                let rank = &mut ranks[r];
                rank.arena = rank
                    .arena
                    .checked_add(part.bank_bytes(g)?)
                    .context("EXL3 stage arena overflow")?;
                ensure!(
                    rank.arena <= input.rank_bank_bytes[r],
                    "EXL3 Top6 layer {layer}, rank {r}: routed arena {} exceeds budget {} bytes",
                    rank.arena,
                    input.rank_bank_bytes[r]
                );
            }
            layers.push(parts);
        }
        Ok(Self { range, layers })
    }

    pub(super) fn shards(&self, layer: usize, tp: usize) -> Result<&[Shard]> {
        ensure!(
            self.range.contains(&layer),
            "layer {layer} outside EXL3 Top6 stage"
        );
        let parts = &self.layers[layer - self.range.start];
        ensure!(parts.len() == tp, "EXL3 Top6 rank count mismatch");
        Ok(parts)
    }
}

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;

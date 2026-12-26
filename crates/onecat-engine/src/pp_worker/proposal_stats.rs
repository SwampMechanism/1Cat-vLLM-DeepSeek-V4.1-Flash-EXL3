// SPDX-License-Identifier: Apache-2.0
//! Read-only W4early shadow on deterministic TP4 verify prefixes. The caller
//! selects rank zero, every eighth round, B1, T=1, top-k=64, top-p=1,
//! min-p=0 and no penalties, and supplies matching snapshots before reuse.

use std::cmp::Ordering;

const TP: usize = 4;
const K: usize = 64;
const STRIDE: usize = 2 * K + 2;
const STEPS: usize = 5;
const EARLY: usize = 2;
const UNIT: f64 = 8_388_608.0;
const WINDOW: u32 = 32;

#[derive(Clone, Copy)]
struct Pick {
    score: f32,
    id: u32,
}

impl Pick {
    fn local(packet: &[u32], i: usize) -> Self {
        Self {
            score: f32::from_bits(packet[i]),
            id: packet[K + i],
        }
    }

    // As in the CUDA merge, even +0 and -0 tie by global ID.
    fn order(&self, other: &Self) -> Ordering {
        if self.score == other.score {
            self.id.cmp(&other.id)
        } else {
            other.score.total_cmp(&self.score)
        }
    }
}

fn valid_local(packet: &[u32], rank: usize, width: u32) -> bool {
    let start = rank as u32 * width;
    let shard = start..start + width;
    let ids = &packet[K..2 * K];
    let lse = f32::from_bits(packet[2 * K]);
    let probe = f32::from_bits(packet[2 * K + 1]);
    // No padding in this mode. The optional probe defaults to -infinity.
    if !lse.is_finite() || probe.is_nan() || probe == f32::INFINITY {
        return false;
    }
    for i in 0..K {
        let pick = Pick::local(packet, i);
        if !pick.score.is_finite()
            || !shard.contains(&pick.id)
            || ids[..i].contains(&pick.id)
            || (i > 0 && pick.order(&Pick::local(packet, i - 1)).is_lt())
        {
            return false;
        }
    }
    true
}

fn winners(step: &[u32], width: u32) -> Option<[Pick; TP]> {
    let mut picks: [Pick; TP] = std::array::from_fn(|r| Pick {
        score: f32::from_bits(step[2 * r]),
        id: step[2 * r + 1],
    });
    for (rank, pick) in picks.iter().enumerate() {
        // Disjoint shards also guarantee distinct winners within the step.
        if !pick.score.is_finite() || pick.id / width != rank as u32 {
            return None;
        }
    }
    picks.sort_unstable_by(Pick::order);
    Some(picks)
}

// proposal.mjs: mass on the 23-bit midpoint grid, expressed as fractions.
// The last positive bin catches the remainder. Only P rounds its CDF to f32.
fn tickets<const N: usize>(mut p: [f64; N], round: impl Fn(f64) -> f64) -> Option<[f64; N]> {
    if p.iter().any(|x| !x.is_finite() || *x < 0.0) || (p.iter().sum::<f64>() - 1.0).abs() > 1e-5 {
        return None;
    }
    let last = p.iter().rposition(|&x| x > 0.0)?;
    let (mut cdf, mut prev) = (0.0, 0.0);
    for (i, mass) in p.iter_mut().enumerate().take(last + 1) {
        cdf = round(cdf + *mass);
        let end = if i == last {
            UNIT
        } else {
            (cdf * UNIT + 0.5).floor().min(UNIT)
        };
        *mass = (end - prev) / UNIT;
        prev = end;
    }
    Some(p)
}

fn target(gather: &[u32], vk: usize, j: usize, w: &[Pick; TP]) -> Option<[f64; TP]> {
    let rows: [&[u32]; TP] = std::array::from_fn(|r| {
        let start = (r * vk + j) * STRIDE;
        &gather[start..start + STRIDE]
    });
    // Four sorted lists, only K pops: no cursor can reach K before the last pop.
    let mut cursor = [0; TP];
    let top: [Pick; K] = std::array::from_fn(|_| {
        let mut rank = 0;
        let mut best = Pick::local(rows[0], cursor[0]);
        for r in 1..TP {
            let next = Pick::local(rows[r], cursor[r]);
            if next.order(&best).is_lt() {
                best = next;
                rank = r;
            }
        }
        cursor[rank] += 1;
        best
    });
    // compute_filtered_probs_t0: normalize the global K in order, not the
    // whole vocab (LSE) or just the intersection. Host exp models CUDA expf.
    let max = top[0].score;
    let weights = top.map(|x| f64::from(x.score - max).exp() as f32);
    let inv = weights.iter().sum::<f32>().recip();
    let p = tickets(weights.map(|x| f64::from(x * inv)), |s| f64::from(s as f32))?;
    Some(w.map(|pick| {
        top.iter()
            .position(|x| x.id == pick.id)
            .map_or(0.0, |i| p[i])
    }))
}

fn proposal(w: &[Pick; TP], j: usize) -> Option<[f64; TP]> {
    let best = f64::from(w[0].score);
    let mut q = [1.0, 0.0, 0.0, 0.0];
    if j >= EARLY || best - f64::from(w[1].score) >= 4.0 {
        return Some(q);
    }
    for i in 1..TP {
        q[i] = (f64::from(w[i].score) - best).exp();
    }
    let z = q[1..].iter().sum::<f64>(); // at least exp(-4) after the gap gate
    let tail = (z / (1.0 + z)).min(0.25);
    q[0] = 1.0 - tail;
    for mass in &mut q[1..] {
        *mass = tail * (*mass / z);
    }
    tickets(q, std::convert::identity)
}

#[derive(Clone, Copy, Default)]
struct Position {
    base: f64,
    overlap: f64,
    alt_p: f64,
    alt_q: f64,
    alt_accept: f64,
}

#[derive(Default)]
struct Stats {
    early: [Position; EARLY],
    base_tokens: f64,
    lo_tokens: f64,
    hi_tokens: f64,
}

pub(super) struct Observation {
    verify_k: usize,
    stats: Stats,
}

/// One complete round or None. Position means are local to the recorded
/// prefixes (including unreached rows); only the length bounds weight reach.
pub(super) fn observe(
    gather: &[u32],
    markov: &[u32],
    row: &[i32],
    vocab: i32,
) -> Option<Observation> {
    let vk = row.len();
    if !matches!(vk, 5 | 6)
        || gather.len() != TP * vk * STRIDE
        || markov.len() != STEPS * TP * 2
        || vocab < (TP * K) as i32
        || vocab % TP as i32 != 0
        || row.iter().any(|&id| !(0..vocab).contains(&id))
    {
        return None;
    }
    let width = vocab as u32 / TP as u32;
    for (i, packet) in gather.chunks_exact(STRIDE).enumerate() {
        if !valid_local(packet, i / vk, width) {
            return None;
        }
    }

    // One correction or bonus, plus the number of accepted drafts before trim.
    let mut stats = Stats {
        base_tokens: 1.0,
        lo_tokens: 1.0,
        hi_tokens: 1.0,
        ..Stats::default()
    };
    let (mut old, mut same) = (1.0, 1.0);
    for (j, step) in markov.chunks_exact(2 * TP).enumerate() {
        let w = winners(step, width)?;
        let Some(&draft) = row.get(j + 1) else {
            continue; // vk=5: fifth packet checked, but no fifth draft to compare
        };
        if w[0].id != draft as u32 {
            return None;
        }
        let p = target(gather, vk, j, &w)?;
        let q = proposal(&w, j)?;
        let keep = p[0].min(q[0]);
        let alt_accept: f64 = (1..TP).map(|i| p[i].min(q[i])).sum();
        if j < EARLY {
            stats.early[j] = Position {
                base: p[0],
                overlap: keep + alt_accept,
                alt_p: p[1..].iter().sum(),
                alt_q: 1.0 - q[0],
                alt_accept,
            };
        }
        // After the first accepted alternative the suffix is unknown. Count
        // that branch once, for between 1 and (vk - 1 - j) accepted drafts.
        let novel = same * alt_accept;
        same *= keep;
        old *= p[0];
        stats.base_tokens += old;
        stats.lo_tokens += same + novel;
        stats.hi_tokens += same + novel * (vk - 1 - j) as f64;
    }
    Some(Observation {
        verify_k: vk,
        stats,
    })
}

#[derive(Default)]
pub(super) struct Totals {
    valid: [u32; 2],
    invalid: u32,
    sums: [Stats; 2],
}

impl Totals {
    pub(super) fn add(&mut self, obs: Option<Observation>) {
        if let Some(Observation { verify_k, stats }) = obs {
            let i = verify_k - 5;
            self.valid[i] += 1;
            let sum = &mut self.sums[i];
            for (s, p) in sum.early.iter_mut().zip(stats.early) {
                s.base += p.base;
                s.overlap += p.overlap;
                s.alt_p += p.alt_p;
                s.alt_q += p.alt_q;
                s.alt_accept += p.alt_accept;
            }
            sum.base_tokens += stats.base_tokens;
            sum.lo_tokens += stats.lo_tokens;
            sum.hi_tokens += stats.hi_tokens;
        } else {
            self.invalid += 1;
        }
        let valid = self.valid.iter().sum::<u32>();
        if valid + self.invalid != WINDOW {
            return;
        }
        tracing::info!(valid, invalid = self.invalid, "pp_w4early_window");
        for (i, &n) in self.valid.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let sum = &self.sums[i];
            let [a, b] = sum.early;
            let scale = 1.0 / f64::from(n);
            tracing::info!(
                verify_k = i + 5,
                n,
                base_1 = a.base * scale,
                overlap_1 = a.overlap * scale,
                delta_1 = (a.overlap - a.base) * scale,
                alt_p_1 = a.alt_p * scale,
                alt_q_1 = a.alt_q * scale,
                alt_accept_1 = a.alt_accept * scale,
                base_2 = b.base * scale,
                overlap_2 = b.overlap * scale,
                delta_2 = (b.overlap - b.base) * scale,
                alt_p_2 = b.alt_p * scale,
                alt_q_2 = b.alt_q * scale,
                alt_accept_2 = b.alt_accept * scale,
                base_tokens = sum.base_tokens * scale,
                lo_tokens = sum.lo_tokens * scale,
                hi_tokens = sum.hi_tokens * scale,
                "pp_w4early"
            );
        }
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: i32 = 512;
    const WIDTH: u32 = VOCAB as u32 / TP as u32;

    // Four tied shard leaders, negligible tail; repeated drafts are legal.
    fn fixture(vk: usize) -> (Vec<u32>, [u32; STEPS * TP * 2], Vec<i32>) {
        let mut gather = vec![0; TP * vk * STRIDE];
        let mut markov = [0; STEPS * TP * 2];
        let mut row = vec![0; vk];
        row[0] = 7;
        for (i, packet) in gather.chunks_exact_mut(STRIDE).enumerate() {
            packet[1..K].fill((-128.0f32).to_bits());
            for slot in 0..K {
                packet[K + slot] = (i / vk) as u32 * WIDTH + slot as u32;
            }
            packet[2 * K + 1] = f32::NEG_INFINITY.to_bits();
        }
        for (i, pair) in markov.chunks_exact_mut(2).enumerate() {
            pair[1] = (i % TP) as u32 * WIDTH;
        }
        (gather, markov, row)
    }

    #[test]
    fn capped_ties_and_bounds_stop_before_bonus() {
        for vk in [5, 6] {
            let (g, m, row) = fixture(vk);
            let s = observe(&g, &m, &row, VOCAB).unwrap().stats;
            for p in s.early {
                assert_eq!(p.base, 0.25);
                assert_eq!(p.alt_p, 0.75);
                assert_eq!(p.alt_q, 0.25);
                assert_eq!(p.alt_accept, 0.25);
                assert_eq!(p.overlap, 0.5);
            }
            let k = (vk - 1) as f64;
            let base = (0..vk).map(|j| 0.25f64.powi(j as i32)).sum::<f64>();
            assert_eq!(s.base_tokens, base);
            assert_eq!(s.lo_tokens, base + 0.25 + 0.0625);
            assert_eq!(s.hi_tokens, base + 0.25 * k + 0.0625 * (k - 1.0));
        }
    }

    #[test]
    fn global_cut_breaks_ties_by_id_and_does_not_renormalize_q() {
        let (mut g, mut m, mut row) = fixture(6);
        g[..K].fill(0);
        m[6] = 1.0f32.to_bits();
        row[1] = (3 * WIDTH) as i32;
        // Row two: only the old winner has appreciable target mass.
        g[STRIDE] = 128.0f32.to_bits();
        let [a, b] = observe(&g, &m, &row, VOCAB).unwrap().stats.early;
        assert_eq!(a.base, 0.0);
        assert_eq!(a.alt_p, 1.0 / 64.0);
        assert_eq!(a.alt_accept, 1.0 / 64.0);
        assert_eq!(a.overlap, a.alt_accept);
        assert_eq!(b.base, 1.0);
        assert_eq!(b.overlap, 0.75);
        assert_eq!(b.alt_accept, 0.0);
    }

    #[test]
    fn target_includes_mass_outside_the_four_winners() {
        let (mut g, mut m, mut row) = fixture(6);
        // The draft is the second target candidate on its shard. The four
        // original target leaders must all remain in the denominator.
        g[1] = (-1.0f32).to_bits();
        m[1] = 1;
        row[1] = 1;
        let a = observe(&g, &m, &row, VOCAB).unwrap().stats.early[0];
        let weight = (-1.0f64).exp();
        assert!((a.base - weight / (4.0 + weight)).abs() <= 2.0 / UNIT);
        assert_eq!(a.overlap, a.base + 0.25);
    }

    #[test]
    fn gap_gate_and_uncapped_tail() {
        let (g, mut m, row) = fixture(5);
        m[0] = 4.0f32.to_bits();
        m[2 * TP] = 3.0f32.to_bits();
        let [a, b] = observe(&g, &m, &row, VOCAB).unwrap().stats.early;
        assert_eq!(a.alt_q, 0.0);
        assert_eq!(a.overlap, a.base);
        let z = 3.0 * (-3.0f64).exp();
        assert!((b.alt_q - z / (1.0 + z)).abs() <= 0.5 / UNIT);
        assert_eq!(b.alt_accept, b.alt_q);
    }

    #[test]
    fn checks_late_winners_and_even_unused_markov_packets() {
        let (g, mut m, mut row) = fixture(5);
        row[4] = WIDTH as i32;
        assert!(observe(&g, &m, &row, VOCAB).is_none());
        m[3 * TP * 2 + 2] = 1.0f32.to_bits();
        assert!(observe(&g, &m, &row, VOCAB).is_some());
        m[39] = 0;
        assert!(observe(&g, &m, &row, VOCAB).is_none());
        m[39] = 3 * WIDTH;
        m[38] = f32::NAN.to_bits();
        assert!(observe(&g, &m, &row, VOCAB).is_none());

        let (g, m, mut row) = fixture(6);
        row[5] = WIDTH as i32;
        assert!(observe(&g, &m, &row, VOCAB).is_none());
    }

    #[test]
    fn rejects_bad_shapes_shards_duplicates_order_and_nonfinite_bonus() {
        let (g, m, mut row) = fixture(6);
        assert!(observe(&g[1..], &m, &row, VOCAB).is_none());
        assert!(observe(&g, &m[..39], &row, VOCAB).is_none());
        assert!(observe(&g, &m, &row[..4], VOCAB).is_none());
        assert!(observe(&g, &m, &row, VOCAB + 1).is_none());
        for (i, x) in [
            (K, WIDTH),
            (K + 1, 0), // duplicate with a lower score, still sorted
            (K + 1, 80),
            (1, 1.0f32.to_bits()),
            (g.len() - STRIDE, f32::NAN.to_bits()),
            (g.len() - 2, f32::INFINITY.to_bits()),
            (g.len() - 1, f32::NAN.to_bits()),
        ] {
            let mut broken = g.clone();
            broken[i] = x;
            assert!(observe(&broken, &m, &row, VOCAB).is_none());
        }
        row[0] = -1;
        assert!(observe(&g, &m, &row, VOCAB).is_none());
    }

    #[test]
    fn window_counts_invalid_calls_and_resets_both_widths() {
        let mut totals = Totals::default();
        for vk in [5, 6] {
            let (g, m, row) = fixture(vk);
            totals.add(observe(&g, &m, &row, VOCAB));
        }
        for _ in 2..WINDOW - 1 {
            totals.add(None);
        }
        assert_eq!(totals.valid, [1, 1]);
        assert_eq!(totals.invalid, WINDOW - 3);
        totals.add(None);
        assert_eq!(totals.valid, [0, 0]);
        assert_eq!(totals.invalid, 0);
        assert!(totals.sums.iter().all(|s| s.early[0].base == 0.0));
    }
}

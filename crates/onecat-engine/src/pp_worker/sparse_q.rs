// SPDX-License-Identifier: Apache-2.0
//! TP4 proposal metadata only. Keep producer slot order (GROUPS * rank + group)
//! for both the CDF and the wire, including entries with zero tickets.
//!
//! Acceptance contributes min(p(x), q(x)) at **every** target ID. Rejection
//! must therefore draw from (p(x) - q(x))_+, including for unchosen x. A
//! scalar q(chosen) cannot do that. Missing IDs have zero mass; never restrict
//! p to the proposal support or renormalize q on the intersection.

use anyhow::{Result, bail, ensure};

use super::q_layout::{BRANCH, GROUPS, PACKET, STEPS, TP, WINNERS, WORDS};

const MAGIC: u32 = 0x5747_3136;
const UNIT: u32 = 1 << 23;

type Row = [[u32; 2]; WINNERS];

// Callers check the exact payload length before splitting it.
fn rows(words: &[u32]) -> &[Row] {
    let (pairs, _) = words.as_chunks::<2>();
    pairs.as_chunks::<WINNERS>().0
}

fn shard_width(vocab: i32) -> Result<u32> {
    ensure!(
        vocab > 0 && vocab % TP as i32 == 0,
        "invalid proposal vocabulary"
    );
    Ok(vocab as u32 / TP)
}

// The slots partition the vocabulary: checking ownership also proves that
// all IDs in a row are legal and distinct, even in the zero-mass tail.
fn check_slot(id: u32, slot: usize, width: u32) -> Result<()> {
    let slot = slot as u32;
    ensure!(id / width == slot / GROUPS, "invalid proposal shard");
    let group = if cfg!(feature = "pp-wide-q") && width == 32_320 {
        // Y1 stripes the original global IDs, not the producer CTAs.
        id % GROUPS
    } else {
        // Invert [floor(c * width / 80), floor((c + 1) * width / 80)).
        // floor(local * 80 / width) is wrong at uneven partition boundaries.
        let local = u64::from(id % width);
        let cta = ((local + 1) * 80 - 1) / u64::from(width);
        cta as u32 % GROUPS
    };
    ensure!(group == slot % GROUPS, "invalid proposal group");
    Ok(())
}

fn winners(row: &Row, width: u32, draft: i32) -> Result<(usize, [f64; WINNERS])> {
    let mut scores = [0.0; WINNERS];
    let mut best = 0;
    for (slot, &[bits, id]) in row.iter().enumerate() {
        check_slot(id, slot, width)?;
        let score = f64::from(f32::from_bits(bits));
        ensure!(score.is_finite(), "nonfinite proposal score");
        scores[slot] = score;
        if score > scores[best] || (score == scores[best] && id < row[best][1]) {
            best = slot;
        }
    }
    ensure!(row[best][1] as i32 == draft, "stale proposal winner");
    Ok((best, scores))
}

fn quantize(scores: [f64; WINNERS], best: usize) -> [u32; WINNERS] {
    let max = scores[best];
    let mut total = 0.0;
    let cdf = scores.map(|score| {
        total += (score - max).exp();
        total
    });
    // Round boundaries, not individual probabilities. The maximum contributes
    // exactly 1, so the last prefix divided by total is exactly 1 as well.
    let mut start = 0;
    cdf.map(|prefix| {
        let end = (prefix / total * f64::from(UNIT)).round() as u32;
        let mass = end - start;
        start = end;
        mass
    })
}

fn pick(masses: &[u32], mut ticket: u32) -> Result<usize> {
    for (slot, &mass) in masses.iter().enumerate() {
        if ticket < mass {
            return Ok(slot);
        }
        ticket -= mass;
    }
    bail!("proposal ticket outside distribution")
}

// Philox4x32-10, zero step offset. Domain 1 is exclusively for proposals;
// the GPU verifier uses 0 for its first draw and >= 2 for retries.
fn philox(seed: u64, j: u32, domain: u32) -> [u32; 4] {
    let mut c = [0, 0, j, domain];
    let mut lo = seed as u32;
    let mut hi = (seed >> 32) as u32;
    for _ in 0..10 {
        let a = 0xd251_1f53 * u64::from(c[0]);
        let b = 0xcd9e_8d57 * u64::from(c[2]);
        c = [
            (b >> 32) as u32 ^ c[1] ^ lo,
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ hi,
            a as u32,
        ];
        lo = lo.wrapping_add(0x9e37_79b9);
        hi = hi.wrapping_add(0xbb67_ae85);
    }
    c
}

// Use the PRODUCING step's per-sequence key. Acceptance and the correction
// use domain 0 or >=2; legacy proposals use domain 1, rows 0..3. These
// tickets use domain 1, rows 32..35 (including for a projected paired row).
// No future step length, batch index, shared cursor or extra RNG state.
pub(super) fn branch_tickets(seed: u64) -> Option<[u32; 4]> {
    cfg!(feature = "pp-branch-q")
        .then(|| std::array::from_fn(|j| philox(seed, 32 + j as u32, 1)[0] >> 9))
}

fn conditional<'a>(
    packet: &'a [u32],
    anchor: i32,
    drafts: &[i32],
    vocab: i32,
) -> Result<&'a [u32]> {
    ensure!(
        cfg!(feature = "pp-branch-q")
            && packet.len() == PACKET
            && packet[0] == BRANCH
            && packet[1] == anchor as u32
            && drafts.len() == STEPS,
        "missing or stale conditional Markov packet"
    );
    let mut tokens = [anchor; STEPS + 1];
    tokens[1..].copy_from_slice(drafts);
    let q = &packet[2..];
    validate(q, &tokens, vocab)?;
    Ok(q)
}

pub(super) fn check_generation(
    packet: &[u32],
    tickets: Option<[u32; 4]>,
    anchor: i32,
    drafts: &[i32],
) -> Result<()> {
    let Some(tickets) = tickets else {
        ensure!(
            !cfg!(feature = "pp-wide-q")
                && packet.len() == PACKET
                && packet[0] == MAGIC
                && packet[1] == anchor as u32
                && drafts.len() == STEPS,
            "bad legacy Markov packet"
        );
        return Ok(());
    };
    let q = conditional(packet, anchor, drafts, 129_280)?;
    for (row, (bins, ticket)) in rows(q).iter().zip(tickets).enumerate() {
        let index = pick(&bins.map(|x| x[1]), ticket)?;
        ensure!(
            bins[index][0] == drafts[row] as u32,
            "conditional Markov draw mismatch"
        );
    }
    Ok(())
}

/// `seed` is the supplied `step.seeds[0]`, already keyed for this step.
/// The caller owns the packet lifetime and binds it to the correct request.
pub(super) fn sample(
    packet: &[u32],
    anchor: i32,
    drafts: [i32; 5],
    vocab: i32,
    seed: u64,
) -> Result<([i32; 5], Vec<u32>)> {
    // Q32 has no score-packet fallback, even for a padded legacy response.
    if cfg!(feature = "pp-wide-q") || packet.first() == Some(&BRANCH) {
        let q = conditional(packet, anchor, &drafts, vocab)?;
        // The draw is bound to this offered path. A second draw here would
        // make every later distribution conditional on the wrong prefix.
        return Ok((drafts, q.to_vec()));
    }
    sample_scores(packet, anchor, drafts, vocab, seed)
}

// Legacy CPU reference. Tests exercise the same CDF and suffix rules at both
// widths; only a narrow build can dispatch to this from a real offer.
pub(super) fn sample_scores(
    packet: &[u32],
    anchor: i32,
    drafts: [i32; STEPS],
    vocab: i32,
    seed: u64,
) -> Result<([i32; STEPS], Vec<u32>)> {
    let width = shard_width(vocab)?;
    ensure!(
        packet.len() == PACKET && packet[0] == MAGIC,
        "invalid proposal packet"
    );
    ensure!(
        (0..vocab).contains(&anchor) && packet[1] == anchor as u32,
        "invalid or stale proposal anchor"
    );
    let mut proposals = drafts;
    let mut greedy_prefix = true;
    let mut q = Vec::with_capacity(WORDS);
    for (j, row) in rows(&packet[2..]).iter().enumerate() {
        let (best, scores) = winners(row, width, drafts[j])?;
        let masses = if greedy_prefix && j < STEPS - 1 {
            let masses = quantize(scores, best);
            let ticket = philox(seed, j as u32, 1)[0] >> 9;
            let chosen = pick(&masses, ticket)?;
            proposals[j] = row[chosen][1] as i32;
            // Keep this draw's full law. Only subsequent scores were
            // conditioned on a prefix that the proposal no longer follows.
            greedy_prefix = chosen == best;
            masses
        } else {
            let mut point = [0; WINNERS];
            point[best] = UNIT;
            point
        };
        for (&[_, id], mass) in row.iter().zip(masses) {
            q.extend_from_slice(&[id, mass]);
        }
    }
    Ok((proposals, q))
}

/// The one-hot suffix still carries all original IDs, including zero-ticket
/// bins. Keep them private to the producing trial, never in a log or on a slot.
#[cfg(feature = "pp-q-profile")]
#[derive(Clone)]
pub(super) struct Candidates([[u32; WINNERS]; STEPS]);

#[cfg(feature = "pp-q-profile")]
impl Candidates {
    pub(super) fn capture(q: &[u32]) -> Option<Self> {
        if q.len() != WORDS {
            return None;
        }
        let support = rows(q);
        Some(Self(std::array::from_fn(|j| support[j].map(|[id, _]| id))))
    }

    pub(super) fn contains(&self, row: usize, correction: i32) -> bool {
        self.0
            .get(row)
            .is_some_and(|ids| ids.contains(&(correction as u32)))
    }
}

/// `tokens` includes the anchor. Even a shortened verify carries all five
/// distributions; only the fifth proposal token itself can be absent.
pub(super) fn validate(q: &[u32], tokens: &[i32], vocab: i32) -> Result<()> {
    let width = shard_width(vocab)?;
    ensure!(
        q.len() == WORDS && matches!(tokens.len(), 5 | 6),
        "invalid proposal verify shape"
    );
    ensure!(
        tokens.iter().all(|t| (0..vocab).contains(t)),
        "invalid proposal verify token"
    );
    for (j, row) in rows(q).iter().enumerate() {
        let mut total = 0u64;
        for (slot, &[id, mass]) in row.iter().enumerate() {
            check_slot(id, slot, width)?;
            total += u64::from(mass);
        }
        ensure!(total == u64::from(UNIT), "invalid proposal mass sum");
        if let Some(&token) = tokens.get(j + 1) {
            ensure!(
                row.iter().any(|&[id, m]| id == token as u32 && m > 0),
                "proposal token has no mass"
            );
        }
        if j == STEPS - 1 {
            ensure!(
                row.iter().any(|&[_, m]| m == UNIT),
                "final proposal must be one-hot"
            );
        }
    }
    Ok(())
}

// Last five IDs of each stripe (Q32) or each group's last CTA (Q16).
#[cfg(test)]
fn tail_id(slot: usize, j: usize) -> u32 {
    let g = GROUPS as usize;
    let local = if cfg!(feature = "pp-wide-q") {
        32_320 - (STEPS - j) * g + slot % g
    } else {
        404 * (80 - g + slot % g) + 399 + j
    };
    (32_320 * (slot / g) + local) as u32
}

// Exercise all shards and a final point mass at the very last slot.
#[cfg(test)]
pub(super) fn test_packet(seed: u64, anchor: i32) -> (Vec<u32>, [i32; STEPS]) {
    let tickets = branch_tickets(seed);
    let mut packet = vec![
        if tickets.is_some() { BRANCH } else { MAGIC },
        anchor as u32,
    ];
    let mass = UNIT / WINNERS as u32;
    let drafts = std::array::from_fn(|j| {
        let draw = tickets.and_then(|t| t.get(j).copied());
        let slot = if tickets.is_some() {
            draw.map_or(WINNERS - 1, |t| (t / mass) as usize)
        } else {
            anchor as usize % WINNERS
        };
        for s in 0..WINNERS {
            let id = tail_id(s, j);
            if tickets.is_some() {
                let m = if draw.is_some() {
                    mass
                } else {
                    UNIT * u32::from(s == slot)
                };
                packet.extend([id, m]);
            } else {
                let score = if s == slot { 0.0 } else { f32::MIN };
                packet.extend([score.to_bits(), id]);
            }
        }
        tail_id(slot, j) as i32
    });
    (packet, drafts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::q_layout::{OTHER_WORDS, STRIDE};

    const G: usize = GROUPS as usize;
    // Width 81: CTAs 0..78 own one ID each, and CTA 79 owns the last two.
    const VOCAB: i32 = 4 * 81;
    const ANCHOR: i32 = 42;
    #[cfg(feature = "pp-branch-q")]
    const BRANCH_SEED: u64 = 0x6734_a8bc_2391_f920;

    fn fixture(active: usize) -> ([u32; PACKET], [i32; 5]) {
        let mut packet = [0; PACKET];
        packet[..2].copy_from_slice(&[MAGIC, ANCHOR as u32]);
        let mut drafts = [0; STEPS];
        for (j, row) in packet[2..].chunks_exact_mut(STRIDE).enumerate() {
            for (s, pair) in row.chunks_exact_mut(2).enumerate() {
                pair[0] = if s < active { 0 } else { f32::MIN.to_bits() };
                pair[1] = (81 * (s / G) + G * j + s % G) as u32;
            }
            drafts[j] = row[1] as i32;
        }
        (packet, drafts)
    }

    fn verify_row(proposals: [i32; 5]) -> [i32; 6] {
        let mut tokens = [ANCHOR; 6];
        tokens[1..].copy_from_slice(&proposals);
        tokens
    }

    #[test]
    fn philox_known_answers_and_proposal_domain() {
        assert_eq!(
            philox(0, 0, 0),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        // Independent BigInt products, cross-checked with philox.mjs.
        let seed = 0x0123_4567_89ab_cdef;
        assert_eq!(
            philox(seed, 2, 1),
            [0x20f4_d595, 0xe962_7d16, 0x7bba_eeb8, 0xdf7a_77a7]
        );
        assert_eq!(
            [0, 1, 2, 3].map(|j| philox(seed, j, 1)[0] >> 9),
            [6_844_671, 7_479_903, 1_079_914, 6_246_569]
        );
    }

    #[test]
    fn only_narrow_builds_accept_legacy_scores() -> Result<()> {
        let (packet, drafts) = fixture(2);
        let sampled = sample(&packet, ANCHOR, drafts, VOCAB, 4);
        let generated = check_generation(&packet, None, ANCHOR, &drafts);
        if cfg!(feature = "pp-wide-q") {
            // Even a valid synthetic score packet padded to the active width
            // cannot stand in for the missing conditional draw.
            assert!(sampled.is_err());
            assert!(generated.is_err());
        } else {
            assert_eq!(sampled?, sample_scores(&packet, ANCHOR, drafts, VOCAB, 4)?);
            generated?;
        }
        let mut wrong = packet.to_vec();
        wrong.resize(2 + OTHER_WORDS, 0);
        assert!(sample(&wrong, ANCHOR, drafts, VOCAB, 4).is_err());
        assert!(check_generation(&wrong, None, ANCHOR, &drafts).is_err());
        Ok(())
    }

    #[test]
    fn slot_ownership_covers_every_real_id_and_preserves_other_geometries() -> Result<()> {
        for id in 0..129_280 {
            let group = if cfg!(feature = "pp-wide-q") {
                id % 8
            } else {
                (id % 32_320) / 404 % 4
            };
            let slot = GROUPS * (id / 32_320) + group;
            check_slot(id, slot as usize, 32_320)?;
        }
        for slot in 0..WINNERS {
            assert!(check_slot(129_280, slot, 32_320).is_err());
            assert!(check_slot(u32::MAX, slot, 32_320).is_err());
        }
        // Even a multiple of eight still uses CTAs outside the real geometry.
        check_slot(400, 1, 32_000)?;
        assert!(check_slot(400, 0, 32_000).is_err());
        Ok(())
    }

    #[test]
    fn full_tp4_shards_use_all_bins_in_producer_order() -> Result<()> {
        let (mut packet, _) = fixture(WINNERS);
        for (s, pair) in packet[2..].chunks_exact_mut(2).enumerate() {
            pair[1] = tail_id(s % WINNERS, STEPS - 1);
        }
        let drafts = [packet[3] as i32; STEPS];
        let seed = 0x0123_4567_89ab_cdef;
        let (y, q) = sample_scores(&packet, ANCHOR, drafts, 129_280, seed)?;
        assert!(
            rows(&q)[0]
                .iter()
                .all(|pair| pair[1] == UNIT / WINNERS as u32)
        );
        let slot = if cfg!(feature = "pp-wide-q") { 26 } else { 13 };
        assert_eq!(y[0] as u32, rows(&packet[2..])[0][slot][1]);
        validate(&q, &verify_row(y), 129_280)
    }

    #[cfg(feature = "pp-branch-q")]
    #[test]
    fn conditional_uses_real_draw_without_redrawing_and_guards_every_row() -> Result<()> {
        let key = BRANCH_SEED;
        let t = branch_tickets(key).unwrap();
        assert_eq!(t, [32, 33, 34, 35].map(|j| philox(key, j, 1)[0] >> 9));
        assert_eq!(t, [2_659_540, 4_376_488, 1_210_072, 4_193_487]);
        let (packet, draws) = test_packet(key, ANCHOR);
        if cfg!(feature = "pp-wide-q") {
            assert_eq!((packet[0], packet.len()), (0x5747_3139, 322));
            assert_eq!(draws, [64_602, 96_928, 32_300, 64_631, 129_279]);
        } else {
            assert_eq!((packet[0], packet.len()), (0x5747_3137, 162));
            assert_eq!(draws, [63_827, 95_744, 31_913, 64_638, 129_279]);
        }
        check_generation(&packet, Some(t), ANCHOR, &draws)?;
        assert!(check_generation(&packet, None, ANCHOR, &draws).is_err());
        let (ids, law) = sample(&packet, ANCHOR, draws, 129_280, key ^ 17)?;
        assert_eq!(ids, draws);
        assert_eq!(law, packet[2..]);
        #[cfg(feature = "pp-q-profile")]
        {
            let candidates = Candidates::capture(&law).unwrap();
            for (j, row) in rows(&packet[2..]).iter().enumerate() {
                // Include all original global IDs, even the one-hot row's unused bins.
                assert_eq!(candidates.0[j], row.map(|[id, _]| id));
            }
        }
        assert_eq!(sample(&packet, ANCHOR, draws, 129_280, 0)?, (ids, law));
        for j in 0..4 {
            let mut wrong = t;
            wrong[j] ^= 1 << 22;
            assert!(check_generation(&packet, Some(wrong), ANCHOR, &draws).is_err());
            wrong[j] = UNIT;
            assert!(check_generation(&packet, Some(wrong), ANCHOR, &draws).is_err());
        }
        let reject = |p: &[u32]| {
            assert!(check_generation(p, Some(t), ANCHOR, &draws).is_err());
            assert!(sample(p, ANCHOR, draws, 129_280, 0).is_err());
        };
        reject(&packet[..PACKET - 1]);
        let mut other = packet.clone();
        other.resize(2 + OTHER_WORDS, 0);
        reject(&other);
        let last = PACKET - STRIDE;
        let wrong_group = if G == 8 {
            1
        } else {
            packet[last] + 404 * (GROUPS / 2)
        };
        for (i, value) in [
            (0, if G == 8 { 0x5747_3137 } else { 0x5747_3139 }),
            (0, 0x5747_3138),
            (0, MAGIC),
            (1, 0),
            (3, packet[3] + 1),
            (last, packet[last + 2]),
            (last, packet[last] + 32_320),
            (last, wrong_group),
            (PACKET - 1, u32::MAX),
        ] {
            let mut bad = packet.clone();
            bad[i] = value;
            reject(&bad);
        }
        assert!(sample(&packet, ANCHOR + 1, draws, 129_280, 0).is_err());
        assert!(check_generation(&packet, Some(t), ANCHOR, &draws[..4]).is_err());
        let mut bad = packet;
        bad[PACKET - 1] -= 1;
        bad[last + 1] += 1;
        reject(&bad);
        Ok(())
    }

    #[cfg(feature = "pp-wide-q")]
    #[test]
    fn y1_rejects_permuted_bins_and_retagged_cta_packets() -> Result<()> {
        let tickets = branch_tickets(BRANCH_SEED);
        let (packet, ids) = test_packet(BRANCH_SEED, ANCHOR);
        check_generation(&packet, tickets, ANCHOR, &ids)?;
        validate(&packet[2..], &verify_row(ids)[..5], 129_280)?;
        let reject = |p: &[u32], draws: [i32; STEPS]| {
            assert!(check_generation(p, tickets, ANCHOR, &draws).is_err());
            assert!(sample(p, ANCHOR, draws, 129_280, 0).is_err());
            assert!(validate(&p[2..], &verify_row(draws)[..5], 129_280).is_err());
        };
        // Swap whole bins in the held-out row. The law and all draws stay
        // intact, even when both masses are zero or only the rank differs.
        let last = PACKET - STRIDE;
        for slot in 1..WINNERS {
            let mut bad = packet.clone();
            bad[last..].as_chunks_mut::<2>().0.swap(0, slot);
            reject(&bad, ids);
        }

        // Rebuild the old Q32 fixture with its actual matching ticket draws.
        let mut old = packet;
        for (j, row) in old[2..].chunks_exact_mut(STRIDE).enumerate() {
            for (s, pair) in row.chunks_exact_mut(2).enumerate() {
                pair[0] = (32_320 * (s / 8) + 404 * (72 + s % 8) + 399 + j) as u32;
            }
        }
        let old_ids = [62_615, 94_128, 31_105, 64_638, 129_279];
        for magic in [0x5747_3138, 0x5747_3139] {
            old[0] = magic;
            reject(&old, old_ids);
        }
        Ok(())
    }

    #[cfg(feature = "pp-branch-q")]
    #[test]
    fn conditional_replays_both_edges_of_every_bin() -> Result<()> {
        let (p, mut ids) = test_packet(0, ANCHOR);
        let mass = UNIT / WINNERS as u32;
        for slot in 0..WINNERS {
            let first = slot as u32 * mass;
            let last = first + mass - 1;
            for (id, row) in ids.iter_mut().take(4).zip(rows(&p[2..])) {
                *id = row[slot][0] as i32;
            }
            let mut t = [first, last, first, last];
            check_generation(&p, Some(t), ANCHOR, &ids)?;
            let (draws, q) = sample(&p, ANCHOR, ids, 129_280, u64::MAX)?;
            assert_eq!(draws, ids);
            validate(&q, &verify_row(draws)[..5], 129_280)?;
            t[3] += 1;
            assert!(check_generation(&p, Some(t), ANCHOR, &ids).is_err());
        }
        Ok(())
    }

    #[test]
    fn stable_softmax_rounds_cumulative_boundaries_and_skips_empty_bins() -> Result<()> {
        let (mut packet, drafts) = fixture(0);
        let scores = [1000.0f32, -1000.0, 997.0, 999.0, 998.5];
        for (s, score) in scores.into_iter().enumerate() {
            packet[2 + 2 * s] = score.to_bits();
        }
        let (y, q) = sample_scores(&packet, ANCHOR, drafts, VOCAB, 0)?;
        validate(&q, &verify_row(y), VOCAB)?;
        let masses = rows(&q)[0].map(|[_, m]| m);
        let expected = [5_112_521, 0, 254_538, 1_880_791, 1_140_758];
        assert_eq!(&masses[..5], &expected);
        assert_eq!(masses.iter().sum::<u32>(), UNIT);
        assert_eq!(pick(&masses, 0)?, 0);
        assert_eq!(pick(&masses, 5_112_520)?, 0);
        assert_eq!(pick(&masses, 5_112_521)?, 2);
        assert_eq!(pick(&masses, UNIT - 1)?, 4);
        assert!(pick(&masses, UNIT).is_err());
        Ok(())
    }

    #[test]
    fn deviation_freezes_only_the_suffix_and_each_call_restarts() -> Result<()> {
        let (packet, drafts) = fixture(2);
        // First upper-half ticket by seed. Seed 6 would deviate at j=4,
        // which must already be deterministic even for a full greedy prefix.
        for (seed, first) in [(4, 0), (0, 1), (10, 2), (1, 3), (6, 4)] {
            let (y, q) = sample_scores(&packet, ANCHOR, drafts, VOCAB, seed)?;
            let tokens = verify_row(y);
            validate(&q, &tokens, VOCAB)?;
            validate(&q, &tokens[..5], VOCAB)?;
            for (j, row) in rows(&q).iter().enumerate() {
                let stochastic = j <= first && j < 4;
                assert!(y[j] == drafts[j] + i32::from(j == first && j < 4));
                for (s, &[id, mass]) in row.iter().enumerate() {
                    assert!(id == rows(&packet[2..])[j][s][1]);
                    let expected = match (stochastic, s) {
                        (true, 0 | 1) => UNIT / 2,
                        (false, 0) => UNIT,
                        _ => 0,
                    };
                    assert_eq!(mass, expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ties_use_global_id_even_for_signed_zero_and_unused_final_row() -> Result<()> {
        let (mut packet, mut drafts) = fixture(WINNERS);
        let last = PACKET - STRIDE;
        packet[last + 1] = 5 * GROUPS; // group 0, now larger than group 1's ID
        packet[last + 2] = (-0.0f32).to_bits();
        packet[PACKET - 1] = (VOCAB - 1) as u32;
        drafts[4] = (5 * G) as i32;
        assert!(sample_scores(&packet, ANCHOR, drafts, VOCAB, 0).is_err());
        drafts[4] = (4 * G + 1) as i32;
        let (y, q) = sample_scores(&packet, ANCHOR, drafts, VOCAB, 0)?;
        assert_eq!(rows(&q)[4][1][1], UNIT);
        validate(&q, &verify_row(y)[..5], VOCAB)
    }

    #[test]
    fn rejects_stale_or_malformed_packets_even_after_deviation() {
        let (packet, drafts) = fixture(WINNERS);
        let run = |p: &[u32], v| sample_scores(p, ANCHOR, drafts, v, 0);
        assert!(run(&[], VOCAB).is_err());
        assert!(run(&packet[..PACKET - 1], VOCAB).is_err());
        let mut invalid_anchor = packet;
        invalid_anchor[1] = u32::MAX;
        assert!(sample_scores(&invalid_anchor, -1, drafts, VOCAB, 0).is_err());
        assert!(run(&packet, 0).is_err());
        assert!(run(&packet, VOCAB + 1).is_err());
        let end = PACKET - 1;
        for (i, word) in [
            (0, 0),
            (1, 0),
            (end, packet[end - 2]),
            (end, packet[end] + 1),           // correct rank, wrong CTA group
            (end, packet[end] - 81 + GROUPS), // correct group, wrong rank
            (end, u32::MAX),
            (end - 1, f32::NAN.to_bits()),
            (end - 1, f32::INFINITY.to_bits()),
            (end - 1, f32::NEG_INFINITY.to_bits()),
            (end - 1, 1.0f32.to_bits()), // no longer matches the greedy draft
        ] {
            let mut bad = packet;
            bad[i] = word;
            assert!(run(&bad, VOCAB).is_err());
        }
    }

    #[test]
    fn validates_all_ids_and_masses_even_on_short_verify() -> Result<()> {
        let (packet, drafts) = fixture(2);
        let (y, q) = sample_scores(&packet, ANCHOR, drafts, VOCAB, 4)?;
        let tokens = verify_row(y);
        assert!(validate(&q[..WORDS - 1], &tokens, VOCAB).is_err());
        assert!(validate(&q, &tokens[..4], VOCAB).is_err());
        for (j, token) in [(0, -1), (1, 2), (2, ANCHOR), (5, VOCAB), (5, 17)] {
            let mut bad = tokens;
            bad[j] = token;
            assert!(validate(&q, &bad, VOCAB).is_err());
        }
        let last = WORDS - STRIDE;
        for (i, word) in [(1, 0), (last + 2, q[last]), (WORDS - 2, VOCAB as u32)] {
            let mut bad = q.clone();
            bad[i] = word;
            assert!(validate(&bad, &tokens[..5], VOCAB).is_err());
        }
        let mut bad = q.clone();
        bad[last + 1] -= 1;
        bad[last + 3] = 1;
        assert!(validate(&bad, &tokens[..5], VOCAB).is_err());
        let mut overflow = q;
        overflow[5] = u32::MAX;
        overflow[7] = 1;
        assert!(validate(&overflow, &tokens, VOCAB).is_err());
        Ok(())
    }

    #[test]
    fn simulated_rejection_preserves_target_with_partial_overlap() -> Result<()> {
        let (packet, drafts) = fixture(4);
        let (_, q) = sample_scores(&packet, ANCHOR, drafts, VOCAB, 0)?;
        let row = &rows(&q)[0];
        // ID 2 is proposal-only, ID 4 target-only. Even when 2 is rejected,
        // the correction at 0 must subtract the unchosen proposal mass there.
        let eighth = UNIT / 8;
        let p = [3, 1, 0, 1, 3].map(|x| x * eighth);
        let proposal: [u32; 5] =
            std::array::from_fn(|i| row.iter().find(|x| x[0] == i as u32).map_or(0, |x| x[1]));
        let residual: [u32; 5] = std::array::from_fn(|i| p[i].saturating_sub(proposal[i]));
        assert_eq!(proposal, [UNIT / 4, UNIT / 4, UNIT / 4, UNIT / 4, 0]);
        assert_eq!(residual, [eighth, 0, 0, 0, 3 * eighth]);
        let total = residual.iter().sum::<u32>();
        let mut draws = [0u32; 5];
        let mut outputs = [0u32; 5];
        const N: u32 = 32_768;
        for seed in 0..u64::from(N) {
            let (y, metadata) = sample_scores(&packet, ANCHOR, drafts, VOCAB, seed)?;
            assert!(rows(&metadata)[0] == *row);
            let i = y[0] as usize;
            draws[i] += 1;
            let [a, b, _, _] = philox(seed, 0, 0);
            // Both divisors are powers of two in this fixture only: no retries.
            let x = if a % proposal[i] < p[i] {
                i
            } else {
                pick(&residual, b % total)?
            };
            outputs[x] += 1;
        }
        for (counts, law) in [(draws, proposal), (outputs, p)] {
            for (count, mass) in counts.into_iter().zip(law) {
                if mass == 0 {
                    assert_eq!(count, 0);
                } else {
                    let observed = f64::from(count) / f64::from(N);
                    assert!((observed - f64::from(mass) / f64::from(UNIT)).abs() < 0.02);
                }
            }
        }
        Ok(())
    }
}

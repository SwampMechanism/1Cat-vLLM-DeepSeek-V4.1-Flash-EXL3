// SPDX-License-Identifier: Apache-2.0
//! Synthetic histograms and in-memory descriptors only. No checkpoint or writer.

use serde_json::{Value, json};

use super::*;
use crate::exl3::validate_exl3_mul1_v1;
use crate::pack_dsv41_exl3::{FLASH_1214, bank_disk_bytes};

fn fixture(widths: &[u8], layers: usize) -> Plan {
    Plan {
        geometry: Geometry {
            layers,
            experts: widths.len(),
            hidden: 128,
            inter: 128,
        },
        rows: vec![widths.to_vec(); layers],
        ep: true,
        profiled: None,
    }
}

fn histogram(plan: &Plan, pp: &[usize], tokens: u64, counts: &[u64]) -> Value {
    let mut hist = json!({
        "format": "onecat_exl3_top6", "version": 1, "top_k": 6, "tokens": tokens,
        "widths_fnv64": plan.width_hashes(pp).unwrap(), "layers": {}
    });
    // Reverse insertion order must not control when rank debt is applied.
    for l in (0..plan.geometry.layers).rev() {
        hist["layers"][l.to_string()] = json!(counts);
    }
    hist
}

fn profile<'a>(raw: &'a [u8], pp: &'a [usize], caps: &'a [u64], slots: usize) -> EpProfile<'a> {
    EpProfile {
        json: raw,
        pp_partition: pp,
        rank_bank_bytes: caps,
        slots_per_layer: slots,
    }
}

fn ids(plan: &Plan, layer: usize, tp: usize) -> Vec<usize> {
    let g = plan.geometry;
    let mut result = vec![usize::MAX; g.experts];
    for (rank, shard) in plan.layer_shards(layer, tp).unwrap().iter().enumerate() {
        assert_eq!(shard.channels, 0..g.inter);
        let scales = 6 * (g.hidden + g.inter) * shard.rows;
        assert_eq!(
            validate_exl3_mul1_v1(
                &shard.meta,
                shard.code_bytes,
                scales as u64,
                g.experts,
                g.hidden,
                g.inter,
            )
            .unwrap(),
            shard.rows
        );
        for (e, owner) in result.iter_mut().enumerate() {
            if shard.owns(e) {
                assert_eq!(*owner, usize::MAX);
                assert_eq!(shard.meta[16 * e + 8], plan.rows[layer][e]);
                *owner = rank;
            }
        }
    }
    assert!(result.iter().all(|&r| r < tp));
    result
}

#[test]
fn no_profile_preserves_uneven_layer_lpt_and_rotating_tp() {
    let mut plan = fixture(&[4, 5, 6, 8, 10], 2);
    plan.geometry.inter = 2304;
    for l in 0..2 {
        assert_eq!(ids(&plan, l, 2), [1, 0, 1, 1, 0]);
    }
    plan.ep = false;
    for (l, sizes) in [[640, 640, 512, 512], [512, 640, 640, 512]]
        .iter()
        .enumerate()
    {
        let mut start = 0;
        for (part, &size) in plan.layer_shards(l, 4).unwrap().iter().zip(sizes) {
            assert_eq!(part.channels, start..start + size);
            assert_eq!(part.rows, 5);
            assert!((0..5).all(|e| part.owns(e)));
            start += size;
        }
        assert_eq!(start, 2304);
    }
}

#[test]
fn profile_cannot_promote_tp_or_change_router_top_k() {
    for (force_ep, top_k) in [(false, 6), (true, 5), (true, 7)] {
        let error = Plan::open_for_pack(
            std::path::Path::new("unused"),
            &json!({"num_experts_per_tok": top_k}),
            0..1,
            force_ep,
            Some(profile(b"{}", &[1], &[100_000; 4], 2)),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("explicit EP and a top-6 router"));
    }
}

#[test]
fn short_group_uses_distinct_ranks_and_rotates_by_stage_debt() {
    let mut plan = fixture(&[4; 10], 2);
    let raw = histogram(&plan, &[2], 5, &[3; 10]).to_string();
    let caps = [3 * 13_824 + 512; 8];
    let req = |slots| profile(raw.as_bytes(), &[2], &caps, slots);
    assert!(StagePlacement::prepare(&plan, 0..2, req(1)).is_err());
    plan.profiled = Some(StagePlacement::prepare(&plan, 0..2, req(2)).unwrap());
    assert_eq!(ids(&plan, 0, 8), [0, 1, 2, 3, 4, 5, 6, 7, 0, 1]);
    assert_eq!(ids(&plan, 1, 8), [2, 3, 4, 5, 6, 7, 0, 1, 2, 3]);
}

#[test]
fn equal_size_runs_balance_top6_and_carry_demand_in_global_layer_order() {
    let mut plan = fixture(&[4; 8], 2);
    let known = br#"{
        "format":"onecat_exl3_top6", "version":1, "top_k":6, "tokens":10,
        "widths_fnv64":[16363504345009345701],
        "layers":{"0":[3,6,7,8,8,9,9,10],"1":[3,6,7,8,8,9,9,10]}
    }"#;
    let reversed = histogram(&plan, &[2], 10, &[3, 6, 7, 8, 8, 9, 9, 10]).to_string();
    for raw in [known.as_slice(), reversed.as_bytes()] {
        let input = profile(raw, &[2], &[100_000; 4], 2);
        plan.profiled = Some(StagePlacement::prepare(&plan, 0..2, input).unwrap());
        // First layer totals by rank: [13,16,15,16]. A reset would repeat row 0.
        assert_eq!(ids(&plan, 1, 4), [1, 3, 2, 3, 0, 2, 1, 0]);
        assert_eq!(ids(&plan, 0, 4), [0, 2, 1, 3, 3, 1, 2, 0]);
    }
    assert!(plan.layer_shards(0, 2).is_err());
    plan.ep = false;
    assert!(plan.layer_shards(0, 4).is_err());
}

#[test]
fn demand_includes_every_scale_vector_not_just_trellis_bytes() {
    let plan = fixture(&[10, 4, 4, 4, 4, 4, 4, 4], 1);
    let mut ranks = [Rank::default(), Rank::default()];
    // 12 tokens. At e2: 5*32_256 < 12*13_824, whereas 5*30_720 > 12*12_288.
    let hits = [5, 12, 12, 11, 10, 9, 7, 6];
    let row = assign(plan.geometry, &plan.rows[0], &hits, &mut ranks).unwrap();
    assert_eq!(row, [0, 1, 0, 1, 1, 0, 0, 1]);
    assert_eq!((ranks[0].payload, ranks[1].payload), (73_728, 55_296));
    assert_eq!((ranks[0].demand, ranks[1].demand), (548_352, 539_136));
}

#[test]
fn byte_debt_resets_only_at_pp_cut_and_caps_include_aligned_metadata() {
    let mut plan = fixture(&[10, 5, 5, 5, 4, 4, 4, 4], 4);
    let pp = [2, 2];
    let raw = histogram(&plan, &pp, 4, &[3; 8]).to_string();
    // One K5 and three K2.5 per first group. 128-B metadata costs 256 B per layer.
    let exact = [76_800 + 512, 76_800 + 512, 61_440 + 512, 61_440 + 512];
    let input = || profile(raw.as_bytes(), &pp, &exact, 2);
    for first in [0, 2] {
        plan.profiled = Some(StagePlacement::prepare(&plan, first..first + 2, input()).unwrap());
        assert_eq!(ids(&plan, first, 4), [0, 1, 2, 3, 1, 2, 3, 0]);
        assert_eq!(ids(&plan, first + 1, 4), [1, 2, 3, 0, 2, 3, 0, 1]);
        assert!(plan.layer_shards(2 - first, 4).is_err());
        let parts = plan.layer_shards(first, 4).unwrap();
        assert_eq!(
            bank_disk_bytes(plan.geometry, &parts).unwrap(),
            138_240 + 1024
        );
    }
    let mut short = exact;
    short[1] -= 1;
    let reject = |range, request| {
        StagePlacement::prepare(&plan, range, request)
            .err()
            .unwrap()
    };
    let err = reject(2..4, profile(raw.as_bytes(), &pp, &short, 2));
    assert!(err.to_string().contains("layer 3, rank 1"));
    assert!(
        reject(2..4, profile(raw.as_bytes(), &pp, &exact, 1))
            .to_string()
            .contains("slots")
    );
    for range in [0..1, 1..3, 0..4, 2..2] {
        reject(range, input());
    }
    for bad in [&[0, 4][..], &[2], &[usize::MAX, 1]] {
        reject(2..4, profile(raw.as_bytes(), bad, &exact, 2));
    }
    for tp in [0, 1, 3] {
        reject(2..4, profile(raw.as_bytes(), &pp, &exact[..tp], 8));
    }
}

#[test]
fn malformed_or_partial_capture_never_falls_back_even_outside_local_stage() {
    let plan = fixture(&[6; 8], 2);
    let pp = [1, 1];
    let good = histogram(&plan, &pp, 4, &[3; 8]);
    let parse =
        |raw: &[u8]| StagePlacement::prepare(&plan, 1..2, profile(raw, &pp, &[100_000; 4], 2));
    assert!(parse(good.to_string().as_bytes()).is_ok());
    for (key, value) in [
        ("format", json!("other")),
        ("version", json!(2)),
        ("top_k", json!(5)),
        ("tokens", json!(0)),
        ("tokens", json!(u64::MAX)),
        ("widths_fnv64", json!([1, 2])),
        ("extra", json!(null)),
        ("layers", json!({"1": [3,3,3,3,3,3,3,3]})),
    ] {
        let mut bad = good.clone();
        bad[key] = value;
        assert!(parse(bad.to_string().as_bytes()).is_err(), "{key}");
    }
    for row in [
        json!([3, 3, 3, 3, 3, 3, 3]),
        json!([3, 3, 3, 3, 3, 3, 3, 3, 0]),
        json!([0, 0, 0, 0, 0, 0, 0, 0]),
        json!([3, 3, 3, 3, 3, 3, 3, 2]),
        json!([5, 1, 3, 3, 3, 3, 3, 3]),
        json!([-1, 4, 4, 4, 4, 3, 3, 3]),
        json!([3.0, 3, 3, 3, 3, 3, 3, 3]),
        json!([null, 3, 3, 3, 3, 3, 3, 3]),
    ] {
        let mut bad = good.clone();
        bad["layers"]["0"] = row;
        assert!(parse(bad.to_string().as_bytes()).is_err());
    }
    let valid = good.to_string();
    for bad in [
        String::new(),
        valid.replace("\"0\":", "\"00\":"),
        valid.replace("\"0\":", "\"0\":[],\"0\":"),
        valid.replace("\"0\":", "\"2\":[],\"0\":"),
        valid.replace("\"0\":[3", "\"0\":[NaN"),
        valid.replace("\"0\":[3", "\"0\":[1e999"),
        format!("{valid}{}", " ".repeat(1024 * 1024)),
    ] {
        assert!(parse(bad.as_bytes()).is_err());
    }
    let overflow = histogram(&plan, &pp, u64::MAX / 6, &[u64::MAX / 6; 8]);
    assert!(parse(overflow.to_string().as_bytes()).is_err());
}

#[test]
fn full_synthetic_1214_stage_has_96_slots_and_wide_byte_and_demand_totals() {
    let mut plan = fixture(&[6; 384], 40);
    plan.geometry = FLASH_1214;
    let tokens = u64::MAX / 6;
    let mut counts = [0; 384];
    counts[..6].fill(tokens);
    let pp = [20, 20];
    let raw = histogram(&plan, &pp, tokens, &counts).to_string();
    let bytes = 20 * (96 * (13_271_040u64 + 44_544) + 6144);
    let caps = [bytes; 4];
    let req = |slots| profile(raw.as_bytes(), &pp, &caps, slots);
    assert!(StagePlacement::prepare(&plan, 20..40, req(95)).is_err());
    plan.profiled = Some(StagePlacement::prepare(&plan, 20..40, req(96)).unwrap());
    for l in 20..40 {
        let owners = ids(&plan, l, 4);
        for r in 0..4 {
            assert_eq!(owners.iter().filter(|&&id| id == r).count(), 96);
        }
    }
}

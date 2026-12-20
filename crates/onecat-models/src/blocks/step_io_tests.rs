// SPDX-License-Identifier: Apache-2.0

use super::{ReplayLimits, StepDeviceStaging, StepInput};

#[test]
fn graph_table_tracks_device_across_verify_decode_shrink_and_padding() {
    let cap = 16_385;
    let mut last = [cap; 2];
    let mut device = vec![99; 2 * cap];
    let mut banks = [vec![77; 2 * cap], vec![88; 2 * cap]];
    let mut shadow = Vec::new();
    let mut valid = false;
    for (step, (verify, bucket, live, want)) in [
        (true, 1, 3000, cap),
        (true, 1, 3001, 3001),
        (false, 1, 3001, 3001),
        (true, 1, 1, 3001),
        (false, 1, 2, 2),
        (false, 2, 3, cap),
        // After a full padded upload the known clean tail needs no second clear.
        (true, 1, 4, 4),
        (false, 1, cap, cap),
        (false, 1, 0, cap),
    ]
    .into_iter()
    .enumerate()
    {
        let host = &mut banks[step & 1];
        let src = vec![step as i32; live];
        let (start, len) = if verify {
            let span = StepDeviceStaging::stage_sparse_prefix(
                &mut host[..cap],
                &mut shadow,
                valid,
                &mut last[0],
                &src,
            );
            valid = true;
            span
        } else {
            valid = false;
            let span = StepDeviceStaging::decode_table_span(&mut last, 1, bucket, live, cap);
            host[..live].copy_from_slice(&src);
            host[live..bucket * span].fill(-1);
            if bucket == 2 {
                host[cap] = 42;
            }
            (0, bucket * span)
        };
        assert_eq!((start, len), (0, bucket * want));
        device[start..start + len].copy_from_slice(&host[start..start + len]);
        assert_eq!(&device[..live], src.as_slice());
        assert!(device[live..cap].iter().all(|&page| page == -1));
        assert_eq!(last[0], live);
        if bucket == 2 {
            assert_eq!((last[1], device[cap]), (1, 42));
            assert!(device[cap + 1..].iter().all(|&page| page == -1));
        }
    }
}

#[test]
fn sparse_verify_preserves_minimal_transfers_and_clears_padding() {
    let mut host = [99; 8];
    let mut device = [99; 8];
    let mut last = 8;
    let mut shadow = Vec::new();
    let cases: &[(&[i32], (usize, usize))] = &[
        (&[2, 3], (0, 8)),
        (&[2, 3], (0, 0)),
        (&[2, 3, 4], (2, 1)),
        (&[2, 9, 4], (1, 1)),
        (&[42], (0, 3)),
        (&[42, -1], (1, 1)),
        (&[42], (0, 0)),
    ];
    for &(src, want) in cases {
        host.fill(77);
        let valid = !shadow.is_empty();
        let (start, len) =
            StepDeviceStaging::stage_sparse_prefix(&mut host, &mut shadow, valid, &mut last, src);
        assert_eq!((start, len), want);
        device[start..start + len].copy_from_slice(&host[start..start + len]);
        assert_eq!(&device[..src.len()], src);
        assert!(device[src.len()..].iter().all(|&page| page == -1));
    }
}

#[test]
fn slot_reuse_refreshes_returning_rows_even_at_the_same_length() {
    let mut cached = [-1, -1, -1, 3];
    let mut rows = [Vec::new(), Vec::new(), Vec::new()];
    let mut shadow: Option<Vec<i32>> = None;
    // (row, pages, unchanged slot, skip D2D). Smaller buckets leave higher rows resident.
    let cases: &[(usize, &[i32], bool, bool)] = &[
        (2, &[7, 8], false, false),
        (1, &[7, 8], true, false),
        (2, &[7, 8], true, true),
        (0, &[7, 9], false, false),
        (1, &[7, 9], true, false),
        (2, &[7, 9], true, false),
        (2, &[7, 9], true, true),
        (0, &[7], false, false),
        (2, &[7], true, false),
        (0, &[7, 10], false, false),
        (1, &[7, 10], true, false),
        (0, &[7, 8], false, false),
        (1, &[7, 8], true, false),
        (0, &[21, 22], false, false),
        (1, &[21, 22], true, false),
    ];
    for &(row, pages, unchanged, resident) in cases {
        let hits = StepDeviceStaging::slot_replay_hits(
            &mut cached,
            row,
            0,
            rows[row].len(),
            shadow.as_deref(),
            pages,
        );
        assert_eq!(hits, (unchanged, resident));
        if !hits.0 {
            shadow = Some(pages.to_vec());
            assert_eq!(cached.iter().filter(|&&slot| slot == 0).count(), 1);
        }
        if !hits.1 {
            rows[row].clone_from(shadow.as_ref().unwrap());
        }
        assert_eq!(rows[row].as_slice(), pages);
        assert_eq!(cached[3], 3);
    }
    // Re-establishing an invalid shadow must also evict the old copies.
    assert_eq!(
        StepDeviceStaging::slot_replay_hits(&mut cached, 0, 0, 2, None, &[21, 22]),
        (false, false)
    );
    assert_eq!(cached, [0, -1, -1, 3]);
}

#[test]
fn graph_replay_checks_real_rows_and_padded_capacity_separately() {
    let limits = ReplayLimits {
        batch: 4,
        tokens: 8,
        stride: 3,
    };
    assert_eq!(limits.check(2, 4, 2, 3, 6).unwrap(), 3);
    assert!(limits.check(1, 1, 1, 0, 0).is_ok());
    for (actual, bucket, width, stride, elems) in [
        (0, 1, 1, 1, 0),
        (1, 0, 1, 1, 1),
        (2, 1, 1, 1, 2),
        (1, 5, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 4, 3, 1, 1),
        (1, 2, usize::MAX, 1, 1),
        (1, 1, 1, -1, 0),
        (1, 1, 1, 4, 4),
        (2, 2, 2, 3, 5),
        (2, 2, 2, 3, 7),
    ] {
        assert!(limits.check(actual, bucket, width, stride, elems).is_err());
    }
    let mut input = StepInput {
        token_ids: vec![4, 5],
        positions: vec![0, 1],
        slot_mapping: vec![],
        block_table: vec![7],
        max_blocks_per_seq: 1,
        seq_lens: vec![2],
        query_start_loc: vec![0, 2],
        state_slots: vec![0],
        reset_state_slots: vec![],
        logit_token_indices: vec![],
        num_seqs: 1,
        num_tokens: 2,
        max_q_len: 2,
        max_kv_len: 2,
        is_pure_decode: false,
        mtp_shifted_tokens: vec![],
        mtp_seq_slots: vec![],
        mtp_produces_output: vec![],
        engram_prefix_seeds: vec![],
        vision_inputs: vec![],
        mrope_positions: None,
        rope_pos_deltas: vec![],
        lora_adapter_ids: vec![],
    };
    assert!(limits.step(&input, 4, 2, false).is_ok());
    assert!(limits.step(&input, 4, 1, false).is_err());
    input.positions.pop();
    assert!(limits.step(&input, 4, 2, false).is_err());
    input.token_ids.pop();
    input.num_tokens = 1;
    assert!(limits.step(&input, 1, 1, false).is_ok());
    assert!(limits.step(&input, 1, 1, true).is_err());
    input.slot_mapping.push(0);
    assert!(limits.step(&input, 1, 1, true).is_ok());
    input.seq_lens.clear();
    assert!(limits.step(&input, 1, 1, true).is_err());
}

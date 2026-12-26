// SPDX-License-Identifier: Apache-2.0
use super::*;
use onecat_ops::OnecatQuantLayout;
use onecat_weights::LoadedTensor;

const BOTH: RowPlan = RowPlan {
    gate: true,
    c2: true,
    gate_split: Some(Fp16SplitK::Three),
};

#[test]
fn only_single_full_ordinary_text_prompts_inherit_the_voted_plan() {
    let dims = GraphCaptureDims {
        num_seqs: 1,
        num_tokens: 1024,
        max_q_len: 1024,
        max_kv_len: 1024,
        max_blocks_per_seq: 64,
    };
    let no = RowPlan::default();
    for gate in [false, true] {
        for c2 in [false, true] {
            let plan = RowPlan { gate, c2, ..BOTH };
            for max_kv_len in [1024, 1025, 16383, 131072] {
                let d = GraphCaptureDims { max_kv_len, ..dims };
                assert_eq!(plan.for_frame(d, true, false, false, false), plan);
            }
        }
    }
    for m in [0, 1, 5, 6, 12, 16, 64, 256, 512, 1023, 1025, 2048] {
        let d = GraphCaptureDims {
            num_tokens: m,
            max_q_len: m,
            max_kv_len: 4096,
            ..dims
        };
        assert_eq!(BOTH.for_frame(d, true, false, false, false), no);
    }
    for d in [
        GraphCaptureDims {
            num_seqs: 2,
            ..dims
        },
        GraphCaptureDims {
            max_q_len: 1023,
            ..dims
        },
        GraphCaptureDims {
            max_kv_len: 1023,
            ..dims
        },
    ] {
        assert_eq!(BOTH.for_frame(d, true, false, false, false), no);
    }
    assert_eq!(BOTH.for_frame(dims, false, false, false, false), no);
    assert_eq!(BOTH.for_frame(dims, true, true, false, false), no);
    assert_eq!(BOTH.for_frame(dims, true, false, true, false), no);
    assert_eq!(BOTH.for_frame(dims, true, false, false, true), no);
}

#[test]
fn independent_vetoes_and_probe_errors_never_skip_a_rendezvous() -> Result<()> {
    for veto in 0..TP {
        for failed in 0..2 {
            let mut votes = [[true; 2]; TP];
            votes[veto][failed] = false;
            for [gate, c2] in votes {
                let mut seen = Vec::new();
                let agreed = RowPlan::agree(
                    Ok(RowPlan {
                        gate,
                        c2,
                        gate_split: None,
                    }),
                    |ok| {
                        let i = seen.len();
                        seen.push(ok);
                        i >= 2 || votes.iter().all(|v| v[i])
                    },
                    |split, _| {
                        assert!(split.is_none());
                        Ok(true)
                    },
                )?;
                assert_eq!(seen[..3], [gate, c2, true]);
                assert_eq!([agreed.gate, agreed.c2], votes[veto]);
                assert_eq!(seen.len(), if agreed.gate { 43 } else { 3 });
                assert_eq!(agreed.gate_split, None);
            }
        }
    }
    let mut seen = Vec::new();
    let result = RowPlan::agree(
        Err(anyhow::anyhow!("probe")),
        |ok| {
            seen.push(ok);
            false
        },
        |_, _| panic!("probe after initialization error"),
    );
    assert!(result.is_err());
    assert_eq!(seen, [false; 3]);
    Ok(())
}

#[test]
fn tp4_uses_one_whole_plan_or_vetoes_and_stops_on_peer_errors() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    // Ordinary fails at rank 0 layer 5, split 1 at rank 3 layer 19.
    // No mixing locally successful plans or skipping layers on the next try.
    for (fail, veto_all) in [(false, false), (false, true), (true, false)] {
        let votes = [const { AtomicBool::new(false) }; TP];
        let barrier = Barrier::new(TP);
        std::thread::scope(|scope| {
            for rank in 0..TP {
                let votes = &votes;
                let barrier = &barrier;
                scope.spawn(move || {
                    let mut calls = Vec::new();
                    let result = RowPlan::agree(
                        Ok(BOTH),
                        |ok| {
                            votes[rank].store(ok, Ordering::Release);
                            barrier.wait();
                            let all = votes.iter().all(|v| v.load(Ordering::Acquire));
                            barrier.wait();
                            all
                        },
                        |split, layer| {
                            calls.push((split, layer));
                            if split.is_none() {
                                return Ok((rank, layer) != (0, 5));
                            }
                            if fail && (rank, layer) == (2, 7) {
                                anyhow::bail!("CUDA failure");
                            }
                            let reject = veto_all || split == Some(Fp16SplitK::One);
                            Ok(!reject || (rank, layer) != (3, 19))
                        },
                    );
                    assert_eq!(calls[0], (None, 0));
                    assert_eq!(calls[5], (None, 5));
                    assert_eq!(calls[6], (Some(Fp16SplitK::One), 0));
                    if fail {
                        assert!(result.is_err());
                        assert_eq!(calls.len(), 6 + 8);
                    } else if veto_all {
                        assert_eq!(calls.len(), 6 + 5 * 20);
                        let plan = result.unwrap();
                        assert!(!plan.gate && plan.gate_split.is_none() && plan.c2);
                    } else {
                        let plan = result.unwrap();
                        assert!(plan.gate && plan.c2);
                        assert_eq!(plan.gate_split, Some(Fp16SplitK::Two));
                        assert_eq!(calls.len(), 6 + 2 * 20);
                        for (i, &call) in calls[26..].iter().enumerate() {
                            assert_eq!(call, (plan.gate_split, i));
                        }
                    }
                });
            }
        });
    }
}

#[test]
fn metadata_and_buffer_boundaries_fail_closed() {
    let ptr = DevicePtr::from_raw_u64(0x1_0000_0000);
    for bytes in [10_485_760, 1_572_864, 24_576, 2_097_152] {
        assert!(probe::span(ptr, bytes, bytes));
        assert!(!probe::span(ptr, bytes - 1, bytes));
        assert!(!probe::span(ptr.byte_add(8), bytes, bytes));
        assert!(!probe::span(DevicePtr::null(), bytes, bytes));
        assert!(!probe::span(
            DevicePtr::from_raw_u64(u64::MAX - 15),
            bytes,
            bytes
        ));
    }
    let mut bias = LoadedTensor {
        name: String::new(),
        offset: 0,
        nbytes: 1536,
        dtype: FP32,
        ggml_type: None,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        shape: vec![384],
        replicated: true,
        global_scale: 1.0,
        quant_group_size: 0,
    };
    let valid = |t: &LoadedTensor| probe::replicated(t, FP32, &[384], 1536);
    assert!(valid(&bias));
    assert!(!probe::replicated(&bias, INT32, &[384], 1536));
    assert!(!probe::replicated(&bias, FP32, &[1, 384], 1536));
    bias.replicated = false;
    assert!(!valid(&bias));
    bias.replicated = true;
    bias.nbytes -= 1;
    assert!(!valid(&bias));
    bias.nbytes += 1;
    bias.layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8;
    assert!(!valid(&bias));
    let half = OnecatDtype::ONECAT_DTYPE_FP16;
    for rows in [384, 512] {
        let mut w = LoadedTensor {
            dtype: half,
            shape: vec![rows, 5120],
            offset: 1 << 34,
            nbytes: rows as u64 * 5120 * 2,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            ..bias.clone()
        };
        let end = (w.offset + w.nbytes) as usize;
        assert!(probe::replicated(&w, half, &[rows, 5120], end));
        assert!(!probe::replicated(&w, half, &[rows, 5120], end - 1));
        w.offset = u64::MAX - 255;
        assert!(!probe::replicated(&w, half, &[rows, 5120], usize::MAX));
    }
}

#[test]
fn input_quarters_descriptors_and_local_router_addresses() {
    let x = DevicePtr::from_raw_u64(0x1_1000_0000);
    let w = DevicePtr::from_raw_u64(0x1_2000_0000);
    let b = DevicePtr::from_raw_u64(0x1_3000_0000);
    let scratch = DeviceMutPtr::from_raw_u64(0x1_4000_0000);
    for rank in 0..4 {
        let tile = Tile::owned(x, rank);
        assert_eq!(tile.rows, 256);
        assert_eq!(tile.input, x.byte_add(rank * 2_621_440));
        for width in [384, 512] {
            let d = fp32_projection(tile.input, w, scratch, tile.rows, width, 5120);
            assert_eq!((d.m, d.n, d.k), (256, width, 5120));
            assert_eq!(
                (d.a, d.b, d.c),
                (tile.input.as_ptr(), w.as_ptr(), scratch.as_mut_ptr())
            );
            assert!(d.out_fp32 && d.accumulate_fp32 && d.bias.is_null());
            assert_eq!((d.alpha, d.beta), (1.0, 0.0));
        }
    }
    let out = Transfers::gate(scratch, [DeviceMutPtr::null(); 2]);
    let r = topk_desc(
        scratch.as_const(),
        b,
        out.local[0],
        out.local[1],
        256,
        384,
        6,
    );
    assert_eq!(r.logits_fp32, scratch.as_const().as_typed_ptr());
    assert_eq!(r.bias_fp32, b.as_typed_ptr());
    assert_eq!(r.out_ids, scratch.byte_add(393_216).as_typed_mut_ptr());
    assert_eq!(r.out_weights, scratch.byte_add(399_360).as_typed_mut_ptr());
    assert_eq!((r.num_tokens, r.num_experts, r.top_k), (256, 384, 6));
    assert!(r.norm_topk_prob && r.routed_scaling_factor == 1.5);
}

#[test]
fn gather_calls_match_rank_major_extents_and_stop_on_either_error() -> Result<()> {
    let base = DeviceMutPtr::from_raw_u64(0x1_4000_0000);
    let dst = [base.byte_add(0x200000), base.byte_add(0x400000)];
    for (pair, offsets, count, kinds) in [
        (
            Transfers::gate(base, dst),
            [393_216, 399_360],
            1536,
            [INT32, FP32],
        ),
        (
            Transfers::c2(base, dst),
            [0, 524_288],
            131_072,
            [FP32, FP32],
        ),
    ] {
        assert_eq!(offsets[0] + 4 * count, offsets[1]);
        assert!(offsets[1] + 4 * count <= 1_572_864);
        for failure in [None, Some(0), Some(1)] {
            let mut calls = 0;
            let result = pair.submit(|src, out, n, dtype| {
                let i = calls;
                calls += 1;
                assert_eq!(src, base.byte_add(offsets[i]).as_const());
                assert_eq!((out, n, dtype), (dst[i], count, kinds[i]));
                assert_eq!(src.as_u64() % 16, 0);
                assert_eq!(out.as_u64() % 16, 0);
                assert_eq!(n * 4 % 16, 0);
                anyhow::ensure!(failure != Some(i), "AG {i}");
                Ok(())
            });
            assert_eq!(calls, failure.map_or(2, |i| i + 1));
            assert_eq!(result.is_err(), failure.is_some());
            if failure.is_none() {
                result?;
            }
        }
    }
    Ok(())
}

#[test]
fn c2_gather_restores_both_matrices_even_when_an_odd_restore_splits_pairs() {
    let base = DeviceMutPtr::from_raw_u64(0x1_4000_0000);
    let pair = Transfers::c2(base, [base.byte_add(0x200000), base.byte_add(0x400000)]);
    let mut full = vec![usize::MAX; 2 * 1024 * 512];
    for rank in 0..4 {
        let x = DevicePtr::from_raw_u64(0x1_0000_0000);
        let offset = (Tile::owned(x, rank).input.as_u64() - x.as_u64()) as usize;
        let first_row = offset / (5120 * 2);
        for plane in 0..2 {
            let dst = plane * 1024 * 512 + rank * pair.count;
            for i in 0..pair.count {
                full[dst + i] = (plane * 1024 + first_row) * 512 + i;
            }
        }
    }
    assert!(full.iter().copied().eq(0..2 * 1024 * 512));
    // v41_c2_pool_norm_kernel addresses an odd position's predecessor at
    // the same channel of row t-1, except t=0 which reads the saved slot.
    for start in [0, 1, 16_383, 16_384] {
        let mut from_slot = 0;
        let mut across_ranks = 0;
        for t in 0..1024 {
            if (t + start) % 2 == 0 {
                continue;
            }
            if t == 0 {
                from_slot += 1;
                continue;
            }
            if t % ROWS == 0 {
                across_ranks += 1;
            }
            for plane in 0..2 {
                for channel in [0, 255, 256, 511] {
                    let at = (plane * 1024 + t) * 512 + channel;
                    assert_eq!(full[at - 512] + 512, full[at]);
                }
            }
        }
        assert_eq!((from_slot, across_ranks), (start % 2, 3 * (start % 2)));
    }
}

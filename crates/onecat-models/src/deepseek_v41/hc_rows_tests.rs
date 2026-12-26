// SPDX-License-Identifier: Apache-2.0
//! CPU-only contract tests. No device session or fabricated operator result.
use super::*;
use crate::deepseek_v41::verify::B1DecodePlan;

#[test]
fn ordinary_prompt_only_including_offset_after_odd_restore() {
    let d = GraphCaptureDims {
        num_seqs: 1,
        num_tokens: 1024,
        max_q_len: 1024,
        max_kv_len: 1024,
        max_blocks_per_seq: 64,
    };
    let opts = PpForwardOptions::default();
    for n in [1024, 1025, 131071, 262144] {
        let dims = GraphCaptureDims {
            max_kv_len: n,
            max_blocks_per_seq: (n + 15) / 16,
            ..d
        };
        assert!(frame(dims, Some(&[]), &opts, false, false));
        assert!(frame(dims, Some(&[1023]), &opts, false, false));
    }
    for m in [1, 5, 6, 10, 12, 256, 1023, 1025, 2048] {
        let bad = GraphCaptureDims {
            num_tokens: m,
            max_q_len: m,
            max_kv_len: 4096,
            max_blocks_per_seq: 256,
            ..d
        };
        assert!(!frame(bad, Some(&[]), &opts, false, false));
    }
    for bad in [
        GraphCaptureDims { num_seqs: 2, ..d },
        GraphCaptureDims {
            max_q_len: 1023,
            ..d
        },
        GraphCaptureDims {
            max_kv_len: 1023,
            ..d
        },
        GraphCaptureDims {
            max_blocks_per_seq: 63,
            ..d
        },
    ] {
        assert!(!frame(bad, Some(&[]), &opts, false, false));
    }
    for logits in [None, Some(&[0][..]), Some(&[0, 1023][..])] {
        assert!(!frame(d, logits, &opts, false, false));
    }
    assert!(!frame(d, Some(&[]), &opts, true, false));
    assert!(!frame(d, Some(&[]), &opts, false, true));
    for bad in [
        PpForwardOptions {
            history_slot: Some(0),
            ..Default::default()
        },
        PpForwardOptions {
            short_decode: true,
            ..Default::default()
        },
        PpForwardOptions {
            bounded_decode: Some(B1DecodePlan { owner: true }),
            ..Default::default()
        },
        PpForwardOptions {
            logits_only: true,
            ..Default::default()
        },
    ] {
        assert!(!frame(d, Some(&[]), &bad, false, false));
    }
}

#[test]
fn both_islands_start_after_sources_and_close_on_expand_only() {
    let mut stale = false;
    let mut transitions = Vec::new();
    let mut gathers = Vec::new();
    let mut restores = Vec::new();
    for id in 0usize..20 {
        let engram = matches!(id, 1 | 14);
        let source = matches!(id, 2 | 8 | 14);
        let slot = id.checked_sub(2).map(|n| n / 6);
        assert!(schedule(id, engram, source, source, slot));
        assert!(!schedule(id, !engram, source, source, slot));
        assert!(!schedule(id, engram, !source, source, slot));
        assert!(!schedule(id, engram, source, !source, slot));
        assert!(!schedule(id, engram, source, source, Some(3)));
        assert_eq!(stale, local(id));
        if engram || source {
            assert!(!stale);
        }
        if local(id) {
            gathers.push(id);
        }
        if matches!(id, 0 | 13 | 19) {
            if stale {
                restores.push(id);
                stale = false;
            }
        } else if local(id + 1) {
            transitions.push(id);
            stale = true;
        }
    }
    assert!(!stale);
    assert_eq!(transitions, [8, 9, 10, 11, 12, 14, 15, 16, 17, 18]);
    assert_eq!(gathers, [9, 10, 11, 12, 13, 15, 16, 17, 18, 19]);
    assert_eq!(restores, [13, 19]);
    assert!(!local(20) && !local(39));
    assert!(!schedule(20, false, true, true, Some(3)));
}

#[test]
fn storage_rejects_short_unaligned_or_wrapping_spans() {
    let n = ROWS * HC * H * 4;
    assert_eq!(n, 20 * 1024 * 1024);
    let p = DevicePtr::from_raw_u64(0x1000);
    assert!(span(p, n, n));
    assert!(!span(p, n - 1, n));
    assert!(!span(p.byte_add(4), n, n));
    assert!(!span(DevicePtr::null(), n, n));
    assert!(!span(DevicePtr::from_raw_u64(u64::MAX - 15), n, n));
    assert!(disjoint(&[(p, n, n), (p.byte_add(n), n, n)]));
    assert!(!disjoint(&[(p, n, n), (p.byte_add(n - 16), n, n)]));
    assert!(!disjoint(&[(p, n, n), (p, n, n)]));
    assert_eq!(workspace(M), Some((M + M * 26 * 5) * 4));
    assert_eq!(workspace(M - 1), None);
    assert_eq!(workspace(M + 1), None);
    assert_eq!(workspace(usize::MAX - 3), None);
}

#[test]
fn both_transition_directions_slice_every_live_plane_not_scratch() {
    let base = DeviceMutPtr::from_raw_u64(0x1000_0000);
    let p = base.as_typed_mut_ptr::<f32>();
    let addr = base.as_mut_ptr().addr();
    for r in 0..4 {
        let first = r * ROWS;
        let stripe = Stripe(first);
        for fp32 in [false, true] {
            let d = stripe.transition(OnecatHcTransitionDesc {
                prev_block_out: base.as_ptr(),
                prev_block_out_fp32: fp32,
                hidden_inout_fp32: p,
                prev_post_fp32: p,
                prev_comb_fp32: p,
                collapse_pre_fp32: p,
                collapse_out_fp16: base.as_mut_ptr(),
                collapse_cbuf_fp32: p,
                collapse_inv_rms_fp32: p,
                ws_mixes_fp32: p,
                next_fn_weight_fp16: base.as_ptr(),
                out_pre_fp32: p,
                out_post_fp32: p,
                out_comb_fp32: p,
                num_tokens: 1024,
                ..Default::default()
            });
            assert_eq!(d.num_tokens, 256);
            let width = if fp32 { 4 } else { 2 };
            assert_eq!(d.prev_block_out.addr(), addr + first * H * width);
            assert_eq!(d.hidden_inout_fp32.addr(), addr + first * 81920);
            assert_eq!(d.collapse_pre_fp32.addr(), addr + first * 16);
            assert_eq!(d.out_pre_fp32.addr(), addr + first * 16);
            assert_eq!(d.prev_post_fp32.addr(), addr + first * 16);
            assert_eq!(d.out_post_fp32.addr(), d.prev_post_fp32.addr());
            assert_eq!(d.prev_comb_fp32.addr(), addr + first * 64);
            assert_eq!(d.out_comb_fp32.addr(), d.prev_comb_fp32.addr());
            assert_eq!(
                d.collapse_out_fp16.addr(),
                if fp32 { addr + first * H * 2 } else { addr }
            );
            assert_eq!(d.collapse_cbuf_fp32, p);
            assert_eq!(d.collapse_inv_rms_fp32, p);
            assert_eq!(d.ws_mixes_fp32, p);
            assert_eq!(d.next_fn_weight_fp16.addr(), addr);
        }
        let e = stripe.expand(OnecatHcCollapseExpandDesc {
            block_out: base.as_ptr(),
            hidden_inout_fp32: p,
            post_fp32: p,
            comb_fp32: p,
            block_out_fp32: true,
            ..Default::default()
        });
        assert!(e.block_out_fp32);
        assert_eq!(e.num_tokens, 256);
        assert_eq!(e.block_out.addr(), addr + first * 20480);
        assert_eq!(e.hidden_inout_fp32.addr(), addr + first * 81920);
        assert_eq!(e.post_fp32.addr(), addr + first * 16);
        assert_eq!(e.comb_fp32.addr(), addr + first * 64);
    }
}

#[test]
fn ffn_reverses_delayed_pre_and_changes_the_entire_weight_bank() {
    let ptr = DeviceMutPtr::from_raw_u64;
    let a = ptr(0x10000);
    let b = ptr(0x20000);
    let sum = ptr(0x30000).as_const();
    let send = ptr(0x40000);
    let norm = ptr(0x50000).as_const();
    let weights = MhcWeights {
        fn_weight: ptr(0x60000).as_const(),
        scale: ptr(0x70000).as_const(),
        base: ptr(0x80000).as_const(),
    };
    let template = OnecatHcTransitionDesc {
        prev_block_out_fp32: true,
        collapse_pre_fp32: a.as_ptr().cast(),
        out_pre_fp32: b.as_mut_ptr().cast(),
        ..Default::default()
    };
    for r in 0..4 {
        let d = Stripe(r * ROWS).ffn(template, sum, norm, &weights, a, send);
        assert_eq!(d.collapse_pre_fp32, b.byte_add(r * 4096).as_ptr().cast());
        assert_eq!(d.out_pre_fp32, a.byte_add(r * 4096).as_mut_ptr().cast());
        assert!(!d.prev_block_out_fp32);
        assert_eq!(d.prev_block_out, sum.byte_add(r * ROWS * H * 2).as_ptr());
        assert_eq!(d.collapse_out_fp16, send.as_mut_ptr());
        assert_eq!(d.collapse_norm_w_fp16, norm.as_ptr());
        assert_eq!(d.next_fn_weight_fp16, weights.fn_weight.as_ptr());
        assert_eq!(d.next_scale_fp32, weights.scale.as_typed_ptr());
        assert_eq!(d.next_base_fp32, weights.base.as_typed_ptr());
    }
}

#[test]
fn boundary_orders_hidden_then_pre_and_stops_on_every_failure() {
    use std::cell::Cell;
    let hidden = DeviceMutPtr::from_raw_u64(0x1000_0000);
    let pre = DeviceMutPtr::from_raw_u64(0x2000_0000);
    let tmp = DeviceMutPtr::from_raw_u64(0x3000_0000);
    for rank in 0..4 {
        for fail in 0..=4 {
            let step = Cell::new(0);
            let advance = |i| -> Result<()> {
                step.set(i + 1);
                anyhow::ensure!(i != fail, "injected step {i}");
                Ok(())
            };
            let ops = [(hidden, 5_242_880), (pre, 1024)];
            let result = Stripe(rank * ROWS).restore(
                hidden,
                pre,
                tmp,
                |dst, src, bytes| {
                    let i = step.get();
                    assert_eq!(i % 2, 0);
                    let (plane, count) = ops[i / 2];
                    assert_eq!(src, plane.as_const().byte_add(rank * count * 4));
                    assert_eq!((dst, bytes), (tmp, count * 4));
                    advance(i)
                },
                |src, dst, count, dtype| {
                    let i = step.get();
                    assert_eq!(i % 2, 1);
                    assert_eq!((src, dtype), (tmp.as_const(), FP32));
                    assert_eq!((dst, count), ops[i / 2]);
                    advance(i)
                },
            );
            assert_eq!(step.get(), (fail + 1).min(4));
            assert_eq!(result.is_ok(), fail == 4);
        }
    }
}

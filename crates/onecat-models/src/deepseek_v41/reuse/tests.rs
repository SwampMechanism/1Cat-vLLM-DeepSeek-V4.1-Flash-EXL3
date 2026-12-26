// SPDX-License-Identifier: Apache-2.0
// Host-only tests. No model, device allocation, session or kernel launch.

use super::*;

fn dims(m: i32) -> GraphCaptureDims {
    GraphCaptureDims {
        num_seqs: 1,
        num_tokens: m,
        max_q_len: m,
        max_kv_len: CAP,
        max_blocks_per_seq: STRIDE,
    }
}

fn stage() -> Stage {
    Stage {
        candidate: true,
        device: 0,
        stream: OnecatStream::null(),
        first: Some(20),
        #[cfg(feature = "ll-post-ffn")]
        ll_post_ffn_comm: None,
        #[cfg(feature = "exl3-flow-zip")]
        flow: None,
        prepared: None,
    }
}

#[cfg(feature = "ll-post-ffn")]
#[test]
fn ll_post_ffn_unanimous_or_disabled() {
    let votes = [Some(1), Some(2), Some(3), Some(4)];
    for (rank, &own) in votes.iter().enumerate() {
        let mut stage = stage();
        stage.bind_ll_post_ffn(1, rank, votes);
        assert_eq!(stage.ll_post_ffn_comm, own);
        for veto in 0..4 {
            let mut declined = votes;
            declined[veto] = None;
            stage.bind_ll_post_ffn(1, rank, declined);
            assert_eq!(stage.ll_post_ffn_comm, None);
            assert_eq!(stage.first, Some(20)); // no effect on reuse11
        }
        stage.first = None;
        stage.bind_ll_post_ffn(1, rank, votes);
        assert_eq!(stage.ll_post_ffn_comm, None);
    }
}

#[test]
fn reuse11_only_full_b1_target() {
    let s = OnecatStream::null();
    let mut stage = stage();
    for m in 0..=8 {
        for decode in [false, true] {
            for verify in [false, true] {
                let mut d = dims(m);
                stage.prepare(d, decode, true, s);
                d.max_kv_len = 1024;
                let admit = matches!((decode, verify, m), (true, false, 1) | (false, true, 5 | 6));
                for _ in 0..2 {
                    let pass = stage.begin(d, verify, true, s);
                    assert_eq!(pass.is_some(), admit);
                    #[cfg(feature = "exl3-flow-zip")]
                    {
                        let selected = flow::eligible(pass.as_ref(), true, true);
                        assert_eq!(selected, admit && verify);
                        assert!(!flow::eligible(pass.as_ref(), false, true));
                        assert!(!flow::eligible(pass.as_ref(), true, false));
                    }
                    assert!(pass.is_none_or(|p| p.next == 20 && p.filled.is_none()));
                }
                assert!(stage.begin(d, verify, true, s).is_none());
                stage.prepare(d, decode, false, s);
                assert!(stage.begin(d, verify, false, s).is_none());
                stage.prepare(d, decode, false, s);
                assert_eq!(stage.begin(d, verify, true, s).is_some(), admit);
                assert!(stage.begin(d, verify, true, s).is_none());
            }
        }
    }
    stage.first = None;
    for m in [1, 5, 6] {
        let mut d = dims(m);
        stage.prepare(d, m == 1, true, s);
        assert!(stage.begin(d, m != 1, true, s).is_none());
        d.num_seqs = 2;
        assert!(Frame::new(d, m == 1).is_none());
        d = dims(m);
        d.max_q_len -= 1;
        assert!(Frame::new(d, m == 1).is_none());
        d = dims(m);
        d.max_blocks_per_seq = STRIDE - 2;
        assert!(Frame::new(d, m == 1).is_none());
    }
}

#[cfg(feature = "exl3-flow-zip")]
#[test]
fn failed_capture_cannot_enable_flow_on_eager_verify() {
    let s = OnecatStream::null();
    for m in [1, 5, 6] {
        for k in [5, 6] {
            let mut stage = stage();
            let d = dims(m);
            stage.prepare(d, m == 1, true, s);
            let warmup = stage.begin(d, m != 1, true, s);
            assert!(warmup.is_some());
            assert_eq!(flow::eligible(warmup.as_ref(), true, true), m != 1);

            // Local or peer begin_capture failed. No recording, confirmation or report.
            if m != 1 {
                stage.clear(); // end_verify_capture, even on failure
                assert!(stage.begin(d, true, true, s).is_none());
            }
            stage.clear(); // prepare_step also clears a failed ordinary M1 preparation
            let eager = dims(k);
            stage.prepare(eager, false, false, s);
            let pass = stage.begin(eager, true, true, s);
            assert!(pass.is_some()); // reuse still admitted
            assert!(!flow::eligible(pass.as_ref(), true, true));
            assert!(stage.begin(eager, true, true, s).is_none());
        }
    }
}

#[test]
fn unrelated_forward_consumes_pending_recording() {
    let s = OnecatStream::null();
    let mut stage = stage();
    for m in [1, 5, 6] {
        let d = dims(m);
        let verify = m != 1;
        let mut changed_stride = d;
        changed_stride.max_blocks_per_seq -= 1;
        for (other, mode, full_pp) in [
            (dims(if m == 5 { 6 } else { 5 }), true, true),
            (changed_stride, verify, true),
            (d, !verify, true),
            (d, verify, false),
        ] {
            stage.prepare(d, !verify, true, s);
            assert!(stage.begin(d, verify, true, s).is_some());
            assert!(stage.begin(other, mode, full_pp, s).is_none());
            assert!(stage.begin(d, verify, true, s).is_none());
        }
    }
}

#[test]
fn reuse11_accepts_g3_verify_tiers_but_not_physical_pairs() {
    for m in [5, 6] {
        for h in [512, 1024, 5120, 8192, 32_768, CAP] {
            let mut d = dims(m);
            d.max_kv_len = h;
            assert!(Frame::new(d, false).is_some());
            d.num_seqs = 2;
            d.num_tokens = 2 * m;
            assert!(Frame::new(d, false).is_none());
        }
    }
}

#[test]
fn reuse11_exact_groups_and_no_stale_hit() -> Result<()> {
    let d = OnecatMlaAttnDesc::default();
    for (layers, count) in [(2..20, 3), (20..40, 5)] {
        let mut filled = None;
        let mut fills = 0;
        for id in layers {
            let Some(b) = Binding::expected(id) else {
                anyhow::bail!("missing binding");
            };
            let index = b.index.is_some();
            assert_eq!(b.writer.is_some(), matches!(id, 2 | 8 | 14 | 20));
            assert!(action(id, !index, filled.as_ref(), &d).is_err());
            if action(id, index, filled.as_ref(), &d)? {
                filled = Some((id, d));
                fills += 1;
            } else {
                assert!(action(id, false, None, &d).is_err());
            }
        }
        assert_eq!(fills, count);
    }
    let old = Some((20, d));
    assert!(action(24, false, old.as_ref(), &d).is_err());
    assert!(action(25, false, old.as_ref(), &d).is_err());
    let mut changed = d;
    changed.history.peers[3] = 16;
    assert!(action(21, false, old.as_ref(), &changed).is_err());
    changed = d;
    changed.history.packed = 1;
    assert!(action(21, false, old.as_ref(), &changed).is_err());
    changed = d;
    changed.window.stride = 1152;
    assert!(action(21, false, old.as_ref(), &changed).is_err());
    assert!(action(21, false, old.as_ref(), &d).is_ok());
    Ok(())
}

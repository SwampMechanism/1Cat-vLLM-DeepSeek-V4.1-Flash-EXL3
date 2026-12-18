// SPDX-License-Identifier: Apache-2.0
//! Shape-sensitive projections inside the *sampled* (2,K) target graph.
//! Two K-row views preserve the M<=8 FP8 scale order and FP16 reductions.
//! No state is read at replay. Only guard this synchronous host-side forward;
//! even a failed capture restores the thread's original dispatch immediately.
use anyhow::Result;
use onecat_ops::{OnecatGemmFp8Desc, OnecatGemmFp16Desc, OnecatStream, Session, linear};
use std::cell::Cell;

thread_local! {static ROWS: Cell<i32> = const { Cell::new(0) };}

pub(super) struct Scope(i32);
impl Drop for Scope {
    fn drop(&mut self) {
        if cfg!(feature = "pp-c4-target") {
            ROWS.set(self.0);
        }
    }
}
pub(super) fn enter(sampled_verify: bool, seqs: i32, m: i32) -> Scope {
    if !cfg!(feature = "pp-c4-target") {
        return Scope(0);
    }
    Scope(
        ROWS.replace(if sampled_verify && seqs == 2 && matches!(m, 10 | 12) {
            m
        } else {
            0
        }),
    )
}
#[inline]
pub(super) fn width(m: i32) -> i32 {
    if cfg!(feature = "pp-c4-target") && matches!(m, 10 | 12) && ROWS.get() == m {
        m / 2
    } else {
        m
    }
}

pub(super) fn gemm_fp16(
    sess: &Session,
    d: &OnecatGemmFp16Desc,
    stream: OnecatStream,
) -> Result<()> {
    let m = width(d.m);
    if m == d.m {
        return linear::gemm_fp16(sess, d, stream);
    }
    let mut part = OnecatGemmFp16Desc { m, ..*d };
    linear::gemm_fp16(sess, &part, stream)?;
    part.a = d.a.wrapping_byte_add((m * d.k) as usize * 2);
    part.c =
        d.c.wrapping_byte_add((m * d.n) as usize * if d.out_fp32 { 4 } else { 2 });
    linear::gemm_fp16(sess, &part, stream)
}

pub(super) fn engram(sess: &Session, d: &OnecatGemmFp8Desc, stream: OnecatStream) -> Result<()> {
    let m = width(d.m);
    if m == d.m {
        return linear::gemm_fp8(sess, d, stream);
    }
    let mut part = OnecatGemmFp8Desc { m, ..*d };
    linear::gemm_fp8(sess, &part, stream)?;
    part.input = d.input.wrapping_byte_add((m * d.k) as usize * 2);
    part.output = d.output.wrapping_byte_add((m * d.n) as usize * 2);
    linear::gemm_fp8(sess, &part, stream)
}

#[cfg(all(test, feature = "pp-c4-target"))]
#[test]
fn only_split_the_matching_sampled_target_and_restore_on_exit() {
    for m in [10, 12] {
        assert_eq!(width(m), m);
        let _scope = enter(true, 2, m);
        assert_eq!(width(m), m / 2);
        assert_eq!(width(22 - m), 22 - m);
        for (sampled, b) in [(false, 2), (true, 1), (true, 3)] {
            let _nested = enter(sampled, b, m);
            assert_eq!(width(m), m);
        }
        assert_eq!(width(m), m / 2);
    }
    assert_eq!(width(12), 12);
}

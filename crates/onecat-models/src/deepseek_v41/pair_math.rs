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

// The packed FP16 head chooses a different accumulation tree at M>8.
// Only the matching two-sequence target is split. Both views share the
// vocabulary and reuse scratch serially on the same (possibly captured) stream.
#[cfg(feature = "pp-c4-target")]
fn head_views(rows: i32, k: i32, n: i32) -> Option<(i32, usize, usize)> {
    let m = width(rows);
    if m == rows || (k, n) != (5120, 32320) {
        return None;
    }
    Some((m, (m * k) as usize * 2, (m * n) as usize * 2))
}

#[cfg(feature = "pp-c4-target")]
pub(super) fn project_head(
    rank: &super::DeepseekV41Rank,
    sess: &Session,
    input: onecat_ops::DevicePtr,
    rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let head = &rank.lm_head;
    let (k, n) = (head.hidden_size, head.vocab_local);
    let Some((m, stride_a, stride_c)) = head_views(rows, k, n) else {
        return Ok(false);
    };
    if !head.is_sharded() || rank.tp_size != 4 {
        return Ok(false);
    }
    let crate::blocks::LmHeadWeight::RawFp16(weight) = head.weight else {
        return Ok(false);
    };
    anyhow::ensure!(
        rank.d_block_out_fp16.len() >= 2 * stride_a && head.d_logits.len() >= 2 * stride_c,
        "short sampled pair projection buffers"
    );
    for half in 0..2 {
        let desc = onecat_ops::OnecatGemmFp16HmmaDesc {
            a: input.byte_add(half * stride_a).as_ptr(),
            b: weight.as_ptr(),
            c: onecat_ops::DeviceMutPtr::from_buf_offset(&head.d_logits, half * stride_c)
                .as_mut_ptr(),
            workspace: rank.d_workspace.as_mut_ptr(),
            workspace_bytes: rank.d_workspace.len(),
            m,
            n,
            k,
            alpha: 1.0,
        };
        linear::gemm_fp16_hmma_sm70(sess, &desc, stream)?;
    }
    Ok(true)
}

#[cfg(all(test, feature = "pp-c4-target"))]
#[test]
fn head_split_keeps_solo_rows_and_disjoint_byte_ranges() {
    for (rows, expected) in [(10, (5, 51200, 323200)), (12, (6, 61440, 387840))] {
        assert_eq!(head_views(rows, 5120, 32320), None);
        let _scope = enter(true, 2, rows);
        assert_eq!(head_views(rows, 5120, 32320), Some(expected));
        assert_eq!(head_views(rows / 2, 5120, 32320), None);
        assert_eq!(head_views(22 - rows, 5120, 32320), None);
        assert_eq!(head_views(rows, 5120, 32256), None);
        assert_eq!(head_views(rows, 4096, 32320), None);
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

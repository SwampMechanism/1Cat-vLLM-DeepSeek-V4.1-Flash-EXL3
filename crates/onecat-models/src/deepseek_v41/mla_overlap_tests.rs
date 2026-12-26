// SPDX-License-Identifier: Apache-2.0
use super::{Span, Step, frame, schedule, source};
use crate::deepseek_v41::types::{dsv41_compress_ratio, qpn8_pack_bytes};

#[test]
fn only_unpaired_sampled_verify_at_four_writers() {
    for (stage, writers) in [((0, 0, 20), &[2, 8, 14][..]), ((1, 20, 40), &[20][..])] {
        for id in 0..40 {
            let ratio = dsv41_compress_ratio(id);
            assert_eq!(
                source(stage, id, ratio),
                writers.iter().position(|&w| w == id)
            );
            assert_eq!(source(stage, id, 3 - ratio), None);
        }
    }
    assert_eq!(source((0, 0, 21), 2, 2), None);
    assert_eq!(source((1, 19, 40), 20, 1), None);
    for m in [-1, 0, 1, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24, 1024] {
        assert_eq!(frame(1, m, true, true), matches!(m, 5 | 6));
        assert!(!frame(2, m, true, true));
        assert!(!frame(1, m, false, true));
        assert!(!frame(1, m, true, false));
    }
    for (n, k) in [(1280, 5120), (8192, 1280), (512, 5120)] {
        for m in [5, 6] {
            assert_eq!(qpn8_pack_bytes(m, n, k, usize::MAX), 0);
        }
        assert!(qpn8_pack_bytes(10, n, k, usize::MAX) > 0);
    }
}

#[cfg(feature = "tp4-projections")]
#[test]
fn sharded_p2_joins_before_index_even_after_partial_fork_failure() {
    use std::cell::RefCell;
    for failure in 0..=5 {
        let log = RefCell::new(Vec::new());
        let step = |i| {
            log.borrow_mut().push(i);
            anyhow::ensure!(i != failure, "injected");
            Ok(())
        };
        let result =
            super::sharded_schedule(|| step(1), || step(2), || step(3), || step(4), || step(5));
        assert_eq!(result.is_ok(), failure == 0);
        let expected: &[i32] = match failure {
            1 => &[1, 4],
            2 => &[1, 2, 4],
            3 | 4 => &[1, 2, 3, 4],
            _ => &[1, 2, 3, 4, 5],
        };
        assert_eq!(log.into_inner(), expected);
    }
}

#[test]
fn reject_short_null_unaligned_wrapping_and_partly_aliased_regions() {
    const Q: usize = 6 * 8192 * 2;
    let q = Span::checked(0x1000, Q, Q).unwrap();
    for (base, cap) in [(0, Q), (1, Q), (0x1000, Q - 1), (usize::MAX - 15, Q)] {
        assert!(Span::checked(base, cap, Q).is_none());
    }
    for (base, ok) in [
        (0x800, true),
        (0x810, false),
        (0x1000, false),
        (0xff0 + Q, false),
        (0x1000 + Q, true),
    ] {
        let other = Span::checked(base, 0x800, 0x800).unwrap();
        assert_eq!(q.separate(other), ok);
        assert_eq!(other.separate(q), ok);
    }
}

#[test]
fn publication_and_latent_precede_index_then_window_join() -> anyhow::Result<()> {
    use Step::*;
    let mut log = Vec::new();
    schedule(|step| {
        log.push(step);
        Ok(())
    })?;
    assert_eq!(
        log,
        [Fork, Latent, Window, Publish, WaitLatent, Index, Join]
    );
    Ok(())
}

#[test]
fn failed_launch_never_retries_or_strands_a_fork() {
    use Step::*;
    let steps = [Fork, Latent, Window, Publish, WaitLatent, Index, Join];
    for (i, &fail) in steps.iter().enumerate() {
        let mut log = Vec::new();
        let result = schedule(|step| {
            log.push(step);
            anyhow::ensure!(step != fail, "injected {step:?}");
            Ok(())
        });
        assert!(result.is_err());
        let mut expected = steps[..=i].to_vec();
        if !matches!(fail, Fork | Join) {
            expected.push(Join);
        }
        assert_eq!(log, expected);
    }
}

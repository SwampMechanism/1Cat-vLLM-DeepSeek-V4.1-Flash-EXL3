// SPDX-License-Identifier: Apache-2.0
//! A one-way loan from untouched, high-numbered physical history pages. This
//! is not a free-count heuristic. Even a cancelled copy to one of these pages
//! retires its overlapping panels permanently. No remap, KV capacity cut,
//! graph pointer change, delayed allocator or change to the weight arena.

use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Result, ensure};
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp8Desc, OnecatQuantLayout, OnecatStream, Session, linear,
    mem,
};

use super::DeepseekV41Rank;
use crate::{LinearWeight, StepInput};

// Staging and the reserved dummy page are outside this band. Each latent
// plane has space for two 20 MiB matrices (C2) or four (C1). Never borrow
// the index, window, prefix-snapshot or DSpark allocations.
const START: usize = 40 * 1024;
const END: usize = 60 * 1024;
const PANEL: usize = 8192 * 1280 * 2;

#[derive(Default)]
pub(super) struct Loan {
    retired: u32,
    stream: OnecatStream,
    frame: bool,
    warm: AtomicU32,
    announced: AtomicU32,
}

impl Loan {
    // All ranks revoke on the same page references, even on a cold miss. One
    // C2 page addresses the same offset in three independent latent planes.
    fn revoke(&mut self, stage: usize, groups: [&[i32]; 3]) -> u32 {
        let mut bits = 0;
        for &page in groups.into_iter().flatten() {
            let page = page as usize;
            if (START..END).contains(&page) {
                let delta = page - START;
                bits |= match stage {
                    0 => 0b01_01_01 << (delta / (PANEL / 2048)),
                    1 => 1 << (delta / (PANEL / 4096)),
                    _ => 0,
                };
            }
        }
        let fresh = bits & !self.retired;
        self.retired |= bits;
        fresh
    }
}

// Local layer -> (latent plane, byte offset, immutable ticket). Only the
// exact two target weights at that address may ever fill a given panel.
fn panel(stage: usize, local: usize, output: bool) -> Option<(usize, usize, u32)> {
    let ticket = local.checked_mul(2)?.checked_add(usize::from(output))?;
    let (plane, slot, stride) = match stage {
        0 if local < 3 => (local, ticket % 2, 2048),
        1 if local < 2 => (0, ticket, 4096),
        _ => return None,
    };
    Some((plane, START * stride + slot * PANEL, 1 << ticket))
}

impl DeepseekV41Rank {
    /// Invoked on every target frame, *before* staged copies. Each TP rank
    /// sees the same page IDs. Drain the immutable-panel reader stream and
    /// restore the original zeroed bytes before any peer can use these as KV.
    pub fn observe_prefill_loan(
        &mut self,
        input: &StepInput,
        src: &[i32],
        dst: &[i32],
        stream: OnecatStream,
        barrier: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let loan = &mut self.prefill_loan;
        loan.frame = false;
        if !matches!((self.pp_size, self.pp_stage), (2, 0 | 1))
            || loan.retired == if self.pp_stage == 0 { 63 } else { 15 }
        {
            return Ok(());
        }
        ensure!(
            !stream.is_null() && (loan.stream.is_null() || loan.stream == stream),
            "prefill loan stream changed"
        );
        loan.stream = stream;
        let retired = loan.revoke(self.pp_stage, [&input.block_table, src, dst]);
        if retired != 0 {
            let warm = *loan.warm.get_mut() & retired;
            *loan.warm.get_mut() &= !retired;
            for ticket in 0..6 {
                if warm & (1 << ticket) != 0 {
                    let (plane, at, _) = panel(self.pp_stage, ticket / 2, ticket % 2 != 0)
                        .ok_or_else(|| anyhow::anyhow!("lost prefill loan owner"))?;
                    let buf = &self.comp_kv_caches[plane];
                    ensure!(at + PANEL <= buf.len(), "short borrowed KV plane");
                    mem::memset_async(DeviceMutPtr::from_buf_offset(buf, at), 0, PANEL, stream)?;
                }
            }
            mem::stream_sync(stream)?;
            barrier()?;
            if self.rank == 0 {
                tracing::info!(
                    stage = self.pp_stage,
                    retired,
                    warm,
                    "returned panels to KV"
                );
            }
        }
        loan.frame = input.num_tokens == 1024
            && input.max_q_len == 1024
            && input.num_seqs == 1
            && !input.is_pure_decode
            && self.pp_external_io
            && (self.pp_size, self.tp_size, self.block_size) == (2, 4, 16)
            && self.usable_kv_blocks >= 65536
            && self.d_workspace.len() >= PANEL
            && self.mla_layout.is_some_and(|l| !l.packed)
            && matches!(
                (
                    self.pp_stage,
                    self.start_layer,
                    self.end_layer,
                    self.comp_cache_ratios.as_slice()
                ),
                (0, 0, 20, [2, 2, 2]) | (1, 20, 40, [1])
            );
        Ok(())
    }

    pub(super) fn loan_projection(
        &self,
        sess: &Session,
        weight: &LinearWeight,
        x: DevicePtr,
        y: DeviceMutPtr,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let loan = &self.prefill_loan;
        if rows != 1024 || !loan.frame || !self.step_image_runs.is_empty() {
            return Ok(false);
        }
        let LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n: 32,
            block_k: 32,
            n,
            k,
        } = weight
        else {
            return Ok(false);
        };
        let output = match (*n, *k) {
            (8192, 1280) => false,
            (5120, 2048) => true,
            _ => return Ok(false),
        };
        let found = self
            .layers
            .iter()
            .take(3)
            .position(|l| std::ptr::eq(weight, if output { &l.wo_b } else { &l.wq_b }));
        let Some((plane, offset, bit)) = found.and_then(|li| panel(self.pp_stage, li, output))
        else {
            return Ok(false);
        };
        if loan.retired & bit != 0 {
            return Ok(false);
        }
        let buf = &self.comp_kv_caches[plane];
        ensure!(
            stream == loan.stream && stream == sess.compute_stream() && offset + PANEL <= buf.len(),
            "invalid prefill loan binding"
        );
        let desc = OnecatGemmFp8Desc {
            input: x.as_ptr(),
            output: y.as_mut_ptr(),
            weight_codes: codes.as_ptr(),
            weight_scales: scales.as_ptr(),
            workspace: DeviceMutPtr::from_buf_offset(buf, offset).as_mut_ptr(),
            workspace_bytes: PANEL,
            m: rows,
            n: *n,
            k: *k,
            block_n: 32,
            block_k: 32,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            ..Default::default()
        };
        // Publication follows a successful enqueue. The next hit is ordered
        // by this exact stream, not by the host-side bitmap.
        let reuse = loan.warm.load(Ordering::Relaxed) & bit != 0;
        linear::gemm_fp8_cached(sess, &desc, reuse, stream)?;
        if !reuse {
            loan.warm.fetch_or(bit, Ordering::Relaxed);
            if self.rank == 0 {
                tracing::info!(stage = self.pp_stage, bit, "filled QPN8 prefill loan");
            }
        } else if self.rank == 0 && loan.announced.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::info!(stage = self.pp_stage, bit, "reused QPN8 prefill loan");
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revoke_on_first_reference_not_free_count() {
        for stage in 0..2 {
            let mut loan = Loan::default();
            let foreign = [-1, 0, START as i32 - 1, END as i32, 65536];
            assert_eq!(loan.revoke(stage, [&foreign, &[], &[]]), 0);
            let first = if stage == 0 { 0b01_01_01 } else { 1 };
            let p = [START as i32];
            assert_eq!(loan.revoke(stage, [&p, &[], &[]]), first);
            assert_eq!(loan.revoke(stage, [&[], &[], &[]]), 0);
            assert_eq!(loan.revoke(stage, [&p, &p, &p]), 0);
            let last = [(END - 1) as i32];
            let mid = [(START + PANEL / 4096) as i32];
            let end = if stage == 0 { 0b10_10_10 } else { 10 };
            assert_eq!(loan.revoke(stage, [&[], &mid, &last]), end);
            assert_eq!(loan.retired, first | end);
        }
    }

    #[test]
    fn tickets_cover_disjoint_latent_stripes_only() {
        for (stage, count, stride) in [(0, 3, 2048), (1, 2, 4096)] {
            let mut used = 0;
            let mut regions = std::collections::BTreeSet::new();
            for li in 0..count {
                for out in [false, true] {
                    let (i, at, bit) = panel(stage, li, out).unwrap();
                    assert!(at >= START * stride && at + PANEL <= END * stride);
                    assert!((at - START * stride).is_multiple_of(PANEL));
                    assert!(regions.insert((i, at)));
                    let mut loan = Loan::default();
                    for page in START..END {
                        loan.retired = 0;
                        let hit = loan.revoke(stage, [&[page as i32], &[], &[]]);
                        assert_eq!(hit & bit != 0, (at..at + PANEL).contains(&(page * stride)));
                    }
                    assert_eq!(used & bit, 0);
                    used |= bit;
                }
            }
            assert_eq!(used, (1 << (2 * count)) - 1);
            assert!(panel(stage, count, false).is_none());
        }
    }
}

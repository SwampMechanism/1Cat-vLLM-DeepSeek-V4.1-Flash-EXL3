// SPDX-License-Identifier: Apache-2.0
// TP4 DSpark context projection. Keep the replicated pack and ordinary graphs:
// only a lockstep, exact-width staged verify commit may issue this collective.
use anyhow::{Context, Result, ensure};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatStream,
    Session, comm, mem, tensor,
};

use super::DeepseekV41Rank;
use super::dspark_load::capture_bucket;
use super::types::{DSPARK_AUX_MAX_TOKS, DSPARK_CTX_GRAPH_KEY_BASE, linear_forward_fast};
use crate::LinearWeight;
use crate::blocks::{BucketedGraphRunner, GraphBucketPolicy};

const TP: usize = 4;
const H: usize = 5120;
const K: usize = 3 * H;
const PART: usize = H / TP;
const RATE: usize = 32;
const CODES: usize = PART * K;
const SCALES: usize = (PART / RATE) * (K / RATE);
const WIDTHS: [usize; 2] = [5, 6];

// QPN8 codes: [N/32, K/16, 32, 16 bytes]; scales: [N/32, K/32] FP32.
// On the pinned SM70 backend K=15360 selects 16 contiguous splits at both
// widths. The CTA output tile shrinks from 32 to 16. Test the result at boot.
fn slice(weight: LinearWeight, rank: usize) -> Option<LinearWeight> {
    let LinearWeight::Fp8 {
        codes,
        scales,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        n: 5120,
        k: 15360,
        block_n: 32,
        block_k: 32,
    } = weight
    else {
        return None;
    };
    if rank >= TP
        || [codes, scales]
            .iter()
            .any(|p| p.is_null() || !p.as_u64().is_multiple_of(16))
    {
        return None;
    }
    Some(LinearWeight::Fp8 {
        codes: codes.byte_add(rank * CODES),
        scales: scales.elem_add::<f32>(rank * SCALES),
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        n: PART as i32,
        k: K as i32,
        block_n: RATE as i32,
        block_k: RATE as i32,
    })
}

// One immutable tiny table for each of M5 and M6, concatenated. For output
// subrow (token, rank), read source subrow (rank, token) of length PART.
fn permutation(m: usize) -> impl Iterator<Item = i32> {
    (0..m * TP).map(move |i| ((i % TP) * m + i / TP) as i32)
}

fn voted<T>(local: Result<T>, vote: &impl Fn(bool) -> bool) -> Result<T> {
    let ready = vote(local.is_ok());
    let value = local?;
    ensure!(ready, "peer failed DSpark projection setup");
    Ok(value)
}

pub(super) struct StagedMain {
    runner: BucketedGraphRunner,
    order: DeviceBuffer,
    weight: LinearWeight,
}

impl StagedMain {
    fn new(sess: &Session, weight: LinearWeight, stream: OnecatStream) -> Result<Self> {
        let runner = BucketedGraphRunner::new(
            sess,
            DSPARK_CTX_GRAPH_KEY_BASE + DSPARK_AUX_MAX_TOKS as u64,
            GraphBucketPolicy {
                eager_buckets: Vec::new(),
                allow_lazy_capture: false,
                max_bucket: 6,
            },
        )?;
        let ids: Vec<_> = WIDTHS.into_iter().flat_map(permutation).collect();
        let order = sess.alloc_buffer(size_of_val(ids.as_slice()))?;
        order.copy_from_host_slice(&ids, stream)?;
        mem::stream_sync(stream)?;
        Ok(Self {
            runner,
            order,
            weight,
        })
    }

    pub(super) fn has_exact(&self, rows: usize) -> bool {
        self.runner.captured_buckets().contains(&rows)
    }

    pub(super) fn launch(&self, rows: usize, stream: OnecatStream) -> Result<()> {
        self.runner.launch_bucket(rows, stream)
    }

    fn reorder(
        &self,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let start = if m == 5 { 0 } else { 5 * TP };
        tensor::qpn_gather_rows_fp16(
            input,
            DevicePtr::from_buf(&self.order).elem_add::<i32>(start),
            output,
            (TP * m) as i32,
            PART as i32,
            stream,
        )
    }
}

impl DeepseekV41Rank {
    fn project_part(
        &self,
        plan: &StagedMain,
        sess: &Session,
        m: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        linear_forward_fast(
            &plan.weight,
            sess,
            DevicePtr::from_buf(&self.dspark_ref()?.d_aux_cat),
            DeviceMutPtr::from_buf(&self.d_block_in),
            m as i32,
            DeviceMutPtr::null(),
            0,
            stream,
        )
    }

    fn run_staged_main(
        &self,
        plan: &StagedMain,
        sess: &Session,
        tp: &Comm,
        m: usize,
        stream: OnecatStream,
        vote: &impl Fn(bool) -> bool,
    ) -> Result<()> {
        let local = DeviceMutPtr::from_buf(&self.d_block_in);
        let scratch = DeviceMutPtr::from_buf(&self.d_workspace);
        // Host only: warmup and recording, never part of graph replay.
        voted(self.project_part(plan, sess, m, stream), vote)?;
        // Treat two adjacent halves as one opaque 32-bit word. This selects
        // the guarded TP4 INT32 LL path on the full stream, never the
        // floating LL-AR slot. No rank-local retry after this submission.
        comm::all_gather(
            tp,
            local.as_const(),
            scratch,
            m * PART / 2,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        plan.reorder(scratch.as_const(), local, m, stream)?;
        self.finish_ctx_projection(sess, m as i32, stream)
    }

    pub(super) fn capture_staged_main(
        &self,
        sess: &Session,
        tp: Option<&Comm>,
        vote: &impl Fn(bool) -> bool,
        stream: OnecatStream,
    ) -> Result<Option<StagedMain>> {
        let ds = self.dspark_ref()?;
        let part = slice(ds.main_proj, self.rank);
        let eligible = (self.pp_size, self.pp_stage, self.tp_size) == (2, 1, TP)
            && (self.start_layer, self.end_layer) == (20, 40)
            && self.hidden_size == H as i32
            && self.mla_layout.is_some_and(|layout| !layout.packed)
            && self.d_block_in.len() >= 6 * H * 2
            && self.d_workspace.len() >= 6 * H * 2
            && ds.d_aux_cat.len() >= 6 * K * 2
            && part.is_some()
            && tp.is_some_and(|c| {
                c.has_nvlink_p2p() && c.world_size() == TP as i32 && c.rank() == self.rank as i32
            });
        if !vote(eligible) {
            return Ok(None);
        }
        let tp = tp.context("missing TP4 group")?;
        let mut plan = voted(
            StagedMain::new(sess, part.context("missing FP8 shard")?, stream),
            vote,
        )?;
        for m in WIDTHS {
            if !vote(ds.ctx_runner.captured_buckets().contains(&m)) {
                continue;
            }
            // Never inherit a valid slot from an earlier, larger bucket. Load
            // both local kernels on zeros before any rank starts polling.
            let prepare = (|| -> Result<()> {
                ds.d_ctx_slots.memset(0xff, stream)?;
                ds.d_ctx_positions.memset(0, stream)?;
                ds.d_aux_cat.memset(0, stream)?;
                self.project_part(&plan, sess, m, stream)?;
                plan.reorder(
                    DevicePtr::from_buf(&ds.d_aux_cat),
                    DeviceMutPtr::from_buf(&self.d_block_in),
                    m,
                    stream,
                )?;
                Ok(())
            })();
            voted(prepare.and(mem::stream_sync(stream)), vote)?;
            capture_bucket(&plan.runner, m, stream, vote, || {
                self.run_staged_main(&plan, sess, tp, m, stream, vote)
            })?;
            self.check_staged_replays(&plan, m, stream, vote)?;
            plan.runner.record_captured_bucket(m);
            if self.rank == 0 {
                tracing::info!(rows = m, "DSpark TP4 staged main_proj RMS parity passed");
            }
        }
        Ok(Some(plan))
    }

    // Compare two different nonzero inputs with the ordinary graph, poisoning
    // both outputs and the gather target so stale results cannot pass.
    fn check_staged_replays(
        &self,
        plan: &StagedMain,
        m: usize,
        stream: OnecatStream,
        vote: &impl Fn(bool) -> bool,
    ) -> Result<()> {
        let ds = self.dspark_ref()?;
        #[cfg(feature = "dspark-ctx3")]
        let kv_words = self
            .dspark_ctx3(ds, m as i32)
            .map_or(0, |p| p.fused_words());
        #[cfg(not(feature = "dspark-ctx3"))]
        let kv_words = 0;
        let words = m * H + kv_words;
        let read = |dst: &mut [u16]| -> Result<()> {
            let (rms, kv) = dst.split_at_mut(m * H);
            if !kv.is_empty() {
                // Fused norm only exists in registers. Materialize the T33
                // parity boundary after replay, never inside the hot graph.
                self.normalize_ctx(ds.main_norm, m as i32, stream)?;
                self.d_workspace.copy_to_host_slice(kv, stream)?;
            }
            self.d_block_in.copy_to_host_slice(rms, stream)?;
            Ok(())
        };
        let poison = || -> Result<()> {
            self.d_block_in.memset(0xff, stream)?;
            mem::memset_async(
                DeviceMutPtr::from_buf(&self.d_workspace),
                0xff,
                m * H * 2,
                stream,
            )
        };
        let mut previous = Vec::new();
        let mut reference = vec![0u16; words];
        let mut actual = vec![0u16; words];
        for seed in [11u32, 97] {
            let input: Vec<u16> = (0..m * K)
                .map(|i| {
                    let bits = (i as u32 + seed).wrapping_mul(0x9e37_79b9);
                    0x2800 | (((bits >> 16) as u16) & 0x83ff)
                })
                .collect();
            let prep = (|| -> Result<()> {
                ds.d_aux_cat.copy_from_host_slice(&input, stream)?;
                poison()?;
                ds.ctx_runner.launch_bucket(m, stream)?;
                read(&mut reference)?;
                poison()
            })();
            voted(prep.and(mem::stream_sync(stream)), vote)?;
            voted(plan.launch(m, stream), vote)?;
            actual.fill(0xffff);
            let copy = read(&mut actual).and_then(|()| {
                ds.d_aux_cat.memset(0, stream)?;
                Ok(())
            });
            voted(
                copy.context("reading DSpark trial")
                    .and(mem::stream_sync(stream)),
                vote,
            )?;
            let exact = reference == actual
                && reference.get(..m * H) != previous.get(..m * H)
                && reference.iter().all(|x| x & 0x7c00 != 0x7c00)
                && reference[..m * H].iter().any(|x| x & 0x7fff != 0);
            ensure!(
                vote(exact),
                "DSpark TP4 M={m}: context RMS/WKV mismatch or invalid output"
            );
            std::mem::swap(&mut previous, &mut actual);
            actual.resize(words, 0xffff);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gate_rejects_a_failed_peer_and_votes_even_on_local_failure() {
        use std::cell::Cell;
        let seen = Cell::new(None);
        let reject = |ok| {
            seen.set(Some(ok));
            false
        };
        assert!(voted(Ok(()), &reject).is_err());
        assert_eq!(seen.get(), Some(true));
        assert!(voted::<()>(Err(anyhow::anyhow!("projection failed")), &reject).is_err());
        assert_eq!(seen.get(), Some(false));
        assert!(voted(Ok(()), &|ok| ok).is_ok());
    }

    #[test]
    fn shard_covers_codes_and_fp32_scales_once() {
        let c = DevicePtr::from_raw_u64(0x1000_0000);
        let s = DevicePtr::from_raw_u64(0x2000_0000);
        let weight = LinearWeight::Fp8 {
            codes: c,
            scales: s,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            n: 5120,
            k: 15360,
            block_n: 32,
            block_k: 32,
        };
        for rank in 0..4 {
            let Some(LinearWeight::Fp8 {
                codes,
                scales,
                n,
                k,
                ..
            }) = slice(weight, rank)
            else {
                panic!("missing valid TP4 projection slice");
            };
            assert_eq!((n, k), (1280, 15360));
            assert_eq!(codes, c.byte_add(rank * 19_660_800));
            assert_eq!(scales, s.byte_add(rank * 76_800));
        }
        assert!(slice(weight, 4).is_none());
        let mut invalid = weight;
        if let LinearWeight::Fp8 { layout, .. } = &mut invalid {
            *layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32;
        }
        assert!(slice(invalid, 0).is_none());
        invalid = weight;
        if let LinearWeight::Fp8 { block_k, .. } = &mut invalid {
            *block_k = 128;
        }
        assert!(slice(invalid, 1).is_none());
    }

    #[test]
    fn gather_restores_token_major_channels_for_both_exact_graphs() {
        let table: Vec<_> = WIDTHS.into_iter().flat_map(permutation).collect();
        assert_eq!(table.len(), 44);
        for (m, start) in [(5, 0), (6, 20)] {
            let mut seen = vec![false; m * 4];
            for row in 0..m {
                for channel in 0..5120 {
                    let src = table[start + row * 4 + channel / 1280] as usize;
                    seen[src] = true;
                    assert_eq!((src % m, (src / m) * 1280 + channel % 1280), (row, channel));
                }
            }
            assert!(seen.into_iter().all(|hit| hit));
        }
    }
}

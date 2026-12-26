// SPDX-License-Identifier: Apache-2.0
//! Post-reduction selection on a full MLA score stripe. Candidate consumers
//! using compact storage never enter this path.
use super::DeepseekV41Rank;
use super::types::{CANDIDATE_BLOCKS, CANDIDATE_SOURCE, CANDIDATE_WINDOW};
use anyhow::Result;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMlaTopkCausalDesc,
    OnecatStream, comm, mla,
};

#[derive(Clone, Copy)]
pub(super) struct IndexPolicy {
    pub sampled: bool,
    pub b1: bool,
    pub compact: bool,
    pub owner: bool,
}

fn full_source(id: usize, ratio: i32) -> bool {
    matches!((id, ratio), (2 | 8 | 14, 2) | (CANDIDATE_SOURCE, 1))
}

// All ranks decide from the same dense tile, not their share of live keys.
// Never shrink or round a ragged stripe: even the scalar AR tail must stay.
fn row_count(id: usize, d: &OnecatMlaTopkCausalDesc) -> Option<usize> {
    (matches!(id, 2 | 8 | 14)
        && d.ratio == 2
        && d.topk == 512
        && (256..=512).contains(&d.num_rows)
        && d.num_rows % 4 == 0
        && (8192..=131072).contains(&d.max_comp_len)
        && d.max_comp_len <= d.max_pages_cap
        && d.num_rows * d.max_comp_len <= 32 << 20)
        .then_some(d.num_rows as usize / 4)
}

fn owned_rows(
    d: &OnecatMlaTopkCausalDesc,
    rows: usize,
    rank: usize,
    out: DeviceMutPtr,
) -> OnecatMlaTopkCausalDesc {
    // positions and out_topk_i32 already include the outer tile offset.
    // Scores start at zero on every tile. Keep the original per-row kernel.
    let first = rows * rank;
    OnecatMlaTopkCausalDesc {
        scores: DevicePtr::from_raw(d.scores)
            .elem_add::<u16>(first * d.max_comp_len as usize)
            .as_ptr(),
        positions: d.positions.wrapping_add(first),
        out_topk_i32: out.as_typed_mut_ptr(),
        num_rows: rows as i32,
        ..*d
    }
}

impl DeepseekV41Rank {
    /// False leaves the complete reduced tile ready for select_index. True
    /// means all IDs have also been gathered in rank (original row) order.
    pub(super) fn reduce_index_fp16(
        &self,
        tp: &Comm,
        scores: &DeviceBuffer,
        d: &OnecatMlaTopkCausalDesc,
        id: usize,
        single_prefill: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let elements = d.num_rows as usize * d.max_comp_len as usize;
        let part = if cfg!(feature = "mla-row-prefill")
            && self.mla_collectives.index_rows
            && single_prefill
            && !self.verify_save_c2
            && let Some(rows) = row_count(id, d)
        {
            self.mla_collectives.bound(Some(tp), stream)?;
            // Stage private IDs beyond the *entire* score reservation. The
            // gather is out-of-place for both LL and one-shot transports.
            let count = rows * d.topk as usize;
            let offset = self.idx_score_bytes.next_multiple_of(16);
            anyhow::ensure!(
                d.scores == self.d_workspace.as_ptr()
                    && elements * 2 <= self.idx_score_bytes
                    && offset + count * size_of::<i32>() <= self.d_workspace.len(),
                "invalid PP0 row selector workspace"
            );
            let local = DeviceMutPtr::from_buf_offset(&self.d_workspace, offset);
            Some((owned_rows(d, rows, self.rank, local), local, count))
        } else {
            None
        };
        comm::all_reduce(
            tp,
            DevicePtr::from_buf(scores),
            DeviceMutPtr::from_buf(scores),
            elements,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let Some((owned, local, count)) = part else {
            return Ok(false);
        };
        mla::attn_mla_index_topk_causal_fp16(&owned, stream)?;
        comm::all_gather(
            tp,
            local.as_const(),
            DeviceMutPtr::from_typed(d.out_topk_i32),
            count,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        Ok(true)
    }

    pub(super) fn select_index(
        &self,
        d: &OnecatMlaTopkCausalDesc,
        id: usize,
        bounded_tile: bool,
        fp16: bool,
        row_start: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        // The owner exchange and legacy reduction leave the same dense
        // prefix. Decode opts in separately from sampled K5/K6.
        if (d.num_rows == 1 || cfg!(feature = "mla-parallel-verify"))
            && bounded_tile
            && !fp16
            && row_start == 0
            && full_source(id, d.ratio)
            && self.can_bound_sampled_verify()
            && mla::try_mla_index_topk_parallel_fp32(
                d,
                self.d_idx_candidates.as_ref(),
                &self.d_workspace,
                stream,
            )?
        {
            return Ok(());
        }
        if let Some(buf) = &self.d_idx_candidates
            && id >= CANDIDATE_SOURCE
            && d.max_comp_len as usize > CANDIDATE_WINDOW
        {
            let dst = DeviceMutPtr::from_buf_offset(buf, row_start * CANDIDATE_BLOCKS * 4);
            mla::attn_mla_index_topk_candidates(d, dst, id == CANDIDATE_SOURCE, fp16, stream)
        } else if fp16 {
            mla::attn_mla_index_topk_causal_fp16(d, stream)
        } else {
            mla::attn_mla_index_topk_causal(d, stream)
        }
    }
}

#[test]
fn pp0_dense_rows_preserve_tile_addresses_and_shape() {
    let scores = DevicePtr::from_raw_u64(0x1000_0000);
    let pos = DevicePtr::from_raw_u64(0x2000_0000).elem_add::<i32>(512);
    let ids = DeviceMutPtr::from_raw_u64(0x3000_0000).elem_add::<i32>(512 * 512);
    let local = DeviceMutPtr::from_raw_u64(0x1400_0000);
    let mut d = OnecatMlaTopkCausalDesc {
        scores: scores.as_ptr(),
        positions: pos.as_typed_ptr(),
        out_topk_i32: ids.as_typed_mut_ptr(),
        num_rows: 512,
        ratio: 2,
        max_comp_len: 65536,
        max_pages_cap: 131072,
        topk: 512,
    };
    for layer in 0..40 {
        assert_eq!(row_count(layer, &d).is_some(), [2, 8, 14].contains(&layer));
    }
    for (n, cols) in [(256, 131072), (316, 105123), (512, 8192), (512, 65536)] {
        d.num_rows = n;
        d.max_comp_len = cols;
        let rows = n as usize / 4;
        assert_eq!(row_count(2, &d), Some(rows));
        for rank in 0..4 {
            let part = owned_rows(&d, rows, rank, local);
            let first = rank * rows;
            assert_eq!(part.num_rows as usize, rows);
            assert_eq!(part.positions, pos.byte_add(first * 4).as_typed_ptr());
            assert_eq!(
                part.scores,
                scores.byte_add(first * cols as usize * 2).as_ptr()
            );
            assert_eq!(part.out_topk_i32, local.as_typed_mut_ptr());
            assert_eq!(part.max_comp_len, cols);
            assert_eq!(part.max_pages_cap, d.max_pages_cap);
        }
        assert_eq!(d.out_topk_i32, ids.as_typed_mut_ptr());
    }
    for (n, cols) in [
        (6, 8192),
        (255, 8192),
        (257, 8192),
        (512, 8191),
        (512, 65537),
        (256, 131073),
    ] {
        d.num_rows = n;
        d.max_comp_len = cols;
        assert_eq!(row_count(8, &d), None);
    }
    d.max_comp_len = 8192;
    d.max_pages_cap = 8191;
    assert_eq!(row_count(8, &d), None);
    d.max_pages_cap = 8192;
    d.ratio = 1;
    assert_eq!(row_count(8, &d), None);
    d.ratio = 2;
    d.topk = 256;
    assert_eq!(row_count(8, &d), None);
}

#[test]
fn parallel_selector_excludes_reused_history_and_consumers() {
    for id in 0..40 {
        assert_eq!(full_source(id, 1), id == 20);
        assert_eq!(full_source(id, 2), [2, 8, 14].contains(&id));
        assert!(!full_source(id, 0));
    }
}

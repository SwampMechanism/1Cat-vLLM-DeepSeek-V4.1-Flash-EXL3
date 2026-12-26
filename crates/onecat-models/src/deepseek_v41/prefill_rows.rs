// SPDX-License-Identifier: Apache-2.0
//! Two independent, startup-voted PP0 projections. Only X is sliced. Every
//! downstream operator (including C2 pooling and both experts) still sees M.
use anyhow::{Context, Result};
use onecat_ops::linear::Fp16SplitK;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session, comm};

use super::{DeepseekV41Rank, MoeWeights, fp32_projection, ops_linear, ops_moe, topk_desc};
use crate::GraphCaptureDims;
use crate::deepseek_v41::{pair_math, types::CompressorWeights};

#[path = "prefill_probe.rs"]
mod probe;
#[cfg(test)]
#[path = "prefill_rows_tests.rs"]
mod tests;

const TP: usize = 4;
const PP0_LAYERS: usize = 20;
// None is the ordinary M256 GemmEx, always tried first. Every other entry
// fixes both the tile and the reduction tree, never a heuristic ordinal.
const GATE_PLANS: [Option<Fp16SplitK>; 6] = [
    None,
    Some(Fp16SplitK::One),
    Some(Fp16SplitK::Two),
    Some(Fp16SplitK::Three),
    Some(Fp16SplitK::Four),
    Some(Fp16SplitK::Five),
];
const M: usize = 1024;
const ROWS: usize = M / TP;
const H: usize = 5120;
const E: usize = 384;
const TOP: usize = 6;
const C2: usize = 512;
const FP32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP32;
const INT32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_INT32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::deepseek_v41) struct RowPlan {
    pub gate: bool,
    pub c2: bool,
    gate_split: Option<Fp16SplitK>,
}

impl RowPlan {
    // Separate the error vote from the numerical vote. All branches below
    // depend only on host consensus; no rank can try the next layer or plan
    // after a peer's operator failure. The caller also wraps us in tp.check.
    fn agree(
        local: Result<Self>,
        mut all: impl FnMut(bool) -> bool,
        mut probe: impl FnMut(Option<Fp16SplitK>, usize) -> Result<bool>,
    ) -> Result<Self> {
        let candidate = local.as_ref().copied().unwrap_or_default();
        let gate = all(candidate.gate);
        let c2 = all(candidate.c2);
        let ok = all(local.is_ok());
        local?;
        anyhow::ensure!(ok, "peer failed during row preflight");
        let mut voted = Self {
            c2,
            ..Self::default()
        };
        if gate {
            'plans: for split in GATE_PLANS {
                for layer in 0..PP0_LAYERS {
                    let local = probe(split, layer);
                    let ok = all(local.is_ok());
                    let pass = local?;
                    anyhow::ensure!(ok, "peer failed probing gate {split:?} layer={layer}");
                    if !all(pass) {
                        continue 'plans;
                    }
                }
                voted.gate = true;
                voted.gate_split = split;
                break;
            }
        }
        Ok(voted)
    }

    // In the PP worker Some([]) is a prompt-only chunk, not a decode graph.
    // Use replicated step metadata, never per-rank vision buffers or timers.
    pub(in crate::deepseek_v41) fn for_frame(
        self,
        dims: GraphCaptureDims,
        prompt: bool,
        sampled: bool,
        verify: bool,
        images: bool,
    ) -> Self {
        if prompt
            && !sampled
            && !verify
            && !images
            && dims.num_seqs == 1
            && dims.num_tokens == M as i32
            && dims.max_q_len == dims.num_tokens
            && dims.max_kv_len >= dims.num_tokens
        {
            self
        } else {
            Self::default()
        }
    }
}

#[derive(Clone, Copy)]
enum Job<'a> {
    Gate(&'a MoeWeights, Option<Fp16SplitK>),
    C2(&'a CompressorWeights),
}

#[derive(Clone, Copy)]
struct Tile {
    input: DevicePtr,
    rows: i32,
}

impl Tile {
    fn owned(input: DevicePtr, rank: usize) -> Self {
        Self {
            input: input.elem_add::<u16>(rank * ROWS * H),
            rows: ROWS as i32,
        }
    }
}

// Both sends are out of place. The unit of count is 32-bit elements per
// rank, not bytes, output elements or pairs. Neither message is a reduction.
#[derive(Clone, Copy)]
struct Transfers {
    local: [DeviceMutPtr; 2],
    full: [DeviceMutPtr; 2],
    count: usize,
    first_type: OnecatDtype,
}

impl Transfers {
    fn gate(scratch: DeviceMutPtr, full: [DeviceMutPtr; 2]) -> Self {
        // Keep [256,384] logits live through TopK. Put IDs and weights
        // immediately after them, not in the full expert input buffers.
        let ids = scratch.elem_add::<f32>(ROWS * E);
        Self {
            local: [ids, ids.elem_add::<i32>(ROWS * TOP)],
            full,
            count: ROWS * TOP,
            first_type: INT32,
        }
    }

    fn c2(scratch: DeviceMutPtr, full: [DeviceMutPtr; 2]) -> Self {
        // Router logits are dead during attention; Q, KV and index scratch
        // are not. Both [256,512] projections fit simultaneously here.
        Self {
            local: [scratch, scratch.elem_add::<f32>(ROWS * C2)],
            full,
            count: ROWS * C2,
            first_type: FP32,
        }
    }

    fn submit(
        self,
        mut gather: impl FnMut(DevicePtr, DeviceMutPtr, usize, OnecatDtype) -> Result<()>,
    ) -> Result<()> {
        let [a, b] = self.local;
        let [first, second] = self.full;
        gather(a.as_const(), first, self.count, self.first_type)?;
        gather(b.as_const(), second, self.count, FP32)
    }
}

impl DeepseekV41Rank {
    fn row_transfers(&self, job: Job<'_>) -> Transfers {
        let scratch = DeviceMutPtr::from_buf(&self.d_router_logits);
        match job {
            Job::Gate(..) => Transfers::gate(
                scratch,
                [(&self.d_expert_ids).into(), (&self.d_expert_weights).into()],
            ),
            Job::C2(_) => Transfers::c2(
                scratch,
                [(&self.d_c2_kv_fp32).into(), (&self.d_c2_score_fp32).into()],
            ),
        }
    }

    // Also used for the M1024 reference and M256 repeat at startup. Keep the
    // two GEMMs ahead of both C2 exchanges, on the session compute stream.
    fn project_rows(
        &self,
        sess: &Session,
        job: Job<'_>,
        tile: Tile,
        [first, second]: [DeviceMutPtr; 2],
        stream: OnecatStream,
        probing: bool,
    ) -> Result<()> {
        let desc = |w, dst, n| fp32_projection(tile.input, w, dst, tile.rows, n, H as i32);
        match job {
            Job::Gate(moe, split) => {
                let logits = DeviceMutPtr::from_buf(&self.d_router_logits);
                let gemm = desc(moe.gate_weight, logits, E as i32);
                if let Some(split) = split {
                    if probing {
                        ops_linear::gemm_fp16_fixed_sync(sess, &gemm, split, stream)?;
                    } else {
                        ops_linear::gemm_fp16_fixed(sess, &gemm, split, stream)?;
                    }
                } else {
                    ops_linear::gemm_fp16(sess, &gemm, stream)?;
                }
                let route = topk_desc(
                    logits.as_const(),
                    moe.gate_bias,
                    first,
                    second,
                    tile.rows,
                    E as i32,
                    TOP as i32,
                );
                ops_moe::moe_router_topk_sqrtsoftplus_fp32(&route, stream)
            }
            Job::C2(comp) => {
                let gate = comp
                    .wgate_weight
                    .context("C2 wgate changed after preflight")?;
                let kv = desc(comp.wkv_weight, first, C2 as i32);
                let score = desc(gate, second, C2 as i32);
                pair_math::gemm_fp16(sess, &kv, stream)?;
                pair_math::gemm_fp16(sess, &score, stream)
            }
        }
    }

    fn project_and_gather_rows(
        &self,
        sess: &Session,
        tp: &Comm,
        job: Job<'_>,
        stream: OnecatStream,
    ) -> Result<()> {
        let tile = Tile::owned(DevicePtr::from_buf(&self.d_block_in), self.rank);
        let pair = self.row_transfers(job);
        self.project_rows(sess, job, tile, pair.local, stream, false)?;
        // Fixed order: IDs then weights, or KV then scores. No eligibility
        // tests, fallback, retry, stream fork or scratch reuse between them.
        pair.submit(|src, dst, count, dtype| comm::all_gather(tp, src, dst, count, dtype, stream))
    }

    #[cfg(feature = "gate-row-prefill")]
    pub(super) fn route_prefill_rows(
        &self,
        sess: &Session,
        tp: &Comm,
        moe: &MoeWeights,
        stream: OnecatStream,
    ) -> Result<()> {
        let job = Job::Gate(moe, self.mla_collectives.rows.gate_split);
        self.project_and_gather_rows(sess, tp, job, stream)
    }

    #[cfg(feature = "c2-row-prefill")]
    pub(in crate::deepseek_v41) fn project_prefill_c2(
        &self,
        sess: &Session,
        tp: &Comm,
        comp: &CompressorWeights,
        stream: OnecatStream,
    ) -> Result<()> {
        self.project_and_gather_rows(sess, tp, Job::C2(comp), stream)
    }
}

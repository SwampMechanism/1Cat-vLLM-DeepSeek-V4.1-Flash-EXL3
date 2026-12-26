// SPDX-License-Identifier: Apache-2.0
//! Startup only, before warmup. No peer reads, AG, state writes or graph
//! capture. GemmEx with FP32 output does not promise M-invariant split K.
use anyhow::Result;
use onecat_ops::{DeviceBuffer, OnecatQuantLayout, device_query, mem};
use onecat_weights::LoadedTensor;

use super::*;
use crate::deepseek_v41::types::{DSV41_ROUTED_SCALING_FACTOR, RoutedExperts};

const FP16: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
const LOGIT_BYTES: usize = M * E * size_of::<f32>();
const _: () = assert!(ROWS * (E + 2 * TOP) * 4 <= LOGIT_BYTES);
const _: () = assert!(ROWS * 2 * C2 * 4 <= LOGIT_BYTES);

pub(super) fn span(ptr: DevicePtr, capacity: usize, bytes: usize) -> bool {
    !ptr.is_null()
        && ptr.as_u64().is_multiple_of(16)
        && capacity >= bytes
        && ptr.as_u64().checked_add(bytes as u64).is_some()
}

fn fits(buf: &DeviceBuffer, bytes: usize) -> bool {
    span(DevicePtr::from_buf(buf), buf.len(), bytes)
}

pub(super) fn replicated(
    t: &LoadedTensor,
    dtype: OnecatDtype,
    shape: &[i64],
    arena_bytes: usize,
) -> bool {
    let width = match dtype {
        FP16 => 2,
        FP32 => 4,
        _ => return false,
    };
    t.replicated
        && t.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
        && t.dtype == dtype
        && t.shape == shape
        && t.nbytes == shape.iter().product::<i64>() as u64 * width
        && t.offset
            .checked_add(t.nbytes)
            .is_some_and(|end| end <= arena_bytes as u64)
}

impl DeepseekV41Rank {
    fn row_weight(&self, name: &str, ptr: DevicePtr, dtype: OnecatDtype, shape: &[i64]) -> bool {
        // Check the backing extent before get_opt forms the arena offset pointer.
        let bytes = self._arena.arena_bytes();
        self._arena.tensors.get(name).is_some_and(|t| {
            replicated(t, dtype, shape, bytes)
                && span(ptr, bytes - t.offset as usize, t.nbytes as usize)
                && self
                    ._arena
                    .get_opt(name)
                    .is_some_and(|(_, raw)| raw == ptr.as_ptr())
        })
    }

    fn gate_storage(&self) -> bool {
        (self.num_experts, self.top_k) == (E as i32, TOP as i32)
            && fits(&self.d_expert_ids, M * TOP * size_of::<i32>())
            && fits(&self.d_expert_weights, M * TOP * size_of::<f32>())
            && self.layers.iter().all(|l| {
                let prefix = format!("layers.{}.ffn.gate", l.global_id);
                matches!(&l.moe.routed, RoutedExperts::Exl3(ex)
                    if ex.local_experts == E as i32 && matches!(ex.intermediate_size, 512 | 640))
                    && self.row_weight(
                        &format!("{prefix}.weight"),
                        l.moe.gate_weight,
                        FP16,
                        &[E as i64, H as i64],
                    )
                    && self.row_weight(
                        &format!("{prefix}.bias"),
                        l.moe.gate_bias,
                        FP32,
                        &[E as i64],
                    )
            })
    }

    fn c2_storage(&self) -> bool {
        self.head_dim == C2 as i32
            && fits(&self.d_c2_kv_fp32, M * C2 * 4)
            && fits(&self.d_c2_score_fp32, M * C2 * 4)
            && fits(&self.d_comp_latent, M * C2 * 2)
            && fits(&self.step_io.d_positions, M * 4)
            && fits(&self.step_io.d_token_to_seq, M * 4)
            && fits(&self.step_io.d_query_start_loc, 2 * 4)
            && fits(&self.step_io.d_state_slots, 4)
            && self.dummy_state_slot > 0
            && self.c2_partial_states.len() == 3
            && self.layers.iter().all(|l| {
                let slot = [2, 8, 14].iter().position(|&id| id == l.global_id);
                let Some(c) = &l.compressor else {
                    return slot.is_none();
                };
                let weight = |name: &str, p, shape: &[i64]| {
                    let key = format!("layers.{}.attn.compressor.{name}.weight", l.global_id);
                    self.row_weight(&key, p, FP16, shape)
                };
                let shape = &[C2 as i64, H as i64];
                l.ratio == 2
                    && weight("wkv", c.wkv_weight, shape)
                    && c.wgate_weight.is_some_and(|p| weight("wgate", p, shape))
                    && weight("norm", c.norm_weight, &[C2 as i64])
                    && c.c2_state_slot == slot
                    && slot
                        .and_then(|i| self.c2_partial_states.get(i))
                        .is_some_and(|buf| {
                            fits(buf, (self.dummy_state_slot as usize + 1) * 2 * C2 * 4)
                        })
            })
    }

    // `ready` is the existing bound MLA group check (local NVLink TP4,
    // stage split, unpacked views, all 20 layers, session compute stream).
    pub(in crate::deepseek_v41) fn preflight_prefill_rows(
        &self,
        sess: &Session,
        ready: bool,
        all: impl FnMut(bool) -> bool,
    ) -> Result<RowPlan> {
        let local = self.local_row_probe(sess, ready);
        if cfg!(feature = "gate-row-prefill")
            && self.pp_stage == 0
            && local.as_ref().is_ok_and(|plan| !plan.gate)
        {
            tracing::warn!(rank = self.rank, ready, "M256 gate admission veto");
        }
        let mut references = Vec::new();
        let plan = RowPlan::agree(local, all, |split, layer| {
            self.probe_gate(sess, split, layer, &mut references)
                .with_context(|| {
                    format!("gate probe rank={} layer={layer} plan={split:?}", self.rank)
                })
        })?;
        if self.rank == 0 {
            tracing::info!(
                stage = self.pp_stage,
                gate_rows = plan.gate,
                gate_split = ?plan.gate_split,
                c2_rows = plan.c2,
                "TP4 M1024 prefill preflight"
            );
        }
        Ok(plan)
    }

    fn local_row_probe(&self, sess: &Session, ready: bool) -> Result<RowPlan> {
        if !ready
            || self.pp_stage != 0
            || self.hidden_size != H as i32
            || self.step_io.max_step_tokens < M
            || !fits(&self.d_block_in, M * H * 2)
            || !fits(&self.d_router_logits, LOGIT_BYTES)
            // Full PP compute streams; FP LL needs room for 80 CTAs at 4/SM.
            || device_query(sess.device_id())?.sm_count < 20
        {
            return Ok(RowPlan::default());
        }
        let mut plan = RowPlan {
            gate: cfg!(feature = "gate-row-prefill")
                && self.layers.len() == PP0_LAYERS
                && self.gate_storage(),
            c2: cfg!(feature = "c2-row-prefill") && self.c2_storage(),
            gate_split: None,
        };
        if !plan.gate && !plan.c2 {
            return Ok(plan);
        }
        // Nonzero, signed, row-varying, finite half words. All ranks see
        // identical input; each compares its own original contiguous quarter.
        let stream = sess.compute_stream();
        let mut state = 0x7214_0961u32;
        let input: Vec<u16> = (0..M * H)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                0x3800 | ((state >> 16) as u16 & 0x83ff)
            })
            .collect();
        self.d_block_in.copy_from_host_slice(&input, stream)?;
        mem::stream_sync(stream)?;
        for l in &self.layers {
            if plan.c2
                && let Some(c) = &l.compressor
                && !self.check_c2(sess, Job::C2(c))?
            {
                tracing::warn!(
                    rank = self.rank,
                    layer = l.global_id,
                    "M256 C2 numerical veto"
                );
                plan.c2 = false;
            }
        }
        Ok(plan)
    }

    fn probe_gate(
        &self,
        sess: &Session,
        split: Option<Fp16SplitK>,
        layer: usize,
        references: &mut Vec<Sample>,
    ) -> Result<bool> {
        let moe = &self.layers.get(layer).context("missing PP0 layer")?.moe;
        if layer == 0
            && let Some(split) = split
        {
            let tile = Tile::owned(DevicePtr::from_buf(&self.d_block_in), self.rank);
            let desc = fp32_projection(
                tile.input,
                moe.gate_weight,
                (&self.d_router_logits).into(),
                tile.rows,
                E as i32,
                H as i32,
            );
            if !ops_linear::supports_gemm_fp16_fixed(sess, &desc, split, sess.compute_stream())? {
                tracing::warn!(rank = self.rank, ?split, "M256 gate fixed plan unavailable");
                return Ok(false);
            }
        }
        // Cache only the original M1024 quarter, never another candidate.
        // Every plan walks layers in order. A veto may leave a short prefix.
        if layer == references.len() {
            references.push(self.trial(sess, Job::Gate(moe, None), true)?);
        }
        let reference = references.get(layer).context("missing gate reference")?;
        let job = Job::Gate(moe, split);
        let candidate = self.trial(sess, job, false)?;
        let repeat = self.trial(sess, job, false)?;
        if let Some(reason) = reference.gate_veto(&candidate, &repeat) {
            tracing::warn!(rank = self.rank, layer, ?split, %reason, "M256 gate numerical veto");
            return Ok(false);
        }
        Ok(true)
    }

    fn check_c2(&self, sess: &Session, job: Job<'_>) -> Result<bool> {
        let reference = self.trial(sess, job, true)?;
        let candidate = self.trial(sess, job, false)?;
        let repeat = self.trial(sess, job, false)?;
        Ok(candidate == repeat && reference.accepts(&candidate))
    }

    fn trial(&self, sess: &Session, job: Job<'_>, full: bool) -> Result<Sample> {
        let stream = sess.compute_stream();
        let pair = self.row_transfers(job);
        let input = DevicePtr::from_buf(&self.d_block_in);
        let (tile, dst, offset) = if full {
            (
                Tile {
                    input,
                    rows: M as i32,
                },
                pair.full,
                self.rank,
            )
        } else {
            (Tile::owned(input, self.rank), pair.local, 0)
        };
        // Poison every output on each pass, including the private sends.
        let bytes = tile.rows as usize * (pair.count / ROWS) * 4;
        for out in dst {
            mem::memset_async(out, 0xff, bytes, stream)?;
        }
        if matches!(job, Job::Gate(..)) {
            mem::memset_async((&self.d_router_logits).into(), 0xff, LOGIT_BYTES, stream)?;
        }
        self.project_rows(sess, job, tile, dst, stream, true)?;
        // Each read synchronizes the compute stream, including on repeats.
        let read = |src: DevicePtr, count| {
            mem::read_device_vec::<u32>(src.elem_add::<u32>(offset * count), count, stream)
        };
        Ok(Sample {
            logits: if matches!(job, Job::Gate(..)) {
                read((&self.d_router_logits).into(), ROWS * E)?
            } else {
                Vec::new()
            },
            first: read(dst[0].as_const(), pair.count)?,
            second: read(dst[1].as_const(), pair.count)?,
        })
    }
}

// Compare repeats as raw words (including signed zero), not with a tolerance.
#[derive(PartialEq, Eq)]
struct Sample {
    logits: Vec<u32>,
    first: Vec<u32>,
    second: Vec<u32>,
}

fn close(reference: u32, candidate: u32, weight: bool) -> bool {
    let (a, b) = (f32::from_bits(reference), f32::from_bits(candidate));
    let (atol, rtol) = if weight { (2e-6, 1e-5) } else { (2e-5, 2e-5) };
    a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * a.abs()
}

fn routes(ids: &[u32], weights: &[u32]) -> bool {
    ids.len() == TOP
        && weights.len() == TOP
        && ids
            .iter()
            .enumerate()
            .all(|(i, id)| *id < E as u32 && !ids[..i].contains(id))
        && weights.iter().all(|&w| f32::from_bits(w) >= 0.0)
        && (weights.iter().copied().map(f32::from_bits).sum::<f32>() - DSV41_ROUTED_SCALING_FACTOR)
            .abs()
            <= 2e-6
}

impl Sample {
    fn gate_veto(&self, candidate: &Self, repeat: &Self) -> Option<String> {
        // Both reruns must match in every word, including IDs and weights.
        // Consequently the reference checks below apply to both passes.
        if candidate != repeat {
            return Some("poisoned repeats differ".into());
        }
        if let Some((i, (a, b))) = self
            .logits
            .iter()
            .zip(&candidate.logits)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            return Some(format!(
                "logit row={} expert={} ref={a:08x} got={b:08x}",
                i / E,
                i % E
            ));
        }
        if self.logits.len() != ROWS * E || !self.accepts(candidate) {
            return Some(if self.first != candidate.first {
                "top-k IDs/order differ".into()
            } else {
                "invalid logits, routes or top-k weights".into()
            });
        }
        None
    }

    fn accepts(&self, candidate: &Self) -> bool {
        let dense = |a: &[u32], b: &[u32]| {
            a.len() == b.len()
                && [a, b]
                    .iter()
                    .all(|v| v.iter().any(|&w| f32::from_bits(w) != 0.0))
                && a.iter().zip(b).all(|(&x, &y)| close(x, y, false))
        };
        if self.first.len() != self.second.len() || candidate.first.len() != candidate.second.len()
        {
            return false;
        }
        if self.logits.is_empty() {
            return candidate.logits.is_empty()
                && self.first.len() == ROWS * C2
                && dense(&self.first, &candidate.first)
                && dense(&self.second, &candidate.second);
        }
        // A single changed expert or permutation vetoes *all* gate layers,
        // regardless of how small the corresponding logit difference was.
        self.first.len() == ROWS * TOP
            && self.logits.len() == ROWS * E
            && self.first == candidate.first
            && self.logits == candidate.logits
            && dense(&self.logits, &candidate.logits)
            && self
                .second
                .iter()
                .zip(&candidate.second)
                .all(|(&a, &b)| close(a, b, true))
            && [self, candidate].iter().all(|s| {
                s.first
                    .chunks_exact(TOP)
                    .zip(s.second.chunks_exact(TOP))
                    .all(|(i, w)| routes(i, w))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp32_limits_reject_one_ulp_above_the_bound_and_nonfinite_words() {
        for (weight, limit) in [(false, 2e-5f32), (true, 2e-6f32)] {
            assert!(close(0, limit.to_bits(), weight));
            assert!(close(0, (-limit).to_bits(), weight));
            assert!(!close(0, limit.to_bits() + 1, weight));
            for bad in [u32::MAX, f32::NAN.to_bits(), f32::INFINITY.to_bits()] {
                assert!(!close(bad, bad, weight));
                assert!(!close(0, bad, weight));
                assert!(!close(bad, 0, weight));
            }
        }
        assert!(close(10f32.to_bits(), 10.0002f32.to_bits(), false));
        assert!(!close(10f32.to_bits(), 10.0003f32.to_bits(), false));
    }

    #[test]
    fn gate_needs_every_bit_and_both_poisoned_passes() {
        let make = || Sample {
            logits: vec![1f32.to_bits(); ROWS * E],
            first: [0, 1, 2, 3, 4, 5].repeat(ROWS),
            second: vec![0.25f32.to_bits(); ROWS * TOP],
        };
        let mut reference = make();
        let mut candidate = make();
        let mut repeat = make();
        assert_eq!(reference.gate_veto(&candidate, &repeat), None);
        let last = ROWS * E - 1;
        candidate.logits[last] += 1;
        assert!(close(reference.logits[last], candidate.logits[last], false));
        assert!(reference.gate_veto(&candidate, &candidate).is_some());
        reference.logits[last] = 0;
        candidate.logits[last] = (-0.0f32).to_bits();
        assert!(reference.gate_veto(&candidate, &candidate).is_some());
        repeat.second[0] += 1;
        assert!(make().accepts(&repeat));
        assert!(make().gate_veto(&make(), &repeat).is_some());
        repeat.first.swap(0, 1);
        assert!(make().gate_veto(&repeat, &repeat).is_some());
        repeat.logits[last] = u32::MAX;
        assert!(repeat.gate_veto(&repeat, &repeat).is_some());
    }

    #[test]
    fn equal_scores_do_not_permit_reordering_duplicate_ids_or_bad_normalization() {
        let make = || Sample {
            logits: vec![1f32.to_bits(); ROWS * E],
            first: [0, 1, 2, 3, 4, 5].repeat(ROWS),
            second: vec![0.25f32.to_bits(); ROWS * TOP],
        };
        let a = make();
        let mut b = make();
        assert!(a.accepts(&b));
        b.first.swap(4, 5);
        assert!(!a.accepts(&b));
        b.first[5] = 5;
        assert!(!b.accepts(&b));
        b.first[5] = 384;
        assert!(!b.accepts(&b));
        let mut b = make();
        b.second[0] = 0.250001f32.to_bits();
        assert!(a.accepts(&b) && a != b);
        b.second[0] = 0.250003f32.to_bits();
        assert!(!a.accepts(&b));
        b.second[1] = 0.249997f32.to_bits();
        assert!(a.accepts(&b));
        b.second[0] = 0.25001f32.to_bits();
        b.second[1] = 0.24999f32.to_bits();
        assert!(!a.accepts(&b));
        b.second.pop();
        assert!(!b.accepts(&b));
    }

    #[test]
    fn both_c2_planes_must_be_live_finite_and_complete() {
        let make = || Sample {
            logits: Vec::new(),
            first: vec![1f32.to_bits(); ROWS * C2],
            second: vec![(-1f32).to_bits(); ROWS * C2],
        };
        let a = make();
        let mut b = make();
        assert!(a.accepts(&b));
        b.second[ROWS * C2 - 1] = u32::MAX;
        assert!(!a.accepts(&b));
        let mut b = make();
        b.first[0] = 1.001f32.to_bits();
        assert!(!a.accepts(&b));
        b.first.fill(0);
        assert!(!b.accepts(&b));
    }
}

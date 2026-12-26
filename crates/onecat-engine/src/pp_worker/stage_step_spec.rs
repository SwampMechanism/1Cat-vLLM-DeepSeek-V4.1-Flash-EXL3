// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Final-Stage Sparse Top-K Sampling, Penalties & Speculative Rejection.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec::{self as ops_spec, OnecatSpecRejectionTopkDesc, OnecatTpMergeSampleDesc};
use onecat_ops::{
    Comm, DeviceMutPtr, Event, OnecatSampleDesc, OnecatStream, Session, stream_sync,
    stream_wait_event,
};

use crate::request::TokenLogprobInfo;

use super::stage_sparse_state::{
    B_ACNT, B_MINP, B_TEMP, B_TOPK, B_TOPP, SPARSE_K, StageSparseState, build_step_csr, d2h, h2d,
    with_sparse_state,
};
pub(super) use super::stage_sparse_state::{
    record_output_tokens_tls, record_prompt_tokens_tls, reset_sparse_slots_tls,
};
use super::stage_step_pack::{
    build_standard_logprobs, build_verify_accepted_logprobs, clamp_masked_verify_counts,
    expand_row_temperatures, pack_pp_bias_csr, pack_pp_bitmask_batch,
};
use super::stage_worker::{PinnedI32Buf, StageSamplerBufs};
use super::wire::{PpStepWire, PpWireFrame, pad_slice};

pub(super) fn can_stage_sample(frame: &PpWireFrame, pinned_len: usize) -> bool {
    let step = &frame.step;
    // b1_trial also checks the sampling policy, masks, bias, penalties and logprobs.
    cfg!(all(
        feature = "pp-fast-sample",
        not(feature = "pp-proposal-shadow")
    )) && frame.b1_trial()
        && step.penalty_csr.is_none()
        && step.seeds.len() == 1
        && step.top_ps.len() == 1
        && step.min_ps.len() == 1
        && matches!(step.input.max_q_len, 5 | 6)
        && step.input.token_ids.len() == step.input.max_q_len as usize
        && pinned_len > step.input.token_ids.len()
}

pub(super) fn stage_sample(
    sess: &Session,
    world_size: usize,
    step: &PpStepWire,
    stream: OnecatStream,
) -> Result<()> {
    with_sparse_state(|guard| {
        let k = step.input.token_ids.len();
        let st = StageSparseState::ensure(guard, sess, world_size, 1, k, 0, 0, 0, 0)?;
        h2d(st.d_draft_tokens, &step.input.token_ids, stream)?;
        // Use frame-owned singletons, not temporary padded vectors. The
        // worker retains the frame through the readback fence.
        h2d(st.d_seq[B_TEMP], &step.temperatures, stream)?;
        h2d(st.d_seeds, &step.seeds, stream)?;
        h2d(st.d_seq[B_TOPP], &step.top_ps, stream)?;
        h2d(st.d_seq[B_TOPK], &step.top_ks, stream)?;
        h2d(st.d_seq[B_MINP], &step.min_ps, stream)
    })
}

pub(super) struct StagedSample<'a> {
    pub(super) gate: &'a super::step_gate::StepGate,
    pub(super) ctx_count: usize,
    pub(super) pinned: &'a mut PinnedI32Buf,
    pub(super) verify_done: &'a Event,
    pub(super) ready: &'a Event,
}

impl StagedSample<'_> {
    fn readback(
        self,
        st: &StageSparseState,
        sess: &Session,
        runner: &DeepseekV41Rank,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        // B1: one count followed by all K token positions. Commit uses only the
        // staged context rows, not the rejection outputs or the host decision.
        let (counts, tokens) = self.pinned.as_mut_slice()[..=self.ctx_count].split_at_mut(1);
        self.verify_done.record(stream)?;
        runner.dspark_launch_sampled_ctx(sess, self.ctx_count, stream, || self.gate.wait())?;
        let copy = sess.copy_stream();
        stream_wait_event(copy, self.verify_done)?;
        let transfer = (|| -> Result<()> {
            d2h(counts, st.d_seq[B_ACNT], copy)?;
            d2h(tokens, st.d_acc_tokens, copy)?;
            self.ready.record(copy)?;
            self.ready.sync()?;
            Ok(())
        })();
        if let Err(error) = transfer {
            // Even if the second copy or the event failed, retire the first DMA
            // before releasing the pinned slice and the TLS device storage.
            let _ = stream_sync(copy);
            return Err(error);
        }
        Ok((counts.to_vec(), tokens.to_vec()))
    }
}

pub(super) type VerifySampleOut = (Vec<i32>, Vec<i32>, Vec<Option<TokenLogprobInfo>>);

#[allow(clippy::too_many_arguments)]
pub(super) fn run_verify6_sparse_rejection(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &DeepseekV41Rank,
    step: &PpStepWire,
    verify_k: usize,
    vocab_size: i32,
    stream: onecat_ops::OnecatStream,
    proposal: Option<&onecat_ops::DeviceBuffer>,
    logit_row_offset: usize,
    staged: Option<StagedSample<'_>>,
    #[cfg(feature = "pp-proposal-shadow")] proposals: &mut super::proposal_shadow::Shadow,
) -> Result<VerifySampleOut> {
    let b = step.input.num_seqs as usize;
    let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
    let sharded = runner.lm_head_is_sharded();
    let record_history = step.penalty_csr.is_none() && step.has_penalties();
    let want_lp = step.requests_logprobs();
    let max_top_lp = step.max_top_logprobs();
    let total_verify = b * vk;
    let temps = staged
        .is_none()
        .then(|| pad_slice(&step.temperatures, b, 0.0));
    let bias_csr = pack_pp_bias_csr(&step.logit_bias, b);
    let packed_masks = pack_pp_bitmask_batch(&step.token_mask_bitmasks, b, vk, vocab_size as usize);
    with_sparse_state(|guard| {
        let csr = build_step_csr(guard, step, b);
        let st = if staged.is_some() {
            // No intervening sampler runs on this rank thread. Slot resets only
            // touch history; never replace the pool containing the staged inputs.
            guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("missing staged sampler"))?
        } else {
            let st = StageSparseState::ensure(
                guard,
                sess,
                world_size,
                b,
                total_verify,
                csr.ids.len(),
                bias_csr.ids.len(),
                packed_masks.num_masked_rows,
                packed_masks.bitmask_words,
            )?;
            h2d(
                st.d_draft_tokens,
                &step.input.token_ids[..total_verify],
                stream,
            )?;
            st
        };
        let mut logits = runner.logits_ptr();
        if logit_row_offset != 0 {
            anyhow::ensure!(
                cfg!(feature = "pp-c4-target")
                    && b == 1
                    && vk == logit_row_offset
                    && matches!(vk, 5 | 6)
                    && sharded
                    && world_size == 4
                    && vocab_size == 129_280
                    && !logits.is_null(),
                "invalid paired logits extent"
            );
            logits =
                logits.wrapping_byte_add(logit_row_offset * (vocab_size as usize / world_size) * 2);
        }
        let gathered = st.run_penalties_and_topk_gather(
            rank,
            world_size,
            tp_comm,
            logits,
            sharded,
            step,
            temps.as_deref(),
            &csr,
            &bias_csr,
            &packed_masks,
            total_verify,
            vk as i32,
            vocab_size,
            true,
            stream,
        )?;
        let tp_size = if sharded { world_size as i32 } else { 1 };
        let emit_lp = rank == 0 && want_lp && total_verify > 0;
        if sharded || rank == 0 {
            if staged.is_none() {
                st.upload_filter_params(step, b, stream)?;
            }
            let desc = OnecatSpecRejectionTopkDesc {
                gathered_packed: gathered,
                draft_tokens: st.d_draft_tokens as *const i32,
                temperatures: st.d_seq[B_TEMP] as *const f32,
                top_ps: st.d_seq[B_TOPP] as *const f32,
                top_ks: st.d_seq[B_TOPK] as *const i32,
                min_ps: st.d_seq[B_MINP] as *const f32,
                out_accepted_counts: st.d_seq[B_ACNT] as *mut i32,
                out_accepted_tokens: st.d_acc_tokens as *mut i32,
                out_accepted_logprobs: if emit_lp {
                    st.d_out_logprobs as *mut f32
                } else {
                    ptr::null_mut()
                },
                seeds: st.d_seeds.cast(),
                step_offset: step.step_offset,
                tp_size,
                num_seqs: b as i32,
                verify_k: vk as i32,
                k: SPARSE_K as i32,
                draft_row_stride: vk as i32,
                draft_col_offset: 1,
                ..OnecatSpecRejectionTopkDesc::default()
            };
            if let Some(q) = proposal {
                #[cfg(feature = "pp-wide-q")]
                ops_spec::spec_rejection_sample_sparse_wide(&desc, q, stream)?;
                #[cfg(not(feature = "pp-wide-q"))]
                ops_spec::spec_rejection_sample_sparse(&desc, q, stream)?;
            } else {
                ops_spec::spec_rejection_sample_topk(&desc, stream)?;
            }
        }
        if !sharded && world_size > 1 {
            let c = tp_comm.ok_or_else(|| {
                anyhow::anyhow!("TP > 1 requires Comm for verify6 rejection broadcast")
            })?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_raw(st.d_seq[B_ACNT]),
                b * 4,
                0,
                stream,
            )?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_raw(st.d_acc_tokens),
                total_verify * 4,
                0,
                stream,
            )?;
        }
        let mut lp_vals = if emit_lp {
            vec![0.0f32; total_verify]
        } else {
            Vec::new()
        };
        let mut top_vals = if emit_lp && max_top_lp > 0 {
            vec![0.0f32; total_verify * max_top_lp]
        } else {
            Vec::new()
        };
        let mut top_ids = if emit_lp && max_top_lp > 0 {
            vec![-1i32; total_verify * max_top_lp]
        } else {
            Vec::new()
        };
        if emit_lp && max_top_lp > 0 {
            let row_temps =
                expand_row_temperatures(temps.as_deref().unwrap_or(&step.temperatures), vk);
            h2d(st.d_spec_row_temps, &row_temps, stream)?;
            let row_seeds: Vec<_> = step
                .seeds
                .iter()
                .flat_map(|&seed| std::iter::repeat_n(seed, vk))
                .collect();
            h2d(st.d_seeds, &row_seeds, stream)?;
            ops_spec::tp_merge_topk_and_sample(
                &OnecatTpMergeSampleDesc {
                    gathered_packed: gathered,
                    temperatures: st.d_spec_row_temps as *const f32,
                    out_token_ids: st.d_spec_scratch_tokens as *mut i32,
                    out_top_logprob_vals: st.d_out_top_lp_vals as *mut f32,
                    out_top_logprob_ids: st.d_out_top_lp_ids as *mut i32,
                    seeds: st.d_seeds.cast(),
                    step_offset: step.step_offset,
                    tp_size,
                    num_rows: total_verify as i32,
                    k: SPARSE_K as i32,
                    top_logprobs_n: max_top_lp as i32,
                    ..OnecatTpMergeSampleDesc::default()
                },
                stream,
            )?;
            d2h(&mut top_vals, st.d_out_top_lp_vals as *const c_void, stream)?;
            d2h(&mut top_ids, st.d_out_top_lp_ids as *const c_void, stream)?;
        }
        #[cfg(feature = "pp-proposal-shadow")]
        let observed = rank == 0
            && sharded
            && world_size == 4
            && b == 1
            && proposals.enqueue(runner, vk, gathered, stream)?;
        let (mut counts, tokens) = if let Some(staged) = staged {
            let result = staged.readback(st, sess, runner, stream)?;
            if rank == 0 {
                use std::sync::atomic::{AtomicU8, Ordering};
                static SEEN: AtomicU8 = AtomicU8::new(0);
                let sparse = proposal.is_some();
                let bit = 1 << (2 * (vk - 5) + usize::from(sparse));
                if SEEN.load(Ordering::Relaxed) & bit == 0
                    && SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0
                {
                    tracing::info!(vk, sparse, "PP staged sampled readback completed");
                }
            }
            result
        } else {
            let mut counts = vec![0i32; b];
            let mut tokens = vec![0i32; total_verify];
            d2h(&mut counts, st.d_seq[B_ACNT], stream)?;
            d2h(&mut tokens, st.d_acc_tokens, stream)?;
            if emit_lp {
                d2h(&mut lp_vals, st.d_out_logprobs as *const c_void, stream)?;
            }
            stream_sync(stream)?;
            (counts, tokens)
        };
        anyhow::ensure!(
            proposal.is_none() || (counts.len() == 1 && (1..=vk as i32).contains(&counts[0])),
            "invalid sparse q result"
        );
        #[cfg(feature = "pp-proposal-shadow")]
        if observed {
            proposals.after_sync(step, vocab_size);
        }
        if packed_masks.num_masked_rows > 0 {
            clamp_masked_verify_counts(step, &mut counts);
        }
        if record_history {
            st.hist
                .record_verify_accepts(&step.input.state_slots, &counts, &tokens, vk);
        }
        let logprobs = if emit_lp {
            build_verify_accepted_logprobs(
                step, b, vk, &counts, &lp_vals, &top_vals, &top_ids, max_top_lp,
            )
        } else {
            Vec::new()
        };
        Ok((counts, tokens, logprobs))
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_standard_sample(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut DeepseekV41Rank,
    sb: &StageSamplerBufs,
    step: &PpStepWire,
    vocab_size: i32,
    need_all_ranks: bool,
    stream: onecat_ops::OnecatStream,
) -> Result<Vec<Option<TokenLogprobInfo>>> {
    let b = step.input.num_seqs as usize;
    let b_i32 = step.input.num_seqs;
    let sharded = runner.lm_head_is_sharded();

    let want_lp = step.requests_logprobs();
    let max_top_lp = step.max_top_logprobs();
    let use_sparse = step.sparse_batch();
    let temps = pad_slice(&step.temperatures, b, 0.0);

    let bias_csr = pack_pp_bias_csr(&step.logit_bias, b);
    let packed_masks = pack_pp_bitmask_batch(&step.token_mask_bitmasks, b, 1, vocab_size as usize);
    with_sparse_state(|guard| -> Result<Vec<Option<TokenLogprobInfo>>> {
        let csr = build_step_csr(guard, step, b);
        let st = StageSparseState::ensure(
            guard,
            sess,
            world_size,
            b,
            b,
            csr.ids.len(),
            bias_csr.ids.len(),
            packed_masks.num_masked_rows,
            packed_masks.bitmask_words,
        )?;
        let gathered = st.run_penalties_and_topk_gather(
            rank,
            world_size,
            tp_comm,
            runner.logits_ptr(),
            sharded,
            step,
            Some(&temps),
            &csr,
            &bias_csr,
            &packed_masks,
            b,
            1,
            vocab_size,
            use_sparse,
            stream,
        )?;
        let full_logits = if use_sparse {
            ptr::null()
        } else {
            runner.gather_full_logits(tp_comm, b_i32, stream)?
        };
        let emit_lp = rank == 0 && want_lp && b > 0;
        if rank == 0 || (need_all_ranks && sharded && use_sparse) {
            st.upload_filter_params(step, b, stream)?;
            if use_sparse {
                ops_spec::tp_merge_topk_and_sample(
                    &OnecatTpMergeSampleDesc {
                        gathered_packed: gathered,
                        temperatures: st.d_seq[B_TEMP] as *const f32,
                        top_ps: st.d_seq[B_TOPP] as *const f32,
                        top_ks: st.d_seq[B_TOPK] as *const i32,
                        min_ps: st.d_seq[B_MINP] as *const f32,
                        out_token_ids: sb.d_out_tokens.as_mut_ptr() as *mut i32,
                        out_token_logprobs: if emit_lp {
                            st.d_out_logprobs as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_vals as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_ids as *mut i32
                        } else {
                            ptr::null_mut()
                        },
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        tp_size: if sharded { world_size as i32 } else { 1 },
                        num_rows: b_i32,
                        k: SPARSE_K as i32,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..OnecatTpMergeSampleDesc::default()
                    },
                    stream,
                )?;
            } else {
                h2d(st.d_seq[B_TEMP], &temps, stream)?;
                ops_spec::sample_tokens(
                    &OnecatSampleDesc {
                        logits: full_logits,
                        temperatures: st.d_seq[B_TEMP] as *const f32,
                        top_ps: st.d_seq[B_TOPP] as *const f32,
                        top_ks: st.d_seq[B_TOPK] as *const i32,
                        min_ps: st.d_seq[B_MINP] as *const f32,
                        out_token_ids: sb.d_out_tokens.as_mut_ptr() as *mut i32,
                        out_token_logprobs: if emit_lp {
                            st.d_out_logprobs as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_vals: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_vals as *mut f32
                        } else {
                            ptr::null_mut()
                        },
                        out_top_logprob_ids: if emit_lp && max_top_lp > 0 {
                            st.d_out_top_lp_ids as *mut i32
                        } else {
                            ptr::null_mut()
                        },
                        seeds: st.d_seeds.cast(),
                        step_offset: step.step_offset,
                        batch_size: b_i32,
                        vocab_size,
                        top_logprobs_n: if emit_lp { max_top_lp as i32 } else { 0 },
                        ..Default::default()
                    },
                    stream,
                )?;
            }
        }
        if need_all_ranks && (!use_sparse || !sharded) && world_size > 1 {
            let c = tp_comm.ok_or_else(|| {
                anyhow::anyhow!("TP > 1 requires Comm for sparse sample broadcast")
            })?;
            ops_comm::broadcast(
                c,
                DeviceMutPtr::from_buf(&sb.d_out_tokens),
                b * 4,
                0,
                stream,
            )?;
        }
        if emit_lp {
            let mut lp_vals = vec![0.0f32; b];
            d2h(&mut lp_vals, st.d_out_logprobs as *const c_void, stream)?;
            let mut top_vals = vec![0.0f32; b * max_top_lp];
            let mut top_ids = vec![-1i32; b * max_top_lp];
            if max_top_lp > 0 {
                d2h(&mut top_vals, st.d_out_top_lp_vals as *const c_void, stream)?;
                d2h(&mut top_ids, st.d_out_top_lp_ids as *const c_void, stream)?;
            }
            stream_sync(stream)?;
            return Ok(build_standard_logprobs(
                step, b, &lp_vals, &top_vals, &top_ids, max_top_lp,
            ));
        }
        Ok(Vec::new())
    })
}

#[cfg(all(test, feature = "pp-sparse-q"))]
#[test]
fn staged_sample_requires_plain_trial_and_space_for_count() {
    use crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame;

    let enabled = cfg!(feature = "pp-fast-sample") && !cfg!(feature = "pp-proposal-shadow");
    for k in [5, 6] {
        let mut f = sparse_frame(k, 512);
        let capacity = k as usize + 1;
        assert_eq!(can_stage_sample(&f, capacity), enabled);
        assert!(!can_stage_sample(&f, capacity - 1));
        f.proposal_q.clear();
        assert_eq!(can_stage_sample(&f, capacity), enabled);
        f.step.min_ps.clear();
        assert!(!can_stage_sample(&f, capacity));
        f.step.min_ps.push(0.0);
        f.step.penalty_csr = Some(Default::default());
        assert!(!can_stage_sample(&f, capacity));
        f.step.penalty_csr = None;
        f.step.want_logprobs = vec![true];
        assert!(!can_stage_sample(&f, capacity));
        f.step.want_logprobs.clear();
        f.micro_batch_id = super::paired_rows::PAIR_ID;
        assert!(!can_stage_sample(&f, capacity));
    }
    assert!(!can_stage_sample(&sparse_frame(4, 512), 7));
}

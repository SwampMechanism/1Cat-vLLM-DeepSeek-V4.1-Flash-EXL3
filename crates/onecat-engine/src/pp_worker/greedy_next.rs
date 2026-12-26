// SPDX-License-Identifier: Apache-2.0
//! Final-stage B1 K6 only. The GPU derives an anchor for the next proposal,
//! not a commit or a prelaunch. The coordinator still owns the verified row.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, ensure};
use onecat_models::DeepseekV41Rank;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE as D, DSPARK_VERIFY_K as K};
use onecat_ops::{OnecatStream, stream_sync};

use super::adaptive_verify::verify_graph_key;
use super::stage_worker::timing::Mark;
use super::stage_worker::{StageAsyncState, StageSamplerBufs};
use super::step_gate::StepGate;
use super::wire::{B1_TRIAL_ID, PpWireFrame, STEP_MODE_VERIFY6_DSPARK, StageStepReply};

impl PpWireFrame {
    /// Only the exact base graph is known to produce all six TP top1x IDs.
    /// A logits-only horizon (even a full-length one) can leave old IDs here.
    /// validate_frame / prepare_verify_replay already checked slots and pages.
    pub(super) fn greedy_next(
        &self,
        limit: Option<i32>,
        graph: Option<(u64, usize)>,
        horizon: Option<i32>,
        staged: usize,
    ) -> bool {
        let s = &self.step;
        let x = &s.input;
        limit.is_some_and(|end| (K as i32..=end).contains(&x.max_kv_len))
            && self.mode == STEP_MODE_VERIFY6_DSPARK
            && self.micro_batch_id < B1_TRIAL_ID
            && self.proposal_q.is_empty()
            && s.is_pure_greedy()
            && s.penalty_csr.is_none()
            // The PP wire omits the sampling arrays for pure greedy frames.
            && s.temperatures.is_empty()
            && s.top_ks.is_empty()
            && s.top_ps.is_empty()
            && s.min_ps.is_empty()
            && s.graph_bucket == Some(1)
            && graph == Some((verify_graph_key(1, K), 1))
            && horizon.is_none()
            && staged == K
            && !x.is_pure_decode
            && (x.num_seqs, x.max_q_len, x.num_tokens) == (1, K as i32, K as i32)
            && x.query_start_loc == [0, K as i32]
            && x.seq_lens == [x.max_kv_len]
            && matches!(x.state_slots.as_slice(), [slot] if *slot >= 0)
            && x.token_ids.len() == K
            && x.positions.len() == K
            && x.positions.iter().copied().eq(x.max_kv_len - K as i32..x.max_kv_len)
            && x.reset_state_slots.is_empty()
            && x.logit_token_indices.is_empty()
            && x.engram_prefix_seeds.is_empty()
            && x.rope_pos_deltas.is_empty()
            && x.lora_adapter_ids.is_empty()
            && x.vision_inputs.is_empty()
            && x.mrope_positions.is_none()
    }
}

/// The first mismatch is the correction. With no mismatch the last target
/// is a bonus. Never trim EOS here or publish an unused target suffix.
fn reply(input: &[i32], read: &[i32]) -> Result<StageStepReply> {
    ensure!(
        input.len() == K && read.len() == K + D,
        "bad greedy-next extent"
    );
    let (target, draft) = read.split_at(K);
    let accepted = 1 + target
        .iter()
        .zip(&input[1..])
        .take_while(|(a, b)| a == b)
        .count();
    Ok(StageStepReply::Verify6Dspark {
        paired_horizon: false,
        groups: Vec::new(),
        accepted_counts: vec![accepted as i32],
        accepted_tokens: target[..accepted].to_vec(),
        new_drafts: draft.to_vec(),
        logprobs: Vec::new(),
    })
}

pub(super) fn run(
    rank: usize,
    runner: &mut DeepseekV41Rank,
    frame: &PpWireFrame,
    gate: &StepGate,
    sb: &mut StageSamplerBufs,
    state: &mut StageAsyncState,
    stream: OnecatStream,
) -> Result<StageStepReply> {
    ensure!(sb.h_out_tokens.len >= K + D, "short greedy-next readback");
    state.timings.draft(runner, 1, stream);
    runner.dspark_launch_greedy_next(&frame.step.input, stream, || gate.wait())?;
    state.timings.mark(Mark::DraftDone, stream);
    // Do not wait on a graph polling its peers until everyone submitted.
    // StepGate aborts on any worker error; never retry a partial submission.
    gate.wait()?;
    let result = if rank == 0 {
        let read = &mut sb.h_out_tokens.as_mut_slice()[..K + D];
        runner.dspark_read_greedy_next(read, stream)?;
        reply(&frame.step.input.token_ids, read)?
    } else {
        stream_sync(stream)?;
        StageStepReply::Empty
    };
    // No copy-stream DMA or detached ticket outlives this frame, including
    // h_branch and staged context H2D on non-root ranks.
    gate.wait()?;
    state.prep_pending = false;
    if rank == 0 {
        static REPLAYS: AtomicU64 = AtomicU64::new(0);
        let count = REPLAYS.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if count == 1 || count.is_multiple_of(1024) {
            tracing::info!(count, "PP greedy-next B1 K6 replay completed");
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pp_worker::adaptive_verify::{
        resolve_step_graph_and_xfer, sampled_verify_graph_key,
    };
    use crate::pp_worker::dspark_launch::tests::greedy_frame;
    use crate::pp_worker::verify_contract::validate_reply;
    use crate::pp_worker::wire::{STEP_MODE_STANDARD, pack_verify_accepts};

    #[test]
    fn greedy_next_requires_voted_exact_base_and_six_staged_rows() {
        let f = greedy_frame(K);
        let end = f.step.input.max_kv_len;
        let (base, transfer, _) = resolve_step_graph_and_xfer(&f, |_| false, |_, _| true);
        assert_eq!(transfer, 6);
        assert!(f.greedy_next(Some(end), base, None, K));
        assert!(!f.greedy_next(Some(end - 1), base, None, K));
        assert!(!f.greedy_next(None, base, None, K));
        assert!(!f.greedy_next(Some(end), base, Some(262_144), K));
        for staged in [0, 5, 7, 12] {
            assert!(!f.greedy_next(Some(end), base, None, staged));
        }
        for wrong in [
            None,
            Some((verify_graph_key(1, 5), 1)),
            Some((verify_graph_key(2, K), 2)),
            Some((sampled_verify_graph_key(262_144, K), 1)),
        ] {
            assert!(!f.greedy_next(Some(end), wrong, None, K));
        }
        let five = greedy_frame(5);
        assert!(!five.greedy_next(Some(end), Some((verify_graph_key(1, 5), 1)), None, 5));
        assert!(!five.greedy_next(Some(end), base, None, K));
    }

    #[test]
    fn greedy_next_excludes_rejection_groups_extensions_and_stale_rows() {
        let f = greedy_frame(K);
        let admit =
            |f: &PpWireFrame| f.greedy_next(Some(1024), Some((verify_graph_key(1, K), 1)), None, K);
        assert!(admit(&f));
        let reject = |edit: fn(&mut PpWireFrame)| {
            let mut bad = f.clone();
            edit(&mut bad);
            assert!(!admit(&bad));
        };
        reject(|f| f.step.all_greedy = false);
        reject(|f| f.step.temperatures = vec![1.0]);
        reject(|f| f.step.top_ks = vec![64]);
        reject(|f| f.step.top_ps = vec![0.9]);
        reject(|f| f.step.min_ps = vec![0.1]);
        reject(|f| f.proposal_q = vec![1]);
        reject(|f| f.micro_batch_id = B1_TRIAL_ID);
        reject(|f| f.micro_batch_id = crate::pp_worker::paired_rows::PAIR_ID);
        reject(|f| f.mode = STEP_MODE_STANDARD);
        reject(|f| f.step.graph_bucket = Some(2));
        reject(|f| f.step.penalty_csr = Some(Default::default()));
        reject(|f| f.step.repetition_penalties = vec![1.2]);
        reject(|f| f.step.logit_bias = vec![vec![(1, -1.0)]]);
        reject(|f| f.step.token_mask_bitmasks = vec![Some(vec![1])]);
        reject(|f| f.step.want_logprobs = vec![true]);
        reject(|f| f.step.top_logprobs = vec![1]);
        reject(|f| f.step.input.num_seqs = 2);
        reject(|f| f.step.input.is_pure_decode = true);
        reject(|f| f.step.input.positions[3] += 1);
        reject(|f| f.step.input.state_slots = vec![-1]);
        reject(|f| f.step.input.reset_state_slots = vec![0]);
        reject(|f| f.step.input.logit_token_indices = vec![3]);
        reject(|f| f.step.input.engram_prefix_seeds = vec![[1, 2, 3]]);
        #[cfg(feature = "pp-sparse-q")]
        for k in [5, 6] {
            let mut sampled =
                crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame(k, 512);
            assert!(!admit(&sampled));
            sampled.proposal_q.clear();
            sampled.micro_batch_id = 0;
            assert!(!admit(&sampled));
        }
    }

    #[test]
    fn greedy_next_all_match_patterns_preserve_correction_bonus_and_reply() {
        let f = greedy_frame(K);
        let x = &f.step.input;
        let input = &x.token_ids;
        for bits in 0usize..1 << D {
            let mut read = [128805; K + D]; // EOS is a token here, not a commit decision.
            for j in 0..D {
                if bits & (1 << j) != 0 {
                    read[j] = input[j + 1];
                }
            }
            read[K..].copy_from_slice(&[51, 52, 53, 54, 55]);
            let n = bits.trailing_ones() as usize + 1;
            let (counts, tokens, anchor, pos, slots, _, _) =
                pack_verify_accepts(&f.step, &[n as i32], &read[..K], 1, K);
            assert_eq!(anchor, [read[n - 1]]);
            assert_eq!(pos, [x.positions[0] + n as i32]);
            assert_eq!(slots, x.state_slots);
            validate_reply(1, K, &counts, &tokens, &read[K..], 129_280).unwrap();
            let got = reply(input, &read).unwrap().encode_tagged(f.micro_batch_id);
            let want = StageStepReply::Verify6Dspark {
                paired_horizon: false,
                groups: Vec::new(),
                accepted_counts: counts,
                accepted_tokens: tokens,
                new_drafts: read[K..].to_vec(),
                logprobs: Vec::new(),
            };
            assert_eq!(StageStepReply::decode_tagged(&got).unwrap(), (0, want));
        }
        assert!(reply(input, &[7; K + D - 1]).is_err());
        assert!(reply(&input[..K - 1], &[7; K + D]).is_err());
    }
}

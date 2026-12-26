// SPDX-License-Identifier: Apache-2.0
//! The single physical target ends here. Both rejection samplers run before
//! either B1 draft reuses the logits buffer. All ranks follow the same order.
use super::q_layout::{PACKET, WORDS};
use super::stage_step_spec::run_verify6_sparse_rejection;
use super::wire::{PpWireFrame, StageStepReply, pack_verify_accepts};
use super::{paired_rows, stage_worker::StageSamplerBufs, step_gate::StepGate};
use anyhow::{Result, ensure};
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::{Comm, OnecatStream, Session, stream_sync};
use std::sync::atomic::{AtomicU64, Ordering};

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut DeepseekV41Rank,
    frame: &PpWireFrame,
    k: usize,
    vocab_size: i32,
    stream: OnecatStream,
    sb: &mut StageSamplerBufs,
    gate: &StepGate,
) -> Result<StageStepReply> {
    ensure!(
        world_size == 4
            && runner.lm_head_is_sharded()
            && vocab_size == 129_280
            && frame.proposal_q.len() == 2 * WORDS
            && runner.has_dspark(),
        "invalid paired head"
    );
    let rows = [
        paired_rows::project(frame, 0),
        paired_rows::project(frame, 1),
    ];
    let mut counts = Vec::with_capacity(2);
    let mut tokens = Vec::with_capacity(2 * k);
    let mut anchors = Vec::with_capacity(2);
    for (i, step) in rows.iter().enumerate() {
        sb.group_draft
            .q
            .copy_from_host_slice(&frame.proposal_q[i * WORDS..(i + 1) * WORDS], stream)?;
        let (n, t, _) = run_verify6_sparse_rejection(
            rank,
            world_size,
            sess,
            tp_comm,
            runner,
            step,
            k,
            vocab_size,
            stream,
            Some(&sb.group_draft.q),
            i * k,
            None,
            #[cfg(feature = "pp-proposal-shadow")]
            &mut sb.proposals,
        )?;
        let (acc, ids, at, ap, slots, _, _) = pack_verify_accepts(step, &n, &t, 1, k);
        ensure!(
            acc.len() == 1 && (1..=k as i32).contains(&acc[0]) && acc[0] as usize == ids.len(),
            "invalid paired acceptance"
        );
        counts.extend(acc);
        tokens.extend(ids);
        anchors.push((at, ap, slots));
        if i == 0 {
            gate.wait()?;
        }
    }
    let mut drafts = Vec::with_capacity(10);
    let mut groups = Vec::with_capacity(2 * PACKET);
    for (i, (at, ap, slots)) in anchors.iter().enumerate() {
        if i == 1 {
            runner.dspark_advance_verify_pair(k, stream)?;
        }
        let n = runner.dspark_stage_verify_ctx_meta(&rows[i].input, k, stream)?;
        ensure!(n == k, "invalid C4 context rows");
        runner.dspark_launch_staged_ctx_commit(sess, n, stream)?;
        gate.wait()?;
        let tickets = super::sparse_q::branch_tickets(rows[i].seeds[0]);
        let n = runner
            .dspark_enqueue_proposal_5(sess, tp_comm, at, ap, slots, stream, None, tickets)?;
        if rank == 0 {
            ensure!(
                n == 5
                    && runner.dspark_read_groups(sb.group_draft.packet.as_mut_slice(), stream)?,
                "missing C4 group capture"
            );
            let drawn = runner.dspark_finish_draft_5_rank0(n, stream)?;
            let packet = sb.group_draft.packet.as_slice();
            super::sparse_q::check_generation(packet, tickets, at[0], &drawn)?;
            drafts.extend(drawn);
            groups.extend_from_slice(packet);
        } else {
            stream_sync(stream)?;
        }
        gate.wait()?;
    }
    if rank != 0 {
        return Ok(StageStepReply::Empty);
    }
    static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let count = COUNTS[k - 5].fetch_add(1, Ordering::Relaxed) + 1;
    if count == 1 || count.is_multiple_of(32) {
        tracing::info!(k, count, "C4 joint target independent B1 replies");
    }
    Ok(StageStepReply::Verify6Dspark {
        groups,
        paired_horizon: true,
        accepted_counts: counts,
        accepted_tokens: tokens,
        new_drafts: drafts,
        logprobs: vec![],
    })
}

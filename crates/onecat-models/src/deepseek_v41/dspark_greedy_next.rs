// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Wave-10 greedy tail adapted to the PP2 DSpark5 buffers and TP startup vote.
//! No sampler inputs, draft-width trimming, new allocations or capture-time H2D.

use anyhow::{Context, Result, ensure};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session, mem, spec};

use super::DeepseekV41Rank;
use super::dspark_load::capture_bucket;
use super::types::{
    DSPARK_BLOCK_SIZE as D, DSPARK_CTX_GRAPH_KEY_BASE, DSPARK_MAX_DRAFT_BATCH, DSPARK_META_I32_LEN,
    DSPARK_META_OFF_ANCHORS, DSPARK_META_OFF_MARKOV_PREV, DSPARK_META_OFF_POSITIONS,
    DSPARK_META_OFF_SLOTS, DSPARK_META_OFF_TOKENS, DSPARK_NOISE_TOKEN_ID, DSPARK_RING_LEN,
    DSPARK_VERIFY_K as K, DSV41_SLIDING_WINDOW,
};
use crate::StepInput;

// An exact key in draft_runner, NEVER a recorded batch bucket. In particular
// select_bucket(2) must not pad a normal draft into this graph.
const NEXT: usize = 0x100 + K;
const _: () = assert!(K == 6 && D == 5 && DSV41_SLIDING_WINDOW + K as i32 <= DSPARK_RING_LEN);
const _: () = assert!(DSPARK_MAX_DRAFT_BATCH < NEXT && (NEXT as u64) < DSPARK_CTX_GRAPH_KEY_BASE);

fn voted(local: Result<()>, vote: &impl Fn(bool) -> bool) -> Result<()> {
    let all = vote(local.is_ok());
    local?;
    ensure!(all, "peer failed DSpark greedy-next");
    Ok(())
}

impl DeepseekV41Rank {
    fn supports_greedy_next(&self, tp: Option<&Comm>) -> bool {
        let Some(ds) = &self.dspark else { return false };
        let io = &self.step_io;
        (self.pp_size, self.pp_stage, self.tp_size) == (2, 1, 4)
            && self.pp_external_io
            && (self.start_layer, self.end_layer) == (20, 40)
            && self.mla_layout.is_some_and(|layout| !layout.packed)
            && (self.hidden_size, self.head_dim, self.local_q_heads) == (5120, 512, 16)
            && self.vocab_size == 129_280
            && self.max_rope_pos >= self.graph_max_kv_len.max((2 * K + D) as i32)
            && self.graph_max_kv_len >= (K + D) as i32
            && tp.is_some_and(|c| {
                c.has_nvlink_p2p() && c.world_size() == 4 && c.rank() == self.rank as i32
            })
            && self.verify_tokens_buf().is_some_and(|b| b.len() >= K * 4)
            && io.d_token_ids.len() >= K * 4
            && io.d_positions.len() >= K * 4
            && io.d_state_slots.len() >= 4
            && ds.d_draft_meta.len() >= DSPARK_META_I32_LEN * 4
            && ds.d_draft_out.len() >= D * 4
            && ds.ctx_runner.select_bucket(K) == Some(K)
            && ds.draft_runner.select_bucket(1) == Some(1)
            && ds.ctx_runner.has_bucket(K)
            && ds.draft_runner.has_bucket(1)
    }

    /// Called only at boot, after successful base verify capture. Publish the
    /// inclusive maximum verify end, leaving space for ALL five draft rows
    /// even if all proposals match. No per-rank replay-time cache fallback.
    pub fn capture_dspark_greedy_next(
        &mut self,
        sess: &Session,
        tp: Option<&Comm>,
        vote: impl Fn(bool) -> bool,
        stream: OnecatStream,
    ) -> Result<Option<i32>> {
        if !vote(self.supports_greedy_next(tp)) {
            return Ok(None);
        }
        voted(self.stage_markov_tickets(None, Some(1), stream), &vote)?;
        let ds = self.dspark_ref()?;
        let setup = (|| -> Result<()> {
            // Skip every context write; draft reads the allocated dummy ring.
            ds.d_ctx_slots.memset(0xff, stream)?;
            ds.d_ctx_positions.memset(0, stream)?;
            ds.d_aux_cat.memset(0, stream)?;
            self.greedy_probe_inputs(K, stream)
        })();
        voted(setup, &vote)?;
        capture_bucket(&ds.draft_runner, NEXT, stream, &vote, || {
            // Same replicated main_proj / voted ctx3 as split greedy. The MP
            // gather belongs exclusively to dspark_launch_sampled_ctx.
            let prefix = (|| -> Result<()> {
                self.run_dspark_ctx_commit_raw(sess, K as i32, stream)?;
                spec::spec_greedy_pack_draft_meta(
                    &spec::SpecGreedyPackDraftMetaArgs {
                        verify_tokens: DevicePtr::from_buf(&self.lm_head.d_verify_tokens),
                        input_tokens: DevicePtr::from_buf(&self.step_io.d_token_ids),
                        positions: DevicePtr::from_buf(&self.step_io.d_positions),
                        state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
                        out_draft_meta: DeviceMutPtr::from_buf(&ds.d_draft_meta),
                        actual_b: 1,
                        run_b: 1,
                        verify_k: K as i32,
                        draft_block_size: D as i32,
                        max_draft_batch: DSPARK_MAX_DRAFT_BATCH as i32,
                        dummy_state_slot: self.dummy_state_slot,
                        noise_token_id: DSPARK_NOISE_TOKEN_ID,
                    },
                    stream,
                )
            })();
            // Host rendezvous in warmup and recording, not a graph node.
            voted(prefix, &vote)?;
            self.run_dspark_draft_forward_raw(sess, tp, 1, stream)
        })
        .context("capturing DSpark greedy-next B1 K6")?;
        ensure!(
            vote(ds.draft_runner.has_bucket(NEXT)),
            "missing greedy-next graph"
        );
        // The ordinary B1 graph consumes the same independently checked
        // metadata. Poison output before each run so a missing Markov write
        // cannot pass by reusing the other launch's result. Boot only.
        let probe_draft = |key| -> Result<[i32; D]> {
            let clear = ds.d_draft_out.memset(0xff, stream);
            voted(clear.context("clearing greedy-next probe output"), &vote)?;
            voted(ds.draft_runner.launch_bucket(key, stream), &vote)?;
            let mut draft = [-1; D];
            let read = ds.d_draft_out.copy_to_host_slice(&mut draft, stream);
            voted(
                read.context("reading greedy-next probe draft")
                    .and(mem::stream_sync(stream)),
                &vote,
            )?;
            ensure!(
                vote(draft.iter().all(|t| (0..self.vocab_size).contains(t))),
                "invalid greedy-next probe draft"
            );
            Ok(draft)
        };
        for accepted in [1, 3, K] {
            voted(self.greedy_probe_inputs(accepted, stream), &vote)?;
            let draft = probe_draft(NEXT)?;
            let mut meta = [0; DSPARK_META_I32_LEN];
            let mut targets = [0; K];
            let read = ds
                .d_draft_meta
                .copy_to_host_slice(&mut meta, stream)
                .and_then(|()| {
                    self.lm_head
                        .d_verify_tokens
                        .copy_to_host_slice(&mut targets, stream)
                });
            voted(
                read.context("reading packed metadata")
                    .and(mem::stream_sync(stream)),
                &vote,
            )?;
            ensure!(
                vote(
                    targets == probe(accepted).1
                        && probe_matches(&meta, self.dummy_state_slot, accepted)
                ),
                "DSpark greedy-next pack mismatch at count={accepted}"
            );
            let split = probe_draft(1)?;
            ensure!(
                vote(split == draft),
                "DSpark greedy-next draft mismatch at count={accepted}"
            );
        }
        let limit = self.graph_max_kv_len - D as i32;
        if self.rank == 0 {
            tracing::info!(limit, "DSpark greedy-next B1 K6 pack replay verified");
        }
        Ok(Some(limit))
    }

    fn greedy_probe_inputs(&self, n: usize, stream: OnecatStream) -> Result<()> {
        let (tokens, winners, positions) = probe(n);
        let slots = [self.dummy_state_slot];
        let copy = (|| -> Result<()> {
            self.step_io
                .d_token_ids
                .copy_from_host_slice(&tokens, stream)?;
            self.step_io
                .d_positions
                .copy_from_host_slice(&positions, stream)?;
            self.step_io
                .d_state_slots
                .copy_from_host_slice(&slots, stream)?;
            self.lm_head
                .d_verify_tokens
                .copy_from_host_slice(&winners, stream)?;
            Ok(())
        })();
        copy.and(mem::stream_sync(stream))
    }

    /// Same compute stream as the base top1x and staged context metadata.
    /// Admission errors are terminal, never an invitation to run a second draft.
    pub fn dspark_launch_greedy_next(
        &mut self,
        x: &StepInput,
        stream: OnecatStream,
        admit: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        ensure!(
            (x.num_seqs, x.max_q_len, x.num_tokens) == (1, K as i32, K as i32)
                && matches!(x.state_slots.as_slice(), [s] if (0..self.dummy_state_slot).contains(s))
                && (K as i32..=self.graph_max_kv_len - D as i32).contains(&x.max_kv_len)
                && self.dspark_ref()?.draft_runner.has_bucket(NEXT),
            "invalid greedy-next replay"
        );
        // Always disarm the previous sampled generation, including wide Q.
        self.stage_markov_tickets(None, Some(1), stream)?;
        let runner = &self.dspark_ref()?.draft_runner;
        admit()?;
        runner.launch_bucket(NEXT, stream)
    }

    /// Only root reads back. Draft project_logits_only reuses d_logits, not
    /// d_verify_tokens. Retire both copies even on a failed second submission.
    pub fn dspark_read_greedy_next(&self, dst: &mut [i32], stream: OnecatStream) -> Result<()> {
        ensure!(
            self.rank == 0 && dst.len() == K + D,
            "bad greedy-next readback"
        );
        let (targets, drafts) = dst.split_at_mut(K);
        let ds = self.dspark_ref()?;
        let read = self
            .lm_head
            .d_verify_tokens
            .copy_to_host_slice(targets, stream)
            .and_then(|()| ds.d_draft_out.copy_to_host_slice(drafts, stream));
        read.context("reading greedy-next targets and drafts")
            .and(mem::stream_sync(stream))
    }
}

fn probe(n: usize) -> ([i32; K], [i32; K], [i32; K]) {
    let tokens = [10, 11, 12, 13, 14, 15];
    let winners = std::array::from_fn(|i| {
        if i + 1 < n {
            tokens[i + 1]
        } else {
            20 + i as i32
        }
    });
    let positions = std::array::from_fn(|i| (n + i) as i32);
    (tokens, winners, positions)
}

fn probe_matches(meta: &[i32; DSPARK_META_I32_LEN], slot: i32, n: usize) -> bool {
    let token = 19 + n as i32;
    meta[DSPARK_META_OFF_SLOTS] == slot
        && meta[DSPARK_META_OFF_ANCHORS] == (2 * n) as i32
        && meta[DSPARK_META_OFF_MARKOV_PREV] == token
        && (0..D).all(|j| {
            meta[DSPARK_META_OFF_TOKENS + j] == if j == 0 { token } else { DSPARK_NOISE_TOKEN_ID }
                && meta[DSPARK_META_OFF_POSITIONS + j] == (2 * n + j) as i32
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_next_votes_before_propagating_a_local_error() {
        let called = std::cell::Cell::new(false);
        let err = voted(Err(anyhow::anyhow!("pack")), &|ok| {
            called.set(true);
            assert!(!ok);
            false
        });
        assert!(called.get() && err.is_err());
        assert!(voted(Ok(()), &|_| false).is_err());
        assert!(voted(Ok(()), &|ok| ok).is_ok());
    }

    #[test]
    fn greedy_next_probe_checks_every_live_pack_word() {
        // Offsets from spec_greedy_pack_draft_meta_kernel, in i32, not bytes.
        let batch = DSPARK_MAX_DRAFT_BATCH;
        let rows = batch * D;
        for n in 1..=K {
            let (ids, targets, positions) = probe(n);
            let mut count = 1;
            while count < K && targets[count - 1] == ids[count] {
                count += 1;
            }
            assert_eq!(count, n);
            let mut meta = [0; DSPARK_META_I32_LEN];
            let token = targets[count - 1];
            let pos = positions[0] + count as i32;
            meta[2 * rows] = 4;
            meta[2 * rows + batch] = pos;
            meta[2 * rows + 2 * batch] = token;
            for j in 0..D {
                meta[j] = if j == 0 { token } else { DSPARK_NOISE_TOKEN_ID };
                meta[rows + j] = pos + j as i32;
            }
            assert!(probe_matches(&meta, 4, n));
            for i in (0..D).chain(rows..rows + D).chain([
                2 * rows,
                2 * rows + batch,
                2 * rows + 2 * batch,
            ]) {
                meta[i] ^= 1;
                assert!(!probe_matches(&meta, 4, n));
                meta[i] ^= 1;
            }
        }
    }
}

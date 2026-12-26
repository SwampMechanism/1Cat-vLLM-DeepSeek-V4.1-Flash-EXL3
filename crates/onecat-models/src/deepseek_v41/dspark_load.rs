// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 DSpark5 sidecar weight loader, QPN/QPN8 prepack, & buffer alloc.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DevicePtr, OnecatSpecMarkovDesc, OnecatStream, PinnedBuf, Session};
use onecat_plan::{AccelDecision, SpecAccelPolicy};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{BucketedGraphRunner, GraphBucketPolicy};

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_CTX_GRAPH_KEY_BASE, DSPARK_MAX_DRAFT_BATCH,
    DSPARK_META_I32_LEN, DSPARK_META_MAX_DT, DSPARK_META_OFF_ANCHORS, DSPARK_META_OFF_MARKOV_PREV,
    DSPARK_META_OFF_POSITIONS, DSPARK_META_OFF_SLOTS, DSPARK_META_OFF_TOKENS,
    DSPARK_NOISE_TOKEN_ID, DSPARK_NUM_EXPERTS, DSPARK_NUM_LAYERS, DSPARK_RING_LEN, DSPARK_TOP_K,
    DSPARK_VERIFY_K, DsparkDrafter, DsparkLayer, MhcWeights, MoeWeights, Mxfp4Experts,
    RoutedExperts, prepack_fp8_qpn8_in_place,
};

impl DeepseekV41Rank {
    #[inline]
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    #[inline]
    pub fn max_batch_cap(&self) -> usize {
        self.step_io.max_batch
    }

    /// Loads the packed TP-sharded `dsv41_dspark` sidecar `.1cw` arena on Stage 3,
    /// prepacks its 3x128 MXFP4 experts into Volta QPN layout in-place, and allocates
    /// per-slot 256-entry sliding-window context rings + coalesced Markov draft scratch.
    pub fn load_dspark(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dspark_dir: &Path,
        loader_threads: usize,
    ) -> Result<bool> {
        self.load_dspark_coordinated(sess, tp_comm, dspark_dir, loader_threads, |_| true)
    }

    /// PP uses the same pre-broadcast staging vote as the target arena.
    pub fn load_dspark_coordinated(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dspark_dir: &Path,
        loader_threads: usize,
        agree: impl FnOnce(Option<bool>) -> bool,
    ) -> Result<bool> {
        if !self.is_last_stage() {
            return Ok(false);
        }
        ensure!(
            self.num_experts >= DSPARK_NUM_EXPERTS && self.top_k >= DSPARK_TOP_K,
            "target router scratch is too small for DSpark5"
        );
        ensure!(
            self.tp_size == 1
                || (self.lm_head.is_sharded()
                    && self.lm_head.vocab_local * self.tp_size as i32 == self.vocab_size
                    && self.lm_head.vocab_offset == self.rank as i32 * self.lm_head.vocab_local),
            "DSpark requires matching sharded target and Markov vocabularies"
        );
        let load_opts = LoadOptions {
            loader_threads: loader_threads.max(2),
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024,
            repack_qpn2: false,
            strict_plan: false,
        };
        let arena = WeightArena::load_rank_coordinated(
            sess,
            tp_comm,
            dspark_dir,
            self.rank,
            self.tp_size,
            &load_opts,
            agree,
        )
        .with_context(|| {
            format!(
                "failed loading DSpark5 sidecar from {}",
                dspark_dir.display()
            )
        })?;

        let stream = sess.compute_stream();
        let embed_tokens = DevicePtr::from_raw(arena.get("embed_tokens.weight")?.1);
        let mut main_proj = LinearWeight::resolve(&arena, "main_proj")?;
        let mut dspark_qpn8_count = usize::from(prepack_fp8_qpn8_in_place(
            &mut main_proj,
            &self.d_workspace,
            stream,
        )?);
        let main_norm = DevicePtr::from_raw(arena.get("main_norm.weight")?.1);
        let final_norm = DevicePtr::from_raw(arena.get("norm.weight")?.1);
        let markov_embed = DevicePtr::from_raw(arena.get("markov_embed.weight")?.1);
        let markov_head_bf16 = DevicePtr::from_raw(arena.get("markov_head.weight")?.1);
        let can_qpn8_wo_a = self.local_o_groups <= 1 || (self.o_lora_rank % 32) == 0;

        let mut layers = Vec::with_capacity(DSPARK_NUM_LAYERS);
        for l in 0..DSPARK_NUM_LAYERS {
            let lp = format!("layers.{l}");
            let attn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn_norm.weight"))?.1);
            let ffn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn_norm.weight"))?.1);
            let q_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.q_norm.weight"))?.1);
            let kv_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.kv_norm.weight"))?.1);
            let attn_sink = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.attn_sink"))?.1);
            let hc_attn = MhcWeights {
                fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_fn.weight"))?.1),
                base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_base"))?.1),
                scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_scale"))?.1),
            };
            let hc_ffn = MhcWeights {
                fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_fn.weight"))?.1),
                base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_base"))?.1),
                scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_scale"))?.1),
            };
            let gate_weight = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.weight"))?.1);
            let gate_bias = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.bias"))?.1);
            let mut experts =
                Mxfp4Experts::bind(&arena, &lp, DSPARK_NUM_EXPERTS, self.hidden_size)?;
            experts.prepack(
                sess,
                &self.d_workspace,
                DSPARK_NUM_EXPERTS,
                self.hidden_size,
                stream,
            )?;

            let mut wq_a = LinearWeight::resolve(&arena, &format!("{lp}.attn.wq_a"))?;
            let mut wq_b = LinearWeight::resolve(&arena, &format!("{lp}.attn.wq_b"))?;
            let mut wkv = LinearWeight::resolve(&arena, &format!("{lp}.attn.wkv"))?;
            let mut wo_a = LinearWeight::resolve(&arena, &format!("{lp}.attn.wo_a"))?;
            let mut wo_b = LinearWeight::resolve(&arena, &format!("{lp}.attn.wo_b"))?;
            let mut shared_gate_up =
                LinearWeight::resolve(&arena, &format!("{lp}.ffn.shared_experts.gate_up_proj"))?;
            let mut shared_down =
                LinearWeight::resolve(&arena, &format!("{lp}.ffn.shared_experts.down_proj"))?;
            ensure!(
                (1..=self.shared_inter_local).contains(&shared_down.in_features())
                    && shared_gate_up.out_features() == 2 * shared_down.in_features()
                    && shared_gate_up.in_features() == self.hidden_size
                    && shared_down.out_features() == self.hidden_size,
                "{lp}: DSpark5 shared expert incompatible with target scratch"
            );
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wq_a,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wq_b,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wkv,
                &self.d_workspace,
                stream,
            )?);
            if can_qpn8_wo_a {
                dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                    &mut wo_a,
                    &self.d_workspace,
                    stream,
                )?);
            }
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut wo_b,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut shared_gate_up,
                &self.d_workspace,
                stream,
            )?);
            dspark_qpn8_count += usize::from(prepack_fp8_qpn8_in_place(
                &mut shared_down,
                &self.d_workspace,
                stream,
            )?);

            layers.push(DsparkLayer {
                attn_norm,
                ffn_norm,
                hc_attn,
                hc_ffn,
                wq_a,
                q_norm,
                wq_b,
                wkv,
                kv_norm,
                wo_a,
                wo_b,
                attn_sink,
                moe: MoeWeights {
                    gate_weight,
                    gate_bias,
                    gate_bias_vl: None,
                    routed: RoutedExperts::Mxfp4(experts),
                    shared_gate_up,
                    shared_down,
                },
            });
        }

        let total_slots = (self.dummy_state_slot as usize) + 1;
        let ring_bytes = total_slots * (DSPARK_RING_LEN as usize) * 512 * 2;
        let mut ctx_rings = Vec::with_capacity(DSPARK_NUM_LAYERS);
        for _ in 0..DSPARK_NUM_LAYERS {
            ctx_rings.push(sess.alloc_zeroed(ring_bytes, stream)?);
        }

        let max_db = DSPARK_MAX_DRAFT_BATCH;
        let max_dt = max_db * DSPARK_BLOCK_SIZE;
        // Preserve up to one full sliding window per eligible sequence,
        // including imbalanced batched prefill. Do not split a fixed 512 rows
        // equally across short and long prompts.
        let aux_capacity = self.step_io.max_step_tokens.clamp(512, DSPARK_AUX_MAX_TOKS);
        #[cfg(feature = "dspark-tail")]
        let (aux_capacity, draft_tail) = self.reserve_draft_tails(sess, aux_capacity, stream)?;
        let d_aux_cat =
            sess.alloc_zeroed(aux_capacity * 3 * (self.hidden_size as usize) * 2, stream)?;
        let d_aux_src_idx = sess.alloc_zeroed(aux_capacity * 4, stream)?;
        let d_ctx_slots = sess.alloc_zeroed(aux_capacity * 4, stream)?;
        let d_ctx_positions = sess.alloc_zeroed(aux_capacity * 4, stream)?;
        let d_draft_meta = sess.alloc_zeroed(DSPARK_META_I32_LEN * 4, stream)?;
        let d_draft_query_kv = sess.alloc_zeroed(max_dt * 512 * 2, stream)?;
        let d_markov_local_pair = sess.alloc_zeroed(max_db * 2 * 4, stream)?;
        let d_markov_gather_pair = sess.alloc_zeroed(self.tp_size * max_db * 2 * 4, stream)?;
        let d_markov_state_ws =
            sess.alloc_zeroed(super::dspark_proposal::WORKSPACE_BYTES, stream)?;
        let d_draft_out = sess.alloc_zeroed(max_dt * 4, stream)?;
        let draft_runner = BucketedGraphRunner::new(
            sess,
            0,
            GraphBucketPolicy {
                eager_buckets: Vec::new(),
                allow_lazy_capture: false,
                max_bucket: DSPARK_MAX_DRAFT_BATCH,
            },
        )?;
        let ctx_runner = BucketedGraphRunner::new(
            sess,
            DSPARK_CTX_GRAPH_KEY_BASE,
            GraphBucketPolicy {
                eager_buckets: Vec::new(),
                allow_lazy_capture: false,
                max_bucket: aux_capacity,
            },
        )?;

        let mut h_draft_meta = PinnedBuf::filled(DSPARK_META_I32_LEN, 0)?;
        h_draft_meta[DSPARK_META_OFF_TOKENS..DSPARK_META_OFF_TOKENS + DSPARK_META_MAX_DT]
            .fill(DSPARK_NOISE_TOKEN_ID);
        h_draft_meta[DSPARK_META_OFF_SLOTS..DSPARK_META_OFF_SLOTS + max_db]
            .fill(self.dummy_state_slot);

        // Preload the selected Markov CUDA module on each rank BEFORE the TP4 barrier so
        // CUDA 12 lazy module loading never deadlocks under concurrent NVLink P2P polling.
        ops_spec::spec_markov_multi_step_bf16(
            &OnecatSpecMarkovDesc {
                block_size: DSPARK_BLOCK_SIZE as i32,
                local_vocab: self.lm_head.vocab_local,
                full_vocab: self.vocab_size,
                vocab_start: self.lm_head.vocab_offset,
                ..Default::default()
            },
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        // Warm up final-stage TP4 NVLink P2P-LL top1x before any graph capture.
        let p2p_ll_top1x = self.lm_head.ensure_p2p_ll_ready(tp_comm, false)?.is_some();

        info!(
            rank = self.rank,
            layers = DSPARK_NUM_LAYERS,
            experts = DSPARK_NUM_EXPERTS,
            top_k = DSPARK_TOP_K,
            ring_mb = (ring_bytes * DSPARK_NUM_LAYERS) / (1024 * 1024),
            dspark_qpn8_count,
            p2p_ll_top1x,
            pp_stage = self.pp_stage,
            aux_capacity,
            "loaded DSpark5 speculative drafter on final stage"
        );

        self.dspark = Some(DsparkDrafter {
            _arena: arena,
            embed_tokens,
            main_proj,
            main_norm,
            final_norm,
            markov_embed,
            markov_head_bf16,
            layers,
            ctx_rings,
            #[cfg(feature = "dspark-tail")]
            draft_tail,
            d_aux_cat,
            d_aux_src_idx,
            d_ctx_slots,
            d_ctx_positions,
            d_draft_meta,
            d_draft_query_kv,
            d_markov_local_pair,
            d_markov_gather_pair,
            d_markov_state_ws,
            d_draft_out,
            h_ctx_slots: PinnedBuf::filled(aux_capacity, -1)?,
            h_ctx_positions: PinnedBuf::filled(aux_capacity, 0)?,
            h_draft_meta,
            #[cfg(feature = "branch-q")]
            h_branch: PinnedBuf::zeroed(super::dspark_proposal::CONTROL_WORDS)?,
            h_draft_out: PinnedBuf::filled(max_dt, 0)?,
            draft_runner,
            ctx_runner,
            #[cfg(feature = "dspark-main-tp4")]
            staged_main: None,
            aux_capture_count: 0,
            aux_capture_direct: false,
        });
        self.accel.spec = AccelDecision::active(
            SpecAccelPolicy::DSparkMarkov,
            format!("DSpark5 Markov drafter loaded on stage {}", self.pp_stage),
        );
        self.accel.spec_draft_steps = DSPARK_VERIFY_K - 1;
        Ok(true)
    }

    /// Vote before warmup, recording and publication. A per-rank fallback can
    /// otherwise replay a different padded batch and hang a TP collective.
    pub fn capture_dspark_draft_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        buckets: &[usize],
        ctx_buckets: &[usize],
        vote: impl Fn(bool) -> bool,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        if self.dspark.is_none() {
            return Ok(Vec::new());
        }
        let dummy_slot = self.dummy_state_slot;
        let mut captured = Vec::new();
        for &b in buckets {
            if b == 0 || b > DSPARK_MAX_DRAFT_BATCH {
                continue;
            }
            {
                let dspark = self.dspark_mut()?;
                for s in 0..b {
                    dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                    dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                    dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                    for j in 0..DSPARK_BLOCK_SIZE {
                        dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                            if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                        dspark.h_draft_meta
                            [DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] = 1 + j as i32;
                    }
                }
                let prep = dspark
                    .d_draft_meta
                    .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream);
                let ready = vote(prep.is_ok());
                prep?;
                ensure!(ready, "peer failed to stage DSpark draft metadata");
            }
            let runner = &self.dspark_ref()?.draft_runner;
            capture_bucket(runner, b, stream, &vote, || {
                self.run_dspark_draft_forward_raw(sess, tp_comm, b, stream)
            })
            .with_context(|| format!("capturing DSpark5 draft B={b}"))?;
            self.dspark_mut()?.draft_runner.record_captured_bucket(b);
            captured.push(b);
        }

        // The caller derives these counts from the very same PP verify grid.
        for &cap in ctx_buckets {
            ensure!(
                cap > 0
                    && cap <= self.dspark_ref()?.h_ctx_slots.len()
                    && cap <= self.step_io.max_step_tokens,
                "invalid DSpark context bucket {cap}"
            );
            {
                let dspark = self.dspark_mut()?;
                for i in 0..cap {
                    dspark.h_ctx_slots[i] = -1;
                    dspark.h_ctx_positions[i] = 0;
                }
                let prep = dspark
                    .d_ctx_slots
                    .copy_from_host_slice(&dspark.h_ctx_slots[..cap], stream)
                    .and_then(|_| {
                        dspark
                            .d_ctx_positions
                            .copy_from_host_slice(&dspark.h_ctx_positions[..cap], stream)
                    });
                let ready = vote(prep.is_ok());
                prep?;
                ensure!(ready, "peer failed to stage DSpark context metadata");
            }
            #[cfg(feature = "dspark-ctx3")]
            {
                // KV is replicated. A rank-local change of arithmetic would
                // persist across proposals even though commit has no reduce.
                let ctx3 = self.dspark_ctx3(self.dspark_ref()?, cap as i32).is_some();
                let all_ctx3 = vote(ctx3);
                let all_legacy = vote(!ctx3);
                ensure!(all_ctx3 || all_legacy, "DSpark ctx3 TP mismatch at M={cap}");
                if self.rank == 0 {
                    info!(rows = cap, ctx3, "DSpark context graph selection");
                }
            }
            let runner = &self.dspark_ref()?.ctx_runner;
            capture_bucket(runner, cap, stream, &vote, || {
                self.run_dspark_ctx_commit_raw(sess, cap as i32, stream)
            })
            .with_context(|| format!("capturing DSpark5 context M={cap}"))?;
            self.dspark_mut()?.ctx_runner.record_captured_bucket(cap);
        }
        #[cfg(feature = "dspark-main-tp4")]
        {
            // Publish only after all ranks have replayed and checked the
            // staged graphs against the ordinary, exact-width context graphs.
            let main = self.capture_staged_main(sess, tp_comm, &vote, stream)?;
            self.dspark_mut()?.staged_main = main;
        }
        Ok(captured)
    }
}

pub(super) fn capture_bucket(
    runner: &BucketedGraphRunner,
    bucket: usize,
    stream: OnecatStream,
    vote: &impl Fn(bool) -> bool,
    forward: impl Fn() -> Result<()>,
) -> Result<()> {
    // Do not synchronize a stream polling a TP collective before all peers
    // have confirmed that they submitted the corresponding work.
    let submit = forward();
    let submitted = vote(submit.is_ok());
    submit?;
    ensure!(submitted, "peer failed DSpark warmup submission");
    let warm = ops_mem::stream_sync(stream);
    let ready = vote(warm.is_ok());
    warm?;
    ensure!(ready, "peer failed DSpark warmup");
    let start = runner.begin_capture(stream);
    let recording = vote(start.is_ok());
    // Never return with an open capture, even if a peer failed to start.
    let local = start.and_then(|()| {
        let body = if recording { forward() } else { Ok(()) };
        body.and(runner.end_capture_bucket(bucket, stream))
    });
    let ok = vote(recording && local.is_ok());
    local?;
    ensure!(ok, "peer failed DSpark capture");
    Ok(())
}

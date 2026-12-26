// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepseekV41Rank initialization, topology resolution, and VRAM buffer allocation.

use std::sync::Mutex;

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, Session, Stream, device_query};
use onecat_plan::{AccelDecision, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig, UnifiedLmHead,
    resolve_max_batch,
};

use super::engram_host::load_shared_engram_host;
use super::types::{
    CANDIDATE_BLOCKS, CANDIDATE_SOURCE, CANDIDATE_WINDOW, DSPARK_BLOCK_SIZE,
    DSPARK_MAX_DRAFT_BATCH, DSPARK_VERIFY_K, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES,
    DSV41_INDEX_TOPK, MoeGeometry, PP_ASYNC_MAX_TOKENS, PipelineStageConfig, RoutedExperts,
    dsv41_compress_ratio, dsv41_engram_channel, dsv41_is_index_source, dsv41_is_kv_source,
    dsv41_kv_source_of,
};
use super::weights::{BoundStageLayers, bind_stage_layers, prepack_stage_weights};
use super::{DeepseekV41Rank, EngramChannel};

impl DeepseekV41Rank {
    /// Capacity of full-sized PP send/receive buffers (not the async ring).
    pub fn step_capacity(plan: &SM70ExecutionPlan) -> usize {
        plan.prefill_chunk
            .max(resolve_max_batch(plan))
            .max(PP_ASYNC_MAX_TOKENS)
    }

    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        Self::new_with_pp(sess, arena, model_cfg, plan, rank, None)
    }

    pub fn new_with_pp(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        pp_cfg: Option<PipelineStageConfig>,
    ) -> Result<Self> {
        ensure!(
            plan.exl3_partition.is_some()
                || (plan.dcp_size == 1 && plan.kernels.kv_codec == "fp16"),
            "V4.1 INT8+DCP plans cannot be loaded by the FP16 window runner"
        );
        let tp_size = plan.tp_size.max(1);
        let (pp_recv_comm, pp_send_comm, pp_recv_peer, pp_send_peer, pp_stage, pp_size) =
            match pp_cfg {
                Some(cfg) => (
                    cfg.pp_recv_comm,
                    cfg.pp_send_comm,
                    cfg.pp_recv_peer,
                    cfg.pp_send_peer,
                    cfg.pp_stage,
                    cfg.pp_size.max(1),
                ),
                None => {
                    let st = arena.header.reserved as usize;
                    (
                        None,
                        None,
                        st.saturating_sub(1) as i32,
                        (st + 1) as i32,
                        st,
                        plan.pp_size.max(1),
                    )
                }
            };

        let cfg_total_layers = model_cfg.num_hidden_layers.max(1);
        let scan_limit = cfg_total_layers.max(40);
        let mut present_layers = Vec::new();
        for i in 0..scan_limit {
            if arena.has(&format!("layers.{i}.attn_norm.weight")) {
                present_layers.push(i);
            }
        }
        let Some(&start_layer) = present_layers.first() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let Some(&last_layer) = present_layers.last() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let end_layer = last_layer + 1;
        let total_layers = cfg_total_layers.max(end_layer);
        if end_layer - start_layer != present_layers.len() {
            bail!(
                "DeepseekV41Rank: non-contiguous stage layers {:?} in WeightArena",
                present_layers
            );
        }

        // Derive runtime dimensions directly from loaded arena weights.
        let first_lp = format!("layers.{start_layer}");
        let wq_a_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wq_a"))?;
        let wq_b_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wq_b"))?;
        let wkv_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wkv"))?;
        let wo_a_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.attn.wo_a"))?;
        let hc_fn_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.hc_attn_fn"))?;
        let gate_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.ffn.gate"))?;
        let sh_down_0 =
            LinearWeight::resolve(&arena, &format!("{first_lp}.ffn.shared_experts.down_proj"))?;

        let hidden_size = wq_a_0.in_features();
        let q_lora_rank = wq_a_0.out_features();
        let kv_lora_rank = wkv_0.out_features();
        ensure!(hidden_size > 0 && kv_lora_rank > 0, "invalid MLA geometry");
        let head_dim = kv_lora_rank; // 512
        let local_q_heads = (wq_b_0.out_features() / head_dim).max(1);
        let hc_count = (hc_fn_0.in_features() / hidden_size).max(1);
        let wo_a_in_dim = wo_a_0.in_features();
        let wo_a_out_dim = wo_a_0.out_features();
        let q_flat_dim = local_q_heads * head_dim;
        let local_o_groups = if wo_a_in_dim > 0 && q_flat_dim % wo_a_in_dim == 0 {
            (q_flat_dim / wo_a_in_dim).max(1)
        } else {
            1
        };
        let o_lora_rank = (wo_a_out_dim / local_o_groups).max(1);

        let num_experts = gate_0.out_features();
        let top_k = if model_cfg.num_experts_per_tok > 0 {
            i32::try_from(model_cfg.num_experts_per_tok)?
        } else {
            6
        };
        let shared_inter_local = sh_down_0.in_features();
        ensure!(
            (1..=num_experts).contains(&top_k) && (1..=i32::MAX / 2).contains(&shared_inter_local),
            "invalid MoE E={num_experts}, top_k={top_k}, shared width={shared_inter_local}"
        );
        let geometry = MoeGeometry {
            hidden_size,
            num_experts,
            top_k,
            intermediate_size: model_cfg.moe_intermediate_size,
            shared_inter_local,
        };
        let vocab_size = model_cfg.vocab_size as i32;
        let block_size = plan.block_size as i32;

        // Stage boundary weights
        let embed_tokens = arena
            .get_opt("embed_tokens.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let final_norm = arena
            .get_opt("norm.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        let (lm_head_weight, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
            match LinearWeight::resolve_opt(&arena, "lm_head")? {
                Some(w) => {
                    let n = w.out_features();
                    let weight = LmHeadWeight::from_linear(w);
                    ensure!(
                        plan.exl3_partition.is_none() || weight.as_fp16_ptr().is_some(),
                        "EXL3 requires the native FP16 target head"
                    );
                    if n == vocab_size {
                        (weight, vocab_size, 0, false)
                    } else if n > 0 && n.checked_mul(tp_size as i32) == Some(vocab_size) {
                        (weight, n, (rank as i32) * n, true)
                    } else {
                        bail!(
                            "unexpected lm_head width {n} for vocab_size={vocab_size} tp={tp_size}"
                        );
                    }
                }
                None => (LmHeadWeight::Inactive, 0, 0, false),
            };

        let max_batch = resolve_max_batch(plan);
        let dummy_state_slot = max_batch as i32;
        let total_state_slots = max_batch + 1;
        let max_step_tokens = Self::step_capacity(plan);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(1_048_576) as i32;
        let mla_layout = plan.exl3_partition.as_ref().map(|_| {
            onecat_plan::exl3::MlaLayout::new(
                max_batch,
                max_step_tokens,
                plan.enable_prefix_cache,
                plan.kv_codec,
            )
        });
        let engram_gather_chunk_rows = max_batch.max(256).min(max_step_tokens);
        let idx_topk = DSV41_INDEX_TOPK;

        // Cross-stage KV mirror / export / topk topology: automatically adapts to BOTH
        // KV-boundary-aligned `8,12,12,8` packs (export_kv/export_topk=false at layers 8 & 20;
        // export_topk=false at layer 32!) AND legacy uniform `10,10,10,10` packs!
        let mut comp_cache_ratios: Vec<i32> = Vec::new();
        let mut kv_source_to_slot: Vec<(usize, usize)> = Vec::new();
        let import_kv_source = if start_layer > 0
            && dsv41_compress_ratio(start_layer) > 0
            && !dsv41_is_kv_source(start_layer)
        {
            if let Some(src_l) = dsv41_kv_source_of(start_layer) {
                let r = dsv41_compress_ratio(src_l);
                let slot = comp_cache_ratios.len();
                comp_cache_ratios.push(r);
                kv_source_to_slot.push((src_l, slot));
                Some((src_l, r, slot, slot))
            } else {
                None
            }
        } else {
            None
        };
        let import_topk = start_layer > 0
            && dsv41_compress_ratio(start_layer) > 0
            && !dsv41_is_index_source(start_layer);
        let export_kv_source = if end_layer < total_layers
            && dsv41_compress_ratio(end_layer) > 0
            && !dsv41_is_kv_source(end_layer)
        {
            dsv41_kv_source_of(end_layer).map(|src_l| (src_l, dsv41_compress_ratio(src_l)))
        } else {
            None
        };
        let export_topk = end_layer < total_layers
            && dsv41_compress_ratio(end_layer) > 0
            && !dsv41_is_index_source(end_layer);

        let stream = sess.compute_stream();
        let mut engram_channels = Vec::new();
        for layer in start_layer..end_layer {
            if let Some(ch) = dsv41_engram_channel(layer) {
                engram_channels.push(EngramChannel {
                    layer,
                    host: load_shared_engram_host(&model_cfg.sources, ch, total_state_slots)?,
                    raw: sess.alloc_zeroed(
                        max_step_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                        stream,
                    )?,
                    pending: Mutex::new(None),
                });
            }
        }

        let BoundStageLayers {
            mut layers,
            owned_bias_vl,
            dsv41_vision,
            num_c2_states,
            local_idx_heads,
            idx_dim,
        } = bind_stage_layers(
            sess,
            &arena,
            &model_cfg.sources.model_dir,
            pp_stage,
            start_layer,
            end_layer,
            rank,
            tp_size,
            geometry,
            &engram_channels,
            &mut comp_cache_ratios,
            &mut kv_source_to_slot,
            stream,
        )?;

        // Dual RoPE caches: window (base=10k) and compressed (base=160k YaRN).
        let step_rope = mla_layout.is_some() && pp_stage == 0;
        let (win_rows, comp_rows) =
            onecat_plan::exl3::rope_rows(step_rope, plan.max_context, max_step_tokens);
        let window_rope_cache = sess.alloc_buffer(win_rows * 64 * 4)?;
        let compressed_rope_cache = sess.alloc_buffer(comp_rows * 64 * 4)?;
        let max_rope_pos = if step_rope {
            ops_mla::ONECAT_MLA_ROPE_STEP
        } else {
            let horizon = i32::try_from(win_rows)?;
            for (buf, compressed) in [(&window_rope_cache, false), (&compressed_rope_cache, true)] {
                ops_mla::rope_init_cache(DeviceMutPtr::from_buf(buf), horizon, compressed, stream)?;
            }
            horizon
        };

        // Allocate scratch buffers BEFORE KV caches so we can size KV caches to actual free VRAM!
        let d_hidden_fp32 =
            sess.alloc_buffer(max_step_tokens * (hc_count as usize) * (hidden_size as usize) * 4)?;
        let d_pre_a = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_pre_b = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_post_fp32 = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_comb_fp32 = sess.alloc_buffer(max_step_tokens * 16 * 4)?;
        let hc_ws_floats = (max_step_tokens * 160).max(max_step_tokens + 64 * 80 * 26);
        let d_hc_mixes_ws = sess.alloc_buffer(hc_ws_floats * 4)?;

        let d_block_in = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_q_latent = sess.alloc_buffer(max_step_tokens * (q_lora_rank as usize) * 2)?;
        let d_q_full = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_kv_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_comp_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_c2_kv_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_c2_score_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let max_verify_tokens =
            (max_batch * DSPARK_VERIFY_K).max(DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE);
        let mut c2_partial_states = Vec::with_capacity(num_c2_states);
        let mut c2_verify_hists = Vec::with_capacity(num_c2_states);
        let mut c2_slot_hists = Vec::with_capacity(num_c2_states);
        for _ in 0..num_c2_states {
            c2_partial_states.push(sess.alloc_zeroed(total_state_slots * 2 * 512 * 4, stream)?);
            c2_verify_hists.push(sess.alloc_zeroed(max_verify_tokens * 2 * 512 * 4, stream)?);
            c2_slot_hists.push(
                sess.alloc_zeroed(total_state_slots * DSPARK_VERIFY_K * 2 * 512 * 4, stream)?,
            );
        }
        let max_kv_copy_pairs = (max_batch * 2).max(16);
        let d_kv_copy_src = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;
        let d_kv_copy_dst = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;

        let d_attn_out = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_o_mid = sess.alloc_buffer(max_step_tokens * (wo_a_out_dim as usize) * 2)?;
        let has_any_indexer = layers.iter().any(|l| l.indexer.is_some());
        let d_idx_q = if has_any_indexer {
            sess.alloc_buffer(
                max_step_tokens * (local_idx_heads as usize) * (idx_dim as usize) * 2,
            )?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_k = sess.alloc_buffer(max_step_tokens * (idx_dim as usize) * 2)?;
        let d_idx_q_weights = if has_any_indexer {
            sess.alloc_buffer(max_step_tokens * (local_idx_heads as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let idx_max_comp_cols = if plan.exl3_partition.is_some() {
            onecat_plan::exl3::index_score_columns(start_layer..end_layer, plan.max_context)
        } else {
            plan.max_context.max(32768)
        };
        // FP32 query-row ceiling. EXL3 takes smaller tiles as the visible
        // history grows; only the byte allocation is fixed at plan time.
        let idx_score_chunk_rows = max_batch.max(256).min(max_step_tokens);
        let score_bytes = if mla_layout.is_some() {
            onecat_plan::exl3::index_score_bytes(idx_max_comp_cols)
        } else {
            idx_score_chunk_rows * idx_max_comp_cols * 4
        };
        // The bounded EXL3 tile borrows d_workspace after Q projection. Legacy
        // unbounded tiles keep a separate allocation. Candidate lists survive
        // multiple layers (20 -> 24/28/32/36) and must NOT alias this scratch.
        let standalone_idx_scores = if has_any_indexer && mla_layout.is_none() {
            Some(sess.alloc_buffer(score_bytes)?)
        } else {
            None
        };
        let d_idx_topk = sess.alloc_zeroed(max_step_tokens * (idx_topk as usize) * 4, stream)?;
        let d_idx_candidates = if plan.max_context > CANDIDATE_WINDOW
            && end_layer > CANDIDATE_SOURCE
            && layers
                .iter()
                .any(|l| matches!(&l.moe.routed, RoutedExperts::Exl3(_)))
        {
            ensure!(
                layers
                    .iter()
                    .any(|l| l.global_id == CANDIDATE_SOURCE && l.indexer.is_some()),
                "1214 long-context candidate source must be on the same stage as its consumers"
            );
            Some(sess.alloc_buffer(max_step_tokens * CANDIDATE_BLOCKS * 4)?)
        } else {
            None
        };

        let d_router_logits =
            sess.alloc_buffer((max_step_tokens * 4).max(64 * 8) * (num_experts as usize))?;
        let d_expert_ids = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_expert_weights = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_moe_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_shared_gate_up =
            sess.alloc_buffer(max_step_tokens * 2 * (shared_inter_local as usize) * 2)?;
        let d_shared_mid =
            sess.alloc_buffer(max_step_tokens * (shared_inter_local as usize) * 2)?;
        let d_shared_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;

        let has_stage_engram = layers.iter().any(|l| l.engram.is_some());
        let engram_local_cols = (5 * (hidden_size as usize)) / tp_size;
        let d_engram_emb = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * 6144 * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_engram_local = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_engram_gathered = if has_stage_engram && tp_size > 1 {
            sess.alloc_buffer(tp_size * engram_gather_chunk_rows * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };

        let has_recv = start_layer > 0;
        let has_send = end_layer < total_layers;
        let recv_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            import_kv_source.is_some(),
            import_topk,
            idx_topk as usize,
        );
        let send_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            export_kv_source.is_some(),
            export_topk,
            idx_topk as usize,
        );
        let d_pp_recv = if has_recv && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * recv_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_pp_send = if has_send && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * send_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let async_pp_tokens = PP_ASYNC_MAX_TOKENS.min(max_step_tokens);
        let d_pp_recv_ring = if has_recv && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_pp_send_ring = if has_send && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_export_kv = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 512 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_export_idx_k = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 128 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };

        let has_lm_head = lm_head_weight.is_active();
        let lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: lm_head_vocab_local,
                vocab_offset: lm_head_vocab_offset,
                sharded: lm_head_sharded,
                max_logit_rows: max_verify_tokens,
                max_full_logit_rows: max_batch,
                max_last_hidden_rows: max_verify_tokens,
                alloc_packed_argmax: false,
                alloc_verify_tokens: if has_lm_head {
                    max_verify_tokens.max(64)
                } else {
                    0
                },
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: lm_head_weight,
            },
            stream,
        )?;
        // Preserve the bounded shared scratch budget. EXL3 chunks internally; never
        // size a second workspace (or a full prefill's worth of split-K scratch).
        let exl3_warp = plan.accel.moe.policy == onecat_plan::MoeAccelPolicy::Exl3Mul1Warp;
        let mut exl3_layers = 0;
        let mut max_mxfp4_inter = 0;
        for layer in &layers {
            match &layer.moe.routed {
                RoutedExperts::Exl3(ex) => {
                    ensure!(
                        !exl3_warp || ex.codes.as_u64().is_multiple_of(16),
                        "SM70 warp reads need a 16-byte aligned EXL3 bank"
                    );
                    exl3_layers += 1;
                }
                RoutedExperts::Mxfp4(mx) => {
                    max_mxfp4_inter = max_mxfp4_inter.max(mx.intermediate_size as usize);
                }
            }
        }
        ensure!(
            !exl3_warp || (exl3_layers == layers.len() && plan.exl3_partition.is_some()),
            "experimental EXL3 reader requires a fully validated routed partition"
        );
        let moe_ws_need = max_step_tokens
            .saturating_mul(top_k as usize)
            .saturating_mul(max_mxfp4_inter + (hidden_size as usize).max(2 * max_mxfp4_inter))
            .saturating_mul(2)
            .saturating_add(8 * 1024 * 1024);
        let ws_alloc_bytes = moe_ws_need.clamp(160 * 1024 * 1024, 320 * 1024 * 1024);
        let d_workspace = sess.alloc_buffer(ws_alloc_bytes)?;
        ensure!(
            mla_layout.is_none() || score_bytes <= d_workspace.len(),
            "MLA score tile exceeds shared compute scratch"
        );
        if exl3_layers > 0 {
            super::exl3::check_workspace(top_k, d_workspace.len())?;
        }
        let d_shared_workspace = sess.alloc_buffer(16 * 1024 * 1024)?;
        let shared_stream = Stream::new(sess, false)?;
        let ev_shared_start = Event::new(sess, false)?;
        let ev_shared_done = Event::new(sess, false)?;

        let qpn8_prepacked_count = prepack_stage_weights(
            sess,
            &mut layers,
            &d_workspace,
            local_o_groups,
            o_lora_rank,
            geometry,
            stream,
        )?;

        // Graph padding in the striped path uses an invalid page, never a shared writer.
        let dummy_kv_block = -1;

        let mut step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_verify_tokens.max(max_batch),
                max_blocks_per_seq_cap,
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        let has_vision = dsv41_vision.is_some()
            || (start_layer == 0
                && step_io.attach_vision_from_arena(sess, &arena, hidden_size, stream)?);

        let page_bytes = |ratio: i32| {
            let rows = (block_size / ratio.max(1)) as usize;
            mla_layout.map_or((rows * 1024, rows * 256), |l| l.page_bytes(ratio as usize))
        };
        let bytes_per_win_blk = block_size as usize * 1024;
        let mut block_bytes = if mla_layout.is_some() {
            0
        } else {
            layers.len() * bytes_per_win_blk
        };
        for &ratio in &comp_cache_ratios {
            let (latent, index) = page_bytes(ratio);
            block_bytes += latent + index;
        }
        if mla_layout.is_some() {
            ensure!(
                block_bytes as u64 == plan.vram.kv_block_bytes
                    && comp_cache_ratios.iter().all(|r| matches!(r, 1 | 2)),
                "MLA source layout differs from planned {} bytes/page",
                plan.vram.kv_block_bytes
            );
        }
        let draft = plan
            .exl3_partition
            .as_ref()
            .and_then(|p| p.dspark.as_ref())
            .map_or(0, |d| d.arena_bytes);
        let headroom =
            onecat_plan::exl3::kv_headroom(has_lm_head, draft, max_batch, max_step_tokens);
        ensure!(
            mla_layout.is_none()
                || (tp_size == 4 && pp_size == 2 && block_size == 16 && plan.nvlink_full_mesh),
            "striped MLA requires PP2 x TP4 NVLink with 16-token pages"
        );
        let (mla_layout, mut win_kv_caches) =
            super::kv::allocate_windows(sess, plan, mla_layout, layers.len(), headroom)?;
        let free = device_query(sess.device_id())?.free_vram_bytes;
        ensure!(
            free >= headroom,
            "insufficient free VRAM for PP runtime and DSpark reserve"
        );
        let max_safe = ((free - headroom) as usize)
            .checked_div(block_bytes)
            .unwrap_or(plan.vram.num_kv_blocks);
        let mut total_kv_blocks = plan.vram.num_kv_blocks.min(max_safe);
        if mla_layout.is_none() {
            total_kv_blocks = total_kv_blocks.min(20480);
        }
        onecat_plan::VramBudget::require_blocks(total_kv_blocks, 16)?;
        let usable_kv_blocks = total_kv_blocks - 1;
        let dummy_kv_block = mla_layout.map_or(i32::try_from(usable_kv_blocks)?, |_| -1);
        if mla_layout.is_none() {
            for _ in &layers {
                win_kv_caches.push(sess.alloc_zeroed(total_kv_blocks * bytes_per_win_blk, stream)?);
            }
        }
        let mut comp_kv_caches = Vec::with_capacity(comp_cache_ratios.len());
        let mut k_idx_caches = Vec::with_capacity(comp_cache_ratios.len());
        for &r in &comp_cache_ratios {
            let (latent, index) = page_bytes(r);
            comp_kv_caches.push(sess.alloc_zeroed(total_kv_blocks * latent, stream)?);
            k_idx_caches.push(sess.alloc_zeroed(total_kv_blocks * index, stream)?);
        }

        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            pp_stage,
            pp_size,
            start_layer,
            end_layer,
            local_q_heads,
            usable_kv_blocks,
            kv_tokens = usable_kv_blocks * (block_size as usize),
            has_stage_engram,
            has_vision,
            native_vision = dsv41_vision.is_some(),
            vl_bias_layers = layers
                .iter()
                .filter(|l| l.moe.gate_bias_vl.is_some())
                .count(),
            import_kv = import_kv_source.is_some(),
            import_topk,
            export_kv = export_kv_source.is_some(),
            export_topk,
            qpn8_prepacked_count,
            exl3_layers,
            exl3_warp,
            "initialized exact DeepseekV41Rank"
        );

        let mut accel = plan.accel.clone();
        if accel.spec.policy == SpecAccelPolicy::DSparkMarkov {
            // Downgrade until DSpark sidecar weights are actually loaded via `load_dspark`.
            accel.spec =
                AccelDecision::fallback(SpecAccelPolicy::None, "DSpark5 drafter pack not loaded");
            accel.spec_draft_steps = 0;
        }

        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            pp_stage,
            pp_size,
            start_layer,
            end_layer,
            pp_recv_comm,
            pp_send_comm,
            pp_recv_peer,
            pp_send_peer,
            pp_external_io: false,
            accel,
            import_kv_source,
            import_topk,
            export_kv_source,
            export_topk,
            vocab_size,
            hidden_size,
            hc_count,
            q_lora_rank,
            local_q_heads,
            head_dim,
            o_lora_rank,
            local_o_groups,
            wo_a_in_dim,
            wo_a_out_dim,
            local_idx_heads,
            idx_dim,
            idx_topk,
            num_experts,
            top_k,
            shared_inter_local,
            block_size,
            max_rope_pos,
            dummy_state_slot,
            graph_max_kv_len,
            idx_score_chunk_rows,
            engram_gather_chunk_rows,
            usable_kv_blocks,
            dummy_kv_block,
            embed_tokens,
            final_norm,
            lm_head,
            step_io,
            layers,
            dsv41_vision,
            _owned_bias_vl: owned_bias_vl,
            step_image_runs: Vec::new(),
            engram_channels,
            window_rope_cache,
            compressed_rope_cache,
            mla_layout,
            #[cfg(feature = "target12-reuse")]
            reuse: super::reuse::Stage::new(plan, sess)?,
            mla_collectives: Default::default(),
            #[cfg(feature = "mla-prefill-loan")]
            prefill_loan: Default::default(),
            mla_views: Vec::new(),
            window_boundaries: vec![None; mla_layout.map_or(0, |l| l.checkpoints)],
            win_kv_caches,
            comp_kv_caches,
            k_idx_caches,
            comp_cache_ratios,
            c2_partial_states,
            c2_verify_hists,
            c2_slot_hists,
            d_kv_copy_src,
            d_kv_copy_dst,
            verify_save_c2: false,
            compact_verify: false,
            owner_verify: Default::default(),
            b1_graphs: Default::default(),
            dspark: None,
            d_hidden_fp32,
            d_pre_a,
            d_pre_b,
            d_post_fp32,
            d_comb_fp32,
            d_hc_mixes_ws,
            d_block_in,
            d_block_out_fp16,
            d_block_out_fp32,
            d_q_latent,
            d_q_full,
            d_kv_latent,
            d_comp_latent,
            d_c2_kv_fp32,
            d_c2_score_fp32,
            d_attn_out,
            d_o_mid,
            d_idx_q,
            d_idx_k,
            d_idx_q_weights,
            standalone_idx_scores,
            idx_score_bytes: score_bytes,
            d_idx_topk,
            d_idx_candidates,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_moe_out_fp32,
            d_shared_gate_up,
            d_shared_mid,
            d_shared_out_fp16,
            d_engram_emb,
            d_engram_local,
            d_engram_gathered,
            d_pp_recv,
            d_pp_send,
            d_pp_recv_ring,
            d_pp_send_ring,
            d_export_kv,
            d_export_idx_k,
            d_workspace,
            d_shared_workspace,
            shared_stream,
            ev_shared_start,
            ev_shared_done,
        })
    }
}

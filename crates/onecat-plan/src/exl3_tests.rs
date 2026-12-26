// SPDX-License-Identifier: Apache-2.0

use serde_json::json;

use super::*;
use crate::MoeAccelPolicy;

fn model() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": [ARCH], "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "fmt": "fp4", "scale_fmt": "ue8m0"},
        "num_hidden_layers": 40, "hidden_size": 5120, "vocab_size": 129280,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "moe_intermediate_size": 2304, "n_routed_experts": 384,
        "num_experts_per_tok": 6, "dspark_n_routed_experts": 128
    }))
    .unwrap()
}

fn hardware() -> Vec<DeviceInfo> {
    (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 31 * GIB,
            nvlink_peers_mask: 15 ^ (1 << id),
            ecc_uncorrected: 0,
            name: "V100".into(),
        })
        .collect()
}

fn config(stage: usize) -> EngineConfig {
    EngineConfig {
        pp_size: 2,
        pp_stage: stage,
        max_concurrency: 1,
        prefill_chunk: 512,
        max_context: 4096,
        mtp_steps: 0,
        ..Default::default()
    }
}

fn info(stage: usize, cut: usize) -> StageInfo {
    StageInfo {
        model_arch: ARCH.into(),
        tp_size: 4,
        pp_size: 2,
        pp_stage: stage,
        pp_partition: vec![cut, 40 - cut],
        start_layer: if stage == 0 { 0 } else { cut },
        end_layer: if stage == 0 { cut } else { 40 },
        num_experts: 384,
        onecat_placement: "tp".into(),
        widths_fnv64: [12, 34],
        dedup_replicated: true,
        shard_lm_head: true,
    }
}

fn plan(cfg: &EngineConfig, cut: usize, arenas: [u64; 4]) -> Result<SM70ExecutionPlan> {
    Exl3Stage(info(cfg.pp_stage, cut)).resolve(cfg, &hardware(), &model(), arenas, None)
}

#[test]
fn dspark_requires_final_stage_arena_and_counts_staging_once() -> Result<()> {
    let mut cfg = config(1);
    cfg.mtp_steps = DRAFT_STEPS;
    cfg.max_concurrency = 8;
    let arenas = [22 * GIB; 4];
    assert!(plan(&cfg, 20, arenas).is_err());
    let mut invalid = info(1, 20);
    invalid.shard_lm_head = false;
    assert!(Exl3Stage::validate(invalid, &cfg, &model()).is_err());
    let draft = DraftArena {
        arena_bytes: 3 * GIB + (256 << 20),
        manifest_hashes: [1, 2, 3, 4],
    };
    let p =
        Exl3Stage(info(1, 20)).resolve(&cfg, &hardware(), &model(), arenas, Some(draft.clone()))?;
    assert_eq!(
        p.vram.estimated_weights_bytes,
        arenas[0] + draft.arena_bytes
    );
    assert_eq!(p.vram.kv_capacity_tokens, (p.vram.num_kv_blocks - 33) * 16);
    assert_eq!(p.mtp_steps, DRAFT_STEPS);
    assert_eq!(p.accel.spec.policy, crate::SpecAccelPolicy::DSparkMarkov);
    assert!(p.spec_dynamic);
    let reader = if cfg!(feature = "experimental-exl3-warp-read") {
        "exl3_mul1_v1_warp"
    } else {
        "exl3_mul1_v1"
    };
    assert_eq!(p.accel.moe.policy.as_str(), reader);
    assert_eq!(serde_json::to_value(p.accel.moe.policy)?, reader);
    cfg.pp_stage = 0;
    cfg.spec_dynamic = false;
    let pp0 = plan(&cfg, 20, arenas)?;
    assert_eq!(pp0.mtp_steps, DRAFT_STEPS);
    assert_eq!(pp0.accel.moe.policy, p.accel.moe.policy);
    assert!(!pp0.spec_dynamic);
    assert_eq!(pp0.vram.estimated_weights_bytes, arenas[0]);
    assert_eq!(
        pp0.vram.kv_capacity_tokens,
        (pp0.vram.num_kv_blocks - 33) * 16
    );
    cfg.mtp_steps = 4;
    assert!(plan(&cfg, 20, arenas).is_err());
    Ok(())
}

#[test]
fn pp2_auto_batch_preserves_scheduler_and_local_fp16_capacity() -> Result<()> {
    let scheduler = SchedulerPolicyConfig {
        schedule_policy: crate::SchedulePolicyKind::Fcfs,
        prefix_state_vram_ratio: 0.25,
        ..Default::default()
    };
    for stage in 0..2 {
        let mut cfg = config(stage);
        cfg.max_concurrency = 0;
        cfg.max_context = 262_144;
        cfg.mtp_steps = DRAFT_STEPS;
        let draft = (stage == 1).then_some(DraftArena {
            arena_bytes: 3 * GIB,
            manifest_hashes: [1; 4],
        });
        let resolve = |policy| {
            Exl3Stage(info(stage, 20)).resolve_with_scheduler_config(
                &cfg,
                &hardware(),
                &model(),
                [20 * GIB; 4],
                draft.clone(),
                policy,
            )
        };
        let p = resolve(scheduler)?;
        assert_eq!(p.scheduler, scheduler);
        assert_eq!(p.max_concurrency, 4);
        assert_eq!(p.max_context, cfg.max_context);
        assert_eq!(p.vram.kv_capacity_tokens, 4 * cfg.max_context);
        assert_eq!(p.vram.num_kv_blocks, 65_536 + 1 + 16);
        let part = p.exl3_partition.as_ref().unwrap();
        assert_eq!(part.staging_blocks, 16);
        assert_eq!(p.host_kv.total_capacity_tokens, p.vram.kv_capacity_tokens);
        assert_eq!(p.host_kv.kv_replica_group_size, 1);
        assert!(!p.host_kv.active_sparse_enabled());
        assert!(!p.prefix_state.l2_state_enabled());
        assert_eq!(
            p.prefix_state.l1_gpu_slots,
            WINDOW_CHECKPOINTS + part.extra_window_slots.unwrap_or(0)
        );
        assert_eq!(p.prefix_state.gpu_bytes_per_slot, 20 * 128 * 1024);
        assert_eq!(
            part.extra_window_slots.is_some(),
            cfg!(feature = "pp-agent-cache")
        );
        assert_eq!(p.kv_codec, KvCodecKind::Fp16);
        assert_eq!(p.kernels.kv_codec, "fp16");
        assert_eq!(p.kernels.attention, "flash_v100_mla_sm70_window128_tp4");
        assert_eq!(p.dcp_size, 1);
        assert!(p.spec_dynamic && p.mtp_steps == 5 && p.enable_prefix_cache);
        assert_eq!(MlaLayout::new(4, 512, true, p.kv_codec).checkpoints, 16);
        let invalid = SchedulerPolicyConfig {
            prefix_state_vram_ratio: 1.0,
            ..scheduler
        };
        assert!(resolve(invalid).is_err());
    }
    Ok(())
}

#[test]
fn packed_quant_tag_cannot_replace_arena_evidence() {
    let mut forged = model();
    forged.quant_scheme = QuantScheme::Exl3Mul1;
    let err = SM70ExecutionPlan::resolve(&config(0), &hardware(), &forged).unwrap_err();
    assert!(err.to_string().contains("validated stage arenas"));
}

#[test]
fn max_resident_arena_replaces_only_the_packed_weight_estimate() {
    let cfg = config(0);
    let source = model();
    assert_eq!(source.quant_scheme, QuantScheme::Mxfp4);
    assert!(SM70ExecutionPlan::resolve(&cfg, &hardware(), &source).is_err());
    for peak in 0..4 {
        let mut arenas = [27 * GIB; 4];
        arenas[peak] += 300 << 20;
        let p = plan(&cfg, 20, arenas).unwrap();
        assert_eq!(p.quant_scheme, QuantScheme::Exl3Mul1);
        #[cfg(not(feature = "experimental-exl3-warp-read"))]
        assert_eq!(p.accel.moe.policy, MoeAccelPolicy::Exl3Mul1);
        #[cfg(feature = "experimental-exl3-warp-read")]
        assert_eq!(p.accel.moe.policy, MoeAccelPolicy::Exl3Mul1Warp);
        assert!(p.kernels.moe.contains("exl3"));
        assert_eq!(p.vram.estimated_weights_bytes, arenas[peak]);
        assert_eq!(p.vram.kv_block_bytes, 7680);
        assert_eq!(p.vram.kv_capacity_tokens, (p.vram.num_kv_blocks - 1) * 16);
        assert_eq!(p.vram.kv_cache_bytes, p.vram.num_kv_blocks as u64 * 7680);
        assert!(p.vram.usable_vram_bytes <= 29 * GIB);
        assert!(p.vram.num_kv_blocks >= 257);
        arenas[peak] = 30 * GIB;
        assert!(plan(&cfg, 20, arenas).is_err());
    }
    let mut stock = cfg;
    stock.pp_size = 4;
    let ordinary = SM70ExecutionPlan::resolve(&stock, &hardware(), &source).unwrap();
    assert_eq!(ordinary.quant_scheme, QuantScheme::Mxfp4);
    assert_eq!(ordinary.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert!(ordinary.exl3_partition.is_none());
    assert_eq!(ordinary.accel.moe.policy, MoeAccelPolicy::Mxfp4QpnOverlap);
}

#[test]
fn pp2_nonuniform_imports_and_partition_guard() {
    for (cut, pp0, pp1) in [
        (20, 7680, 5120),
        // L19 imports L14's compressed KV mirror in addition to owning L20.
        (19, 7680, 7680),
        (14, 5120, 7680),
        (8, 2560, 10240),
        (2, 0, 12800),
    ] {
        for (stage, expected) in [(0, pp0), (1, pp1)] {
            let p = plan(&config(stage), cut, [22 * GIB; 4]).unwrap();
            assert_eq!(p.vram.kv_block_bytes, expected);
            assert!(p.vram.kv_capacity_tokens >= p.max_context);
            if stage == 1 {
                assert_eq!(p.vram.usable_vram_bytes, 26 * GIB);
            }
        }
    }
    for stage in 0..2 {
        let cfg = config(stage);
        for cut in [0, 21, 24, 39, 40] {
            assert!(plan(&cfg, cut, [20 * GIB; 4]).is_err());
        }
        let mut bad = info(stage, 19);
        bad.pp_partition = vec![20, 20];
        assert!(Exl3Stage::validate(bad, &cfg, &model()).is_err());
    }
}

#[test]
fn v41_metadata_and_router_precision_are_not_the_backbone_layout() -> Result<()> {
    let mut cfg = json!({
        "model_type":"deepseek_v41", "n_routed_experts":384,
        "quantization_config":{"quant_method":"fp8", "expert_dtype":"fp4"}
    });
    let parsed = ModelConfig::from_json_value(&cfg)?;
    assert_eq!(parsed.family, ModelFamily::DeepseekV41);
    assert_eq!(parsed.architecture, ARCH);
    assert_eq!(parsed.quant_scheme, QuantScheme::Fp8Block);
    cfg["architectures"] = json!([ARCH]);
    cfg["model_type"] = serde_json::Value::Null;
    cfg["quantization_config"]["scale_fmt"] = json!("ue8m0");
    let parsed = ModelConfig::from_json_value(&cfg)?;
    assert_eq!(parsed.family, ModelFamily::DeepseekV41);
    assert_eq!(parsed.quant_scheme, QuantScheme::Mxfp4);
    cfg["quantization_config"]["expert_dtype"] = json!("nvfp4");
    assert_eq!(
        ModelConfig::from_json_value(&cfg)?.quant_scheme,
        QuantScheme::Nvfp4
    );
    Ok(())
}

#[test]
fn score_horizon_includes_only_locally_ranked_keys() {
    assert_eq!(index_score_columns(0..2, 65536), 0);
    assert_eq!(index_score_columns(0..20, 1024), 0);
    assert_eq!(index_score_columns(0..20, 1025), 513);
    assert_eq!(index_score_columns(20..40, 512), 0);
    assert_eq!(index_score_columns(20..40, 513), 513);
    assert_eq!(index_score_columns(12..40, 4096), 4096);
}

#[test]
fn padded_table_and_slot_cache_are_both_budgeted_monotonically() {
    assert_eq!(device_table_bytes(4, 262_144), 2 * 4 * (16_384 + 1) * 4);
    let boundary = ((32 << 20) / (512 * 4) - 1) * BLOCK;
    assert_eq!(device_table_bytes(512, boundary), 64 << 20);
    assert!(device_table_bytes(512, boundary + 1) > device_table_bytes(512, boundary));
}

#[test]
fn candidates_only_on_layer_20_above_16k() {
    for cut in [19, 20] {
        for stage in 0..2 {
            let mut cfg = config(stage);
            for chunk in [128, 512, 1024] {
                cfg.prefill_chunk = chunk;
                cfg.max_context = 16384;
                let before = plan(&cfg, cut, [22 * GIB; 4]).unwrap().vram;
                cfg.max_context += 1;
                let after = plan(&cfg, cut, [22 * GIB; 4]).unwrap().vram;
                let candidates = if stage == 1 {
                    chunk.max(256) * 2048 * 4
                } else {
                    0
                };
                // Both acquire one column, but scores reuse existing scratch.
                // Both padded tables grow. Only PP1 grows RoPE and candidates.
                assert_eq!(
                    after.activation_workspace_bytes - before.activation_workspace_bytes,
                    u64::from(stage == 1) * 512 + 2 * 4 + candidates as u64
                );
            }
        }
    }
}

// Tight arena fixtures must exclude discretionary snapshots when deriving
// the minimum workspace for a 20-layer stage from a roomy reference plan.
fn base_budget(p: SM70ExecutionPlan) -> VramBudget {
    let mut v = p.vram;
    if let Some(extra) = p.exl3_partition.unwrap().extra_window_slots {
        v.activation_workspace_bytes -= (extra * 20 * WINDOW_TOKENS * WINDOW_ROW_BYTES) as u64;
    }
    v
}

#[test]
fn auto_context_accounts_for_candidate_discontinuity_and_dummy_page() {
    let mut cfg = config(1);
    cfg.max_context = 16384;
    let v = base_budget(plan(&cfg, 20, [22 * GIB; 4]).unwrap());
    // Round the artificial arena down to a pack boundary; 255 spare bytes
    // cannot buy an extra page. Include the padded device table stride.
    let base =
        (v.usable_vram_bytes - v.activation_workspace_bytes - 1025 * v.kv_block_bytes) & !255;
    cfg.max_context = 0;
    // One more page would fit if the candidate scratch were ignored.
    let limited = plan(&cfg, 20, [base - v.kv_block_bytes; 4]).unwrap();
    assert_eq!(limited.max_context, 16384);
    let extra = v.kv_block_bytes + 16 * 512 + 512 * 2048 * 4 + 256;
    let expanded = plan(&cfg, 20, [base - extra; 4]).unwrap();
    assert_eq!(expanded.max_context, 16400);
    assert_eq!(expanded.vram.num_kv_blocks, 1026);
    cfg.max_context = 16401;
    let err = plan(&cfg, 20, [base - extra; 4]).unwrap_err().to_string();
    assert!(err.contains("pre-load hard ceiling"));
    assert!(!err.contains("--kv-codec int8"));
    cfg.strict_plan = false;
    let mut relaxed = plan(&cfg, 20, [base - extra; 4]).unwrap();
    let cap = relaxed.vram.kv_capacity_tokens;
    assert!(cap < cfg.max_context);
    relaxed
        .reconcile_context(&cfg, cap / cfg.block_size)
        .unwrap();
    assert_eq!(relaxed.max_context, cap);
}

#[test]
fn retry_uses_same_arena_and_worker_never_shrinks_receive_buffers() {
    let mut cfg = config(0);
    cfg.prefill_chunk = 4096;
    let peak = 27 * GIB + (300 << 20);
    let p = plan(&cfg, 20, [27 * GIB, peak, 27 * GIB, 27 * GIB]).unwrap();
    assert!(p.prefill_chunk < 4096);
    assert_eq!(p.vram.estimated_weights_bytes, peak);
    cfg.pp_stage = 1;
    let p = plan(&cfg, 20, [22 * GIB; 4]).unwrap();
    assert_eq!(p.prefill_chunk, 4096);
    // At this boundary PP1 could fit by shrinking its buffers, but doing so
    // independently of PP0 would leave it unable to receive a full step.
    let v = base_budget(p);
    let tight = (v.usable_vram_bytes - v.activation_workspace_bytes) & !255;
    assert!(plan(&cfg, 20, [tight; 4]).is_err());
    cfg.prefill_chunk = 512;
    assert!(plan(&cfg, 20, [tight; 4]).is_ok());
}

#[test]
fn tp4_window_and_history_are_independent_at_long_context() -> Result<()> {
    for (codec, pp0, pp1) in [
        (KvCodecKind::Fp16, 7680, 5120),
        (KvCodecKind::Nvfp4Planar, 2136, 1424),
    ] {
        let layout = MlaLayout::new(4, 512, true, codec);
        assert_eq!(layout.window_layer_bytes(), (5 * 640 + 16 * 128) * 1024);
        for (stage, page) in [(0, pp0), (1, pp1)] {
            let mut cfg = config(stage);
            cfg.max_concurrency = 4;
            cfg.kv_codec = codec;
            cfg.mtp_steps = 5;
            for context in [262144, MLA_MAX_CONTEXT] {
                cfg.max_context = context;
                let draft = (stage == 1).then_some(DraftArena {
                    arena_bytes: 3 * GIB,
                    manifest_hashes: [1; 4],
                });
                let p = Exl3Stage(info(stage, 20)).resolve(
                    &cfg,
                    &hardware(),
                    &model(),
                    [20 * GIB; 4],
                    draft,
                )?;
                assert_eq!(p.kv_codec, codec);
                assert_eq!(p.vram.kv_block_bytes, page);
                assert_eq!(p.vram.kv_capacity_tokens, (p.vram.num_kv_blocks - 17) * 16);
                assert!(p.vram.num_kv_blocks >= context / 16 + 17);
                assert_eq!(p.max_context, context);
                assert_eq!(p.mtp_steps, 5);
                assert!(
                    p.vram.kv_cache_bytes
                        + p.vram.activation_workspace_bytes
                        + p.vram.estimated_weights_bytes
                        <= p.vram.usable_vram_bytes
                );
            }
        }
    }
    assert_eq!(rope_rows(true, MLA_MAX_CONTEXT, 512), (512, 1024));
    assert_eq!(
        rope_rows(false, MLA_MAX_CONTEXT, 512),
        (MLA_MAX_CONTEXT, MLA_MAX_CONTEXT)
    );
    assert_eq!(index_score_bytes(MLA_MAX_CONTEXT), 64 << 20);
    assert_eq!(index_score_bytes(0), 0);
    Ok(())
}

#[test]
fn agent_windows_charge_only_spare_bytes_and_recheck_live_rank() -> Result<()> {
    let mut cfg = config(0);
    cfg.max_context = 262_144;
    cfg.max_concurrency = 4;
    cfg.prefill_chunk = 1024;
    cfg.mtp_steps = DRAFT_STEPS;
    cfg.kv_codec = KvCodecKind::Fp16;
    cfg.enable_prefix_cache = true;
    let p = plan(&cfg, 20, [20 * GIB; 4])?;
    assert_eq!(p.vram.num_kv_blocks, 65_536 + 17);
    assert_eq!(p.vram.kv_capacity_tokens, 4 * 262_144);
    let opt = p.exl3_partition.as_ref().unwrap().extra_window_slots;
    assert_eq!(opt, cfg!(feature = "pp-agent-cache").then_some(240));
    let mut v = p.vram;
    let used = v.estimated_weights_bytes + v.activation_workspace_bytes + v.kv_cache_bytes;
    let slot = 20 * 128 * 1024;
    v.usable_vram_bytes = used + 2 * slot - 1;
    assert_eq!(kv::reserve_agent_windows(&mut v, 20), 0);
    v.usable_vram_bytes += 1;
    assert_eq!(kv::reserve_agent_windows(&mut v, 20), 1);
    assert_eq!(v.num_kv_blocks, 65_553);
    let layout = MlaLayout::new(4, 1024, true, cfg.kv_codec);
    let base = 20 * layout.window_layer_bytes() as u64 + v.kv_cache_bytes;
    let fit = |extra, free| {
        layout
            .with_agent_windows(20, extra, free, v.kv_cache_bytes)
            .checkpoints
    };
    assert_eq!(fit(240, 0), 16);
    assert_eq!(fit(240, base + 2 * slot - 1), 16);
    assert_eq!(fit(240, base + 2 * slot), 17);
    assert_eq!(fit(5, u64::MAX), 21);
    assert_eq!(fit(usize::MAX, u64::MAX), 256);
    let off = MlaLayout::new(4, 1024, false, cfg.kv_codec);
    assert_eq!(off.with_agent_windows(20, 240, u64::MAX, 0), off);
    cfg.kv_codec = KvCodecKind::Nvfp4Planar;
    assert_eq!(
        plan(&cfg, 20, [20 * GIB; 4])?
            .exl3_partition
            .unwrap()
            .extra_window_slots,
        None
    );
    Ok(())
}

#[test]
fn mla_requires_mesh_and_rejects_out_of_range_context() {
    let mut cfg = config(0);
    cfg.strict_plan = false;
    let mut devices = hardware();
    devices[1].nvlink_peers_mask = 0;
    assert!(
        Exl3Stage(info(0, 20))
            .resolve(&cfg, &devices, &model(), [20 * GIB; 4], None)
            .is_err()
    );
    let mut ampere = hardware();
    for gpu in &mut ampere {
        gpu.sm_major = 8;
        gpu.sm_minor = 6;
    }
    assert!(
        Exl3Stage(info(0, 20))
            .resolve(&cfg, &ampere, &model(), [20 * GIB; 4], None)
            .unwrap_err()
            .to_string()
            .contains("SM70")
    );
    cfg.max_context = MLA_MAX_CONTEXT + 1;
    assert!(plan(&cfg, 20, [20 * GIB; 4]).is_err());
}

#[test]
fn reject_incompatible_shapes_and_wrong_rank_ranges() {
    let mut cfg = config(1);
    let stage = Exl3Stage(info(1, 20));
    let wrong = br#"{"pp_stage":1,"start_layer":19,"end_layer":40}"#;
    assert!(stage.check_range(wrong).is_err());
    assert!(stage.check_backbone(|_| None).is_err());
    let mut wrong_model = model();
    wrong_model.moe_intermediate_size = 1536;
    assert!(Exl3Stage::validate(info(1, 20), &cfg, &wrong_model).is_err());
    assert!(Exl3Stage::validate(info(0, 20), &cfg, &model()).is_err());
    assert!(plan(&cfg, 20, [GIB, GIB, GIB, 0]).is_err());
    cfg.kv_codec = KvCodecKind::Int8PerTokenHead;
    assert!(plan(&cfg, 20, [22 * GIB; 4]).is_err());
    cfg.kv_codec = KvCodecKind::Fp16;
    cfg.devices = vec![0, 1, 2, 2];
    assert!(plan(&cfg, 20, [22 * GIB; 4]).is_err());
}

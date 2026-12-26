// SPDX-License-Identifier: Apache-2.0

use super::*;

fn inspect(model: &Path, pack_dir: Option<&Path>, plan_only: bool) -> Result<PreflightModel> {
    preflight_model_and_overlays(&PreflightInput {
        model,
        pack_dir,
        tp: 1,
        pp: 1,
        pp_stage: 0,
        plan_only,
        overlays: &PackOverlayArgs::default(),
    })
}

fn write_v41_config(dir: &Path) {
    let cfg = json!({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "fmt": "fp4", "scale_fmt": "ue8m0"},
        "num_hidden_layers": 40, "hidden_size": 5120, "vocab_size": 129280,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "moe_intermediate_size": 2304, "n_routed_experts": 384,
        "num_experts_per_tok": 6, "dspark_n_routed_experts": 128
    });
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
}

#[test]
fn plan_and_runtime_require_the_selected_stage_even_next_to_legacy_diw() {
    let tmp = TmpGuard::new("stage_mismatch");
    write_qwen25_7b_config(&tmp.0, false);
    write_dummy_1cw(&tmp.0.join("rank0.1cw"), 0, 1);
    fs::write(tmp.0.join("rank0.diw"), []).unwrap();
    for plan_only in [true, false] {
        let input = PreflightInput {
            model: &tmp.0,
            pack_dir: Some(&tmp.0),
            tp: 1,
            pp: 2,
            pp_stage: 1,
            plan_only,
            overlays: &PackOverlayArgs::default(),
        };
        let err = preflight_model_and_overlays(&input).err().unwrap();
        assert!(err.to_string().contains("--pp-stage"), "{err}");
        let out_of_range = PreflightInput {
            pp_stage: 2,
            ..input
        };
        let err = preflight_model_and_overlays(&out_of_range).err().unwrap();
        assert!(err.to_string().contains("outside --pp"), "{err}");
    }
}

#[test]
fn config_only_is_read_only_and_plan_only() {
    let tmp = TmpGuard::new("config_only");
    write_qwen25_7b_config(&tmp.0, false);
    let pre = inspect(&tmp.0, None, true).unwrap();
    assert!(pre.existing_pack_dir.as_os_str().is_empty());
    let cfg = EngineConfig {
        tp_size: 1,
        max_context: 4096,
        ..Default::default()
    };
    let plan = resolve_preflight_plan(&pre, cfg, None, &full_mesh_v100s(1)).unwrap();
    assert!(plan.exl3_partition.is_none());
    assert!(inspect(&tmp.0, None, false).is_err());
    assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 1);

    write_v41_config(&tmp.0);
    assert!(inspect(&tmp.0, None, true).is_ok());
    for marker in [
        "stage_info.json",
        "pack_meta.json",
        "exl3_moe_plan.json",
        "rank0.1cw",
    ] {
        let path = tmp.0.join(marker);
        fs::write(&path, "{}").unwrap();
        assert!(inspect(&tmp.0, None, true).is_err(), "{marker}");
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn incomplete_stage_is_not_a_stock_estimate_even_with_safetensors() {
    let tmp = TmpGuard::new("partial_stage");
    write_v41_config(&tmp.0);
    let shard = tmp.0.join("model.safetensors");
    write_min_st(
        &shard,
        &[("layers.0.ffn.shared_experts.w1.weight", vec![1])],
    );
    let stage = tmp.0.join("stage_info.json");
    fs::write(&stage, r#"{"routed_layout":"exl3_mul1_v1"}"#).unwrap();
    for plan_only in [true, false] {
        let err = inspect(&tmp.0, None, plan_only).err().unwrap().to_string();
        assert!(
            err.contains("stage_info.json") && err.contains(".1cw"),
            "{err}"
        );
    }
    assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 3);
    // A stock rank remains eligible for the regular header checks.
    fs::write(stage, "{}").unwrap();
    write_dummy_1cw(&tmp.0.join("rank0.1cw"), 0, 1);
    for plan_only in [true, false] {
        let pre = inspect(&tmp.0, None, plan_only).unwrap();
        assert_eq!(pre.existing_pack_dir, tmp.0);
        assert!(!pre.estimate_before_pack);
    }
}

#[test]
fn only_routed_exl3_or_a_plan_defers_runtime_and_requires_a_pack_for_plan() {
    let tmp = TmpGuard::new("exl3_source");
    write_v41_config(&tmp.0);
    let shard = tmp.0.join("model.safetensors");
    write_min_st(
        &shard,
        &[
            ("mtp.0.ffn.experts.0.w1.trellis", vec![1]),
            ("layers.0.ffn.shared_experts.w1.suh", vec![1]),
        ],
    );
    for plan_only in [true, false] {
        assert!(
            inspect(&tmp.0, None, plan_only)
                .unwrap()
                .estimate_before_pack
        );
    }
    let stock = TmpGuard::new("stock_pack");
    write_dummy_1cw(&stock.0.join("rank0.1cw"), 0, 1);
    let marker = tmp.0.join("exl3_moe_plan.json");
    fs::write(&marker, "{}").unwrap();
    for by_plan in [true, false] {
        if !by_plan {
            fs::remove_file(&marker).unwrap();
            write_min_st(&shard, &[("layers.0.ffn.experts.0.w1.trellis", vec![1])]);
        }
        for path in [&tmp.0, &shard] {
            let err = inspect(path, None, true).err().unwrap().to_string();
            assert!(err.contains("EXL3") && err.contains("--pack-dir"), "{err}");
            assert!(!inspect(path, None, false).unwrap().estimate_before_pack);
        }
        for plan_only in [true, false] {
            let err = inspect(&tmp.0, Some(&stock.0), plan_only)
                .err()
                .unwrap()
                .to_string();
            assert!(err.contains("EXL3"), "{err}");
        }
        assert_eq!(
            fs::read_dir(&tmp.0).unwrap().count(),
            if by_plan { 3 } else { 2 }
        );
    }
    fs::write(shard, b"bad header").unwrap();
    assert!(inspect(&tmp.0, None, true).is_err());
}

// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::onecw_writer::TempFileGuard;

#[test]
fn embedded_and_standalone_counts_do_not_confuse_backbone_and_draft() {
    let mut full = json!({"text_config": {
        "num_hidden_layers": 40, "n_routed_experts": 384, "num_experts_per_tok": 6,
        "num_nextn_predict_layers": 3, "dspark_n_routed_experts": 128,
        "dspark_target_layer_ids": [37, 38, 39], "dspark_num_experts_per_tok": 3
    }});
    let standalone = json!({"num_hidden_layers": 3, "n_routed_experts": 128});
    for cfg in [&full, &full["text_config"], &standalone] {
        assert_eq!(draft_counts(cfg).unwrap(), (3, 128));
        check_config(cfg).unwrap();
    }
    for (field, bad) in [
        ("num_nextn_predict_layers", 4),
        ("dspark_n_routed_experts", 384),
        ("dspark_num_experts_per_tok", 6),
        ("dspark_markov_rank", 128),
        ("dspark_block_size", 7),
        ("hidden_size", 2048),
        ("vocab_size", 128000),
    ] {
        let mut wrong = full.clone();
        wrong["text_config"][field] = json!(bad);
        assert!(check_config(&wrong).is_err(), "accepted {field}={bad}");
    }
    full["quantization_config"] = json!({"expert_dtype": "nvfp4"});
    assert!(check_config(&full).is_err());
}

// Only construct sparse headers. No materialized expert payload or 1214 pack.
fn expert_headers(bad: Option<(&str, &str, [usize; 2])>) -> (TempFileGuard, Store) {
    static ID: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "dspark_header_{}_{}.safetensors",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::create_new(&path).unwrap();
    let guard = TempFileGuard::new(path);
    let mut header = json!({});
    let mut bytes = 0usize;
    let mut add = |key: String, dt: &str, dims: [usize; 2]| {
        let (dt, dims) = match bad {
            Some((name, ty, shape)) if name == key => (ty, shape),
            _ => (dt, dims),
        };
        let start = bytes;
        bytes += dims[0] * dims[1] * Dtype::from_st_str(dt).unwrap().elem_bytes();
        header[key] = json!({"dtype":dt, "shape":dims, "data_offsets":[start, bytes]});
    };
    for p in [1, 3, 2] {
        let dims = |width| if p == 2 { (H, width) } else { (width, H) };
        let (n, k) = dims(128);
        let base = format!("mtp.0.ffn.shared_experts.w{p}");
        add(format!("{base}.weight"), "F8_E4M3", [n, k]);
        add(format!("{base}.scale"), "F8_E8M0", [n / 32, k / 32]);
        let (n, k) = dims(256);
        for e in 0..128 {
            let base = format!("mtp.0.ffn.experts.{e}.w{p}");
            add(format!("{base}.weight"), "I8", [n, k / 2]);
            add(format!("{base}.scale"), "F8_E8M0", [n, k / 32]);
        }
    }
    let raw = serde_json::to_vec(&header).unwrap();
    file.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&raw).unwrap();
    file.set_len((8 + raw.len() + bytes) as u64).unwrap();
    let store = Store::open_exl3(guard.path()).unwrap();
    (guard, store)
}

#[test]
fn pp1_requires_source_and_tp4_draft_widths_are_independent() {
    let (_guard, store) = expert_headers(None);
    let opts = Dsv41PackOptions {
        pp_size: 2,
        pp_stage: 1,
        tp_size: 4,
        ..Default::default()
    };
    let cfg = json!({"num_hidden_layers":40, "moe_intermediate_size":2304});
    let dir = Path::new(".");
    assert!(StageDraft::prepare(dir, &cfg, &store, &opts, true).is_err());
    assert!(
        StageDraft::prepare(dir, &cfg, &store, &opts, false)
            .unwrap()
            .is_none()
    );
    for tp in [1, 2, 4] {
        check_experts(&store, &cfg, "mtp.0.ffn", tp).unwrap();
    }
    // Divisible by 32*TP, but would emit 4672 W13 rows per rank (limit 4608).
    let (_wide, wide) =
        expert_headers(Some(("mtp.0.ffn.experts.0.w1.weight", "I8", [9344, H / 2])));
    assert!(
        check_experts(&wide, &cfg, "mtp.0.ffn", 4)
            .unwrap_err()
            .to_string()
            .contains("exceeds DSpark")
    );
    for bad in [
        ("mtp.0.ffn.experts.127.w2.scale", "F32", [H, 8]),
        ("mtp.0.ffn.experts.127.w2.scale", "F8_E8M0", [H, 7]),
        ("mtp.0.ffn.experts.27.w3.weight", "F8_E4M3", [256, H / 2]),
        ("mtp.0.ffn.experts.1.w1.scale", "F8_E8M0", [128, H / 16]),
        ("mtp.0.ffn.shared_experts.w3.scale", "F8_E8M0", [4, H / 16]),
    ] {
        let (_guard, store) = expert_headers(Some(bad));
        assert!(
            check_experts(&store, &cfg, "mtp.0.ffn", 4).is_err(),
            "accepted {bad:?}"
        );
    }
}

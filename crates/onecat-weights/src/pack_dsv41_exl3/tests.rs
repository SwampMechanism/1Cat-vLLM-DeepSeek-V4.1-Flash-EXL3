// SPDX-License-Identifier: Apache-2.0

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use super::*;
use crate::{
    Dsv41PackOptions, HfPackOptions, ONECW_VERSION, OnecwFile, PackCacheKey,
    pack_deepseek_v41_stage, pack_hf_safetensors_with_options,
};

const H: usize = 128;
const I: usize = 2304;
const E: usize = 5;
const MIA: [usize; E] = [32, 40, 48, 64, 80];
const LEGACY: [usize; E] = [32, 48, 64, 80, 80];
const FILE: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("exl3_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Source {
    header: Value,
    data: Vec<u8>,
}

fn scale(e: usize, proj: usize, v: bool, i: usize) -> [u8; 2] {
    let word = 1 + i + 2500 * (proj + 4 * usize::from(v)) + 100 * e;
    (word as u16).to_le_bytes()
}

impl Source {
    fn add(&mut self, key: &str, dt: &str, shape: &[usize], bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        self.header[key] = json!({
            "dtype": dt, "shape": shape, "data_offsets": [start, self.data.len()]
        });
    }

    fn dense(&mut self, l: usize) {
        let lp = format!("layers.{l}");
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
        ] {
            self.add(&format!("{lp}.{suffix}"), "BF16", &[H], &[0; H * 2]);
        }
        for hc in ["hc_attn", "hc_ffn"] {
            self.add(&format!("{lp}.{hc}_fn"), "BF16", &[24, H], &[0; 48 * H]);
            self.add(&format!("{lp}.{hc}_base"), "F32", &[24], &[0; 96]);
            self.add(&format!("{lp}.{hc}_scale"), "F32", &[3], &[0; 12]);
        }
        self.add(&format!("{lp}.attn.attn_sink"), "F32", &[8], &[0; 32]);
        self.add(
            &format!("{lp}.ffn.gate.weight"),
            "BF16",
            &[E, H],
            &[0; E * H * 2],
        );
        self.add(&format!("{lp}.ffn.gate.bias"), "F32", &[E], &[0; E * 4]);
        for (name, r, c) in [
            ("attn.wq_a", H, H),
            ("attn.wkv", H, H),
            ("attn.wq_b", 256, H),
            ("attn.wo_a", 256, H),
            ("attn.wo_b", H, 256),
            ("ffn.shared_experts.w1", I, H),
            ("ffn.shared_experts.w3", I, H),
            ("ffn.shared_experts.w2", H, I),
        ] {
            self.add(
                &format!("{lp}.{name}.weight"),
                "F8_E4M3",
                &[r, c],
                &vec![0x38; r * c],
            );
            self.add(
                &format!("{lp}.{name}.scale"),
                "F8_E8M0",
                &[r / 32, c / 32],
                &vec![127; r * c / 1024],
            );
        }
    }

    fn new(layers: usize, widths: [usize; E]) -> Self {
        let mut src = Self {
            header: json!({
                "__metadata__": {"format":"pt", "codebook":"mul1", "tile_layout":"stock"}
            }),
            data: Vec::new(),
        };
        src.add("embed.weight", "BF16", &[8, H], &[0; 16 * H]);
        src.add("norm.weight", "BF16", &[H], &[0; H * 2]);
        src.add("head.weight", "BF16", &[8, H], &[0; 16 * H]);
        // Not a backbone expert. The DSpark key must not affect detection or counts.
        src.add("mtp.0.ffn.experts.0.w1.weight", "I8", &[1], &[0]);
        for l in 0..layers {
            src.dense(l);
            for (e, w) in widths.into_iter().enumerate() {
                for p in [1, 2, 3] {
                    let base = format!("layers.{l}.ffn.experts.{e}.w{p}");
                    let (input, output) = if p == 2 { (I, H) } else { (H, I) };
                    let trellis: Vec<u8> = (0..input / 16 * (output / 16) * w)
                        .flat_map(|j| ((j * 31 + p * 97 + e * 17 + l) as u16).to_le_bytes())
                        .collect();
                    src.add(
                        &format!("{base}.trellis"),
                        "I16",
                        &[input / 16, output / 16, w],
                        &trellis,
                    );
                    for (name, v, n) in [("suh", false, input), ("svh", true, output)] {
                        let bytes: Vec<_> = (0..n).flat_map(|i| scale(e, p, v, i)).collect();
                        src.add(&format!("{base}.{name}"), "F16", &[n], &bytes);
                    }
                    src.add(
                        &format!("{base}.mul1"),
                        "I32",
                        &[],
                        &[0x2d, 0xd1, 0xdc, 0x83],
                    );
                }
            }
        }
        src
    }

    fn write(&self, dir: &Path, layers: usize) {
        let config = json!({
            "architectures":["DeepseekV41ForCausalLM"], "model_type":"deepseek_v41",
            "quantization_config":{"quant_method":"fp8", "expert_dtype":"fp4"},
            "text_config":{"model_type":"deepseek_v41_text", "num_hidden_layers":layers,
                "hidden_size":H, "moe_intermediate_size":I, "n_routed_experts":E,
                "dspark_n_routed_experts":128, "num_attention_heads":8}
        });
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let mut f = File::create(dir.join(FILE)).unwrap();
        let raw = serde_json::to_vec(&self.header).unwrap();
        f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&raw).unwrap();
        f.write_all(&self.data).unwrap();
    }

    fn index(&self) -> Value {
        let mut index = json!({"weight_map":{}});
        for name in self.header.as_object().unwrap().keys() {
            if name != "__metadata__" {
                index["weight_map"][name] = json!(FILE);
            }
        }
        index
    }
}

fn digit_plan() -> Value {
    json!({"format":"exl3_moe_plan", "version":1, "codebook":"mul1", "num_layers":1,
        "num_experts":E, "hidden_size":H, "moe_intermediate_size":I,
        "layers":{"0":{"k":"23455"}}, "summary":{"bpw":3.8}})
}

fn check_rank(path: &Path, l: usize, widths: [usize; E], channels: Range<usize>, owned: &[usize]) {
    let f = OnecwFile::open(path).unwrap();
    let base = format!("layers.{l}.ffn.experts");
    assert!(!f.has_tensor(&format!("{base}.w13.weight")));
    let read = |name: &str, dtype: &str, shape: &[i64]| {
        let key = format!("{base}.exl3.{name}");
        let tm = f.tensor(&key).unwrap();
        assert_eq!(tm.layout, "exl3_mul1_v1");
        assert_eq!(tm.dtype, dtype);
        assert_eq!(tm.shape, shape);
        assert!(!tm.replicated);
        tm.parse_dtype().unwrap();
        tm.parse_layout().unwrap();
        f.read_tensor_bytes(&key).unwrap().unwrap()
    };
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    let mut meta = [0u32; E * 4];
    for (row, &e) in owned.iter().enumerate() {
        let w = widths[e];
        meta[e * 4] = (codes.len() / 4) as u32;
        meta[e * 4 + 1] = row as u32;
        meta[e * 4 + 2] = (w / 8) as u32;
        for p in [1, 3, 2] {
            let (inputs, outputs, full_out) = if p == 2 {
                (channels.clone(), 0..H, H)
            } else {
                (0..H, channels.clone(), I)
            };
            // Coordinate oracle independent of the packer's byte strides.
            for strip in outputs.start / 32..outputs.end / 32 {
                for a in inputs.start / 16..inputs.end / 16 {
                    for half in 0..2 {
                        for pos in 0..w {
                            let j = (a * (full_out / 16) + 2 * strip + half) * w + pos;
                            codes.extend(((j * 31 + p * 97 + e * 17 + l) as u16).to_le_bytes());
                        }
                    }
                }
            }
        }
        for (p, v) in [
            (1, false),
            (3, false),
            (1, true),
            (3, true),
            (2, false),
            (2, true),
        ] {
            let range = if (p == 2) == v {
                0..H
            } else {
                channels.clone()
            };
            scales.extend(range.flat_map(|i| scale(e, p, v, i)));
        }
    }
    let meta: Vec<_> = meta.into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(read("meta", "uint32", &[E as i64, 4]), meta);
    let shape = [owned.len() as i64, (3 * (H + channels.len())) as i64];
    assert!(read("scales", "fp16", &shape) == scales);
    assert!(read("codes", "uint8", &[codes.len() as i64]) == codes);
}

#[test]
fn inferred_mia_half_bits_all_tp_global_rotation_and_dedup() {
    let tmp = Temp::new();
    let mut src = Source::new(2, MIA);
    // Torch-style bank without encoder-specific tile or codebook metadata.
    src.header["__metadata__"] = json!({"format":"pt"});
    src.write(&tmp.0, 2);
    fs::write(tmp.0.join(INDEX), src.index().to_string()).unwrap();
    for path in [tmp.0.clone(), tmp.0.join(INDEX), tmp.0.join(FILE)] {
        assert!(crate::is_exl3_source(&path).unwrap());
    }
    for tp in [1, 2, 4, 8] {
        let out = tmp.0.join(format!("tp{tp}"));
        let opts = HfPackOptions {
            tp_size: tp,
            pp_size: 2,
            pp_stage: 1,
            ..Default::default()
        };
        let summary = pack_hf_safetensors_with_options(&tmp.0.join(INDEX), &out, &opts).unwrap();
        assert_eq!(summary.model_arch, "DeepseekV41ForCausalLM");
        let mut start = 0;
        let mut max_arena = 0;
        for r in 0..tp {
            let n = match tp {
                1 => 2304,
                2 => 1152,
                4 => [512, 640, 640, 512][r],
                _ => [256, 384, 384, 256, 256, 256, 256, 256][r],
            };
            let path = out.join(format!("rank{r}.1cw"));
            check_rank(&path, 1, MIA, start..start + n, &[0, 1, 2, 3, 4]);
            let f = OnecwFile::open(&path).unwrap();
            assert_eq!(
                f.read_tensor_bytes("norm.weight").unwrap().is_none(),
                r != 0
            );
            assert!(!f.has_tensor("layers.0.ffn.experts.exl3.codes"));
            max_arena = max_arena.max(f.manifest().arena_bytes);
            start += n;
        }
        assert_eq!(summary.arena_bytes, max_arena);
        assert_eq!(start, I);
    }
}

#[test]
fn prepacked_stage_reuses_opaque_banks_and_native_vision_with_release_preflight() {
    let tmp = Temp::new();
    let mut src = Source::new(2, MIA);
    let bias = "layers.0.ffn.gate.bias_vl";
    src.add(bias, "F32", &[E], &[0; 4 * E]);
    src.add("model.visual.norm.weight", "BF16", &[H], &[0; 2 * H]);
    src.write(&tmp.0, 2);
    let out = tmp.0.join("pp0");
    let opts = HfPackOptions {
        tp_size: 4,
        pp_size: 2,
        ..Default::default()
    };
    pack_hf_safetensors_with_options(&tmp.0, &out, &opts).unwrap();
    assert!(crate::is_exl3_stage(&out).unwrap());
    crate::validate_onecw_pack_for_plan(&out, 4, 2).unwrap();
    let path = out.join("rank0.1cw");
    assert!(!crate::is_exl3_source(&path).unwrap());
    let resolve = |options: &HfPackOptions| {
        crate::resolve_or_prepare_pack_dir_with_options(&path, None, None, options)
    };
    assert_eq!(resolve(&opts).unwrap(), out);
    let wrong = HfPackOptions {
        tp_size: 2,
        ..opts.clone()
    };
    assert!(resolve(&wrong).unwrap_err().to_string().contains("--tp 4"));
    let overlay = HfPackOptions {
        dspark_dir: Some(tmp.0.clone()),
        ..opts
    };
    assert!(
        resolve(&overlay)
            .unwrap_err()
            .to_string()
            .contains("pre-packed .1cw")
    );
    for rank in 0..4 {
        let f = OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
        for (name, dtype) in [(bias, "fp32"), ("visual.norm.weight", "fp16")] {
            let tensor = f.tensor(name).unwrap();
            assert_eq!(tensor.dtype, dtype);
            assert!(tensor.replicated);
            assert_eq!(f.read_tensor_bytes(name).unwrap().is_some(), rank == 0);
        }
        let shared = f
            .tensor("layers.0.ffn.shared_experts.gate_up_proj.weight")
            .unwrap();
        assert_eq!(shared.layout, "fp8_block32");
        let codes = f.tensor("layers.0.ffn.experts.exl3.codes").unwrap();
        assert_eq!(codes.layout, EXL3_MUL1_LAYOUT);
    }
}

#[test]
fn raw_probe_ignores_draft_and_shared_keys_but_defers_to_a_present_plan() {
    let tmp = Temp::new();
    let mut src = Source::new(0, MIA);
    for key in [
        "mtp.0.ffn.experts.0.w1.trellis",
        "layers.0.ffn.shared_experts.w1.suh",
    ] {
        src.add(key, "F16", &[1], &[0; 2]);
    }
    src.write(&tmp.0, 1);
    assert!(!crate::is_exl3_source(&tmp.0).unwrap());
    fs::write(tmp.0.join(PLAN_FILE), digit_plan().to_string()).unwrap();
    assert!(crate::is_exl3_source(&tmp.0).unwrap());
    // This is a routing hint, not permission to publish a malformed bank.
    assert!(
        pack_hf_safetensors_with_options(&tmp.0, &tmp.0.join("out"), &HfPackOptions::default())
            .is_err()
    );
}

#[test]
fn explicit_ep_preserves_inferred_half_bits_and_never_replaces_a_pack() {
    let tmp = Temp::new();
    Source::new(1, MIA).write(&tmp.0, 1);
    let out = tmp.0.join("out");
    let opts = Dsv41PackOptions {
        tp_size: 2,
        pp_size: 1,
        ..Default::default()
    };
    let pack = || crate::pack_deepseek_v41_exl3_ep(&tmp.0, &out, &opts);
    pack().unwrap();
    // K5 + K2.5 vs K4 + K3 + K2, ordered locally by global ID.
    check_rank(&out.join("rank0.1cw"), 0, MIA, 0..I, &[1, 4]);
    check_rank(&out.join("rank1.1cw"), 0, MIA, 0..I, &[0, 2, 3]);
    assert!(pack().is_err());
    assert!(!out.join(".exl3-packing").exists());
    assert!(!tmp.0.join(PLAN_FILE).exists());
}

#[test]
fn digit_five_is_k5_and_ep_uses_stable_whole_experts() {
    let tmp = Temp::new();
    Source::new(1, LEGACY).write(&tmp.0, 1);
    let mut plan = digit_plan();
    plan["onecat_placement"] = json!("ep");
    fs::write(tmp.0.join(PLAN_FILE), plan.to_string()).unwrap();
    let out = tmp.0.join("out");
    let opts = Dsv41PackOptions {
        tp_size: 2,
        pp_size: 1,
        checksum: true,
        ..Default::default()
    };
    pack_deepseek_v41_stage(&tmp.0, &out, &opts).unwrap();
    check_rank(&out.join("rank0.1cw"), 0, LEGACY, 0..I, &[2, 3]);
    check_rank(&out.join("rank1.1cw"), 0, LEGACY, 0..I, &[0, 1, 4]);
}

#[test]
fn plan_is_authoritative_and_part_of_directory_and_file_cache_keys() {
    let tmp = Temp::new();
    let src = Source::new(1, MIA);
    src.write(&tmp.0, 1);
    fs::write(tmp.0.join(INDEX), src.index().to_string()).unwrap();
    let key = |path: PathBuf| {
        PackCacheKey {
            model_path: path,
            tp_size: 1,
            pp_size: 1,
            pp_stage: 0,
            quant_tag: "test".into(),
            format_version: ONECW_VERSION,
        }
        .fingerprint()
        .unwrap()
    };
    let path = tmp.0.join(PLAN_FILE);
    let keys = || {
        [
            key(tmp.0.clone()),
            key(tmp.0.join(FILE)),
            key(tmp.0.join(INDEX)),
        ]
    };
    let inferred = keys();
    let mut plan = digit_plan();
    plan["onecat_placement"] = json!("tp");
    fs::write(&path, plan.to_string()).unwrap();
    let tp = keys();
    plan["onecat_placement"] = json!("ep");
    fs::write(&path, plan.to_string()).unwrap();
    let ep = keys();
    for i in 0..3 {
        assert_ne!(inferred[i], tp[i]);
        assert_ne!(tp[i], ep[i]);
    }
    let cfg = Geometry {
        layers: 1,
        experts: E,
        hidden: H,
        inter: I,
    };
    for (field, bad) in [
        ("codebook", json!("other")),
        ("version", json!(2)),
        ("onecat_placement", json!("auto")),
        ("num_experts", json!(4)),
        ("layers", json!({"1":{"k":"23455"}})),
        ("layers", json!({"0":{"k":"2345"}})),
        ("layers", json!({"0":{"k":"2.534"}})),
        ("layers", json!({"0":["23455"]})),
        ("layers", json!({"0":{"k":"23455", "extra":1}})),
    ] {
        let mut v = digit_plan();
        v[field] = bad;
        assert!(Plan::from_digits(v.to_string().as_bytes(), cfg).is_err());
    }
    let duplicate = digit_plan()
        .to_string()
        .replace("\"0\":", "\"0\":{\"k\":\"23455\"},\"0\":");
    assert!(Plan::from_digits(duplicate.as_bytes(), cfg).is_err());
    // Legacy digit '5' cannot be used as an alias for W=40.
    plan["layers"]["0"]["k"] = json!("25345");
    fs::write(&path, plan.to_string()).unwrap();
    let opts = HfPackOptions {
        tp_size: 1,
        ..Default::default()
    };
    let err = pack_hf_safetensors_with_options(&tmp.0, &tmp.0.join("out"), &opts).unwrap_err();
    assert!(err.to_string().contains("conflicts"));
}

#[test]
fn rejects_malformed_inferred_banks_and_does_not_publish() {
    let tmp = Temp::new();
    let mut src = Source::new(1, MIA);
    let out = tmp.0.join("out");
    let opts = HfPackOptions {
        tp_size: 1,
        ..Default::default()
    };
    let reject = |src: &Source| {
        src.write(&tmp.0, 1);
        assert!(pack_hf_safetensors_with_options(&tmp.0, &out, &opts).is_err());
        assert!(!out.join("rank0.1cw").exists());
        assert!(!out.join("rank0.1cw.tmp").exists());
    };
    reject(&Source::new(1, [32, 56, 48, 64, 80]));
    let base = "layers.0.ffn.experts.1.w3";
    let mut index = src.index();
    index["weight_map"]
        .as_object_mut()
        .unwrap()
        .remove(&format!("{base}.svh"));
    fs::write(tmp.0.join(INDEX), index.to_string()).unwrap();
    reject(&src);
    fs::remove_file(tmp.0.join(INDEX)).unwrap();
    let pristine = src.header.clone();
    for (suffix, field, bad) in [
        ("trellis", "dtype", json!("U16")),
        ("trellis", "shape", json!([144, 8, 40])),
        ("trellis", "shape", json!([8, 120, 48])),
        ("suh", "dtype", json!("BF16")),
        ("svh", "shape", json!([1, I])),
        ("mul1", "shape", json!([1])),
        ("mul1", "data_offsets", json!([0, 4])),
    ] {
        src.header[format!("{base}.{suffix}")][field] = bad;
        reject(&src);
        src.header = pristine.clone();
    }
    src.header["__metadata__"]["tile_layout"] = json!("strip_major");
    reject(&src);
    src.header = pristine;
    let last = "layers.0.ffn.experts.4.w2";
    for (suffix, value) in [("mul1", 0u16), ("suh", 0x7e00), ("svh", 0xfc00)] {
        let start = src.header[format!("{last}.{suffix}")]["data_offsets"][0]
            .as_u64()
            .unwrap() as usize;
        let original = src.data[start..start + 2].to_vec();
        src.data[start..start + 2].copy_from_slice(&value.to_le_bytes());
        reject(&src);
        src.data[start..start + 2].copy_from_slice(&original);
    }
    let off = src.header[format!("{last}.suh")]["data_offsets"][0]
        .as_u64()
        .unwrap() as usize;
    src.data[off..off + 2 * I].fill(0);
    reject(&src);
}

#[test]
fn reader_rejects_bad_offsets_even_without_checksums() {
    let tmp = Temp::new();
    Source::new(1, MIA).write(&tmp.0, 1);
    let out = tmp.0.join("out");
    let opts = HfPackOptions {
        tp_size: 1,
        ..Default::default()
    };
    pack_hf_safetensors_with_options(&tmp.0, &out, &opts).unwrap();
    crate::WeightArena::validate_pack(&out, 1, 1, 0).unwrap();
    let path = out.join("rank0.1cw");
    let f = OnecwFile::open(&path).unwrap();
    let tm = f.tensor("layers.0.ffn.experts.exl3.meta").unwrap();
    assert_eq!(tm.fnv64, 0);
    let offset = f.header().data_offset + tm.offset + 16;
    let mut meta = f.read_tensor_bytes(&tm.name).unwrap().unwrap();
    let codes = f.tensor("layers.0.ffn.experts.exl3.codes").unwrap().nbytes;
    let scales = f.tensor("layers.0.ffn.experts.exl3.scales").unwrap().nbytes;
    assert!(validate_exl3_mul1_v1(&meta, codes - 4, scales, E, H, I).is_err());
    assert!(validate_exl3_mul1_v1(&meta, codes, scales + 2, E, H, I).is_err());
    for (index, bad) in [(16, 1), (20, 0), (24, 7), (28, 1)] {
        let old = meta[index];
        meta[index] = bad;
        assert!(validate_exl3_mul1_v1(&meta, codes, scales, E, H, I).is_err());
        meta[index] = old;
    }
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .write_all_at(&[0; 4], offset)
        .unwrap();
    assert!(OnecwFile::open(&path).is_err());
    assert!(crate::WeightArena::validate_pack(&out, 1, 1, 0).is_err());
}

#[test]
fn exl3_draft_stays_in_final_stage_and_missing_cached_rank_is_rebuilt() {
    let tmp = Temp::new();
    let src = Source::new(2, MIA);
    src.write(&tmp.0, 2);
    let draft = tmp.0.join("draft");
    fs::create_dir(&draft).unwrap();
    let mut d = Source {
        header: json!({}),
        data: Vec::new(),
    };
    d.dense(0);
    d.header = Value::Object(
        d.header
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.replace("layers.0.", "mtp.0."), v.clone()))
            .collect(),
    );
    // Deliberately different embedding: the drafter must use the target's zeros.
    d.add("embed.weight", "BF16", &[8, H], &[1; 16 * H]);
    d.add(
        "mtp.0.main_proj.weight",
        "F8_E4M3",
        &[H, 3 * H],
        &[0; 3 * H * H],
    );
    d.add("mtp.0.main_proj.scale", "F8_E8M0", &[4, 12], &[127; 48]);
    for name in ["main_norm", "norm"] {
        d.add(&format!("mtp.0.{name}.weight"), "BF16", &[H], &[0; 2 * H]);
    }
    for name in ["embed", "head"] {
        d.add(
            &format!("mtp.0.markov_head.{name}.weight"),
            "BF16",
            &[8, 16],
            &[0; 256],
        );
    }
    for e in 0..E {
        for p in [1, 3, 2] {
            let base = format!("mtp.0.ffn.experts.{e}.w{p}");
            let (n, k) = if p == 2 { (H, 256) } else { (256, H) };
            d.add(
                &format!("{base}.weight"),
                "I8",
                &[n, k / 2],
                &vec![0; n * k / 2],
            );
            d.add(
                &format!("{base}.scale"),
                "F8_E8M0",
                &[n, k / 32],
                &vec![127; n * k / 32],
            );
        }
    }
    d.write(&draft, 40);
    let config = json!({"text_config": {"num_hidden_layers": 40, "n_routed_experts": 384,
        "num_nextn_predict_layers": 1, "dspark_n_routed_experts": E}});
    fs::write(draft.join("config.json"), config.to_string()).unwrap();
    let mut opts = HfPackOptions {
        tp_size: 4,
        pp_size: 2,
        dspark_dir: Some(draft.clone()),
        ..Default::default()
    };
    let first = tmp.0.join("pp0");
    let last = tmp.0.join("pp1");
    let s0 = pack_hf_safetensors_with_options(&tmp.0, &first, &opts).unwrap();
    assert!(!s0.has_mtp && !first.join("dsv41_dspark").exists());
    opts.pp_stage = 1;
    let s1 = pack_hf_safetensors_with_options(&tmp.0, &last, &opts).unwrap();
    assert!(s1.has_mtp && !tmp.0.join("dsv41_dspark").exists());
    let nested = last.join("dsv41_dspark");
    let f = OnecwFile::open(&nested.join("rank0.1cw")).unwrap();
    assert_eq!(
        f.read_tensor_bytes("embed_tokens.weight").unwrap().unwrap(),
        vec![0; 16 * H]
    );
    assert_eq!(crate::paired_dspark_dir(&last, None, 4).unwrap(), nested);
    let alternate = tmp.0.join("alternate");
    pack_hf_safetensors_with_options(&tmp.0, &alternate, &opts).unwrap();
    // Exact same shapes, source and checksum policy, but a different publication.
    assert!(crate::paired_dspark_dir(&alternate, Some(&nested), 4).is_err());
    let sibling = tmp.0.join("dsv41_dspark");
    fs::rename(&nested, &sibling).unwrap();
    assert!(crate::paired_dspark_dir(&last, None, 4).is_err());
    assert_eq!(
        crate::paired_dspark_dir(&last, Some(&sibling), 4).unwrap(),
        sibling
    );
    fs::rename(&sibling, &nested).unwrap();
    let bytes: u64 = [last, nested]
        .iter()
        .flat_map(|dir| {
            (0..4).map(move |r| {
                fs::metadata(dir.join(format!("rank{r}.1cw")))
                    .unwrap()
                    .len()
            })
        })
        .sum();
    assert_eq!(s1.total_disk_bytes, bytes);

    // Reuse those same tensors as an indexed, embedded draft for auto-pack.
    // The index owns both the target embedding and the real (not dummy) W1.
    fs::rename(draft.join(FILE), tmp.0.join("mtp.safetensors")).unwrap();
    let mut index = src.index();
    for key in d
        .header
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| k.starts_with("mtp."))
    {
        index["weight_map"][key] = json!("mtp.safetensors");
    }
    fs::write(tmp.0.join(INDEX), index.to_string()).unwrap();
    let path = tmp.0.join("config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    config["text_config"]["num_nextn_predict_layers"] = json!(1);
    config["text_config"]["dspark_n_routed_experts"] = json!(E);
    fs::write(path, config.to_string()).unwrap();
    opts.dspark_dir = Some(tmp.0.clone());
    let cache = tmp.0.join("cache");
    let resolve = || {
        crate::resolve_or_prepare_pack_dir_with_options(&tmp.0, None, Some(&cache), &opts).unwrap()
    };
    let hit = resolve();
    let missing = hit.join("dsv41_dspark/rank3.1cw");
    fs::remove_file(&missing).unwrap();
    assert_eq!(resolve(), hit);
    assert!(missing.is_file() && !cache.join("dsv41_dspark").exists());
}

#[test]
fn full_1214_lengths_cross_four_gib_and_rotation_wraps() {
    let g = FLASH_1214;
    let widths = vec![6; g.experts];
    let tp1 = shards(g, &widths, 1, 0, false).unwrap();
    assert_eq!(tp1[0].code_bytes, 5_096_079_360);
    let owned = validate_exl3_mul1_v1(
        &tp1[0].meta,
        tp1[0].code_bytes,
        384 * 6 * (5120 + 2304),
        384,
        5120,
        2304,
    )
    .unwrap();
    assert_eq!(owned, 384);
    for tp in [1, 2, 4, 8] {
        let mut totals = vec![0; tp];
        for layer in 0..40 {
            let ranks = shards(g, &widths, tp, layer, false).unwrap();
            assert_eq!(
                ranks.iter().map(|s| s.code_bytes).sum::<u64>(),
                tp1[0].code_bytes
            );
            for (total, shard) in totals.iter_mut().zip(&ranks) {
                *total += shard.channels.len();
            }
        }
        assert_eq!(totals, vec![40 * I / tp; tp]);
    }
    assert!(exl3_tp_slice(576, 4, 0, 0).is_err());
    assert!(exl3_tp_slice(I, 3, 0, 0).is_err());
    assert!(exl3_tp_slice(I, 8, 8, 0).is_err());
}

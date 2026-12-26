// SPDX-License-Identifier: Apache-2.0
//! EXL3 admission. A present v1 digit plan is authoritative; never fall back
//! to inspecting widths when the plan is unreadable or disagrees with a bank.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::Value;

use super::EpProfile;
use super::placement::StagePlacement;
use crate::exl3::expert_bytes;
use crate::st_reader::{RawSafetensorsStore, RawStDtype, UniqueMap, is_routed};

pub(crate) const PLAN_FILE: &str = "exl3_moe_plan.json";

pub(crate) fn plan_bytes(dir: &Path) -> Result<Option<Vec<u8>>> {
    let path = dir.join(PLAN_FILE);
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
        Ok(_) => (),
    }
    let info = fs::metadata(&path).with_context(|| format!("cannot stat '{}'", path.display()))?;
    ensure!(
        info.is_file() && info.len() <= 1024 * 1024,
        "invalid {PLAN_FILE} file or size"
    );
    let bytes = fs::read(&path).with_context(|| format!("cannot read '{}'", path.display()))?;
    Ok(Some(bytes))
}

#[derive(Clone, Copy, Deserialize)]
pub(super) struct Geometry {
    #[serde(rename = "num_hidden_layers")]
    pub layers: usize,
    #[serde(rename = "n_routed_experts")]
    pub experts: usize,
    #[serde(rename = "hidden_size")]
    pub hidden: usize,
    #[serde(rename = "moe_intermediate_size")]
    pub inter: usize,
}

pub(super) const FLASH_1214: Geometry = Geometry {
    layers: 40,
    experts: 384,
    hidden: 5120,
    inter: 2304,
};

impl Geometry {
    fn check(self) -> Result<()> {
        // Bound all source allocations before any payload reads, including in
        // malformed sparse files. These are the 1214 routed descriptor limits.
        ensure!(
            (1..=FLASH_1214.layers).contains(&self.layers)
                && (1..=FLASH_1214.experts).contains(&self.experts)
                && self.hidden <= FLASH_1214.hidden
                && self.inter <= FLASH_1214.inter,
            "EXL3 geometry outside DeepSeek-V4.1 Flash 1214 bounds"
        );
        expert_bytes(self.hidden, self.inter, 10)?;
        Ok(())
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Placement {
    #[default]
    Tp,
    Ep,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DigitPlan {
    format: String,
    version: u32,
    codebook: String,
    num_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    layers: UniqueMap<UniqueMap<String>>,
    #[serde(default)]
    onecat_placement: Placement,
    #[serde(default, rename = "summary")]
    _summary: Option<serde::de::IgnoredAny>,
}

pub(crate) struct Plan {
    pub(super) geometry: Geometry,
    pub(crate) ep: bool,
    pub(super) profiled: Option<StagePlacement>,
    // Twice the bit width, never raw plan digits. 5 here means 2.5 bits.
    pub(super) rows: Vec<Vec<u8>>,
}

impl Plan {
    /// Fingerprint ordered logical widths, independent of TP rotation or EP.
    /// Each stage inspects the entire source and can compare both schedules.
    pub(crate) fn width_hashes(&self, counts: &[usize]) -> Result<Vec<u64>> {
        let mut first = 0usize;
        let mut hashes = Vec::with_capacity(counts.len());
        for &count in counts {
            let end = first
                .checked_add(count)
                .context("PP layer count overflow")?;
            let rows = self
                .rows
                .get(first..end)
                .context("invalid PP stage range")?;
            hashes.push(crate::fnv1a_64(&rows.concat()));
            first = end;
        }
        ensure!(first == self.rows.len(), "incomplete EXL3 partition");
        Ok(hashes)
    }

    pub(super) fn from_digits(raw: &[u8], g: Geometry) -> Result<Self> {
        ensure!(
            raw.iter().find(|b| !b.is_ascii_whitespace()) == Some(&b'{'),
            "{PLAN_FILE} must be an object"
        );
        let plan: DigitPlan =
            serde_json::from_slice(raw).with_context(|| format!("invalid {PLAN_FILE}"))?;
        ensure!(
            plan.format == "exl3_moe_plan" && plan.version == 1 && plan.codebook == "mul1",
            "{PLAN_FILE}: expected exl3_moe_plan v1 with codebook mul1"
        );
        ensure!(
            plan.num_layers == g.layers
                && plan.layers.0.len() == g.layers
                && plan.num_experts == g.experts
                && plan.hidden_size == g.hidden
                && plan.moe_intermediate_size == g.inter,
            "{PLAN_FILE}: geometry or layer coverage does not match config.json"
        );
        let mut rows = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let k = plan
                .layers
                .0
                .get(&l.to_string())
                .filter(|row| row.0.len() == 1)
                .and_then(|row| row.0.get("k"))
                .with_context(|| format!("{PLAN_FILE}: missing or malformed layer {l}"))?;
            ensure!(
                k.len() == g.experts && k.bytes().all(|b| matches!(b, b'2'..=b'5')),
                "{PLAN_FILE}: layer {l} needs exactly {} integer K2..5 digits (no K2.5 encoding)",
                g.experts
            );
            rows.push(k.bytes().map(|b| (b - b'0') * 2).collect());
        }
        Ok(Self {
            geometry: g,
            ep: matches!(plan.onecat_placement, Placement::Ep),
            profiled: None,
            rows,
        })
    }

    pub(crate) fn open(
        dir: &Path,
        text: &Value,
        stage: std::ops::Range<usize>,
    ) -> Result<(RawSafetensorsStore, Option<Self>)> {
        Self::open_for_pack(dir, text, stage, false, None)
    }

    /// Only the explicit whole-expert pack may supply a separate traffic profile.
    /// No sidecar discovery: auto-pack, TP and standalone banks never opt in.
    pub(crate) fn open_for_pack(
        dir: &Path,
        text: &Value,
        stage: std::ops::Range<usize>,
        force_ep: bool,
        profile: Option<EpProfile<'_>>,
    ) -> Result<(RawSafetensorsStore, Option<Self>)> {
        ensure!(
            profile.is_none() || (force_ep && text["num_experts_per_tok"] == 6),
            "EXL3 Top6 profile requires explicit EP and a top-6 router"
        );
        let raw = plan_bytes(dir)?;
        if raw.is_none() {
            // Do not impose the stricter bank/index rules on stock MXFP4 or MTP.
            let probe = RawSafetensorsStore::open(dir)?;
            if !probe.has_exl3_routed_keys() {
                ensure!(!force_ep, "explicit EP requires routed EXL3 banks");
                return Ok((probe, None));
            }
        }
        let g: Geometry =
            serde_json::from_value(text.clone()).context("invalid EXL3 text config")?;
        g.check()?;
        if g.layers == FLASH_1214.layers && g.hidden == FLASH_1214.hidden {
            validate_flash_schedule(text, g)?;
        }
        ensure!(
            stage.start < stage.end && stage.end <= g.layers,
            "invalid EXL3 PP stage"
        );
        if let Some(top_k) = text.get("num_experts_per_tok") {
            ensure!(
                top_k
                    .as_u64()
                    .is_some_and(|n| (1..=8).contains(&n) && n <= g.experts as u64),
                "invalid EXL3 num_experts_per_tok"
            );
        }
        let digits = raw
            .as_deref()
            .map(|b| Self::from_digits(b, g))
            .transpose()?;
        let store = RawSafetensorsStore::open_exl3(dir)?;
        let count = store.keys().iter().filter(|k| is_routed(k)).count();
        ensure!(
            g.layers * g.experts * 12 == count,
            "missing or extra routed EXL3 keys: found {count}, expected 12 per expert for {} layers x {} experts",
            g.layers,
            g.experts
        );
        let mut rows = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let expected = digits.as_ref().map(|p| p.rows[l].as_slice());
            rows.push(validate_bank(&store, g, l, expected)?);
        }
        if g.layers == FLASH_1214.layers && g.hidden == FLASH_1214.hidden {
            // The index already covers the whole checkpoint. Reject an incompatible
            // second stage before streaming the first hundred GiB of the first one.
            check_flash_headers(&store)?;
            for l in 0..g.layers {
                check_backbone(&store, text, g, l)?;
            }
        } else {
            for l in stage.clone() {
                check_backbone(&store, text, g, l)?;
            }
        }
        let mut plan = Self {
            geometry: g,
            rows,
            ep: force_ep || digits.is_some_and(|p| p.ep),
            profiled: None,
        };
        if let Some(profile) = profile {
            plan.profiled = Some(StagePlacement::prepare(&plan, stage, profile)?);
        }
        Ok((store, Some(plan)))
    }
}

// The runner specializes these constants. Validate the actual text config,
// rather than inferring a schedule from the number of routed records alone.
fn validate_flash_schedule(text: &Value, g: Geometry) -> Result<()> {
    let ratios = text["compress_ratios"]
        .as_array()
        .context("missing compression schedule")?;
    ensure!(
        g.inter == FLASH_1214.inter
            && g.experts == FLASH_1214.experts
            // Match the planner's effective text_config, not root-level fallbacks.
            && text["num_attention_heads"] == 64
            && text["num_key_value_heads"] == 1
            && text["head_dim"] == 512
            && text["num_experts_per_tok"] == 6
            && text["n_shared_experts"] == 1
            && text["scoring_func"] == "sqrtsoftplus"
            && text["norm_topk_prob"] == true
            && text["routed_scaling_factor"] == 1.5
            && text["swiglu_limit"].as_f64() == Some(10.0)
            && text["sliding_window"] == 128
            && text["index_topk"] == 512
            && text["candidate_source_layer_id"] == 20
            && text["candidate_block_size"] == 8
            && text["candidate_topk_blocks"] == 2048
            && text["kv_source_layer_ids"] == serde_json::json!([2, 8, 14, 20])
            && text["index_source_layer_ids"] == serde_json::json!([2, 8, 14, 20, 24, 28, 32, 36])
            && text["engram_layer_ids"] == serde_json::json!([1, 14])
            && text["engram_num_embeddings"] == serde_json::json!([384006168, 384016682])
            && ratios.len() >= 40
            && ratios[..40].iter().enumerate().all(|(l, ratio)| {
                ratio.as_u64()
                    == Some(match l {
                        0..=1 => 0,
                        2..=19 => 2,
                        _ => 1,
                    })
            }),
        "incompatible 1214 router, MLA candidate, compression or Engram configuration"
    );
    Ok(())
}

// Match the native runner's 1214 geometry *before* TP slicing, fusion or
// conversion. FP8 block and scale types are checked by check_backbone.
fn check_flash_headers(store: &RawSafetensorsStore) -> Result<()> {
    let real = |key: &str, dims: &[usize]| -> Result<()> {
        let meta = store
            .meta(key)
            .with_context(|| format!("missing '{key}'"))?;
        ensure!(
            meta.shape == dims
                && matches!(
                    meta.dtype,
                    RawStDtype::F16 | RawStDtype::Bf16 | RawStDtype::F32
                ),
            "expected real-valued 1214 tensor '{key}' {dims:?}, got {:?} {:?}",
            meta.dtype,
            meta.shape
        );
        Ok(())
    };
    for (keys, dims) in [
        (
            ["embed.weight", "model.embed_tokens.weight"],
            &[129280, 5120][..],
        ),
        (["head.weight", "lm_head.weight"], &[129280, 5120][..]),
        (["norm.weight", "model.norm.weight"], &[5120][..]),
    ] {
        let key = store
            .resolve_key(&keys)
            .with_context(|| format!("missing {}", keys[0]))?;
        real(&key, dims)?;
    }
    for l in 0..FLASH_1214.layers {
        let check = |name: &str, dims: &[usize]| real(&format!("layers.{l}.{name}"), dims);
        for (key, width) in [
            ("attn_norm.weight", 5120),
            ("ffn_norm.weight", 5120),
            ("attn.q_norm.weight", 1280),
            ("attn.kv_norm.weight", 512),
            ("attn.attn_sink", 64),
            ("ffn.gate.bias", 384),
        ] {
            check(key, &[width])?;
        }
        check("ffn.gate.weight", &[384, 5120])?;
        for hc in ["hc_attn", "hc_ffn"] {
            check(&format!("{hc}_fn"), &[24, 4 * 5120])?;
            check(&format!("{hc}_base"), &[24])?;
            check(&format!("{hc}_scale"), &[3])?;
        }
        let projection = |key: &str, n, k| {
            require_tensor(
                store,
                &format!("layers.{l}.attn.{key}.weight"),
                RawStDtype::Fp8E4m3,
                &[n, k],
            )
        };
        projection("wq_a", 1280, 5120)?;
        projection("wq_b", 32768, 1280)?;
        projection("wkv", 512, 5120)?;
        projection("wo_a", 8192, 4096)?;
        projection("wo_b", 5120, 8192)?;
        if matches!(l, 2 | 8 | 14 | 20) {
            check("attn.compressor.wkv.weight", &[512, 5120])?;
            check("attn.compressor.norm.weight", &[512])?;
            if l != 20 {
                check("attn.compressor.wgate.weight", &[512, 5120])?;
            }
            check("attn.indexer.wk.weight", &[128, 512])?;
            check("attn.indexer.k_norm.weight", &[128])?;
        }
        if matches!(l, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36) {
            check("attn.indexer.weights_proj.weight", &[32, 5120])?;
            projection("indexer.wq_b", 4096, 1280)?;
        }
    }
    Ok(())
}

fn require_tensor(
    store: &RawSafetensorsStore,
    key: &str,
    dt: RawStDtype,
    shape: &[usize],
) -> Result<()> {
    let m = store
        .meta(key)
        .with_context(|| format!("missing EXL3 tensor '{key}'"))?;
    ensure!(
        m.dtype == dt && m.shape == shape,
        "'{key}': expected {dt:?} {shape:?}, got {:?} {:?}",
        m.dtype,
        m.shape
    );
    Ok(())
}

/// Check *all* companion descriptors before opening any output stream. Marker
/// values and scale payloads are checked during the single streaming read.
pub(super) fn validate_bank(
    store: &RawSafetensorsStore,
    g: Geometry,
    layer: usize,
    planned: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let mut row = Vec::with_capacity(g.experts);
    for e in 0..g.experts {
        let prefix = format!("layers.{layer}.ffn.experts.{e}");
        let key = format!("{prefix}.w1.trellis");
        let w = store
            .meta(&key)
            .with_context(|| format!("missing '{key}'"))?
            .shape
            .get(2)
            .copied();
        let twice = match w {
            Some(32) => 4,
            Some(40) => 5,
            Some(48) => 6,
            Some(64) => 8,
            Some(80) => 10,
            _ => bail!("'{key}': unsupported EXL3 trellis width {w:?}"),
        };
        if let Some(bits) = planned {
            ensure!(
                bits.get(e) == Some(&twice),
                "'{key}' width conflicts with {PLAN_FILE}"
            );
        }
        let words = 8 * usize::from(twice);
        for proj in [1, 3, 2] {
            let base = format!("{prefix}.w{proj}");
            let (k, n) = if proj == 2 {
                (g.inter, g.hidden)
            } else {
                (g.hidden, g.inter)
            };
            require_tensor(
                store,
                &format!("{base}.trellis"),
                RawStDtype::I16,
                &[k / 16, n / 16, words],
            )?;
            require_tensor(store, &format!("{base}.suh"), RawStDtype::F16, &[k])?;
            require_tensor(store, &format!("{base}.svh"), RawStDtype::F16, &[n])?;
            require_tensor(store, &format!("{base}.mul1"), RawStDtype::I32, &[])?;
        }
        row.push(twice);
    }
    Ok(row)
}

// The native FP8 backbone is still required. In particular, a plan-less
// checkpoint with EXL3 *dense* projections is not a native FP8 checkpoint.
fn check_backbone(
    store: &RawSafetensorsStore,
    text: &Value,
    g: Geometry,
    layer: usize,
) -> Result<()> {
    let key = |s: &str| format!("layers.{layer}.{s}");
    let shape = |k: &str| -> Result<&[usize]> {
        store
            .meta(k)
            .map(|m| m.shape.as_slice())
            .with_context(|| format!("missing '{k}' in EXL3 backbone"))
    };
    let check = |name: &str, expected: &[usize]| -> Result<()> {
        let k = key(name);
        ensure!(
            shape(&k)? == expected,
            "invalid '{k}' shape; expected {expected:?}"
        );
        Ok(())
    };
    check("ffn.gate.weight", &[g.experts, g.hidden])?;
    check("ffn.gate.bias", &[g.experts])?;
    if store.has(&key("ffn.gate.bias_vl")) {
        check("ffn.gate.bias_vl", &[g.experts])?;
    }
    ensure!(
        matches!(shape(&key("attn.attn_sink"))?, [n] if *n > 0),
        "invalid attention sink"
    );
    let is_source = |field: &str| {
        text.get(field)
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|l| l.as_u64() == Some(layer as u64)))
    };
    if is_source("kv_source_layer_ids") {
        for suffix in [
            "compressor.wkv",
            "compressor.norm",
            "indexer.wk",
            "indexer.k_norm",
        ] {
            shape(&key(&format!("attn.{suffix}.weight")))?;
        }
        if text["compress_ratios"].get(layer).and_then(Value::as_u64) == Some(2) {
            shape(&key("attn.compressor.wgate.weight"))?;
        }
    }
    let mut linears = vec![
        "attn.wq_a",
        "attn.wkv",
        "attn.wq_b",
        "attn.wo_a",
        "attn.wo_b",
    ];
    if is_source("index_source_layer_ids") || store.has(&key("attn.indexer.wq_b.weight")) {
        linears.push("attn.indexer.wq_b");
        ensure!(
            shape(&key("attn.indexer.weights_proj.weight"))?.len() == 2,
            "invalid indexer projection"
        );
    }
    for name in [
        "ffn.shared_experts.w1",
        "ffn.shared_experts.w3",
        "ffn.shared_experts.w2",
    ] {
        let dims = if name.ends_with("w2") {
            [g.hidden, g.inter]
        } else {
            [g.inter, g.hidden]
        };
        check(&format!("{name}.weight"), &dims)?;
        linears.push(name);
    }
    for name in linears {
        let w = key(&format!("{name}.weight"));
        let s = key(&format!("{name}.scale"));
        let s = if store.has(&s) {
            s
        } else {
            key(&format!("{name}.weight_scale_inv"))
        };
        let &[n, k] = shape(&w)? else {
            bail!("invalid FP8 dimensions for '{w}'");
        };
        ensure!(
            n > 0 && k > 0 && n.is_multiple_of(32) && k.is_multiple_of(32),
            "expected FP8 block-32 geometry for '{w}'"
        );
        require_tensor(store, &w, RawStDtype::Fp8E4m3, &[n, k])?;
        ensure!(
            shape(&s)? == [n / 32, k / 32]
                && store
                    .meta(&s)
                    .is_some_and(|m| matches!(m.dtype, RawStDtype::Fp8E8m0 | RawStDtype::F32)),
            "incompatible block-32 scale '{s}'"
        );
    }
    Ok(())
}

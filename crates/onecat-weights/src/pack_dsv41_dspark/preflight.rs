// SPDX-License-Identifier: Apache-2.0
//! EXL3 stage-local DSpark admission. Keep the exact stores whose headers were checked.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::{SIDECAR, pack_store};
use crate::pack_dsv41::{DsparkPackOptions, Dsv41PackOptions};
use crate::st_reader::{RawSafetensorsStore as Store, RawStDtype as Dtype, RawStMeta};
use crate::{ONECW_RESERVED_PREFIX, ONECW_TENSOR_ALIGN, PackSummary};

const H: usize = 5120;
const VOCAB: usize = 129280;
const REAL: &[Dtype] = &[Dtype::F16, Dtype::Bf16, Dtype::F32];

fn field<'a>(cfg: &'a Value, name: &str) -> Option<&'a Value> {
    cfg.get("text_config")
        .and_then(|t| t.get(name))
        .or_else(|| cfg.get(name))
}

// An embedded draft's num_hidden_layers/n_routed_experts describe the *target*.
// Prefer draft-specific fields across both scopes before standalone defaults.
pub(super) fn draft_counts(cfg: &Value) -> Result<(usize, usize)> {
    let count = |names: &[&str], default| -> Result<usize> {
        let Some(v) = names.iter().find_map(|key| field(cfg, key)) else {
            return Ok(default);
        };
        let n = v
            .as_u64()
            .filter(|&n| n > 0)
            .with_context(|| format!("invalid DSpark count {v} for {names:?}"))?;
        Ok(usize::try_from(n)?)
    };
    Ok((
        count(
            &[
                "num_nextn_predict_layers",
                "dspark_num_hidden_layers",
                "num_hidden_layers",
            ],
            3,
        )?,
        count(
            &["dspark_n_routed_experts", "n_routed_experts", "num_experts"],
            128,
        )?,
    ))
}

pub(crate) struct StageDraft<'a> {
    dir: &'a Path,
    external: Option<Store>,
    backbone: &'a Store,
    embed: String,
    counts: (usize, usize),
    opts: &'a Dsv41PackOptions,
    pub(crate) disk_bytes: u64,
}

impl<'a> StageDraft<'a> {
    pub(crate) fn prepare(
        model_dir: &Path,
        config: &Value,
        backbone: &'a Store,
        opts: &'a Dsv41PackOptions,
        flash: bool,
    ) -> Result<Option<Self>> {
        let Some(dir) = opts.dspark_dir.as_deref() else {
            ensure!(
                !flash || (opts.pp_size, opts.tp_size) != (2, 4),
                "1214 EXL3 PP2 TP4 requires --dspark-dir on PP1 (may be the 1214 checkpoint itself)"
            );
            return Ok(None);
        };
        let external = (dir != model_dir)
            .then(|| Store::open_exl3(dir))
            .transpose()?;
        let store = external.as_ref().unwrap_or(backbone);
        let external_config = if external.is_some() {
            Some(serde_json::from_slice(&fs::read(dir.join("config.json"))?)?)
        } else {
            None
        };
        let cfg = external_config.as_ref().unwrap_or(config);
        let counts = draft_counts(cfg)?;
        let embed = backbone
            .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
            .context("DSpark requires the paired backbone embedding")?;
        let embedding = backbone
            .meta(&embed)
            .context("missing backbone embedding")?;
        if flash {
            ensure!(
                counts == (3, 128),
                "1214 DSpark5 needs 3 MTP layers and 128 experts, got {counts:?}"
            );
            ensure!(
                opts.tp_size == 1 || opts.shard_lm_head,
                "DSpark5 needs a vocabulary-sharded target head"
            );
            check_config(config)?;
            if let Some(dedicated) = &external_config {
                check_config(dedicated)?;
            }
            tensor(backbone, &embed, &[VOCAB, H], REAL)?;
            check_headers(store, cfg, opts.tp_size)?;
        }
        let disk_bytes = budget(dir, store, embedding, opts)?;
        Ok(Some(Self {
            dir,
            external,
            backbone,
            embed,
            counts,
            opts,
            disk_bytes,
        }))
    }

    pub(crate) fn pack(self, out_dir: &Path, generation: u64) -> Result<PackSummary> {
        let out = out_dir.join(SIDECAR);
        fs::create_dir(&out)?;
        pack_store(
            self.dir,
            &out,
            &DsparkPackOptions {
                tp_size: self.opts.tp_size,
                embed_from: None,
                dedup_replicated: self.opts.dedup_replicated,
                checksum: self.opts.checksum,
                skip_verify: self.opts.skip_verify,
            },
            self.external.as_ref().unwrap_or(self.backbone),
            self.counts,
            Some((self.backbone, &self.embed, generation)),
        )
    }
}

// Standalone exports may omit target metadata. Reject contradictory declarations
// in either scope; actual shapes and layer/expert coverage are always mandatory.
fn check_config(cfg: &Value) -> Result<()> {
    let embedded = field(cfg, "num_hidden_layers").and_then(Value::as_u64) == Some(40);
    for scope in [Some(cfg), cfg.get("text_config")].into_iter().flatten() {
        ensure!(scope.is_object(), "invalid DSpark config object");
        for (key, expected) in [
            ("num_hidden_layers", if embedded { 40 } else { 3 }),
            ("n_routed_experts", if embedded { 384 } else { 128 }),
            ("num_experts", if embedded { 384 } else { 128 }),
            ("num_experts_per_tok", if embedded { 6 } else { 3 }),
            ("num_nextn_predict_layers", 3),
            ("dspark_num_hidden_layers", 3),
            ("dspark_n_routed_experts", 128),
            ("dspark_num_experts_per_tok", 3),
            ("dspark_block_size", 5),
            ("dspark_noise_token_id", 128799),
            ("dspark_markov_rank", 256),
            ("hidden_size", H),
            ("vocab_size", VOCAB),
            ("num_attention_heads", 64),
            ("num_key_value_heads", 1),
            ("qk_rope_head_dim", 64),
            ("head_dim", 512),
            ("q_lora_rank", 1280),
            ("o_lora_rank", 1024),
            ("o_groups", 8),
            ("hc_mult", 4),
            ("n_shared_experts", 1),
            ("sliding_window", 128),
        ] {
            if let Some(value) = scope.get(key) {
                ensure!(
                    value.as_u64() == Some(expected as u64),
                    "1214 DSpark5: expected {key}={expected}, got {value}"
                );
            }
        }
        if let Some(ids) = scope.get("dspark_target_layer_ids") {
            ensure!(
                ids == &json!([37, 38, 39]),
                "wrong DSpark target layers: {ids}"
            );
        }
        let mx = |v: &Value| matches!(v.as_str(), Some("fp4" | "mxfp4"));
        ensure!(
            scope.get("expert_dtype").is_none_or(mx)
                && scope.get("dspark_expert_dtype").is_none_or(mx),
            "incompatible DSpark expert dtype"
        );
        if let Some(q) = scope.get("quantization_config") {
            ensure!(
                q.is_object()
                    && q.get("expert_dtype").is_none_or(mx)
                    && q.get("quant_method").is_none_or(|v| v == "fp8")
                    && q.get("weight_block_size")
                        .is_none_or(|v| v == &json!([32, 32]))
                    && q.get("scale_fmt").is_none_or(|v| v == "ue8m0"),
                "1214 DSpark5 requires FP8 block-32 and MXFP4 experts"
            );
        }
    }
    Ok(())
}

fn tensor(store: &Store, key: &str, shape: &[usize], allowed: &[Dtype]) -> Result<()> {
    // The strict reader already verifies shape * dtype bytes against offsets and EOF.
    let m = store
        .meta(key)
        .with_context(|| format!("missing DSpark tensor '{key}'"))?;
    ensure!(
        m.shape == shape && allowed.contains(&m.dtype),
        "DSpark '{key}': expected {shape:?} {allowed:?}, got {:?} {:?}",
        m.shape,
        m.dtype
    );
    Ok(())
}

fn fp8(store: &Store, base: &str, n: usize, k: usize) -> Result<()> {
    tensor(store, &format!("{base}.weight"), &[n, k], &[Dtype::Fp8E4m3])?;
    let scale = format!("{base}.scale");
    let inv = format!("{base}.weight_scale_inv");
    ensure!(
        store.has(&scale) != store.has(&inv),
        "expected one FP8 scale for '{base}'"
    );
    let key = if store.has(&scale) { scale } else { inv };
    tensor(
        store,
        &key,
        &[n / 32, k / 32],
        &[Dtype::Fp8E8m0, Dtype::F32],
    )
}

fn check_headers(store: &Store, cfg: &Value, tp: usize) -> Result<()> {
    let mut routed = 0;
    for key in store.keys().iter().filter_map(|k| k.strip_prefix("mtp.")) {
        ensure!(
            matches!(key.split_once('.'), Some(("0" | "1" | "2", _))),
            "unexpected DSpark key mtp.{key}"
        );
        routed += usize::from(key.contains(".ffn.experts."));
    }
    ensure!(
        routed == 3 * 128 * 6,
        "expected 3 x 128 DSpark MXFP4 triples with scales, got {routed} records"
    );
    fp8(store, "mtp.0.main_proj", H, 3 * H)?;
    tensor(store, "mtp.0.main_norm.weight", &[H], REAL)?;
    tensor(store, "mtp.2.norm.weight", &[H], REAL)?;
    for key in ["embed", "head"] {
        tensor(
            store,
            &format!("mtp.2.markov_head.{key}.weight"),
            &[VOCAB, 256],
            REAL,
        )?;
    }
    for l in 0..3 {
        let real =
            |name: &str, shape: &[usize]| tensor(store, &format!("mtp.{l}.{name}"), shape, REAL);
        for (name, width) in [
            ("attn_norm.weight", H),
            ("ffn_norm.weight", H),
            ("attn.q_norm.weight", 1280),
            ("attn.kv_norm.weight", 512),
            ("attn.attn_sink", 64),
            ("ffn.gate.bias", 128),
        ] {
            real(name, &[width])?;
        }
        real("ffn.gate.weight", &[128, H])?;
        for hc in ["hc_attn", "hc_ffn"] {
            real(&format!("{hc}_fn"), &[24, 4 * H])?;
            real(&format!("{hc}_base"), &[24])?;
            real(&format!("{hc}_scale"), &[3])?;
        }
        for (name, n, k) in [
            ("wq_a", 1280, H),
            ("wq_b", 32768, 1280),
            ("wkv", 512, H),
            ("wo_a", 8192, 4096),
            ("wo_b", H, 8192),
        ] {
            fp8(store, &format!("mtp.{l}.attn.{name}"), n, k)?;
        }
        check_experts(store, cfg, &format!("mtp.{l}.ffn"), tp)?;
    }
    Ok(())
}

fn check_experts(store: &Store, cfg: &Value, ffn: &str, tp: usize) -> Result<()> {
    // Neither draft width follows the rotating EXL3 shards. Only shared FP8
    // uses the target's shared scratch; MXFP4 has its own per-layer stride.
    let width = |bank: &str| -> Result<usize> {
        let key = format!("{ffn}.{bank}.w1.weight");
        let n = store
            .meta(&key)
            .and_then(|m| m.shape.first())
            .copied()
            .with_context(|| format!("missing DSpark width for '{key}'"))?;
        ensure!(
            n > 0 && n.is_multiple_of(32 * tp) && n / tp <= i32::MAX as usize / 2,
            "invalid DSpark width {n} for '{key}' TP{tp}"
        );
        Ok(n)
    };
    let shared = width("shared_experts")?;
    ensure!(
        shared <= 2304,
        "{ffn}: shared expert exceeds 1214 target scratch"
    );
    let routed = width("experts.0")?;
    ensure!(
        routed / tp <= super::DSPARK_MAX_LOCAL_INTER,
        "{ffn}: routed width {routed} exceeds DSpark TP{tp} scratch"
    );
    let standalone = field(cfg, "num_hidden_layers").and_then(Value::as_u64) == Some(3);
    let declared = field(cfg, "dspark_moe_intermediate_size")
        .or_else(|| field(cfg, "moe_intermediate_size").filter(|_| standalone));
    if let Some(n) = declared {
        ensure!(
            n.as_u64() == Some(routed as u64),
            "{ffn}: wrong DSpark routed width"
        );
    }
    for proj in [1, 3, 2] {
        let dims = |i| if proj == 2 { (H, i) } else { (i, H) };
        let (n, k) = dims(shared);
        fp8(store, &format!("{ffn}.shared_experts.w{proj}"), n, k)?;
        let (n, k) = dims(routed);
        for e in 0..128 {
            let base = format!("{ffn}.experts.{e}.w{proj}");
            tensor(
                store,
                &format!("{base}.weight"),
                &[n, k / 2],
                &[Dtype::I8, Dtype::U8],
            )?;
            // The streaming writer copies these bytes verbatim, unlike FP8 scales.
            tensor(
                store,
                &format!("{base}.scale"),
                &[n, k / 32],
                &[Dtype::Fp8E8m0],
            )?;
        }
    }
    Ok(())
}

fn budget(dir: &Path, store: &Store, embed: &RawStMeta, opts: &Dsv41PackOptions) -> Result<u64> {
    let tp = opts.tp_size as u64;
    let replicas = if opts.dedup_replicated { 1 } else { tp };
    let padding = tp * ONECW_TENSOR_ALIGN;
    let mut bytes = tp * ONECW_RESERVED_PREFIX + padding;
    let elems = |m: &RawStMeta| (m.byte_len / m.dtype.elem_bytes()) as u64;
    bytes = bytes.saturating_add(elems(embed).saturating_mul(2 * replicas));
    // MXFP4 is sharded byte-for-byte. Bound dense conversions by FP32, and
    // charge alignment per source (including each part of a fused tensor).
    for key in store.keys().iter().filter(|k| k.starts_with("mtp.")) {
        let m = store.meta(key).context("missing DSpark descriptor")?;
        let size = if key.contains(".ffn.experts.") {
            m.byte_len as u64
        } else {
            let elem = if m.dtype == Dtype::Fp8E4m3 { 1 } else { 4 };
            elems(m).saturating_mul(elem * replicas)
        };
        bytes = bytes.saturating_add(size).saturating_add(padding);
    }
    for name in crate::pack_ops::HF_AUX_FILES
        .iter()
        .copied()
        .chain(["tokenizer-compat/tokenizer.json"])
    {
        let file = dir.join(name);
        if file.is_file() {
            bytes = bytes.saturating_add(fs::metadata(file)?.len());
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests;

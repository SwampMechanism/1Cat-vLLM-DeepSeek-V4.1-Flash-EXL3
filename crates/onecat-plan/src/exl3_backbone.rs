// SPDX-License-Identifier: Apache-2.0
//! Validate the stage geometry the 1214 runner consumes, not just its routed banks.

use anyhow::{Context, Result, ensure};

use super::Exl3Stage;

impl Exl3Stage {
    /// Borrow the dtype, dimensions and replication flag from the validated
    /// container without introducing a dependency on the container crate.
    pub fn check_backbone<'a>(
        &self,
        lookup: impl Fn(&str) -> Option<(&'a str, &'a [i64], bool)>,
    ) -> Result<()> {
        let get = |name: &str, dtype: &str, replicated: bool| -> Result<&'a [i64]> {
            let (dt, shape, rep) = lookup(name).with_context(|| format!("missing {name}"))?;
            ensure!(dt == dtype && rep == replicated, "invalid {name} storage");
            Ok(shape)
        };
        let exact = |name: &str, dtype: &str, rep: bool, shape: &[i64]| -> Result<()> {
            ensure!(get(name, dtype, rep)? == shape, "expected {name} {shape:?}");
            Ok(())
        };
        if self.index() == 0 {
            exact("embed_tokens.weight", "fp16", true, &[129280, 5120])?;
            ensure!(
                lookup("lm_head.weight").is_none() && lookup("norm.weight").is_none(),
                "unexpected final-stage tensors on PP0"
            );
        } else {
            ensure!(lookup("embed_tokens.weight").is_none(), "embedding on PP1");
            exact("norm.weight", "fp16", true, &[5120])?;
            let sharded = self.0.shard_lm_head;
            let rows = if sharded { 32320 } else { 129280 };
            exact("lm_head.weight", "fp16", !sharded, &[rows, 5120])?;
        }

        for layer in self.layers() {
            let lp = format!("layers.{layer}");
            let rep = |key: &str, shape: &[i64]| exact(&format!("{lp}.{key}"), "fp16", true, shape);
            let fp8 = |key: &str, replicated: bool| -> Result<(i64, i64)> {
                let name = format!("{lp}.{key}.weight");
                let &[n, k] = get(&name, "fp8_e4m3", replicated)? else {
                    anyhow::bail!("expected matrix {name}");
                };
                ensure!(
                    n > 0 && k > 0 && n % 32 == 0 && k % 32 == 0,
                    "invalid {name}"
                );
                exact(
                    &format!("{name}_scale_inv"),
                    "fp32",
                    replicated,
                    &[n / 32, k / 32],
                )?;
                Ok((n, k))
            };
            rep("attn_norm.weight", &[5120])?;
            rep("ffn_norm.weight", &[5120])?;
            rep("ffn.gate.weight", &[384, 5120])?;
            exact(&format!("{lp}.ffn.gate.bias"), "fp32", true, &[384])?;
            // Pre-release packs can source this bias alongside the native ViT.
            let vision_bias = format!("{lp}.ffn.gate.bias_vl");
            if lookup(&vision_bias).is_some() {
                exact(&vision_bias, "fp32", true, &[384])?;
            }
            ensure!(
                fp8("ffn.shared_experts.gate_up_proj", false)? == (1152, 5120)
                    && fp8("ffn.shared_experts.down_proj", false)? == (5120, 576),
                "{lp}: expected shared width 576 per TP rank"
            );
            for hc in ["hc_attn", "hc_ffn"] {
                rep(&format!("{hc}_fn.weight"), &[24, 4 * 5120])?;
                exact(&format!("{lp}.{hc}_base"), "fp32", true, &[24])?;
                exact(&format!("{lp}.{hc}_scale"), "fp32", true, &[3])?;
            }
            let (q, hidden) = fp8("attn.wq_a", true)?;
            let (o, group) = fp8("attn.wo_a", false)?;
            ensure!(
                (q, hidden, o, group) == (1280, 5120, 2048, 4096)
                    && fp8("attn.wo_b", false)? == (5120, o)
                    && fp8("attn.wq_b", false)? == (8192, q)
                    && fp8("attn.wkv", true)? == (512, 5120),
                "{lp}: incompatible MLA projection geometry"
            );
            rep("attn.q_norm.weight", &[q])?;
            rep("attn.kv_norm.weight", &[512])?;
            exact(&format!("{lp}.attn.attn_sink"), "fp32", false, &[16])?;
            if matches!(layer, 2 | 8 | 14 | 20) {
                rep("attn.compressor.wkv.weight", &[512, 5120])?;
                rep("attn.compressor.norm.weight", &[512])?;
                if layer != 20 {
                    rep("attn.compressor.wgate.weight", &[512, 5120])?;
                }
                rep("attn.indexer.wk.weight", &[128, 512])?;
                rep("attn.indexer.k_norm.weight", &[128])?;
            }
            if matches!(layer, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36) {
                let key = format!("{lp}.attn.indexer.weights_proj.weight");
                let &[heads, 5120] = get(&key, "fp16", false)? else {
                    anyhow::bail!("invalid {key}");
                };
                let (rows, cols) = fp8("attn.indexer.wq_b", false)?;
                ensure!(
                    (heads, rows, cols) == (8, 1024, q),
                    "{lp}: expected 128-wide index heads"
                );
            }
        }
        Ok(())
    }
}

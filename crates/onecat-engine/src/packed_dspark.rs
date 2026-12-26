// SPDX-License-Identifier: Apache-2.0
//! CPU admission for the separate TP4 DSpark5 arena. The draft MoE is MXFP4,
//! independent of the target's rotating EXL3 TP shards or EP placement.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use onecat_plan::exl3::DraftArena;
use onecat_weights::{
    DSPARK_MAX_LOCAL_INTER, ONECW_FLAG_REPLICATED_OMITTED, OnecwFile, WeightArena,
};

use super::{check_arena, open_rank};

fn locate(pack: &Path) -> Result<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    onecat_weights::paired_dspark_dir(pack, explicit.as_deref(), 4)
        .context("1214 EXL3 requires its own DSpark5 sidecar; pack PP1 with --dspark-dir")
}

pub(super) fn inspect(pack: &Path) -> Result<(PathBuf, DraftArena)> {
    let dir = locate(pack)?;
    let mut hashes = [0; 4];
    let mut root: Option<OnecwFile> = None;
    let mut arena_bytes = 0;
    for (rank, hash) in hashes.iter_mut().enumerate() {
        let path = WeightArena::rank_file_path(&dir, rank);
        let file = open_rank(&path, None)
            .with_context(|| format!("opening DSpark5 {}", path.display()))?;
        let h = file.header();
        let m = file.manifest();
        ensure!(
            (h.rank, h.world_size, h.tp_size, h.pp_size, h.reserved) == (rank as u32, 4, 4, 1, 0)
                && (m.rank, m.world_size, m.tp_size, m.pp_size) == (h.rank, 4, 4, 1)
                && h.manifest_fnv64 != 0
                && m.format == "1cw_v1"
                && m.model_arch == "DSparkDeepseekV41ForCausalLM",
            "invalid TP4 DSpark5 header or architecture: {}",
            path.display()
        );
        check_arena(h, m, h.flags & ONECW_FLAG_REPLICATED_OMITTED != 0)?;
        *hash = h.manifest_fnv64;
        if let Some(first) = &root {
            let peer = first.manifest();
            ensure!(
                first.header().flags == h.flags
                    && m.replicated_bytes == peer.replicated_bytes
                    && m.arena_bytes == arena_bytes
                    && m.tensors.len() == peer.tensors.len(),
                "DSpark5 rank {rank} arena or broadcast mismatch"
            );
            for (a, b) in m.tensors.iter().zip(&peer.tensors) {
                ensure!(
                    a.name == b.name
                        && a.shape == b.shape
                        && a.replicated == b.replicated
                        && a.offset == b.offset
                        && a.nbytes == b.nbytes
                        && a.dtype == b.dtype
                        && a.layout == b.layout
                        && a.global_scale == b.global_scale
                        && (!a.replicated || a.fnv64 == 0 || a.fnv64 == b.fnv64),
                    "DSpark5 rank {rank} disagrees on {}",
                    a.name
                );
            }
        } else {
            validate(&file)?;
            arena_bytes = m.arena_bytes;
            root = Some(file);
        }
    }
    Ok((
        dir,
        DraftArena {
            arena_bytes,
            manifest_hashes: hashes,
        },
    ))
}

fn validate(file: &OnecwFile) -> Result<()> {
    // Seven global tensors plus 31 per layer. Looking up every distinct name
    // below also rejects duplicates, missing scales and hidden extra layers.
    ensure!(
        file.manifest().tensors.len() == 7 + 3 * 31,
        "invalid DSpark5 inventory"
    );
    let check =
        |name: &str, dtype: &str, layout: &str, replicated: bool, dims: &[i64]| -> Result<()> {
            let t = file
                .tensor(name)
                .with_context(|| format!("missing DSpark5 {name}"))?;
            let elem = match dtype {
                "fp16" | "bf16" => 2,
                "fp32" => 4,
                _ => 1,
            };
            // Packed MXFP4 shapes already count pairs of nibbles as one byte.
            let bytes = dims.iter().map(|&d| d as u64).product::<u64>() * elem;
            ensure!(
                t.shape == dims
                    && t.dtype == dtype
                    && t.layout == layout
                    && t.replicated == replicated
                    && t.nbytes == bytes
                    && t.global_scale == 1.0,
                "incompatible DSpark5 {name}: expected {dims:?} {dtype}/{layout}"
            );
            Ok(())
        };
    let fp8 = |name: &str, rep: bool, n: i64, k: i64| -> Result<()> {
        check(
            &format!("{name}.weight"),
            "fp8_e4m3",
            "fp8_block32",
            rep,
            &[n, k],
        )?;
        check(
            &format!("{name}.weight_scale_inv"),
            "fp32",
            "fp8_block32",
            rep,
            &[n / 32, k / 32],
        )
    };
    let rep = |name: &str, shape: &[i64]| check(name, "fp16", "row_major", true, shape);
    rep("embed_tokens.weight", &[129280, 5120])?;
    rep("main_norm.weight", &[5120])?;
    rep("norm.weight", &[5120])?;
    rep("markov_embed.weight", &[129280, 256])?;
    check(
        "markov_head.weight",
        "bf16",
        "row_major",
        false,
        &[32320, 256],
    )?;
    fp8("main_proj", true, 5120, 15360)?;
    for layer in 0..3 {
        let lp = format!("layers.{layer}");
        for (name, width) in [
            ("attn_norm", 5120),
            ("ffn_norm", 5120),
            ("attn.q_norm", 1280),
            ("attn.kv_norm", 512),
        ] {
            rep(&format!("{lp}.{name}.weight"), &[width])?;
        }
        for hc in ["hc_attn", "hc_ffn"] {
            rep(&format!("{lp}.{hc}_fn.weight"), &[24, 20480])?;
            for (suffix, n) in [("base", 24), ("scale", 3)] {
                check(
                    &format!("{lp}.{hc}_{suffix}"),
                    "fp32",
                    "row_major",
                    true,
                    &[n],
                )?;
            }
        }
        rep(&format!("{lp}.ffn.gate.weight"), &[128, 5120])?;
        check(
            &format!("{lp}.ffn.gate.bias"),
            "fp32",
            "row_major",
            true,
            &[128],
        )?;
        check(
            &format!("{lp}.attn.attn_sink"),
            "fp32",
            "row_major",
            false,
            &[16],
        )?;
        for (key, replicated, n, k) in [
            ("wq_a", true, 1280, 5120),
            ("wq_b", false, 8192, 1280),
            ("wkv", true, 512, 5120),
            ("wo_a", false, 2048, 4096),
            ("wo_b", false, 5120, 2048),
        ] {
            fp8(&format!("{lp}.attn.{key}"), replicated, n, k)?;
        }
        let ff = format!("{lp}.ffn");
        let width = |name: &str| {
            file.tensor(name)
                .and_then(|t| t.shape.get(1))
                .copied()
                .with_context(|| format!("missing DSpark5 dimension {name}"))
        };
        let shared = width(&format!("{ff}.shared_experts.down_proj.weight"))?;
        let twice = width(&format!("{ff}.experts.w13.weight"))?;
        ensure!(
            (32..=576).contains(&shared)
                && shared % 32 == 0
                && (64..=2 * DSPARK_MAX_LOCAL_INTER as i64).contains(&twice)
                && twice % 64 == 0,
            "invalid DSpark5 expert widths at {lp}"
        );
        fp8(
            &format!("{ff}.shared_experts.gate_up_proj"),
            false,
            2 * shared,
            5120,
        )?;
        fp8(
            &format!("{ff}.shared_experts.down_proj"),
            false,
            5120,
            shared,
        )?;
        for (proj, n, k) in [("w13", twice, 5120), ("w2", 5120, twice / 2)] {
            let name = format!("{ff}.experts.{proj}");
            check(
                &format!("{name}.weight"),
                "mxfp4_e2m1",
                "mxfp4_v41",
                false,
                &[128, n, k / 2],
            )?;
            check(
                &format!("{name}.scale"),
                "uint8",
                "mxfp4_v41",
                false,
                &[128, n, k / 32],
            )?;
        }
    }
    Ok(())
}

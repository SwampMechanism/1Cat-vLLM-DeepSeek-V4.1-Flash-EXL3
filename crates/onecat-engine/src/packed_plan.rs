// SPDX-License-Identifier: Apache-2.0
//! CPU preflight shared by `plan`, the coordinator and nonzero PP workers.
//! The engine can depend on both the container reader and the planner. Neither
//! needs to depend on the other to pass the local, validated arena sizes through.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_ops::DeviceInfo;
use onecat_plan::exl3::Exl3Stage;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan, SchedulerPolicyConfig};
use onecat_weights::{
    EXL3_MUL1_LAYOUT, ONECW_FLAG_REPLICATED_OMITTED, ONECW_HEADER_BYTES, ONECW_TENSOR_ALIGN,
    OnecwFile, OnecwHeader, OnecwManifest, OnecwTensorMeta, WeightArena, fnv1a_64,
    tensor_layer_idx,
};

#[path = "packed_dspark.rs"]
mod dspark;

/// Bind the PP1 path again right before staging to detect a replaced pack.
pub(crate) fn admitted_dspark_dir(
    config: &EngineConfig,
    plan: &SM70ExecutionPlan,
) -> Result<std::path::PathBuf> {
    let expected = plan
        .exl3_partition
        .as_ref()
        .and_then(|p| p.dspark.as_ref())
        .context("missing DSpark5 PP1 admission")?;
    let (path, actual) = dspark::inspect(&config.pack_dir)?;
    ensure!(
        &actual == expected,
        "DSpark5 manifests changed after admission"
    );
    Ok(path)
}

/// Resolve before the first VRAM admission check, worker spawn or PP rendezvous.
pub fn resolve_execution_plan(
    config: &EngineConfig,
    hw: &[DeviceInfo],
    model: &ModelConfig,
) -> Result<SM70ExecutionPlan> {
    resolve_execution_plan_with_scheduler(config, hw, model, SchedulerPolicyConfig::default())
}

/// One admission path for the read-only CLI, stage zero and every PP peer.
pub fn resolve_execution_plan_with_scheduler(
    config: &EngineConfig,
    hw: &[DeviceInfo],
    model: &ModelConfig,
    scheduler: SchedulerPolicyConfig,
) -> Result<SM70ExecutionPlan> {
    scheduler.validate()?;
    ensure!(
        !scheduler.pd_role.is_disaggregated(),
        "this colocated V100 build cannot transfer FP16 MLA slots over the release INT8 PD protocol"
    );
    let ordinary = || {
        SM70ExecutionPlan::resolve_with_scheduler_config(
            config,
            hw,
            model,
            model.dcp_enabled,
            scheduler,
        )
    };
    if config.pack_dir.as_os_str().is_empty() {
        return ordinary();
    }
    let Some(stage) = Exl3Stage::read(config, model, EXL3_MUL1_LAYOUT)? else {
        // A single-bank fixture, a lost stage_info or a mixed set of ranks must
        // not be silently admitted as a conventional pack. Leave other families
        // and configuration-only estimates on the ordinary planner path.
        if Exl3Stage::supports(model) && matches!(config.tp_size, 1 | 2 | 4 | 8) {
            for rank in 0..config.tp_size {
                let path = WeightArena::rank_file_path(&config.pack_dir, rank);
                let file = open_rank(&path, None)?;
                ensure!(
                    !file
                        .manifest()
                        .tensors
                        .iter()
                        .any(|t| t.layout == EXL3_MUL1_LAYOUT),
                    "{}: EXL3 requires a full pack and matching stage_info.json",
                    path.display()
                );
            }
        }
        // A config-only estimate may describe stock 1CatRT. A live rank in
        // this build uses the 1214 FP16 window runner, not INT8+DCP. Never
        // admit an ordinary V4.1 pack using the stock runner's larger capacity.
        ensure!(
            !Exl3Stage::supports(model),
            "stock V4.1 INT8+DCP needs the upstream engine; this build requires a 1214 EXL3 stage"
        );
        return ordinary();
    };
    if cfg!(feature = "pp-sparse-q") && config.mtp_steps > 0 {
        ensure!(
            onecat_ops::spec::markov_has_groups(),
            "pp-sparse-q needs a matching SM70 library with ONECAT_PROPOSAL_GROUPS=ON"
        );
    }

    let mut arenas = [0; 4];
    let mut root = None;
    let mut widths = vec![vec![0; model.num_experts]; stage.layers().len()];
    for (rank, arena) in arenas.iter_mut().enumerate() {
        let path = WeightArena::rank_file_path(&config.pack_dir, rank);
        let file = open_rank(&path, Some(&stage))?;
        check_rank(&file, root.as_ref(), &stage, model, rank, &mut widths)
            .with_context(|| format!("invalid EXL3 rank {}", path.display()))?;
        *arena = file.manifest().arena_bytes;
        if rank == 0 {
            root = Some(file);
        }
    }
    ensure!(
        widths.iter().flatten().all(|&width| width != 0),
        "EXL3 stage has unowned experts"
    );
    ensure!(
        fnv1a_64(&widths.concat()) == stage.local_widths_hash(),
        "EXL3 precision schedule disagrees with the rank metadata"
    );
    let draft = if stage.index() == 1 && config.mtp_steps > 0 {
        Some(dspark::inspect(&config.pack_dir)?.1)
    } else {
        None
    };
    stage.resolve_with_scheduler_config(config, hw, model, arenas, draft, scheduler)
}

fn open_rank(path: &Path, stage: Option<&Exl3Stage>) -> Result<OnecwFile> {
    let mut stream = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let header = OnecwHeader::read_from(&mut stream)?;
    ensure!(
        (1..=64 * 1024 * 1024).contains(&header.manifest_bytes)
            && header.manifest_offset >= u64::from(ONECW_HEADER_BYTES)
            && header
                .manifest_offset
                .checked_add(header.manifest_bytes)
                .is_some_and(|end| end <= header.data_offset),
        "invalid manifest extent in {}",
        path.display()
    );
    // The production reader checks file length, FNV, aligned nonoverlapping
    // spans, routing geometry, H128 splits and every tiny expert metadata row.
    let rank = OnecwFile::open(path)?;
    ensure!(
        rank.header() == &header,
        "rank header changed during planning"
    );
    if let Some(stage) = stage {
        // The generic manifest does not expose the streaming writer's PP fields.
        // Bind that small projection to the *same* validated manifest checksum.
        stream.seek(SeekFrom::Start(header.manifest_offset))?;
        let mut raw = vec![0; usize::try_from(header.manifest_bytes)?];
        stream.read_exact(&mut raw)?;
        ensure!(
            header.manifest_fnv64 != 0 && fnv1a_64(&raw) == header.manifest_fnv64,
            "missing or changed EXL3 manifest checksum in {}",
            path.display()
        );
        stage.check_range(&raw)?;
    }
    Ok(rank)
}

fn check_rank(
    file: &OnecwFile,
    root: Option<&OnecwFile>,
    stage: &Exl3Stage,
    model: &ModelConfig,
    rank: usize,
    widths: &mut [Vec<u8>],
) -> Result<()> {
    let h = file.header();
    let m = file.manifest();
    ensure!(
        (h.rank, h.world_size, h.tp_size, h.pp_size, h.reserved)
            == (rank as u32, 4, 4, 2, stage.index() as u32)
            && (m.rank, m.world_size, m.tp_size, m.pp_size)
                == (h.rank, h.world_size, h.tp_size, h.pp_size)
            && m.format == "1cw_v1"
            && m.model_arch == model.architecture,
        "header or manifest does not describe local rank {rank} of this pipeline stage"
    );
    check_arena(h, m, stage.dedup_replicated())?;
    if let Some(first) = root {
        ensure!(
            first.manifest().replicated_bytes == m.replicated_bytes
                && first.manifest().tensors.len() == m.tensors.len(),
            "rank {rank} tensor inventory or broadcast size differs from rank 0"
        );
    }
    for t in &m.tensors {
        if t.name.starts_with("layers.") {
            ensure!(
                tensor_layer_idx(&t.name).is_some_and(|l| stage.layers().contains(&l)),
                "out-of-stage tensor {}",
                t.name
            );
        }
        if t.layout != EXL3_MUL1_LAYOUT {
            check_dense(t)?;
            if let Some(first) = root {
                let peer = first.tensor(&t.name).context("tensor missing on rank 0")?;
                ensure!(
                    (peer.replicated, &peer.shape, &peer.dtype, &peer.layout)
                        == (t.replicated, &t.shape, &t.dtype, &t.layout)
                        && (!t.replicated
                            || (peer.offset == t.offset
                                && (t.fnv64 == 0 || peer.fnv64 == t.fnv64))),
                    "rank 0 descriptor mismatch for {}",
                    t.name
                );
            }
        }
    }
    stage.check_backbone(|name| {
        file.tensor(name)
            .map(|t| (t.dtype.as_str(), t.shape.as_slice(), t.replicated))
    })?;
    for (layer, seen) in stage.layers().zip(widths) {
        let key = format!("layers.{layer}.ffn.experts.exl3.meta");
        let t = file
            .tensor(&key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            t.layout == EXL3_MUL1_LAYOUT && t.nbytes == seen.len() as u64 * 16,
            "invalid {key}"
        );
        let meta = file.read_tensor_bytes(&key)?.context("omitted EXL3 meta")?;
        // The reader already validated each record. Across ranks, TP must use
        // identical bit widths and EP must partition every global ID exactly once.
        let mut owned = 0;
        for (width, record) in seen.iter_mut().zip(meta.chunks_exact(16)) {
            let bits = record[8];
            if bits != 0 {
                ensure!(
                    *width == 0 || (!stage.is_ep() && *width == bits),
                    "inconsistent EXL3 ownership or bit width at layer {layer}"
                );
                *width = bits;
                owned += 1;
            }
        }
        ensure!(
            (owned < seen.len()) == stage.is_ep(),
            "wrong EXL3 placement at layer {layer}"
        );
    }
    Ok(())
}

fn check_arena(h: &OnecwHeader, m: &OnecwManifest, dedup: bool) -> Result<()> {
    let prefix = m.replicated_bytes;
    let omitted = if dedup && h.rank != 0 { prefix } else { 0 };
    ensure!(
        h.flags == u32::from(dedup) * ONECW_FLAG_REPLICATED_OMITTED
            && prefix > 0
            && prefix.is_multiple_of(ONECW_TENSOR_ALIGN)
            && m.file_data_offset_in_arena == omitted
            && m.data_bytes == h.data_bytes
            && omitted.checked_add(h.data_bytes) == Some(m.arena_bytes),
        "invalid replicated prefix or resident arena length"
    );
    let mut cursor = 0;
    for t in &m.tensors {
        ensure!(
            t.nbytes != 0 && t.offset == cursor && t.replicated == (cursor < prefix),
            "invalid streamed tensor placement for {}",
            t.name
        );
        cursor = t
            .offset
            .checked_add(t.nbytes)
            .and_then(|n| n.checked_next_multiple_of(ONECW_TENSOR_ALIGN))
            .context("tensor extent overflow")?;
        ensure!(
            !t.replicated || cursor <= prefix,
            "tensor straddles broadcast boundary"
        );
    }
    ensure!(cursor == m.arena_bytes, "incorrect EXL3 arena extent");
    Ok(())
}

fn check_dense(t: &OnecwTensorMeta) -> Result<()> {
    let bytes = match (t.dtype.as_str(), t.layout.as_str()) {
        ("fp8_e4m3", "fp8_block32") => 1u64,
        ("fp16", "row_major") => 2,
        ("fp32", "row_major" | "fp8_block32") => 4,
        _ => anyhow::bail!("unexpected dtype/layout for {}", t.name),
    };
    let size = t
        .shape
        .iter()
        .try_fold(bytes, |n, &dim| n.checked_mul(u64::try_from(dim).ok()?));
    ensure!(size == Some(t.nbytes), "wrong byte count for {}", t.name);
    Ok(())
}

#[cfg(test)]
#[path = "packed_plan_tests.rs"]
mod tests;

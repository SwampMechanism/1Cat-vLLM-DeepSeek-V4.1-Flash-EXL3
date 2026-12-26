// SPDX-License-Identifier: Apache-2.0
//! On-disk EXL3 MUL1 routed-expert contract. No GPU or source checkpoint needed.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::format::{OnecwHeader, OnecwManifest, OnecwTensorMeta, fnv1a_64};

pub const EXL3_MUL1_LAYOUT: &str = "exl3_mul1_v1";
const EXPERTS: &str = ".ffn.experts.exl3.";
const BLOCK: usize = 128;

/// Contiguous intermediate channels for one rank. The extra H128 blocks start at
/// rank `global_layer % tp`, wrapping around; channel ranges remain in rank order.
pub fn exl3_tp_slice(
    intermediate: usize,
    tp: usize,
    rank: usize,
    global_layer: usize,
) -> Result<Range<usize>> {
    ensure!(
        matches!(tp, 1 | 2 | 4 | 8) && rank < tp,
        "invalid EXL3 TP rank {rank}/{tp}"
    );
    let blocks = intermediate / BLOCK;
    ensure!(
        intermediate.is_multiple_of(BLOCK) && blocks >= tp,
        "EXL3 intermediate={intermediate} cannot be split into {tp} nonempty H128 shards"
    );
    let width = |r: usize| {
        let slot = (r + tp - global_layer % tp) % tp;
        (blocks / tp + usize::from(slot < blocks % tp)) * BLOCK
    };
    let start = (0..rank).map(width).sum::<usize>();
    Ok(start..start + width(rank))
}

pub(crate) fn expert_bytes(hidden: usize, inter: usize, twice_bits: u8) -> Result<u64> {
    ensure!(
        hidden > 0 && inter > 0 && hidden.is_multiple_of(BLOCK) && inter.is_multiple_of(BLOCK),
        "invalid EXL3 H128 dimensions H={hidden}, I={inter}"
    );
    ensure!(
        matches!(twice_bits, 4 | 5 | 6 | 8 | 10),
        "unsupported EXL3 twice_bits={twice_bits}"
    );
    (hidden as u64 / 16)
        .checked_mul(inter as u64)
        .and_then(|n| n.checked_mul(3 * u64::from(twice_bits)))
        .context("EXL3 code size overflow")
}

pub(crate) fn scale_row_bytes(hidden: usize, inter: usize) -> Result<u64> {
    (hidden as u64)
        .checked_add(inter as u64)
        .and_then(|n| n.checked_mul(6))
        .context("EXL3 scale row size overflow")
}

/// Validate the raw LE `[global_experts, 4]` u32 metadata against the **byte**
/// lengths of both payloads. Returns the local expert/scale row count. No need
/// to materialize the (potentially multi-GiB) codes or scales on the host.
/// `inter_local` is the rank's H128 width, or the full width for whole-expert EP.
pub fn validate_exl3_mul1_v1(
    meta: &[u8],
    code_bytes: u64,
    scale_bytes: u64,
    global_experts: usize,
    hidden: usize,
    inter_local: usize,
) -> Result<usize> {
    let (records, tail) = meta.as_chunks::<16>();
    ensure!(
        global_experts != 0 && records.len() == global_experts && tail.is_empty(),
        "EXL3 meta must have {global_experts} four-word rows"
    );
    let mut cursor = 0u64;
    let mut owned = 0usize;
    for (e, record) in records.iter().enumerate() {
        if *record == [0; 16] {
            continue;
        }
        let words = record.as_chunks::<4>().0;
        let offset = u32::from_le_bytes(words[0]);
        let row = u32::from_le_bytes(words[1]);
        let twice_bits = u32::from_le_bytes(words[2]);
        ensure!(
            matches!(twice_bits, 4 | 5 | 6 | 8 | 10) && words[3] == [0; 4],
            "invalid EXL3 expert {e} twice_bits={twice_bits} or reserved word"
        );
        ensure!(
            u64::from(offset) * 4 == cursor && row as usize == owned,
            "EXL3 expert {e} has inconsistent code offset {offset} or scale row {row}"
        );
        let size = expert_bytes(hidden, inter_local, twice_bits as u8)?;
        cursor = cursor
            .checked_add(size)
            .context("EXL3 code span overflow")?;
        ensure!(cursor / 4 <= u32::MAX as u64, "EXL3 u32 word span overflow");
        owned += 1;
    }
    ensure!(
        owned > 0 && cursor == code_bytes,
        "EXL3 code length {code_bytes} != {cursor} or no local experts"
    );
    ensure!(
        scale_row_bytes(hidden, inter_local)?.checked_mul(owned as u64) == Some(scale_bytes),
        "EXL3 scale length {scale_bytes} inconsistent with {owned} owned experts"
    );
    Ok(owned)
}

/// Inspect the declared layout, not an estimate derived from HF quantization.
pub fn is_exl3_stage(dir: &Path) -> Result<bool> {
    if dir.as_os_str().is_empty() {
        return Ok(false);
    }
    let info = dir.join("stage_info.json");
    if !info.is_file() {
        return Ok(false);
    }
    let stage: serde_json::Value = serde_json::from_slice(&std::fs::read(info)?)?;
    Ok(stage["routed_layout"] == EXL3_MUL1_LAYOUT)
}

/// Called by both the CPU reader and the GPU loader, before allocating an arena.
/// Only read the tiny metadata arrays. Check each against the *same layer's*
/// gate and shared projection, not rank zero or a PP-local layer number.
pub(crate) fn validate_manifest(
    file: &File,
    header: &OnecwHeader,
    manifest: &OnecwManifest,
) -> Result<()> {
    if !manifest
        .tensors
        .iter()
        .any(|t| t.layout == EXL3_MUL1_LAYOUT || t.name.contains(EXPERTS))
    {
        return Ok(());
    }
    let tp = header.tp_size as usize;
    let rank = header.rank as usize;
    ensure!(
        matches!(tp, 1 | 2 | 4 | 8)
            && rank < tp
            && manifest.rank == header.rank
            && manifest.tp_size == header.tp_size
            && manifest.data_bytes == header.data_bytes,
        "invalid EXL3 topology or payload length"
    );
    let mut layers = BTreeSet::new();
    let mut by_name = HashMap::new();
    let mut ranges = Vec::new();
    for t in &manifest.tensors {
        ensure!(
            by_name.insert(t.name.as_str(), t).is_none(),
            "duplicate .1cw tensor {}",
            t.name
        );
        if let Some(lp) = t.name.strip_suffix(".ffn.gate.weight") {
            layers.insert(lp);
        }
        if let Some((lp, kind)) = t.name.split_once(EXPERTS) {
            ensure!(
                matches!(kind, "codes" | "scales" | "meta") && t.layout == EXL3_MUL1_LAYOUT,
                "invalid EXL3 tensor or layout: {}",
                t.name
            );
            layers.insert(lp);
            ensure!(
                !t.replicated && t.offset >= manifest.replicated_bytes && t.global_scale == 1.0,
                "invalid EXL3 shard {}",
                t.name
            );
            ensure!(
                t.offset
                    .checked_sub(manifest.file_data_offset_in_arena)
                    .and_then(|start| start.checked_add(t.nbytes))
                    .is_some_and(|end| end <= header.data_bytes),
                "EXL3 tensor {} outside rank payload",
                t.name
            );
        } else {
            ensure!(
                t.layout != EXL3_MUL1_LAYOUT && !t.name.contains(".ffn.experts."),
                "unexpected tensor {} in EXL3 pack",
                t.name
            );
        }
        if t.nbytes != 0 {
            let end = t
                .offset
                .checked_add(t.nbytes)
                .context("invalid tensor span")?;
            ranges.push((t.offset, end));
        }
    }
    ranges.sort_unstable();
    ensure!(
        ranges.windows(2).all(|p| p[0].1 <= p[1].0),
        "overlapping tensors in EXL3 pack"
    );
    for lp in layers {
        let layer: usize = lp
            .strip_prefix("layers.")
            .context("invalid EXL3 prefix")?
            .parse()?;
        let get = |suffix: &str| -> Result<&OnecwTensorMeta> {
            let key = format!("{lp}.ffn.{suffix}");
            by_name
                .get(key.as_str())
                .copied()
                .with_context(|| format!("missing '{key}'"))
        };
        let codes = get("experts.exl3.codes")?;
        let scales = get("experts.exl3.scales")?;
        let meta = get("experts.exl3.meta")?;
        let (experts, hidden, inter) = if manifest.model_arch == crate::pack_dsv41_exl3::BANK_ARCH {
            ensure!(
                manifest.tensors.len() == 3 && layer < 40,
                "invalid standalone 1214 bank"
            );
            (384, 5120, 2304)
        } else {
            let gate = get("gate.weight")?;
            let shared = get("shared_experts.gate_up_proj.weight")?;
            let [experts, hidden] = *gate.shape.as_slice() else {
                anyhow::bail!("invalid {lp} EXL3 router shape");
            };
            let [gate_up, input] = *shared.shape.as_slice() else {
                anyhow::bail!("invalid {lp} shared expert shape");
            };
            ensure!(
                input == hidden && gate_up > 0 && gate_up % 2 == 0,
                "invalid {lp} shared expert dimensions"
            );
            let inter = (gate_up as usize / 2)
                .checked_mul(tp)
                .context("EXL3 intermediate overflow")?;
            (experts, hidden, inter)
        };
        let [local, width] = *scales.shape.as_slice() else {
            anyhow::bail!("invalid {lp} EXL3 scale shape");
        };
        ensure!(
            (1..=384).contains(&experts)
                && (1..=5120).contains(&hidden)
                && (1..=2304).contains(&inter)
                && (1..=experts).contains(&local)
                && width > 0
                && width % 3 == 0,
            "invalid {lp} EXL3 dimensions"
        );
        ensure!(
            codes.dtype == "uint8"
                && codes.shape == [i64::try_from(codes.nbytes)?]
                && scales.dtype == "fp16"
                && meta.dtype == "uint32"
                && meta.shape == [experts, 4]
                && meta.nbytes == experts as u64 * 16,
            "invalid {lp} EXL3 blob descriptors"
        );
        let expected = if local == experts {
            exl3_tp_slice(inter, tp, rank, layer)?.len()
        } else {
            ensure!(tp > 1, "partial EP ownership on TP1");
            inter
        };
        ensure!(
            width / 3 - hidden == i64::try_from(expected)?,
            "wrong {lp} EXL3 intermediate width"
        );
        let mut raw = vec![0; meta.nbytes as usize];
        let rel = meta.offset - manifest.file_data_offset_in_arena;
        let pos = header
            .data_offset
            .checked_add(rel)
            .context("EXL3 meta offset overflow")?;
        file.read_exact_at(&mut raw, pos)?;
        ensure!(
            meta.fnv64 == 0 || meta.fnv64 == fnv1a_64(&raw),
            "{lp} EXL3 meta checksum mismatch"
        );
        let owned = validate_exl3_mul1_v1(
            &raw,
            codes.nbytes,
            scales.nbytes,
            experts as usize,
            hidden as usize,
            expected,
        )
        .with_context(|| format!("invalid {lp} EXL3 blobs"))?;
        ensure!(owned == local as usize, "wrong {lp} EXL3 scale row count");
    }
    Ok(())
}

// SPDX-License-Identifier: Apache-2.0
//! DeepSeek-V4.1 routed EXL3 admission. No repack, device allocation or readback.

use anyhow::{Context, Result, ensure};
use onecat_ops::DevicePtr;
use onecat_weights::{EXL3_MUL1_LAYOUT, OnecwTensorMeta, WeightArena, exl3_tp_slice};

use super::types::{Exl3Experts, MoeGeometry};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;

impl Exl3Experts {
    pub(super) fn bind(
        arena: &WeightArena,
        lp: &str,
        layer: usize,
        rank: usize,
        tp: usize,
        geometry: MoeGeometry,
    ) -> Result<Option<Self>> {
        let prefix = format!("{lp}.ffn.experts");
        let names = ["codes", "scales", "meta"].map(|s| format!("{prefix}.exl3.{s}"));
        if !names.iter().any(|name| arena.has(name)) {
            return Ok(None);
        }
        ensure!(
            !arena.has(&format!("{prefix}.w13.weight")),
            "{lp}: ambiguous MXFP4 and EXL3 routed experts"
        );
        // The loaded arena maps U32 to INT32 storage and the layout to ROW_MAJOR.
        // Use the original manifest tags; the weights reader already checked every
        // metadata record (offset, scale row, twice_bits and reserved word) on CPU.
        let get = |name: &str| {
            arena
                .manifest
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing EXL3 tensor {name}"))
        };
        let [codes, scales, meta] = &names;
        let tensors = [get(codes)?, get(scales)?, get(meta)?];
        let (local_experts, intermediate_size) = validate(tensors, layer, rank, tp, geometry)
            .with_context(|| format!("invalid {lp} EXL3 shard on rank {rank}/{tp}"))?;
        let [codes, scales, meta] = tensors;
        Ok(Some(Self {
            codes: DevicePtr::from_raw(arena.get(&codes.name)?.1),
            scales: DevicePtr::from_raw(arena.get(&scales.name)?.1),
            meta: DevicePtr::from_raw(arena.get(&meta.name)?.1),
            codes_bytes: usize::try_from(codes.nbytes)?,
            intermediate_size,
            local_experts,
        }))
    }
}

fn validate(
    tensors: [&OnecwTensorMeta; 3],
    layer: usize,
    rank: usize,
    tp: usize,
    geometry: MoeGeometry,
) -> Result<(i32, i32)> {
    let [codes, scales, meta] = tensors;
    let e = geometry.num_experts;
    let k = geometry.top_k;
    ensure!(
        geometry.hidden_size == HIDDEN as i32 && geometry.intermediate_size == INTERMEDIATE,
        "expected EXL3 H={HIDDEN}, I={INTERMEDIATE}, got H={}, I={}",
        geometry.hidden_size,
        geometry.intermediate_size
    );
    ensure!(
        (1..=384).contains(&e) && (1..=8).contains(&k) && k <= e,
        "unsupported EXL3 router E={e}, top_k={k}"
    );
    ensure!(
        tensors.iter().all(|t| t.layout == EXL3_MUL1_LAYOUT)
            && codes.dtype == "uint8"
            && scales.dtype == "fp16"
            && meta.dtype == "uint32",
        "expected {EXL3_MUL1_LAYOUT} U8 codes, F16 scales and U32 metadata"
    );
    ensure!(
        meta.shape == [i64::from(e), 4] && meta.nbytes == e as u64 * 16,
        "expected EXL3 metadata [{e}, 4]"
    );
    let [local, cols] = *scales.shape.as_slice() else {
        anyhow::bail!("expected 2D EXL3 scales");
    };
    ensure!(
        (1..=i64::from(e)).contains(&local) && (local == i64::from(e) || tp > 1),
        "invalid EXL3 ownership: {local}/{e} on TP{tp}"
    );
    // The extra H128 tiles rotate by GLOBAL layer, including at PP boundaries.
    // Whole-expert EP instead owns a subset of rows at the full width.
    let shard = exl3_tp_slice(INTERMEDIATE, tp, rank, layer)?;
    let inter = if local == i64::from(e) {
        shard.len()
    } else {
        INTERMEDIATE
    };
    let width = 3 * (HIDDEN + inter);
    ensure!(
        cols == width as i64 && scales.nbytes == local as u64 * width as u64 * 2,
        "expected EXL3 scales [{local}, {width}] for I_local={inter}"
    );
    // One half-bit across W1, W3, W2. Keep byte counts wide, including K2.5
    // (twice_bits=5) and full-width mixed-bit payloads larger than 4 GiB.
    let unit = (3 * HIDDEN * inter / 16) as u64;
    ensure!(
        codes.shape == [i64::try_from(codes.nbytes)?]
            && codes.nbytes.is_multiple_of(unit)
            && (4 * local as u64..=10 * local as u64).contains(&(codes.nbytes / unit)),
        "invalid EXL3 codes length {} for {local} experts at I_local={inter}",
        codes.nbytes
    );
    Ok((local as i32, inter as i32))
}

/// Minimum scratch after CUDA reduces split-K to one and chunks to a single
/// token. Both FP16 gate/up inputs and FP32 down output dominate for 2*I <= H.
/// Each slot also needs a uint4 tile and an i32 row, plus one shared i32 count.
pub(super) fn check_workspace(top_k: i32, bytes: usize) -> Result<()> {
    ensure!((1..=8).contains(&top_k), "invalid EXL3 top_k={top_k}");
    let per_slot = 2 * HIDDEN * 2 + HIDDEN * 4 + 16 + 4;
    let minimum = top_k as usize * per_slot + 4;
    ensure!(
        bytes >= minimum,
        "EXL3 workspace {bytes} bytes cannot fit one token ({minimum} bytes)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: MoeGeometry = MoeGeometry {
        hidden_size: 5120,
        num_experts: 384,
        top_k: 6,
        intermediate_size: 2304,
        shared_inter_local: 576,
    };

    // Manifest only: exercise multi-GiB sizes without materializing weights.
    fn blobs(local: i64, inter: i64, twice_bits: i64) -> [OnecwTensorMeta; 3] {
        let tensor = |dtype: &str, shape: Vec<i64>, bytes: i64| OnecwTensorMeta {
            name: String::new(),
            offset: 0,
            nbytes: bytes as u64,
            dtype: dtype.into(),
            layout: EXL3_MUL1_LAYOUT.into(),
            shape,
            replicated: false,
            fnv64: 0,
            global_scale: 1.0,
        };
        let bytes = 3 * 5120 * inter * local * twice_bits / 16;
        let cols = 3 * (5120 + inter);
        [
            tensor("uint8", vec![bytes], bytes),
            tensor("fp16", vec![local, cols], local * cols * 2),
            tensor("uint32", vec![384, 4], 384 * 16),
        ]
    }

    #[test]
    fn rotating_tp_uses_global_layer_not_stage_or_first_layer_width() -> Result<()> {
        for (tp, rank, layer, inter) in [
            (1, 0, 0, 2304),
            (2, 1, 1, 1152),
            (4, 0, 8, 640),
            (4, 0, 9, 512),
            (4, 0, 11, 640),
            (8, 4, 20, 384),
            (8, 4, 21, 256),
            (8, 0, 23, 384),
        ] {
            let data = blobs(384, inter, 5);
            assert_eq!(
                validate(data.each_ref(), layer, rank, tp, MODEL)?,
                (384, inter as i32)
            );
        }
        let wrong_layer = blobs(384, 640, 4);
        assert!(validate(wrong_layer.each_ref(), 9, 0, 4, MODEL).is_err());
        let full = blobs(384, 2304, 10);
        assert!(full[0].nbytes > u64::from(u32::MAX));
        assert_eq!(validate(full.each_ref(), 0, 0, 1, MODEL)?, (384, 2304));
        Ok(())
    }

    #[test]
    fn whole_expert_ep_keeps_global_ids_and_accepts_half_bit_codes() -> Result<()> {
        let data = blobs(2, 2304, 5);
        assert_eq!(validate(data.each_ref(), 20, 2, 4, MODEL)?, (2, 2304));
        assert!(validate(data.each_ref(), 0, 0, 1, MODEL).is_err());
        assert!(validate(blobs(96, 640, 4).each_ref(), 0, 0, 4, MODEL).is_err());

        // Only global IDs 1 and 383 are owned. The second offset counts words,
        // not bytes; each K2.5 expert is exactly half of this codes payload.
        let mut meta = vec![0u8; 384 * 16];
        meta[16 + 8] = 5;
        let last = 383 * 16;
        let offset = u32::try_from(data[0].nbytes / 8)?;
        meta[last..last + 4].copy_from_slice(&offset.to_le_bytes());
        meta[last + 4] = 1;
        meta[last + 8] = 5;
        let owned = |raw: &[u8]| {
            onecat_weights::validate_exl3_mul1_v1(
                raw,
                data[0].nbytes,
                data[1].nbytes,
                384,
                5120,
                2304,
            )
        };
        assert_eq!(owned(&meta)?, 2);
        for field in [last, last + 4, last + 8, last + 12] {
            let mut bad = meta.clone();
            bad[field] ^= 2;
            assert!(owned(&bad).is_err());
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_geometry_and_manifest_before_dispatch() {
        let data = blobs(384, 512, 6);
        let valid = |t: &[OnecwTensorMeta; 3], g| validate(t.each_ref(), 9, 0, 4, g).is_ok();
        assert!(valid(&data, MODEL));
        for bad in [
            MoeGeometry {
                hidden_size: 4096,
                ..MODEL
            },
            MoeGeometry {
                intermediate_size: 1536,
                ..MODEL
            },
            MoeGeometry {
                num_experts: 385,
                ..MODEL
            },
            MoeGeometry { top_k: 0, ..MODEL },
            MoeGeometry { top_k: 9, ..MODEL },
        ] {
            assert!(!valid(&data, bad));
        }
        for i in 0..3 {
            let mut bad = data.clone();
            bad[i].layout = "row_major".into();
            assert!(!valid(&bad, MODEL));
            let mut bad = data.clone();
            bad[i].dtype = "int32".into();
            assert!(!valid(&bad, MODEL));
            let mut bad = data.clone();
            bad[i].nbytes -= 1;
            assert!(!valid(&bad, MODEL));
            let mut bad = data.clone();
            bad[i].shape.push(1);
            assert!(!valid(&bad, MODEL));
        }
        for bad in [blobs(0, 2304, 4), blobs(385, 2304, 4), blobs(384, 576, 4)] {
            assert!(!valid(&bad, MODEL));
        }
        assert!(validate(data.each_ref(), 9, 4, 4, MODEL).is_err());
        assert!(validate(data.each_ref(), 9, 0, 3, MODEL).is_err());
    }

    #[test]
    fn workspace_must_fit_one_token_not_the_entire_prefill() {
        assert!(check_workspace(6, 245_883).is_err());
        assert!(check_workspace(6, 245_884).is_ok());
        assert!(check_workspace(8, 245_884).is_err());
        assert!(check_workspace(8, 160 * 1024 * 1024).is_ok());
    }
}

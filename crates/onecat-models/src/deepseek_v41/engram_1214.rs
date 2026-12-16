// SPDX-License-Identifier: Apache-2.0
//! Shared by the offline adapter and the reader. Never take offsets or paths from a manifest.

use std::fs::{self, File, Metadata};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub const REVISION: &str = "1589ebaad349c28fa53ee02584ff0b48c1728522";
pub const HASH: &str = "engram_hash.safetensors";
pub const INDEX: &str = "engram_small.safetensors.index.json";

#[derive(Clone, Copy)]
pub struct Table {
    pub layer: usize,
    pub name: &'static str,
    pub rows: u64,
    pub codes: u64,
    pub scales: u64,
    pub size: u64,
    pub sha256: &'static str,
}

// Absolute byte positions (including the length word and padded safetensors header).
pub const TABLES: [Table; 2] = [
    Table {
        layer: 1,
        name: "model-00047-of-00048.safetensors",
        rows: 384_006_168,
        codes: 664,
        scales: 98_305_579_672,
        size: 101_535_150_936,
        sha256: "d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf",
    },
    Table {
        layer: 14,
        name: "model-00048-of-00048.safetensors",
        rows: 384_016_682,
        codes: 672,
        scales: 98_308_271_264,
        size: 101_537_926_640,
        sha256: "56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead",
    },
];

pub const PROJECTIONS: [(&str, &str, [u64; 2]); 4] = [
    ("q_weight", "BF16", [4, 5120]),
    ("k_weight", "BF16", [4, 5120]),
    ("wkv.weight", "F8_E4M3", [25600, 6144]),
    ("wkv.scale", "F8_E8M0", [800, 192]),
];

/// Validate the complete six-tensor wire layout without touching any payload bytes.
pub fn check_header(file: &File, t: Table) -> Result<()> {
    let mut len = [0; 8];
    file.read_exact_at(&mut len, 0)?;
    ensure!(
        file.metadata()?.len() == t.size && u64::from_le_bytes(len) == t.codes - 8,
        "incorrect 1214 header/file length: {}",
        t.name
    );
    let mut raw = vec![0; (t.codes - 8) as usize];
    file.read_exact_at(&mut raw, 8)?;
    validate_layout(&serde_json::from_slice(&raw)?, t)
}

fn validate_layout(header: &Value, t: Table) -> Result<()> {
    let object = header.as_object().context("invalid Engram header")?;
    ensure!(
        object.keys().filter(|k| *k != "__metadata__").count() == 6,
        "unexpected 1214 Engram tensor set"
    );
    let mut spans = Vec::new();
    let embedding = [
        ("embed.weight", "F8_E4M3", [t.rows, 256]),
        ("embed.scale", "F8_E8M0", [t.rows, 8]),
    ];
    for (suffix, dtype, shape) in embedding.into_iter().chain(PROJECTIONS) {
        let key = format!("layers.{}.engram.{suffix}", t.layer);
        let tensor = &header[&key];
        let start = tensor["data_offsets"][0]
            .as_u64()
            .context("missing offset")?;
        let width = if dtype == "BF16" { 2 } else { 1 };
        let end = start
            .checked_add(shape[0] * shape[1] * width)
            .context("Engram extent overflow")?;
        ensure!(
            tensor == &json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]})
                && (suffix != "embed.weight" || start == 0)
                && (suffix != "embed.scale" || start == t.scales - t.codes),
            "invalid 1214 Engram tensor {key}"
        );
        spans.push((start, end));
    }
    spans.sort_unstable();
    let mut at = 0;
    for (start, end) in spans {
        ensure!(start == at, "gap or overlap in {}", t.name);
        at = end;
    }
    ensure!(at == t.size - t.codes, "wrong extent for {}", t.name);
    Ok(())
}

// Same five fields as the publication receipt. This detects stale views, not hostile writers;
// both the verified originals and the separately prepared view must be kept immutable.
pub fn stamp(m: &Metadata) -> Result<Value> {
    ensure!(m.is_file(), "Engram input is not a regular file");
    let ns = |s: i64, n: i64| -> Result<i64> {
        s.checked_mul(1_000_000_000)
            .and_then(|v| v.checked_add(n))
            .context("Engram timestamp overflow")
    };
    Ok(json!([
        m.dev(),
        m.ino(),
        m.len(),
        ns(m.mtime(), m.mtime_nsec())?,
        ns(m.ctime(), m.ctime_nsec())?
    ]))
}

/// A private eight-key sidecar index, NOT a replacement for the model index. The original
/// shards also carry the unchanged projections (none are in the r1214-u01 override).
pub fn sidecar_index(root: &Path) -> Result<Value> {
    let mut weights = json!({});
    let mut files = json!({});
    for t in TABLES {
        let m = fs::metadata(root.join(t.name)).with_context(|| format!("missing {}", t.name))?;
        ensure!(m.len() == t.size, "wrong length for {}", t.name);
        files[t.name] = json!({"stat": stamp(&m)?, "sha256": t.sha256});
        for (suffix, _, _) in PROJECTIONS {
            weights[format!("layers.{}.engram.{suffix}", t.layer)] = json!(t.name);
        }
    }
    let mut index = json!({
        "metadata": {
            "layout": "onecat-engram-split-v1", "revision": REVISION,
            "hash_stat": stamp(&fs::metadata(root.join(HASH))?)?, "files": files
        },
        "weight_map": weights
    });
    // The example and CLI can resolve serde_json's preserve_order feature differently.
    index.sort_all_objects();
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_extents_and_projection_suffix() -> Result<()> {
        for t in TABLES {
            let mut h = json!({});
            let mut at = 0u64;
            let prefix = format!("layers.{}.engram", t.layer);
            assert_eq!(t.scales, t.codes + 256 * t.rows);
            assert_eq!(t.size - t.codes - 264 * t.rows, 157_521_920);
            for (name, dtype, shape) in [
                ("embed.weight", "F8_E4M3", [t.rows, 256]),
                ("embed.scale", "F8_E8M0", [t.rows, 8]),
            ]
            .into_iter()
            .chain(PROJECTIONS)
            {
                let end = at + shape[0] * shape[1] * if dtype == "BF16" { 2 } else { 1 };
                h[format!("{prefix}.{name}")] = json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [at, end]
                });
                at = end;
            }
            validate_layout(&h, t)?;
            let scale = format!("{prefix}.embed.scale");
            h[&scale]["dtype"] = json!("U8");
            assert!(validate_layout(&h, t).is_err());
            h[&scale]["dtype"] = json!("F8_E8M0");
            h[&scale]["data_offsets"][0] = json!(256);
            assert!(validate_layout(&h, t).is_err());
        }
        Ok(())
    }
}

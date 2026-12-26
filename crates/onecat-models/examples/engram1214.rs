// SPDX-License-Identifier: Apache-2.0
//! Offline: engram1214 DSEH ORIGINAL_SHARD_DIR RECEIPT_OR_--rehash [NEW_VIEW]
//! Without NEW_VIEW this only validates. Use the immutable 1214 publication receipt on
//! its original filesystem; on relocated inputs --rehash reads both entire files once.
//! Keep the new, private directory outside all model/pack trees. Set ONECAT_ENGRAM_DIR
//! to that directory only after success. Never add these links to a model index.

use std::fs::{self, File};
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use onecat_weights::SafetensorsSource;
use serde_json::{Value, json};

#[path = "engram1214/sha256.rs"]
mod sha256;
#[path = "../src/deepseek_v41/engram_1214.rs"]
mod split;

const DSEH_SHA: &str = "659cc86ca69dca3ddc82bbc2710b138256dcb983f1135eddb76da392a7665431";
const RECEIPT_SHA: &str = "f67bb963fe543d2eb940db09d85f51fcba560e3d0dcfb2c14317070b4fcbe92a";
const DSEH_LEN: usize = 517_988;
const VOCAB: usize = 129_280;

fn pinned(path: &Path, len: u64, sha: &str) -> Result<Vec<u8>> {
    let m = path.metadata()?;
    ensure!(m.is_file() && m.len() == len, "invalid {}", path.display());
    let bytes = fs::read(path)?;
    ensure!(
        sha256::hex(bytes.as_slice())? == sha,
        "SHA-256 mismatch: {}",
        path.display()
    );
    Ok(bytes)
}

// DSEH v1 is little-endian <4s8i> then V*i32, 8*i64, 48*i64, 48*i64.
// The engine wants a flat 24-head channel, not three independent 8-head channels.
fn hash_sidecar(data: &[u8]) -> Result<Vec<u8>> {
    let mut prefix = b"DSEH".to_vec();
    for word in [1i32, VOCAB as i32, 2, 4, 8, 2, 1, 14] {
        prefix.extend_from_slice(&word.to_le_bytes());
    }
    ensure!(
        data.len() == DSEH_LEN && data.starts_with(&prefix),
        "invalid 1214 DSEH v1 header or extent"
    );
    let payload = &data[prefix.len()..];
    let mut header = json!({});
    let mut at = 0;
    for (name, dtype, shape, bytes) in [
        ("token_map", "I32", json!([VOCAB]), VOCAB * 4),
        ("multipliers", "I64", json!([2, 4]), 8 * 8),
        ("primes", "I64", json!([2, 24]), 48 * 8),
        ("offsets", "I64", json!([2, 24]), 48 * 8),
    ] {
        header[format!("model.engram_{name}")] = json!({
            "dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]
        });
        at += bytes;
    }
    ensure!(at == payload.len(), "wrong DSEH payload size");
    let mut raw = serde_json::to_vec(&header)?;
    raw.resize(raw.len().next_multiple_of(8), b' ');
    let mut out = (raw.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&raw);
    out.extend_from_slice(payload);
    Ok(out)
}

fn verify_tables(root: &Path, proof: &Path) -> Result<Value> {
    let receipt: Option<Value> = if proof == Path::new("--rehash") {
        None
    } else {
        Some(serde_json::from_slice(&pinned(proof, 4126, RECEIPT_SHA)?)?)
    };
    let mut checked = json!({});
    for t in split::TABLES {
        let file = File::open(root.join(t.name)).with_context(|| t.name)?;
        let stat = split::stamp(&file.metadata()?)?;
        split::check_header(&file, t)?;
        if let Some(doc) = &receipt {
            let record = &doc["receipt"][t.name];
            ensure!(
                record["revision"] == split::REVISION
                    && record["sha256"] == t.sha256
                    && record["stat"] == stat,
                "{} not at its receipted identity; use --rehash for relocated originals",
                t.name
            );
        } else {
            // Header reads are positional, so hashing starts at byte zero.
            ensure!(sha256::hex(&file)? == t.sha256, "bad SHA-256: {}", t.name);
        }
        ensure!(stat == split::stamp(&file.metadata()?)?, "source changed");
        checked[t.name] = stat;
        println!(
            "layer {}: {} rows; codes @ {}, scales @ {}; split HF, effective bias 0",
            t.layer, t.rows, t.codes, t.scales
        );
    }
    Ok(checked)
}

fn create(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = File::create_new(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        matches!(args.len(), 3 | 4),
        "usage: engram1214 DSEH ORIGINAL_SHARD_DIR RECEIPT_OR_--rehash [NEW_VIEW]"
    );
    let hash = hash_sidecar(&pinned(&args[0], DSEH_LEN as u64, DSEH_SHA)?)?;
    let root = args[1].canonicalize()?;
    let checked = verify_tables(&root, &args[2])?;
    let Some(out) = args.get(3) else {
        return Ok(());
    };
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(
        !parent.canonicalize()?.starts_with(&root),
        "view must be outside the source tree"
    );
    fs::create_dir(out).context("need a fresh view directory with an existing parent")?;
    for t in split::TABLES {
        symlink(root.join(t.name), out.join(t.name))?;
    }
    create(&out.join(split::HASH), &hash)?;
    SafetensorsSource::open(&out.join(split::HASH))?;
    let index = split::sidecar_index(out)?;
    for t in split::TABLES {
        ensure!(
            index["metadata"]["files"][t.name]["stat"] == checked[t.name],
            "source changed before publication"
        );
    }
    // Write the opt-in index last. It names only the eight projections, never the tables.
    create(&out.join(split::INDEX), &serde_json::to_vec(&index)?)?;
    SafetensorsSource::open(&out.join(split::INDEX))?;
    println!("prepared 1214 Engram view: {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_weights::{SourceDtype, WeightSource};

    #[test]
    fn dseh_channel_order_and_wire_dtypes() -> Result<()> {
        let mut data = b"DSEH".to_vec();
        for word in [1i32, 129280, 2, 4, 8, 2, 1, 14] {
            data.extend_from_slice(&word.to_le_bytes());
        }
        data.resize(36 + 4 * VOCAB, 0);
        data[44..48].copy_from_slice(&2i32.to_le_bytes());
        for word in 0..104i64 {
            data.extend_from_slice(&(word + (1i64 << 40)).to_le_bytes());
        }
        let path =
            std::env::temp_dir().join(format!("engram1214-{}.safetensors", std::process::id()));
        create(&path, &hash_sidecar(&data)?)?;
        let hf = SafetensorsSource::open(&path)?;
        fs::remove_file(path)?;
        let map = hf.meta("model.engram_token_map").context("token map")?;
        assert_eq!(map.dtype, SourceDtype::I32);
        assert_eq!(map.shape, [VOCAB]);
        assert_eq!(hf.read_tensor_vec(&map.name)?, data[36..36 + VOCAB * 4]);
        for (key, width, start) in [
            ("multipliers", 4, 0),
            ("primes", 24, 8),
            ("offsets", 24, 56),
        ] {
            let name = format!("model.engram_{key}");
            let meta = hf.meta(&name).context("hash tensor")?;
            assert_eq!(meta.dtype, SourceDtype::I64);
            assert_eq!(meta.shape, [2, width]);
            for channel in 0..2 {
                let off = 36 + 4 * VOCAB + (start + channel * width) * 8;
                assert_eq!(
                    hf.read_row_slice(&name, channel, 1)?,
                    data[off..off + 8 * width]
                );
            }
        }
        data[32] = 1;
        assert!(hash_sidecar(&data).is_err());
        assert!(hash_sidecar(&data[..35]).is_err());
        Ok(())
    }
}

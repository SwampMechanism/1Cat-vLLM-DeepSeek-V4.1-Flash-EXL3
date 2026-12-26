// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Engram row storage, concurrent pread and RAM cache.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail, ensure};
use onecat_plan::model_config::ModelSources;
use rayon::prelude::*;

use super::types::DSV41_ENGRAM_ROW_BYTES;

#[path = "engram_1214.rs"]
pub(super) mod split;

pub(super) const DSV41_ENGRAM_CACHE_BITS: usize = 20;
pub(super) const DSV41_ENGRAM_CACHE_SIZE: usize = 1 << DSV41_ENGRAM_CACHE_BITS;
const CACHE_MUL: u64 = 0x9E37_79B9_7F4A_7C15;

/// Locate Engram sidecars shipped with the pack or model (or their `engram/`
/// subdirectories), with an optional `ONECAT_ENGRAM_DIR` fallback.
pub(super) fn engram_paths(
    sources: &ModelSources,
    layer: usize,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let filename = format!("engram-{layer:02}.rows");
    let model = &sources.model_dir;
    let pack = &sources.pack_dir;
    let mut dirs = [pack, model]
        .into_iter()
        .filter(|p| !p.as_os_str().is_empty())
        .flat_map(|p| [p.to_owned(), p.join("engram")])
        .collect::<Vec<_>>();
    let env_dir = std::env::var_os("ONECAT_ENGRAM_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = env_dir {
        let sub = dir.join("engram");
        dirs.push(dir);
        dirs.push(sub);
    }
    // Only the offline adapter's private index opts in. Never infer a revision from the
    // presence of HF shards, or pair a split hash/projection bundle with legacy rows.
    // A legacy packed bundle is not evidence of the 1214 revision. It must
    // not shadow the authenticated view even when present beside the model.
    let require_1214 = onecat_weights::is_exl3_stage(pack)?;
    let complete = |dir: &Path| {
        dir.join(split::INDEX).is_file()
            || (!require_1214
                && dir.join(split::HASH).is_file()
                && dir.join("engram_small.safetensors").is_file())
    };
    let root = dirs
        .iter()
        .find(|p| complete(p.as_path()))
        .with_context(|| {
            if require_1214 {
                return format!("EXL3 layer {layer} needs a verified engram1214 view; set ONECAT_ENGRAM_DIR");
            }
            format!(
                "DeepSeek layer {layer} requires packed Engram sidecars or a prepared engram1214 view in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?
        .clone();
    let index = root.join(split::INDEX);
    if index.is_file() {
        let table = split::TABLES
            .iter()
            .find(|t| t.layer == layer)
            .context("unknown 1214 Engram layer")?;
        ensure!(
            !root.join("engram_small.safetensors").exists()
                && !root.join("engram-01.rows").exists()
                && !root.join("engram-14.rows").exists(),
            "mixed packed and split Engram bundle: {}",
            root.display()
        );
        let expected = serde_json::to_vec(&split::sidecar_index(&root)?)?;
        ensure!(
            index.metadata()?.len() == expected.len() as u64 && std::fs::read(&index)? == expected,
            "stale or invalid 1214 Engram index {}; revalidate the immutable inputs",
            index.display()
        );
        return Ok((root.join(split::HASH), index, root.join(table.name)));
    }
    let file = dirs
        .iter()
        .map(|dir| dir.join(&filename))
        .find(|p| p.is_file())
        .with_context(|| {
            format!(
                "DeepSeek layer {layer} requires {filename} and its .json metadata in {}, {}, or ONECAT_ENGRAM_DIR",
                model.display(),
                pack.display()
            )
        })?;
    Ok((
        root.join("engram_hash.safetensors"),
        root.join("engram_small.safetensors"),
        file,
    ))
}

pub(super) enum EngramRows {
    Packed(File),
    Split(File, split::Table),
}

impl EngramRows {
    pub(super) fn read(&self, id: u64, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Packed(file) => {
                let off = id
                    .checked_mul(DSV41_ENGRAM_ROW_BYTES as u64)
                    .context("Engram row offset overflow")?;
                file.read_exact_at(dst, off)?;
            }
            Self::Split(file, t) => {
                ensure!(id < t.rows, "Engram row {id} outside layer {}", t.layer);
                let (codes, scales) = dst.split_at_mut(256);
                file.read_exact_at(codes, t.codes + id * 256)?;
                file.read_exact_at(scales, t.scales + id * 8)?;
                // Hold unqualified exponents and NaNs before they reach the cache/GPU. The
                // E4M3 decoder would otherwise interpret the two NaN encodings as finite.
                ensure!(
                    scales.iter().all(|s| (112..=133).contains(s))
                        && !codes.iter().any(|b| b & 0x7f == 0x7f),
                    "1214 Engram layer {} row {id}: invalid code or out-of-range zero-bias scale",
                    t.layer
                );
            }
        }
        Ok(())
    }
}

pub(super) fn open_engram_rows(
    path: &Path,
    layer: usize,
    rows: u64,
) -> Result<(Arc<EngramRows>, i32)> {
    if let Some(&t) = split::TABLES
        .iter()
        .find(|t| path.file_name().is_some_and(|name| name == t.name))
    {
        let file = File::open(path)?;
        ensure!(
            t.layer == layer && rows == t.rows,
            "wrong 1214 Engram table for layer {layer} ({rows} rows)"
        );
        split::check_header(&file, t)?;
        // Original split HF uses zero bias on BOTH the row and WKV sides. In particular,
        // 133 - scale_max is the packed repacker's fallback, not the split HF bias.
        return Ok((Arc::new(EngramRows::Split(file, t)), 0));
    }
    let metadata = path.with_extension("json");
    let raw = std::fs::read(&metadata)
        .with_context(|| format!("missing Engram row metadata {}", metadata.display()))?;
    let meta: serde_json::Value =
        serde_json::from_slice(&raw).with_context(|| format!("invalid {}", metadata.display()))?;
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if meta["layer"] != layer
        || meta["row_bytes"] != DSV41_ENGRAM_ROW_BYTES
        || meta["rows"] != rows
        || rows.checked_mul(DSV41_ENGRAM_ROW_BYTES as u64) != Some(file.metadata()?.len())
    {
        bail!(
            "Engram layer {layer} needs {rows} rows of {DSV41_ENGRAM_ROW_BYTES} bytes, check {} and {}",
            path.display(),
            metadata.display()
        );
    }
    let bias = meta["row_bias"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .with_context(|| format!("missing or invalid row_bias in {}", metadata.display()))?;
    Ok((Arc::new(EngramRows::Packed(file)), bias))
}

// Keep the CPU pool local to the stage. Each batch borrows its own buffers
// until all reads finish, including when another batch is submitted concurrently.
pub(super) struct EngramPreadPool(rayon::ThreadPool);

impl EngramPreadPool {
    pub(super) fn new(n_threads: usize) -> Result<Self> {
        Ok(Self(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .thread_name(|tid| format!("engram-pread-{tid}"))
                .build()?,
        ))
    }

    pub(super) fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        self.0.spawn(job);
    }

    pub(super) fn read_rows(
        &self,
        file: &EngramRows,
        row_ids: &[u64],
        raw: &mut [u8],
    ) -> Result<()> {
        ensure!(
            row_ids.len().checked_mul(DSV41_ENGRAM_ROW_BYTES) == Some(raw.len()),
            "wrong Engram row buffer size"
        );
        let read = |(dst, &id): (&mut [u8], &u64)| file.read(id, dst);
        if row_ids.len() <= 4 {
            raw.chunks_mut(DSV41_ENGRAM_ROW_BYTES)
                .zip(row_ids)
                .try_for_each(read)?;
        } else {
            self.0.install(|| {
                raw.par_chunks_mut(DSV41_ENGRAM_ROW_BYTES)
                    .zip(row_ids)
                    .try_for_each(read)
            })?;
        }
        Ok(())
    }
}

#[cfg(feature = "engram-assoc4")]
#[path = "engram_assoc4.rs"]
mod assoc4;
#[cfg(feature = "engram-assoc4")]
pub(super) use assoc4::EngramRowRamCache;

#[cfg(not(feature = "engram-assoc4"))]
pub(super) struct EngramRowRamCache {
    keys: Vec<u64>,
    data: Vec<u8>, // [DSV41_ENGRAM_CACHE_SIZE * DSV41_ENGRAM_ROW_BYTES]
}

#[cfg(not(feature = "engram-assoc4"))]
impl EngramRowRamCache {
    pub(super) fn new() -> Self {
        Self {
            keys: vec![u64::MAX; DSV41_ENGRAM_CACHE_SIZE],
            data: vec![0u8; DSV41_ENGRAM_CACHE_SIZE * DSV41_ENGRAM_ROW_BYTES],
        }
    }

    #[inline]
    fn slot(row_id: u64) -> usize {
        (row_id.wrapping_mul(CACHE_MUL) >> (64 - DSV41_ENGRAM_CACHE_BITS)) as usize
    }

    #[inline]
    pub(super) fn get(&self, row_id: u64) -> Option<&[u8]> {
        let s = Self::slot(row_id);
        if self.keys[s] == row_id {
            let off = s * DSV41_ENGRAM_ROW_BYTES;
            Some(&self.data[off..off + DSV41_ENGRAM_ROW_BYTES])
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn put(&mut self, row_id: u64, bytes: &[u8]) {
        let s = Self::slot(row_id);
        self.keys[s] = row_id;
        let off = s * DSV41_ENGRAM_ROW_BYTES;
        self.data[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(bytes);
    }
}

pub(super) fn fill_engram_rows_cached(
    pread_pool: &EngramPreadPool,
    ram_cache_mu: &Mutex<EngramRowRamCache>,
    file: &EngramRows,
    row_ids: &[u64],
    dst: &mut [u8],
) -> Result<()> {
    let active_rows = row_ids.len();
    let active_bytes = active_rows * DSV41_ENGRAM_ROW_BYTES;
    if dst.len() > active_bytes {
        dst[active_bytes..].fill(0);
    }
    if active_rows == 0 {
        return Ok(());
    }

    // 1. Check the RAM cache and deduplicate misses.
    let mut miss_positions: Vec<(usize, u64)> = Vec::new();
    let mut unique_map: HashMap<u64, usize> = HashMap::new();
    let mut unique_ids: Vec<u64> = Vec::new();
    {
        let cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (idx, &rid) in row_ids.iter().enumerate() {
            if let Some(hit) = cache.get(rid) {
                let off = idx * DSV41_ENGRAM_ROW_BYTES;
                dst[off..off + DSV41_ENGRAM_ROW_BYTES].copy_from_slice(hit);
            } else {
                miss_positions.push((idx, rid));
                if let std::collections::hash_map::Entry::Vacant(e) = unique_map.entry(rid) {
                    e.insert(unique_ids.len());
                    unique_ids.push(rid);
                }
            }
        }
    }

    if unique_ids.is_empty() {
        return Ok(());
    }

    // 2. Sort unique missing row_ids ascending for optimal OS page-cache / NFS read-ahead.
    unique_ids.sort_unstable();
    for (pos, &rid) in unique_ids.iter().enumerate() {
        unique_map.insert(rid, pos);
    }

    let mut miss_raw = vec![0u8; unique_ids.len() * DSV41_ENGRAM_ROW_BYTES];
    pread_pool.read_rows(file, &unique_ids, &mut miss_raw)?;

    // 3. Populate RAM cache and scatter into destination buffer.
    {
        let mut cache = ram_cache_mu
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (u_idx, &rid) in unique_ids.iter().enumerate() {
            let src_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
            cache.put(rid, &miss_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
        }
    }
    for &(dst_idx, rid) in &miss_positions {
        let u_idx = unique_map[&rid];
        let src_off = u_idx * DSV41_ENGRAM_ROW_BYTES;
        let dst_off = dst_idx * DSV41_ENGRAM_ROW_BYTES;
        dst[dst_off..dst_off + DSV41_ENGRAM_ROW_BYTES]
            .copy_from_slice(&miss_raw[src_off..src_off + DSV41_ENGRAM_ROW_BYTES]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_pread_preserves_codes_scales_order_and_rejects_unknowns() -> Result<()> {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("onecat-split-{}", std::process::id()));
        let mut f = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        let table = split::Table {
            rows: 6,
            codes: 16,
            scales: 16 + 6 * 256,
            ..split::TABLES[0]
        };
        f.write_all(&[0; 16])?;
        for code in [0x80, 0x01, 0xfe, 0x7f, 0xff, 0] {
            f.write_all(&[code; 256])?;
        }
        for scale in [112, 128, 133, 122, 120, 134] {
            f.write_all(&[scale; 8])?;
        }
        let rows = EngramRows::Split(f, table);
        let pool = EngramPreadPool::new(2)?;
        let mut dst = [0; 5 * 264];
        pool.read_rows(&rows, &[2, 0, 1, 2, 1], &mut dst)?;
        let expected = [(0xfe, 133), (0x80, 112), (1, 128), (0xfe, 133), (1, 128)];
        for (row, (code, scale)) in dst.chunks_exact(264).zip(expected) {
            assert_eq!(row[..256], [code; 256]);
            assert_eq!(row[256..], [scale; 8]);
        }
        for id in [3, 4, 5, 6, u64::MAX] {
            assert!(pool.read_rows(&rows, &[id], &mut dst[..264]).is_err());
        }
        assert!(pool.read_rows(&rows, &[0], &mut dst[..263]).is_err());
        Ok(())
    }
}

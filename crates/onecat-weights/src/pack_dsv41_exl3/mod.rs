// SPDX-License-Identifier: Apache-2.0
//! Bounded, ordered EXL3 MUL1 expert streaming for the DeepSeek-V4.1 backbone.

use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::exl3::{
    EXL3_MUL1_LAYOUT, exl3_tp_slice, expert_bytes, scale_row_bytes, validate_exl3_mul1_v1,
};
use crate::onecw_writer::{ONECW_RESERVED_PREFIX, OnecwWriteStats, TempFileGuard};
use crate::pack_dsv41_layers::finalize_and_verify;
use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline, write_ranks_parallel};
use crate::st_reader::{RawSafetensorsStore, is_routed};
use crate::stream_writer::StreamingOnecwWriter;

mod placement;
mod plan;
#[cfg(test)]
mod tests;

pub(crate) use placement::EpProfile;
use plan::{FLASH_1214, Geometry, validate_bank};
pub(crate) use plan::{PLAN_FILE, Plan, plan_bytes};

const MUL1: [u8; 4] = 0x83dc_d12du32.to_le_bytes();
const BATCH: usize = 4;
pub(crate) const BANK_ARCH: &str = "DeepseekV41Exl3Bank";

/// Maximum input size of an offline EXL3 Top6 histogram, including whitespace.
pub const EXL3_TOP6_MAX_BYTES: usize = 1024 * 1024;

#[derive(Clone)]
struct Shard {
    channels: Range<usize>,
    code_bytes: u64,
    rows: usize,
    meta: Vec<u8>,
}

/// Longest processing time first. Charge the actual three code matrices and
/// six FP16 vectors, not floating point BPW. Break ties by expert id, then rank.
fn owners(g: Geometry, widths: &[u8], tp: usize) -> Result<Vec<usize>> {
    ensure!(widths.len() >= tp, "too few experts for EXL3 EP{tp}");
    let scales = scale_row_bytes(g.hidden, g.inter)?;
    let mut order: Vec<_> = (0..widths.len()).collect();
    order.sort_by_key(|&e| std::cmp::Reverse(widths[e]));
    let mut loads = vec![0u64; tp];
    let mut result = vec![0; widths.len()];
    for e in order {
        let (rank, load) = loads
            .iter_mut()
            .enumerate()
            .min_by_key(|(_, bytes)| **bytes)
            .context("empty EXL3 EP group")?;
        let codes = expert_bytes(g.hidden, g.inter, widths[e])?;
        *load = load
            .checked_add(codes)
            .and_then(|n| n.checked_add(scales))
            .context("EP byte count overflow")?;
        result[e] = rank;
    }
    Ok(result)
}

fn shards(g: Geometry, widths: &[u8], tp: usize, layer: usize, ep: bool) -> Result<Vec<Shard>> {
    ensure!(
        matches!(tp, 1 | 2 | 4 | 8) && widths.len() == g.experts,
        "invalid EXL3 TP or expert count"
    );
    let placement = ep.then(|| owners(g, widths, tp)).transpose()?;
    build_shards(g, widths, tp, layer, placement.as_deref())
}

fn build_shards(
    g: Geometry,
    widths: &[u8],
    tp: usize,
    layer: usize,
    placement: Option<&[usize]>,
) -> Result<Vec<Shard>> {
    if let Some(ids) = placement {
        ensure!(
            ids.len() == widths.len() && ids.iter().all(|&r| r < tp),
            "invalid EXL3 owners at layer {layer}"
        );
    }
    let mut shards = Vec::with_capacity(tp);
    for rank in 0..tp {
        let channels = if placement.is_some() {
            0..g.inter
        } else {
            exl3_tp_slice(g.inter, tp, rank, layer)?
        };
        let mut code_bytes = 0u64;
        let mut rows = 0usize;
        let mut meta = Vec::with_capacity(g.experts * 16);
        for (e, &twice) in widths.iter().enumerate() {
            if placement.is_some_and(|p| p[e] != rank) {
                meta.extend_from_slice(&[0; 16]);
                continue;
            }
            let offset = u32::try_from(code_bytes / 4).context("EXL3 code offset overflow")?;
            for word in [offset, u32::try_from(rows)?, u32::from(twice), 0] {
                meta.extend_from_slice(&word.to_le_bytes());
            }
            let bytes = expert_bytes(g.hidden, channels.len(), twice)?;
            code_bytes = code_bytes
                .checked_add(bytes)
                .context("EXL3 code length overflow")?;
            rows += 1;
        }
        ensure!(
            code_bytes / 4 <= u32::MAX as u64,
            "EXL3 codes exceed u32 word span"
        );
        shards.push(Shard {
            channels,
            code_bytes,
            rows,
            meta,
        });
    }
    Ok(shards)
}

// Never stage over another generation's rank*.1cw, .tmp or stage_info.json.
// An interrupted explicit pack stays isolated. Auto-packs already use a fresh
// directory. Hold the guard until *all* ranks and the manifest are finalized.
pub(crate) fn reserve_output(dir: &Path, bytes: u64) -> Result<TempFileGuard> {
    std::fs::create_dir_all(dir)?;
    let occupied = || {
        format!(
            "EXL3 needs a fresh, empty output directory: {}",
            dir.display()
        )
    };
    ensure!(std::fs::read_dir(dir)?.next().is_none(), "{}", occupied());
    let lock = dir.join(".exl3-packing");
    std::fs::File::create_new(&lock).with_context(occupied)?;
    let guard = TempFileGuard::new(lock);
    // A different writer could have finished between the directory scan and lock.
    for entry in std::fs::read_dir(dir)? {
        ensure!(entry?.path() == guard.path(), "{}", occupied());
    }
    crate::PackCache::new(dir).check_output_space(bytes)?;
    Ok(guard)
}

fn bank_disk_bytes(g: Geometry, shards: &[Shard]) -> Result<u64> {
    shards.iter().try_fold(0u64, |total, part| {
        total
            .checked_add(part.bank_bytes(g)?)
            .context("EXL3 bank size overflow")
    })
}

impl Shard {
    // These three non-replicated tensors also occupy this much of the rank arena.
    fn bank_bytes(&self, g: Geometry) -> Result<u64> {
        use crate::format::ONECW_TENSOR_ALIGN as ALIGN;
        let scales = scale_row_bytes(g.hidden, self.channels.len())?
            .checked_mul(self.rows as u64)
            .context("EXL3 scale size overflow")?;
        [self.code_bytes, scales, self.meta.len() as u64]
            .into_iter()
            .try_fold(0u64, |total, n| {
                total.checked_add(n.checked_next_multiple_of(ALIGN)?)
            })
            .context("EXL3 aligned bank size overflow")
    }

    fn owns(&self, e: usize) -> bool {
        // Low byte of the third LE u32: twice_bits, or zero for non-owners.
        self.meta[e * 16 + 8] != 0
    }
}

#[derive(Default)]
struct Chunk {
    codes: Vec<u8>,
    scales: Vec<u8>,
}

fn read_scale(store: &RawSafetensorsStore, key: &str) -> Result<Vec<u8>> {
    let raw = store.read_tensor(key)?;
    let mut nonzero = false;
    for &pair in raw.as_chunks::<2>().0 {
        let mag = u16::from_le_bytes(pair) & 0x7fff;
        ensure!(mag < 0x7c00, "non-finite EXL3 scale in '{key}'");
        nonzero |= mag != 0;
    }
    ensure!(nonzero, "all-zero EXL3 scale vector '{key}'");
    Ok(raw)
}

/// Stock [in/16, out/16, 16*K] i16 -> [out/32, in/16, 2, 16*K].
/// Copy pairs of tiles verbatim, including the W=40 half-bit case.
fn append_strips(
    out: &mut Vec<u8>,
    src: &[u8],
    inputs: Range<usize>,
    outputs: Range<usize>,
    full_out: usize,
    twice: u8,
) {
    let pair = 2 * 2 * 8 * usize::from(twice);
    let stride = full_out / 32 * pair;
    let rows = &src[inputs.start / 16 * stride..inputs.end / 16 * stride];
    for strip in outputs.start / 32..outputs.end / 32 {
        let start = strip * pair;
        for row in rows.chunks_exact(stride) {
            out.extend_from_slice(&row[start..start + pair]);
        }
    }
}

fn prepare_batch(
    store: &RawSafetensorsStore,
    lp: &str,
    g: Geometry,
    widths: &[u8],
    shards: &[Shard],
    batch: usize,
) -> Result<Vec<Chunk>> {
    let experts = batch * BATCH..((batch + 1) * BATCH).min(g.experts);
    let mut chunks = Vec::with_capacity(shards.len());
    for shard in shards {
        let mut chunk = Chunk::default();
        let mut capacity = 0usize;
        for e in experts.clone().filter(|&e| shard.owns(e)) {
            let bytes = expert_bytes(g.hidden, shard.channels.len(), widths[e])?;
            capacity = capacity
                .checked_add(usize::try_from(bytes)?)
                .context("EXL3 batch overflow")?;
        }
        chunk.codes.try_reserve_exact(capacity)?;
        chunks.push(chunk);
    }
    for e in experts {
        let mut su = Vec::with_capacity(3);
        let mut sv = Vec::with_capacity(3);
        for proj in [1, 3, 2] {
            let base = format!("{lp}.ffn.experts.{e}.w{proj}");
            let raw = store.read_tensor(&format!("{base}.trellis"))?;
            su.push(read_scale(store, &format!("{base}.suh"))?);
            sv.push(read_scale(store, &format!("{base}.svh"))?);
            ensure!(
                store.read_tensor(&format!("{base}.mul1"))? == MUL1,
                "wrong MUL1 marker in '{base}.mul1'"
            );
            for (shard, chunk) in shards.iter().zip(&mut chunks) {
                if !shard.owns(e) {
                    continue;
                }
                let local = shard.channels.clone();
                let (input, output, full_out) = if proj == 2 {
                    (local, 0..g.hidden, g.hidden)
                } else {
                    (0..g.hidden, local, g.inter)
                };
                append_strips(&mut chunk.codes, &raw, input, output, full_out, widths[e]);
            }
        }
        for (shard, chunk) in shards.iter().zip(&mut chunks) {
            if shard.owns(e) {
                let i = 2 * shard.channels.start..2 * shard.channels.end;
                // SU1 H, SU3 H, SV1 I, SV3 I, SU2 I, SV2 H.
                for v in [
                    su[0].as_slice(),
                    &su[1],
                    &sv[0][i.clone()],
                    &sv[1][i.clone()],
                    &su[2][i],
                    &sv[2],
                ] {
                    chunk.scales.extend_from_slice(v);
                }
            }
        }
    }
    Ok(chunks)
}

impl Plan {
    // Both disk preflight and streaming use the very same profiled metadata.
    // No profile: retain per-layer LPT for EP and the original rotating TP split.
    fn layer_shards(&self, layer: usize, tp: usize) -> Result<Cow<'_, [Shard]>> {
        if let Some(stage) = &self.profiled {
            ensure!(self.ep, "EXL3 Top6 placement requires EP");
            return Ok(Cow::Borrowed(stage.shards(layer, tp)?));
        }
        let row = self.rows.get(layer).context("missing EXL3 plan row")?;
        Ok(Cow::Owned(shards(self.geometry, row, tp, layer, self.ep)?))
    }

    /// Preflight before the first rank file, for explicit and cached packs.
    /// Budget the actual on-disk PP stage, not the source directory or the VRAM
    /// arenas. In particular H-wide scale vectors are duplicated by TP, but the
    /// two large Engram tables and the other stage's banks are never emitted.
    pub(crate) fn disk_budget(
        &self,
        store: &RawSafetensorsStore,
        opts: &crate::pack_dsv41::Dsv41PackOptions,
        stage: Range<usize>,
    ) -> Result<u64> {
        use crate::format::ONECW_TENSOR_ALIGN as ALIGN;
        use crate::st_reader::RawStDtype;
        let tp = opts.tp_size as u64;
        let replicas = if opts.dedup_replicated { 1 } else { tp };
        let mut bytes = tp * ONECW_RESERVED_PREFIX;
        if let Some(profiled) = &self.profiled {
            ensure!(stage == profiled.range, "EXL3 Top6 stage mismatch");
        }
        for layer in stage.clone() {
            let parts = self.layer_shards(layer, opts.tp_size)?;
            bytes += bank_disk_bytes(self.geometry, &parts)?;
        }
        for name in store.keys() {
            let (copies, elem) = match name.as_str() {
                "embed.weight" | "model.embed_tokens.weight" if stage.start == 0 => (replicas, 2),
                "head.weight" | "lm_head.weight" if stage.end == self.geometry.layers => {
                    (if opts.shard_lm_head { 1 } else { replicas }, 2)
                }
                "norm.weight" | "model.norm.weight" if stage.end == self.geometry.layers => {
                    (replicas, 2)
                }
                n if stage.start == 0
                    && (n.starts_with("visual.") || n.starts_with("model.visual.")) =>
                {
                    (replicas, 4)
                }
                n if n.starts_with("layers.")
                    && !is_routed(n)
                    && !n.contains(".engram.")
                    && crate::tensor_layer_idx(n).is_some_and(|l| stage.contains(&l)) =>
                {
                    let sharded = [
                        ".attn.wq_b.",
                        ".attn.wo_a.",
                        ".attn.wo_b.",
                        ".attn.attn_sink",
                        ".attn.indexer.wq_b.",
                        ".attn.indexer.weights_proj.",
                        ".ffn.shared_experts.",
                    ]
                    .iter()
                    .any(|s| n.contains(s));
                    // Upper bound for converted scales, FP32 parameters and FP16 norms.
                    (if sharded { 1 } else { replicas }, 4)
                }
                _ => continue,
            };
            let meta = store
                .meta(name)
                .context("missing dense tensor descriptor")?;
            let elem = if meta.dtype == RawStDtype::Fp8E4m3
                && name.starts_with("layers.")
                && name.ends_with(".weight")
            {
                1
            } else {
                elem
            };
            let count = (meta.byte_len / meta.dtype.elem_bytes()) as u64;
            bytes = bytes
                .saturating_add(count.saturating_mul(elem * copies))
                .saturating_add(tp * ALIGN);
        }
        Ok(bytes)
    }

    pub(crate) fn emit(
        &self,
        writers: &mut [StreamingOnecwWriter],
        store: &RawSafetensorsStore,
        layer: usize,
        checksum: bool,
    ) -> Result<()> {
        let widths = self.rows.get(layer).context("missing EXL3 layer")?;
        let parts = self.layer_shards(layer, writers.len())?;
        emit_layer(
            writers,
            store,
            layer,
            self.geometry,
            widths,
            &parts,
            checksum,
        )
    }
}

fn emit_layer(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    layer: usize,
    g: Geometry,
    widths: &[u8],
    shards: &[Shard],
    checksum: bool,
) -> Result<()> {
    let lp = format!("layers.{layer}");
    let prefix = format!("{lp}.ffn.experts.exl3");
    let mut scales: Vec<Vec<u8>> = Vec::with_capacity(writers.len());
    for (w, shard) in writers.iter_mut().zip(shards) {
        let row = scale_row_bytes(g.hidden, shard.channels.len())?;
        let size = row
            .checked_mul(shard.rows as u64)
            .context("EXL3 scale size overflow")?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(usize::try_from(size)?)?;
        scales.push(buf);
        w.begin_streamed_tensor(
            format!("{prefix}.codes"),
            "uint8",
            EXL3_MUL1_LAYOUT,
            vec![i64::try_from(shard.code_bytes)?],
            shard.code_bytes,
            false,
            1.0,
            checksum,
        )?;
    }
    // Four batches in flight, one source projection at a time per worker. No
    // full-layer code buffers, second trellis pass, or per-TP-rank source reads.
    run_ordered_pipeline(
        g.experts.div_ceil(BATCH),
        4,
        packer_threads().min(4),
        |batch| prepare_batch(store, &lp, g, widths, shards, batch),
        |_, chunks| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&chunks[r].codes))?;
            for (r, chunk) in chunks.into_iter().enumerate() {
                scales[r].extend_from_slice(&chunk.scales);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        let shard = &shards[r];
        let local = shard.channels.len();
        let rows = validate_exl3_mul1_v1(
            &shard.meta,
            shard.code_bytes,
            scales[r].len() as u64,
            g.experts,
            g.hidden,
            local,
        )?;
        w.end_streamed_tensor()?;
        w.add_tensor(
            format!("{prefix}.scales"),
            Some(&scales[r]),
            "fp16",
            EXL3_MUL1_LAYOUT,
            vec![rows as i64, (3 * (g.hidden + local)) as i64],
            scales[r].len() as u64,
            false,
            1.0,
            checksum,
        )?;
        w.add_tensor(
            format!("{prefix}.meta"),
            Some(&shard.meta),
            "uint32",
            EXL3_MUL1_LAYOUT,
            vec![g.experts as i64, 4],
            shard.meta.len() as u64,
            false,
            1.0,
            checksum,
        )
    })?;
    store.release_shard(&format!("{lp}.ffn.experts.0.w1.trellis"));
    Ok(())
}

/// Pack only one complete 1214 routed layer (384 experts, H=5120, I=2304)
/// for A/B checks. `source` may be one safetensors file or an indexed directory.
/// A sibling digit plan, if present, must agree. The result contains just the
/// three production tensors per rank; it is **not** a runnable full model.
pub fn pack_exl3_1214_bank(
    source: &Path,
    out_dir: &Path,
    layer: usize,
    tp: usize,
    ep: bool,
) -> Result<Vec<OnecwWriteStats>> {
    let g = FLASH_1214;
    ensure!(
        layer < g.layers && matches!(tp, 1 | 2 | 4 | 8),
        "invalid 1214 layer or TP"
    );
    let dir = if source.is_dir() {
        source
    } else {
        source.parent().context("missing bank parent")?
    };
    let raw = plan_bytes(dir)?;
    let plan = raw
        .as_deref()
        .map(|b| Plan::from_digits(b, g))
        .transpose()?;
    let store = RawSafetensorsStore::open_exl3(source)?;
    let prefix = format!("layers.{layer}.");
    let count = store
        .keys()
        .iter()
        .filter(|k| k.starts_with(&prefix) && is_routed(k))
        .count();
    ensure!(
        count == 12 * g.experts,
        "layer {layer} has {count} routed keys, expected 4608"
    );
    let planned = plan.as_ref().map(|p| p.rows[layer].as_slice());
    let widths = validate_bank(&store, g, layer, planned)?;
    let ep = ep || plan.is_some_and(|p| p.ep);
    let parts = shards(g, &widths, tp, layer, ep)?;
    let bytes = tp as u64 * ONECW_RESERVED_PREFIX + bank_disk_bytes(g, &parts)?;
    let _output = reserve_output(out_dir, bytes)?;
    let mut writers = (0..tp)
        .map(|rank| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{rank}.1cw")),
                rank as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(layer),
                Some(layer + 1),
                BANK_ARCH,
                false,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    emit_layer(&mut writers, &store, layer, g, &widths, &parts, false)?;
    finalize_and_verify(writers, false)
}

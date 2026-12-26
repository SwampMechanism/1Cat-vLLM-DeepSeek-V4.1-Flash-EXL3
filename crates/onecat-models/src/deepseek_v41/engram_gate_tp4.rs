// SPDX-License-Identifier: Apache-2.0
//! One complete K and one quarter of V per rank. The load-time decision uses
//! only the shared TP plan and SharedEngramHost's verified 1214 index. A local
//! miss is a load error (stage_rank_init wraps new_with_pp in tp.check), never
//! permission to send a different number of bytes from the other three ranks.

use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatNgramGateDesc, OnecatStream,
    Session, comm, mem, mhc,
};
use onecat_weights::WeightSource;

use super::{DSV41_RMS_EPS, DeepseekV41Rank, EngramGpuWeights};
use crate::deepseek_v41::engram_io::split;
use crate::deepseek_v41::types::{DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES};

const TP: usize = 4;
const H: usize = 5120;
const V: usize = H / TP;
const LOCAL: usize = H + V;
const HIDDEN_BYTES: usize = TP * H * 4;
// EngramPacket in mla_dspark_engram.cu: V, gate, three initialized pad words.
const PACKET: usize = V * 2 + 16;
const CHUNK: usize = 1024;

#[derive(Clone, Copy)]
pub(super) struct Owner {
    rank: usize,
    layer: usize,
    stream: OnecatStream,
}

fn enabled(path: &Path, tp: usize) -> bool {
    tp == TP && path.ends_with(split::INDEX)
}

// Both cuts are N32-aligned. Apply the same permutation to codes and scales
// BEFORE the ordinary in-place QPN8 prepack. Never change N, K or split-K.
fn cuts(rank: usize, block: usize) -> [Range<usize>; 2] {
    let k = rank * H;
    let v = TP * H + rank * V;
    [k / block..(k + H) / block, v / block..(v + V) / block]
}

impl Owner {
    pub(super) fn admit(
        path: &Path,
        tp: usize,
        rank: usize,
        layer: usize,
        hidden: usize,
        bias: i32,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if !enabled(path, tp) {
            return Ok(None);
        }
        ensure!(
            rank < TP && matches!(layer, 1 | 14) && hidden == H && bias == 0 && !stream.is_null(),
            "invalid 1214 Engram TP4 projection geometry"
        );
        Ok(Some(Self {
            rank,
            layer,
            stream,
        }))
    }

    pub(super) fn check_source(self, sf: &impl WeightSource) -> Result<()> {
        for (suffix, dtype, [rows, cols]) in split::PROJECTIONS {
            let key = format!("layers.{}.engram.{suffix}", self.layer);
            ensure!(
                sf.meta(&key).is_some_and(|m| {
                    m.dtype.as_str() == dtype && m.shape == [rows as usize, cols as usize]
                }),
                "invalid 1214 Engram tensor {key}"
            );
        }
        Ok(())
    }

    pub(super) fn read(self, sf: &impl WeightSource, key: &str, block: usize) -> Result<Vec<u8>> {
        let [k, v] = cuts(self.rank, block);
        let mut bytes = sf.read_row_slice(key, k.start, k.len())?;
        bytes.extend(sf.read_row_slice(key, v.start, v.len())?);
        Ok(bytes)
    }

    pub(super) fn bind<'a>(
        self,
        model: &'a DeepseekV41Rank,
        w: &'a EngramGpuWeights,
        comm: Option<&'a Comm>,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<Gate<'a>> {
        let tp = comm.context("missing Engram TP4 communicator")?;
        let channel = model
            .engram_channels
            .get(w.channel)
            .context("Engram channel")?;
        ensure!(
            model.tp_size == TP
                && model.rank == self.rank
                && stream == self.stream
                && tp.is_local_p2p()
                && tp.has_nvlink_p2p()
                && tp.world_size() == TP as i32
                && tp.rank() == self.rank as i32
                && channel.layer == self.layer
                && channel.host.is_split()
                && model.hidden_size == H as i32
                && model.hc_count == TP as i32
                && w.local_cols == LOCAL as i32
                && w.wkv_qpn8,
            "Engram TP4 changed group, stream or layout after load"
        );
        let n = usize::try_from(tokens)?;
        ensure!(
            n > 0
                && n <= model.step_io.max_step_tokens
                && n <= i32::MAX as usize / DSV41_ENGRAM_HEADS,
            "Engram TP4 step exceeds staging"
        );
        // Validate ALL spans and storage before even the first pack. Never
        // derive chunk boundaries or a fallback from local scratch capacity.
        check_runs(&model.step_image_runs, n)?;
        let fits = |b: &DeviceBuffer, len| {
            b.len() >= len && !b.as_ptr().is_null() && b.as_ptr().addr().is_multiple_of(16)
        };
        ensure!(
            fits(
                &channel.raw,
                n * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES
            ) && fits(&model.d_hidden_fp32, n * HIDDEN_BYTES)
                && fits(&model.d_engram_emb, n * 6144 * 2)
                && fits(&model.d_engram_local, n * LOCAL * 2)
                && fits(&model.d_engram_gathered, n.min(CHUNK) * TP * PACKET),
            "short or misaligned Engram TP4 storage"
        );
        Ok(Gate {
            owner: self,
            model,
            w,
            tp,
            n,
        })
    }
}

fn check_runs(runs: &[(Range<usize>, bool)], n: usize) -> Result<()> {
    let mut at = 0;
    for (span, _) in runs {
        ensure!(
            span.start == at && !span.is_empty() && span.end <= n,
            "invalid Engram span"
        );
        at = span.end;
    }
    ensure!(runs.is_empty() || at == n, "incomplete Engram spans");
    Ok(())
}

// Called only after check_runs. Every rank walks the same physical text
// spans, including the final short slice; no allocation during capture.
fn text_chunks(
    runs: &[(Range<usize>, bool)],
    n: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let all = runs.is_empty().then_some(0..n);
    let text = runs
        .iter()
        .filter(|(_, image)| !*image)
        .map(|(r, _)| r.clone());
    all.into_iter().chain(text).flat_map(|range| {
        let end = range.end;
        range.step_by(CHUNK).map(move |i| (i, (end - i).min(CHUNK)))
    })
}

// Both compact forms leave key null, so an old backend rejects them rather
// than indexing a local shard as a full KV gather. local_cols counts FP16 slots.
fn apply_desc(hidden: DeviceMutPtr, gathered: DevicePtr, rows: usize) -> OnecatNgramGateDesc {
    OnecatNgramGateDesc {
        value: gathered.as_ptr(),
        hidden_inout_fp32: hidden.as_typed_mut_ptr(),
        num_tokens: rows as i32,
        hc_count: TP as i32,
        hidden_size: H as i32,
        tp_size: TP as i32,
        local_cols: (PACKET / 2) as i32,
        eps: DSV41_RMS_EPS,
        ..Default::default()
    }
}

fn pack_desc(
    w: &EngramGpuWeights,
    rank: usize,
    hidden: DeviceMutPtr,
    local: DevicePtr,
    send: DeviceMutPtr,
    rows: usize,
) -> OnecatNgramGateDesc {
    let offset = rank * H * 4;
    OnecatNgramGateDesc {
        q_weight_fp32: DevicePtr::from_buf_offset(&w.q_weight_fp32, offset).as_typed_ptr(),
        k_weight_fp32: DevicePtr::from_buf_offset(&w.k_weight_fp32, offset).as_typed_ptr(),
        out_gated: send.as_mut_ptr(),
        local_cols: LOCAL as i32,
        ..apply_desc(hidden.byte_add(offset), local, rows)
    }
}

pub(super) struct Gate<'a> {
    owner: Owner,
    model: &'a DeepseekV41Rank,
    w: &'a EngramGpuWeights,
    tp: &'a Comm,
    n: usize,
}

impl Gate<'_> {
    // All WKV reads (including the second sampled half) precede reuse of
    // d_engram_emb. Raw tickets, local projections, receive and hidden are
    // disjoint, rank-owned and stable through graph replay. All on compute.
    pub(super) fn run(self) -> Result<()> {
        let stream = self.owner.stream;
        let send = DeviceMutPtr::from_buf(&self.model.d_engram_emb);
        let recv = DeviceMutPtr::from_buf(&self.model.d_engram_gathered);
        for (start, rows) in text_chunks(&self.model.step_image_runs, self.n) {
            let hidden =
                DeviceMutPtr::from_buf_offset(&self.model.d_hidden_fp32, start * HIDDEN_BYTES);
            let local = DevicePtr::from_buf_offset(&self.model.d_engram_local, start * LOCAL * 2);
            let pack = pack_desc(self.w, self.owner.rank, hidden, local, send, rows);
            let apply = apply_desc(hidden, recv.as_const(), rows);
            mhc::ngram_embed_gate_fp32(&pack, stream)?;
            // Opaque words: FP16 LL sentinel escaping can change gate bits.
            comm::all_gather(
                self.tp,
                send.as_const(),
                recv,
                rows * (PACKET / 4),
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            mhc::ngram_embed_gate_fp32(&apply, stream)?;
        }
        Ok(())
    }
}

// Execute both forms before the stage-wide load vote, without any collective.
// A single row has identical full and rank-major Atlas order. Use real Q/K
// weights and distinct synthetic K,V data; a stale DSO must fail here.
pub(super) fn preflight(sess: &Session, w: &EngramGpuWeights, stream: OnecatStream) -> Result<()> {
    let kv: Vec<u16> = (0..TP * LOCAL)
        .map(|i| 0x3000 + (i % 3071) as u16 + if i % 3 == 0 { 0x8000 } else { 0 })
        .collect();
    let mut shards = Vec::with_capacity(kv.len());
    for rank in 0..TP {
        for cut in cuts(rank, 1) {
            shards.extend_from_slice(&kv[cut]);
        }
    }
    let hidden: Vec<f32> = (0..TP * H).map(|i| (i % 127) as f32 / 64.0 - 1.0).collect();
    let mut reference = vec![0u32; TP * H];
    let mut actual = vec![0u32; TP * H];
    let full = sess.alloc_buffer(kv.len() * 2)?;
    let local = sess.alloc_buffer(shards.len() * 2)?;
    let packets = sess.alloc_buffer(TP * PACKET)?;
    let atlas = sess.alloc_buffer(HIDDEN_BYTES)?;
    let trial = sess.alloc_buffer(HIDDEN_BYTES)?;
    let submit = (|| -> Result<()> {
        full.copy_from_host_slice(&kv, stream)?;
        local.copy_from_host_slice(&shards, stream)?;
        atlas.copy_from_host_slice(&hidden, stream)?;
        trial.copy_from_host_slice(&hidden, stream)?;
        let h = DeviceMutPtr::from_buf(&trial);
        for rank in 0..TP {
            let pack = pack_desc(
                w,
                rank,
                h,
                DevicePtr::from_buf_offset(&local, rank * LOCAL * 2),
                DeviceMutPtr::from_buf_offset(&packets, rank * PACKET),
                1,
            );
            mhc::ngram_embed_gate_fp32(&pack, stream)?;
        }
        mhc::ngram_embed_gate_fp32(&apply_desc(h, DevicePtr::from_buf(&packets), 1), stream)?;
        let control = OnecatNgramGateDesc {
            key: full.as_ptr(),
            q_weight_fp32: w.q_weight_fp32.as_ptr().cast(),
            k_weight_fp32: w.k_weight_fp32.as_ptr().cast(),
            hidden_inout_fp32: atlas.as_mut_ptr().cast(),
            num_tokens: 1,
            hidden_size: H as i32,
            tp_size: TP as i32,
            local_cols: LOCAL as i32,
            eps: DSV41_RMS_EPS,
            ..Default::default()
        };
        mhc::ngram_embed_gate_fp32(&control, stream)?;
        atlas.copy_to_host_slice(&mut reference, stream)?;
        trial.copy_to_host_slice(&mut actual, stream)?;
        Ok(())
    })();
    // Drain on submission errors too, before any host/device storage drops.
    let drained = mem::stream_sync(stream);
    submit.context("Engram gate+V preflight (matching backend required)")?;
    drained?;
    ensure!(
        reference == actual
            && actual.iter().all(|&bits| f32::from_bits(bits).is_finite())
            && actual.iter().zip(&hidden).any(|(&a, h)| a != h.to_bits()),
        "Engram TP4 gate+V differs from Atlas on startup probe"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_verified_tp4_bundle_selects_a_different_shard() {
        let path = Path::new(split::INDEX);
        assert!(enabled(path, 4));
        assert!(!enabled(Path::new("engram_small.safetensors"), 4));
        for tp in [1, 2, 8] {
            assert!(!enabled(path, tp));
        }
    }

    #[test]
    fn every_projection_row_and_its_scale_have_exactly_one_owner() {
        let mut seen = vec![false; TP * LOCAL];
        for rank in 0..TP {
            let scales: Vec<_> = cuts(rank, 32).into_iter().flatten().collect();
            assert_eq!(scales.len(), LOCAL / 32);
            for (i, row) in cuts(rank, 1).into_iter().flatten().enumerate() {
                assert_eq!(row / 32, scales[i / 32]);
                assert_eq!(row % 32, i % 32);
                let expected = if i < H {
                    rank * H + i
                } else {
                    TP * H + rank * V + i - H
                };
                assert_eq!(row, expected);
                assert!(!std::mem::replace(&mut seen[row], true));
            }
        }
        assert!(seen.into_iter().all(|x| x));
    }

    #[test]
    fn gather_uses_only_text_and_the_actual_tail_stride() {
        let runs = [(0..5, false), (5..7, true), (7..1032, false)];
        assert!(text_chunks(&runs, 1032).eq([(0, 5), (7, 1024), (1031, 1)]));
        assert!(text_chunks(&[(0..6, true)], 6).next().is_none());
        assert!(text_chunks(&[], 12).eq([(0, 12)]));
        assert!(text_chunks(&[], 2048).eq([(0, 1024), (1024, 1024)]));
    }

    #[test]
    fn reject_late_bad_runs_before_first_collective() {
        assert!(check_runs(&[], 5).is_ok());
        assert!(check_runs(&[(0..1, true), (1..1026, false)], 1026).is_ok());
        assert!(check_runs(&[(0..5, false), (5..7, true)], 6).is_err());
        assert!(check_runs(&[(0..4, false), (3..6, true)], 6).is_err());
        assert!(check_runs(&[(0..4, false)], 6).is_err());
    }
}

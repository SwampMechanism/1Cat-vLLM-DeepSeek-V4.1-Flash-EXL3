// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Backwards-Clean PP Wire Extensions (Logit Bias, Token Bitmasks & Logprobs).

use anyhow::{Result, bail};

use crate::request::TokenLogprobInfo;
use crate::scheduler::PenaltyHistoryCsr;
use std::sync::Arc;

use super::q_layout::{PACKET, WORDS};
use super::wire_codec::{PpStepWire, StageStepReply, WireReader, WireWriter};

impl PartialEq for StageStepReply {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (
                Self::Standard {
                    tokens: t1,
                    logprobs: l1,
                },
                Self::Standard {
                    tokens: t2,
                    logprobs: l2,
                },
            ) => t1 == t2 && logprobs_bits_eq(l1, l2),
            (
                Self::PrefillDspark {
                    tokens: t1,
                    drafts: d1,
                    logprobs: l1,
                },
                Self::PrefillDspark {
                    tokens: t2,
                    drafts: d2,
                    logprobs: l2,
                },
            ) => t1 == t2 && d1 == d2 && logprobs_bits_eq(l1, l2),
            (
                Self::Verify6Dspark {
                    groups: g1,
                    paired_horizon: p1,
                    accepted_counts: c1,
                    accepted_tokens: t1,
                    new_drafts: d1,
                    logprobs: l1,
                },
                Self::Verify6Dspark {
                    groups: g2,
                    paired_horizon: p2,
                    accepted_counts: c2,
                    accepted_tokens: t2,
                    new_drafts: d2,
                    logprobs: l2,
                },
            ) => {
                g1 == g2 && p1 == p2 && c1 == c2 && t1 == t2 && d1 == d2 && logprobs_bits_eq(l1, l2)
            }
            _ => false,
        }
    }
}

pub(super) fn read_proposal(r: &mut WireReader<'_>, last: bool, id: u32) -> Result<Vec<u32>> {
    let rows = match id {
        super::wire::B1_TRIAL_ID if cfg!(feature = "pp-sparse-q") => 1,
        super::paired_rows::PAIR_ID if cfg!(feature = "pp-c4-target") => 2,
        _ => bail!("unexpected PP proposal"),
    };
    if !last {
        bail!("unexpected PP proposal")
    }
    read_q_words(r, rows * WORDS)
}

pub(super) fn read_groups(r: &mut WireReader<'_>, present: bool) -> Result<Vec<u32>> {
    if !present {
        return Ok(Vec::new());
    }
    if !cfg!(feature = "pp-sparse-q") {
        bail!("unexpected PP proposal response");
    }
    let groups = read_q_words(r, PACKET)?;
    #[cfg(feature = "pp-wide-q")]
    if groups[0] != super::q_layout::BRANCH {
        bail!("missing conditional Q32 response");
    }
    Ok(groups)
}

fn read_q_words(r: &mut WireReader<'_>, expected: usize) -> Result<Vec<u32>> {
    if r.u32()? as usize != expected {
        bail!("invalid PP proposal size");
    }
    let bytes = r.take(expected * size_of::<u32>())?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

const EXT_LOGIT_BIAS: u8 = 1 << 0;
const EXT_TOKEN_MASK: u8 = 1 << 1;
const EXT_LOGPROBS: u8 = 1 << 2;
const EXT_PENALTY_CSR: u8 = 1 << 3;
const EXT_KNOWN_MASK: u8 = EXT_LOGIT_BIAS | EXT_TOKEN_MASK | EXT_LOGPROBS | EXT_PENALTY_CSR;

/// Result of one coordinated PP step (standard prefill/decode, Jump-Forward, or DSpark5 verify).
#[derive(Debug, Clone)]
pub(crate) struct PpStepResult {
    pub accepted_per_seq: Vec<Vec<i32>>,
    pub logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
    /// Per-row verified draft width (K-1); zero for ordinary rows. May be
    /// empty for an entirely regular step. Not part of the network protocol.
    pub draft_widths: Vec<usize>,
}

#[derive(Debug, Default)]
pub(super) struct StepWireExtensions {
    pub(super) logit_bias: Vec<Vec<(i32, f32)>>,
    pub(super) token_mask_bitmasks: Vec<Option<Vec<u32>>>,
    pub(super) want_logprobs: Vec<bool>,
    pub(super) top_logprobs: Vec<usize>,
    pub(super) penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
}

pub(super) fn step_extensions_wire_capacity(s: &PpStepWire) -> usize {
    let mut cap = 0usize;
    if !s.logit_bias.is_empty() {
        cap += 4 + s.logit_bias.iter().map(|b| 4 + b.len() * 8).sum::<usize>();
    }
    if !s.token_mask_bitmasks.is_empty() {
        cap += 4 + s
            .token_mask_bitmasks
            .iter()
            .map(|m| m.as_ref().map_or(1, |w| 5 + w.len() * 4))
            .sum::<usize>();
    }
    if !s.want_logprobs.is_empty() || !s.top_logprobs.is_empty() {
        cap += 8 + s.want_logprobs.len() + s.top_logprobs.len() * 4;
    }
    if let Some(csr) = &s.penalty_csr {
        cap += 12 + 4 * (csr.offsets.len() + csr.ids.len() + csr.counts.len());
    }
    if cap > 0 { cap + 1 } else { 0 }
}

/// Appends optional trailing `PpStepWire` extension sections (`logit_bias`, `token_mask_bitmasks`,
/// `want_logprobs`/`top_logprobs`, `penalty_csr`). Writes 0 extra bytes when absent.
pub(super) fn encode_step_extensions(w: &mut WireWriter, s: &PpStepWire) {
    let mut flags = 0u8;
    if !s.logit_bias.is_empty() {
        flags |= EXT_LOGIT_BIAS;
    }
    if !s.token_mask_bitmasks.is_empty() {
        flags |= EXT_TOKEN_MASK;
    }
    if !s.want_logprobs.is_empty() || !s.top_logprobs.is_empty() {
        flags |= EXT_LOGPROBS;
    }
    if s.penalty_csr.is_some() && s.has_penalties() {
        flags |= EXT_PENALTY_CSR;
    }
    if flags == 0 {
        return;
    }
    w.u8(flags);
    if flags & EXT_LOGIT_BIAS != 0 {
        w.u32(s.logit_bias.len() as u32);
        for biases in &s.logit_bias {
            w.u32(biases.len() as u32);
            for &(tok_id, bias) in biases {
                w.i32(tok_id);
                w.f32(bias);
            }
        }
    }
    if flags & EXT_TOKEN_MASK != 0 {
        w.u32(s.token_mask_bitmasks.len() as u32);
        for opt_mask in &s.token_mask_bitmasks {
            match opt_mask {
                None => w.u8(0),
                Some(words) => {
                    w.u8(1);
                    w.vec_u32(words);
                }
            }
        }
    }
    if flags & EXT_LOGPROBS != 0 {
        w.u32(s.want_logprobs.len() as u32);
        for &want in &s.want_logprobs {
            w.u8(u8::from(want));
        }
        w.u32(s.top_logprobs.len() as u32);
        for &top_k in &s.top_logprobs {
            w.u32(top_k as u32);
        }
    }
    if flags & EXT_PENALTY_CSR != 0
        && let Some(csr) = &s.penalty_csr
    {
        w.vec_i32(&csr.offsets);
        w.vec_i32(&csr.ids);
        w.vec_i32(&csr.counts);
    }
}

fn decode_penalty_csr(r: &mut WireReader<'_>, num_seqs: usize) -> Result<PenaltyHistoryCsr> {
    // Check both the declared extent and the remaining bytes before allocating each vector.
    let mut read_vec = |expected: usize| -> Result<Vec<i32>> {
        let len = r.u32()? as usize;
        if len != expected || len > r.remaining() / 4 {
            bail!("invalid PP penalty CSR length {len}, expected {expected}");
        }
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            let value = r.i32()?;
            if value < 0 {
                bail!("negative PP penalty CSR value");
            }
            values.push(value);
        }
        Ok(values)
    };
    let offsets = read_vec(num_seqs + 1)?;
    if offsets[0] != 0 || offsets.windows(2).any(|w| w[0] > w[1]) {
        bail!("invalid PP penalty CSR offsets");
    }
    let entries = offsets[num_seqs] as usize;
    let ids = read_vec(entries)?;
    let counts = read_vec(entries)?;
    if r.remaining() != 0 {
        bail!("trailing bytes after PP penalty CSR");
    }
    Ok(PenaltyHistoryCsr {
        offsets,
        ids,
        counts,
    })
}

/// Decodes optional trailing `PpStepWire` extensions. Backwards-clean: returns empty vectors
/// when the frame ends immediately after `prefix_deltas` (`remaining == 0`).
pub(super) fn decode_step_extensions(
    r: &mut WireReader<'_>,
    num_seqs: usize,
) -> Result<StepWireExtensions> {
    if r.remaining() == 0 {
        return Ok(StepWireExtensions::default());
    }
    let flags = r.u8()?;
    if flags & !EXT_KNOWN_MASK != 0 {
        bail!("unexpected PpWireFrame extension flags 0x{flags:02x}");
    }

    let mut ext = StepWireExtensions::default();
    if flags & EXT_LOGIT_BIAS != 0 {
        let n_seqs = r.u32()? as usize;
        if n_seqs > r.remaining() / 4 {
            bail!(
                "wire frame truncated for logit_bias outer len {n_seqs} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut logit_bias = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            let count = r.u32()? as usize;
            if count > r.remaining() / 8 {
                bail!(
                    "wire frame truncated for logit_bias inner len {count} (remaining {} bytes)",
                    r.remaining()
                );
            }
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let tok_id = r.i32()?;
                let bias = r.f32()?;
                entries.push((tok_id, bias));
            }
            logit_bias.push(entries);
        }
        ext.logit_bias = logit_bias;
    }

    if flags & EXT_TOKEN_MASK != 0 {
        let n_seqs = r.u32()? as usize;
        if n_seqs > r.remaining() {
            bail!(
                "wire frame truncated for token_mask_bitmasks len {n_seqs} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut masks = Vec::with_capacity(n_seqs);
        for _ in 0..n_seqs {
            match r.u8()? {
                0 => masks.push(None),
                1 => masks.push(Some(r.vec_u32()?)),
                other => bail!("unexpected token_mask presence tag {other}"),
            }
        }
        ext.token_mask_bitmasks = masks;
    }

    if flags & EXT_LOGPROBS != 0 {
        let n_want = r.u32()? as usize;
        if n_want > r.remaining() {
            bail!(
                "wire frame truncated for want_logprobs len {n_want} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut want = Vec::with_capacity(n_want);
        for _ in 0..n_want {
            want.push(r.u8()? != 0);
        }
        let n_top = r.u32()? as usize;
        if n_top > r.remaining() / 4 {
            bail!(
                "wire frame truncated for top_logprobs len {n_top} (remaining {} bytes)",
                r.remaining()
            );
        }
        let mut top = Vec::with_capacity(n_top);
        for _ in 0..n_top {
            top.push(r.u32()? as usize);
        }
        ext.want_logprobs = want;
        ext.top_logprobs = top;
    }
    if flags & EXT_PENALTY_CSR != 0 {
        ext.penalty_csr = Some(Arc::new(decode_penalty_csr(r, num_seqs)?));
    }

    Ok(ext)
}

pub(super) fn logprobs_wire_capacity(logprobs: &[Option<TokenLogprobInfo>]) -> usize {
    if logprobs.is_empty() {
        return 0;
    }
    4 + logprobs
        .iter()
        .map(|opt| opt.as_ref().map_or(1, |lp| 9 + lp.top_logprobs.len() * 8))
        .sum::<usize>()
}

/// Appends optional per-token `TokenLogprobInfo` entries onto a `StageStepReply`.
/// Writes 0 extra bytes when `logprobs` is empty.
pub(super) fn encode_logprobs(w: &mut WireWriter, logprobs: &[Option<TokenLogprobInfo>]) {
    if logprobs.is_empty() {
        return;
    }
    w.u32(logprobs.len() as u32);
    for opt in logprobs {
        match opt {
            None => w.u8(0),
            Some(info) => {
                w.u8(1);
                w.f32(info.logprob);
                w.u32(info.top_logprobs.len() as u32);
                for &(tok_id, lp) in &info.top_logprobs {
                    w.i32(tok_id);
                    w.f32(lp);
                }
            }
        }
    }
}

/// Decodes optional trailing `StageStepReply` logprobs. Returns empty `Vec` when absent.
pub(super) fn decode_logprobs(r: &mut WireReader<'_>) -> Result<Vec<Option<TokenLogprobInfo>>> {
    if r.remaining() == 0 {
        return Ok(Vec::new());
    }
    let n = r.u32()? as usize;
    if n > r.remaining() {
        bail!(
            "wire reply truncated for logprobs len {n} (remaining {} bytes)",
            r.remaining()
        );
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        match r.u8()? {
            0 => out.push(None),
            1 => {
                let logprob = r.f32()?;
                let k = r.u32()? as usize;
                if k > r.remaining() / 8 {
                    bail!(
                        "wire reply truncated for top_logprobs len {k} (remaining {} bytes)",
                        r.remaining()
                    );
                }
                let mut top_logprobs = Vec::with_capacity(k);
                for _ in 0..k {
                    let tok_id = r.i32()?;
                    let lp = r.f32()?;
                    top_logprobs.push((tok_id, lp));
                }
                out.push(Some(TokenLogprobInfo {
                    logprob,
                    top_logprobs,
                }));
            }
            other => bail!("unexpected StageStepReply logprob presence tag {other}"),
        }
    }
    Ok(out)
}

/// Exact bit-level equality for `TokenLogprobInfo` slices (handles `-0.0` and `NaN` identically).
pub(super) fn logprobs_bits_eq(
    a: &[Option<TokenLogprobInfo>],
    b: &[Option<TokenLogprobInfo>],
) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(lhs, rhs)| match (lhs, rhs) {
            (None, None) => true,
            (Some(x), Some(y)) => {
                x.logprob.to_bits() == y.logprob.to_bits()
                    && x.top_logprobs.len() == y.top_logprobs.len()
                    && x.top_logprobs
                        .iter()
                        .zip(y.top_logprobs.iter())
                        .all(|(&(id1, v1), &(id2, v2))| id1 == id2 && v1.to_bits() == v2.to_bits())
            }
            _ => false,
        })
}

#[derive(Debug, Clone)]
#[cfg_attr(test, derive(Default))]
pub(super) struct StageReadyReport {
    pub(super) usable_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) c4_ready: bool,
    pub(super) has_dspark: bool,
    pub(super) boot_s: f64,
    pub(super) pread_h2d_s: f64,
    pub(super) broadcast_s: f64,
    pub(super) repack_s: f64,
    pub(super) graph_s: f64,
    pub(super) total_file_bytes: u64,
}

/// Preserve the base report and its optional paired-row capability. Only the
/// minimum resident bank on this stage is safe to advertise to the scheduler.
#[derive(Debug, Clone)]
pub(super) struct StageReadiness {
    report: StageReadyReport,
    pub(super) window_slots: usize,
}

impl std::ops::Deref for StageReadiness {
    type Target = StageReadyReport;

    fn deref(&self) -> &Self::Target {
        &self.report
    }
}

impl StageReadyReport {
    pub(super) fn with_window_slots(self, window_slots: usize) -> StageReadiness {
        StageReadiness {
            report: self,
            window_slots,
        }
    }

    #[cfg(test)]
    pub(super) fn encode(&self) -> Vec<u8> {
        self.clone()
            .with_window_slots(onecat_plan::exl3::WINDOW_CHECKPOINTS)
            .encode()
    }

    #[cfg(test)]
    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        Ok(StageReadiness::decode(buf)?.report)
    }
}

const MLA_SLOTS_ID: u32 = u32::from_le_bytes(*b"MLA1");

impl StageReadiness {
    pub(super) fn encode(&self) -> Vec<u8> {
        let mut w = WireWriter::with_capacity(224);
        w.u64(self.usable_kv_blocks as u64);
        w.u64(self.usable_gdn_slots as u64);
        w.i32(self.graph_max_kv_len);
        w.u32(self.captured_buckets.len() as u32);
        for &b in &self.captured_buckets {
            w.u32(b as u32);
        }
        w.u32(self.captured_verify_buckets.len() as u32);
        for &b in &self.captured_verify_buckets {
            w.u32(b as u32);
        }
        w.u32(self.captured_verify_shapes.len() as u32);
        for &(vb, vk) in &self.captured_verify_shapes {
            w.u32(vb as u32);
            w.u32(vk as u32);
        }
        w.u8(u8::from(self.has_dspark));
        w.f64(self.boot_s);
        w.f64(self.pread_h2d_s);
        w.f64(self.broadcast_s);
        w.f64(self.repack_s);
        w.f64(self.graph_s);
        w.u64(self.total_file_bytes);
        if self.window_slots > onecat_plan::exl3::WINDOW_CHECKPOINTS {
            w.u32(MLA_SLOTS_ID);
            w.u32(self.window_slots as u32);
        }
        // Legacy readers ignore the suffix. A missing or unknown capability
        // never authorizes combining frames on the sender.
        if self.c4_ready {
            w.u32(super::paired_rows::PAIR_ID);
        }
        w.buf
    }

    pub(super) fn decode(buf: &[u8]) -> Result<Self> {
        let mut r = WireReader::new(buf);
        let usable_kv_blocks = r.u64()? as usize;
        let usable_gdn_slots = r.u64()? as usize;
        let graph_max_kv_len = r.i32()?;
        let nb = r.u32()? as usize;
        let mut captured_buckets = Vec::with_capacity(nb);
        for _ in 0..nb {
            captured_buckets.push(r.u32()? as usize);
        }
        let nvb = r.u32()? as usize;
        let mut captured_verify_buckets = Vec::with_capacity(nvb);
        for _ in 0..nvb {
            captured_verify_buckets.push(r.u32()? as usize);
        }
        let nvs = r.u32()? as usize;
        let mut captured_verify_shapes = Vec::with_capacity(nvs);
        for _ in 0..nvs {
            let vb = r.u32()? as usize;
            let vk = r.u32()? as usize;
            captured_verify_shapes.push((vb, vk));
        }
        let has_dspark = r.u8()? != 0;
        let boot_s = r.f64()?;
        let pread_h2d_s = r.f64()?;
        let broadcast_s = r.f64()?;
        let repack_s = r.f64()?;
        let graph_s = r.f64()?;
        let total_file_bytes = r.u64()?;
        // A legacy EXL3 peer with prefix caching has exactly the base bank.
        let window_slots = match r.remaining() {
            0 | 4 => onecat_plan::exl3::WINDOW_CHECKPOINTS,
            8 | 12 if r.u32()? == MLA_SLOTS_ID => r.u32()? as usize,
            _ => bail!("invalid PP stage readiness extension"),
        };
        let c4_ready = r.remaining() == 4 && r.u32()? == super::paired_rows::PAIR_ID;
        Ok(StageReadyReport {
            c4_ready,
            usable_kv_blocks,
            usable_gdn_slots,
            graph_max_kv_len,
            captured_buckets,
            captured_verify_buckets,
            captured_verify_shapes,
            has_dspark,
            boot_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            graph_s,
            total_file_bytes,
        }
        .with_window_slots(window_slots))
    }
}

#[test]
fn stage_window_slots_roundtrip_with_and_without_paired_rows() -> Result<()> {
    for c4_ready in [false, true] {
        let base = StageReadyReport {
            c4_ready,
            ..Default::default()
        };
        let legacy = base.encode();
        for slots in [onecat_plan::exl3::WINDOW_CHECKPOINTS, 17, 121, 256] {
            let frame = base.clone().with_window_slots(slots).encode();
            let decoded = StageReadiness::decode(&frame)?;
            assert_eq!(decoded.window_slots, slots);
            assert_eq!(decoded.c4_ready, c4_ready);
            if slots == onecat_plan::exl3::WINDOW_CHECKPOINTS {
                assert_eq!(frame, legacy);
            } else {
                assert_eq!(frame.len(), legacy.len() + 8);
                assert!(StageReadiness::decode(&frame[..frame.len() - 1]).is_err());
            }
        }
    }
    Ok(())
}

// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Compact Binary TCP Wire Framing, Protocol Payloads & Socket Helpers.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::DSPARK_VERIFY_K;

use crate::scheduler::PenaltyHistoryCsr;

pub(crate) use super::wire_codec::{PpStepWire, PrefixControlDelta};
pub(super) use super::wire_codec::{PpWireFrame, StageStepReply, WireReader, WireWriter};
pub(crate) use super::wire_ext::PpStepResult;
pub(super) use super::wire_ext::StageReadyReport;

pub(super) const TAG_HELLO: u8 = 1;
pub(super) const TAG_NCCL_INIT: u8 = 2;
pub(super) const TAG_STAGE_READY: u8 = 3;
pub(super) const TAG_CLUSTER_READY: u8 = 4;
pub(super) const TAG_STEP: u8 = 5;
pub(super) const TAG_TOKENS: u8 = 6;
pub(super) const TAG_SHUTDOWN: u8 = 7;
// Distinct tag: legacy HELLO ignores trailing bytes.
pub(super) const TAG_EXL3_HELLO: u8 = 8;

pub(super) const STEP_MODE_STANDARD: u8 = 0;
pub(super) const STEP_MODE_PREFILL_DSPARK: u8 = 1;
pub(super) const STEP_MODE_VERIFY6_DSPARK: u8 = 2;
pub(super) const STEP_MODE_PREFILL_DSPARK_CTX_ONLY: u8 = 3;

pub(super) const REPLY_STATUS_OK: u8 = 0;
pub(super) const REPLY_STATUS_ERR: u8 = 1;
pub(super) const REPLY_STATUS_PREFILL_DSPARK: u8 = 2;
pub(super) const REPLY_STATUS_VERIFY6_DSPARK: u8 = 3;
// Reserved verify tag, not an ordinal. Legacy status 3 keeps PP0 at K6.
pub(super) const B1_TRIAL_ID: u32 = 1 << 31;
pub(super) const REPLY_STATUS_VERIFY_B1_PAIR: u8 = 4;

pub(super) const VERIFY_GRAPH_KEY_BASE: u64 = 10_000;
pub(super) const VERIFY_BATCH_BUCKETS: [usize; 4] = [1, 2, 4, 8];
/// Upstream framing limit; the Atlas HELLO contract is intentionally tighter.
pub(super) const MAX_PP_FRAME_BYTES: usize = 256 * 1024 * 1024;

pub(super) fn write_frame(stream: &mut TcpStream, tag: u8, payload: &[u8]) -> Result<()> {
    if payload.len() > MAX_PP_FRAME_BYTES {
        bail!("PP wire frame payload exceeds hard cap {MAX_PP_FRAME_BYTES}");
    }
    let total = 5 + payload.len();
    if total <= 4096 {
        let mut stack_buf = [0u8; 4096];
        stack_buf[0] = tag;
        stack_buf[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        if !payload.is_empty() {
            stack_buf[5..total].copy_from_slice(payload);
        }
        stream.write_all(&stack_buf[..total])?;
    } else {
        let mut buf = Vec::with_capacity(total);
        buf.push(tag);
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
        stream.write_all(&buf)?;
    }
    Ok(())
}

pub(super) fn read_frame(stream: &mut impl Read) -> Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream.read_exact(&mut hdr)?;
    let tag = hdr[0];
    let len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    if matches!(tag, TAG_HELLO | TAG_EXL3_HELLO) && len > 256 {
        bail!("oversize PP HELLO ({len} bytes)");
    }
    #[cfg(feature = "engram-early-anchor")]
    if tag == super::early_anchor::HINT && len != super::early_anchor::BYTES {
        bail!("bad early anchor size");
    }
    if len > MAX_PP_FRAME_BYTES {
        bail!("PP wire frame payload {len} bytes exceeds hard cap {MAX_PP_FRAME_BYTES}");
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut buf)?;
    }
    Ok((tag, buf))
}

pub(super) fn master_endpoint(master: &str) -> Result<String> {
    let addr = master.trim();
    if addr.is_empty() {
        bail!("empty --pp-master");
    }
    if let Ok(ip) = addr.parse::<std::net::IpAddr>() {
        return Ok(SocketAddr::new(ip, 29500).to_string());
    }
    let Some((host, port)) = addr.rsplit_once(':') else {
        return Ok(format!("{addr}:29500"));
    };
    if host.is_empty() || !matches!(port.parse::<u16>(), Ok(1..)) {
        bail!("invalid --pp-master '{addr}', expected host:port");
    }
    Ok(addr.to_owned())
}

pub(super) fn connect_with_retry(addr_str: &str, timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    let addrs: Vec<SocketAddr> = master_endpoint(addr_str)?
        .to_socket_addrs()
        .with_context(|| format!("failed to resolve --pp-master '{addr_str}'"))?
        .collect();
    if addrs.is_empty() {
        bail!("--pp-master '{addr_str}' resolved to no socket addresses");
    }
    let mut last_err = None;
    while Instant::now() < deadline {
        for &sa in &addrs {
            match TcpStream::connect_timeout(&sa, Duration::from_secs(2)) {
                Ok(s) => return Ok(s),
                Err(e) => last_err = Some(e),
            }
        }
        thread::sleep(Duration::from_millis(200));
    }
    bail!(
        "timed out connecting to --pp-master '{addr_str}' after {}s: {:?}",
        timeout.as_secs(),
        last_err
    )
}

#[inline]
pub(super) fn pad_slice<T: Copy>(src: &[T], len: usize, default: T) -> Vec<T> {
    (0..len)
        .map(|i| src.get(i).copied().unwrap_or(default))
        .collect()
}

impl PpStepWire {
    /// Sparse merge has at most K candidates. A nonpositive top_k disables
    /// the filter in the full sampler; it does not mean truncate to K. Temp
    /// zero (including a compressed greedy frame) still only needs argmax.
    pub(super) fn sparse_row(&self, row: usize) -> bool {
        self.all_greedy
            || self.temperatures.get(row).is_some_and(|&t| t <= 0.0)
            || self
                .top_ks
                .get(row)
                .is_some_and(|&k| (1..=super::stage_sparse_state::SPARSE_K as i32).contains(&k))
    }

    pub(super) fn sparse_batch(&self) -> bool {
        (0..self.input.num_seqs as usize).all(|i| self.sparse_row(i))
    }

    /// An unfinished prompt has no sampled output. Neutralize its coefficients too, so
    /// a chunk without a CSR never starts recording legacy per-slot history.
    pub(crate) fn for_output_rows(mut self, outputs: impl IntoIterator<Item = bool>) -> Self {
        if !self.input.is_pure_decode {
            for (i, produces_output) in outputs.into_iter().enumerate() {
                if !produces_output {
                    if let Some(rep) = self.repetition_penalties.get_mut(i) {
                        *rep = 1.0;
                    }
                    if let Some(pres) = self.presence_penalties.get_mut(i) {
                        *pres = 0.0;
                    }
                    if let Some(freq) = self.frequency_penalties.get_mut(i) {
                        *freq = 0.0;
                    }
                }
            }
        }
        // The scheduler can also track counts for bias-only rows in a mixed batch.
        self.penalty_csr = self.penalty_subset(0..self.input.num_seqs as usize);
        self
    }

    fn row_has_penalty(&self, i: usize) -> bool {
        self.repetition_penalties
            .get(i)
            .is_some_and(|&r| r > 0.0 && r != 1.0)
            || self.presence_penalties.get(i).is_some_and(|&p| p != 0.0)
            || self.frequency_penalties.get(i).is_some_and(|&f| f != 0.0)
    }

    /// Select original sequence rows, including empty rows, in micro-batch order.
    pub(super) fn penalty_subset(
        &self,
        rows: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Option<Arc<PenaltyHistoryCsr>> {
        let src = self.penalty_csr.as_ref()?;
        let mut identity = rows.len() + 1 == src.offsets.len();
        let mut entries = 0;
        let mut active = false;
        for (dst, i) in rows.clone().enumerate() {
            let len = (src.offsets[i + 1] - src.offsets[i]) as usize;
            let enabled = self.row_has_penalty(i);
            identity &= dst == i && (enabled || len == 0);
            if enabled {
                active = true;
                entries += len;
            }
        }
        if !active {
            return None;
        }
        if identity {
            return Some(Arc::clone(src));
        }
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut ids = Vec::with_capacity(entries);
        let mut counts = Vec::with_capacity(entries);
        offsets.push(0);
        for i in rows {
            if self.row_has_penalty(i) {
                let range = src.offsets[i] as usize..src.offsets[i + 1] as usize;
                ids.extend_from_slice(&src.ids[range.clone()]);
                counts.extend_from_slice(&src.counts[range]);
            }
            offsets.push(ids.len() as i32);
        }
        Some(Arc::new(PenaltyHistoryCsr {
            offsets,
            ids,
            counts,
        }))
    }
}

/// Legacy frames without a scheduler CSR use per-slot history for GPU penalties.
#[derive(Default)]
pub(super) struct SlotPenaltyHistory {
    slots: Vec<HashMap<i32, i32>>,
}

impl SlotPenaltyHistory {
    pub(super) fn reset_slots(&mut self, reset_slots: &[i32]) {
        for &s in reset_slots {
            if s >= 0 && (s as usize) < self.slots.len() {
                self.slots[s as usize].clear();
            }
        }
    }

    fn slot_map(&mut self, slot: usize) -> &mut HashMap<i32, i32> {
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, HashMap::new);
        }
        &mut self.slots[slot]
    }

    pub(super) fn record_prompt(&mut self, step: &PpStepWire) {
        for s in 0..(step.input.num_seqs as usize) {
            let slot = step.input.state_slots[s];
            if slot < 0 {
                continue;
            }
            let beg = step.input.query_start_loc.get(s).copied().unwrap_or(0) as usize;
            let end = step
                .input
                .query_start_loc
                .get(s + 1)
                .copied()
                .unwrap_or(step.input.num_tokens) as usize;
            let map = self.slot_map(slot as usize);
            for &tok in &step.input.token_ids[beg..end.min(step.input.token_ids.len())] {
                map.entry(tok).or_insert(0);
            }
        }
    }

    pub(super) fn record_outputs(&mut self, state_slots: &[i32], tokens: &[i32]) {
        for (&slot, &tok) in state_slots.iter().zip(tokens.iter()) {
            if slot >= 0 {
                *self.slot_map(slot as usize).entry(tok).or_insert(0) += 1;
            }
        }
    }

    pub(super) fn record_verify_accepts(
        &mut self,
        state_slots: &[i32],
        counts: &[i32],
        tokens: &[i32],
        verify_k: usize,
    ) {
        for (s, &slot) in state_slots.iter().enumerate() {
            if slot >= 0 {
                let cnt = (counts[s] as usize).clamp(1, verify_k);
                let map = self.slot_map(slot as usize);
                for &tok in &tokens[s * verify_k..s * verify_k + cnt] {
                    *map.entry(tok).or_insert(0) += 1;
                }
            }
        }
    }

    pub(super) fn build_csr(&self, state_slots: &[i32]) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        let mut off = Vec::with_capacity(state_slots.len() + 1);
        let mut ids = Vec::new();
        let mut cnts = Vec::new();
        off.push(0);
        for &slot in state_slots {
            if slot >= 0 && (slot as usize) < self.slots.len() {
                for (&tok, &cnt) in &self.slots[slot as usize] {
                    ids.push(tok);
                    cnts.push(cnt);
                }
            }
            off.push(ids.len() as i32);
        }
        (off, ids, cnts)
    }
}

#[allow(clippy::type_complexity)]
pub(super) fn pack_verify_accepts(
    step: &PpStepWire,
    raw_counts: &[i32],
    raw_tokens: &[i32],
    b: usize,
    verify_k: usize,
) -> (
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
) {
    let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
    let total_verify = b * vk;
    let mut acc_counts = Vec::with_capacity(b);
    let mut acc_tokens = Vec::with_capacity(total_verify);
    let mut anc_toks = Vec::with_capacity(b);
    let mut anc_pos = Vec::with_capacity(b);
    let mut anc_slots = Vec::with_capacity(b);
    let mut ctx_slots = vec![-1i32; total_verify];
    let mut ctx_pos = vec![0i32; total_verify];
    for (s, &count) in raw_counts[..b].iter().enumerate() {
        let base = s * vk;
        let slot = step.input.state_slots[s];
        let pos0 = step.input.positions[base];
        let cnt = count.clamp(1, vk as i32) as usize;
        for j in 0..cnt {
            acc_tokens.push(raw_tokens[base + j]);
            ctx_slots[base + j] = slot;
            ctx_pos[base + j] = pos0 + j as i32;
        }
        acc_counts.push(cnt as i32);
        anc_toks.push(raw_tokens[base + cnt - 1]);
        anc_pos.push(pos0 + cnt as i32);
        anc_slots.push(slot);
    }
    (
        acc_counts, acc_tokens, anc_toks, anc_pos, anc_slots, ctx_slots, ctx_pos,
    )
}

#[cfg(test)]
mod tests {
    use onecat_models::StepInput;

    use crate::request::TokenLogprobInfo;

    use super::*;

    #[test]
    fn read_frame_rejects_oversized_payload_without_allocating() {
        for (tag, len, msg) in [
            (TAG_STEP, MAX_PP_FRAME_BYTES as u32 + 1, "exceeds hard cap"),
            (TAG_EXL3_HELLO, 257, "oversize PP HELLO"),
            (TAG_HELLO, 257, "oversize PP HELLO"),
        ] {
            let mut hdr = [tag; 5];
            hdr[1..].copy_from_slice(&len.to_le_bytes());
            let err = read_frame(&mut hdr.as_slice()).unwrap_err();
            assert!(err.to_string().contains(msg));
        }
    }

    fn sample_step_input(num_seqs: i32, num_tokens: i32) -> StepInput {
        StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: (10..10 + num_tokens).collect(),
            positions: (5..5 + num_tokens).collect(),
            slot_mapping: Vec::new(),
            block_table: vec![0; num_seqs as usize],
            max_blocks_per_seq: 1,
            seq_lens: vec![11; num_seqs as usize],
            query_start_loc: vec![0, num_tokens],
            state_slots: (0..num_seqs).collect(),
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            num_seqs,
            num_tokens,
            max_q_len: num_tokens,
            max_kv_len: 11,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: vec![[1, 2, 3]],
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        }
    }

    fn penalty_frame() -> PpWireFrame {
        PpWireFrame {
            proposal_q: Vec::new(),
            step: PpStepWire {
                input: sample_step_input(1, 6),
                restore_gdn_copies: Vec::new(),
                save_gdn_copies: Vec::new(),
                graph_bucket: Some(1),
                temperatures: vec![0.8],
                top_ps: vec![0.9],
                top_ks: vec![40],
                min_ps: vec![0.05],
                repetition_penalties: vec![1.15],
                presence_penalties: vec![0.2],
                frequency_penalties: vec![0.1],
                penalty_csr: Some(Arc::new(PenaltyHistoryCsr {
                    offsets: vec![0, 2],
                    ids: vec![72, 13],
                    counts: vec![0, 3],
                })),
                logit_bias: Vec::new(),
                token_mask_bitmasks: Vec::new(),
                want_logprobs: Vec::new(),
                top_logprobs: Vec::new(),
                all_greedy: false,
                seeds: vec![99],
                step_offset: 7,
            },
            mode: STEP_MODE_VERIFY6_DSPARK,
            micro_batch_id: 2,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        }
    }

    #[test]
    fn unrestricted_sampling_requires_the_full_vocabulary_but_greedy_does_not() {
        let mut step = penalty_frame().step;
        step.input.num_seqs = 2;
        step.all_greedy = false;
        step.temperatures = vec![0.0, 0.8];
        for k in [-1, 0, 1, 64, 65] {
            step.top_ks = vec![-1, k];
            assert!(step.sparse_row(0));
            assert_eq!(step.sparse_row(1), (1..=64).contains(&k));
            assert_eq!(step.sparse_batch(), step.sparse_row(1));
        }
        step.top_ks.clear();
        assert!(!step.sparse_batch());
        step.temperatures.clear();
        step.all_greedy = true;
        assert!(step.sparse_batch());
    }

    #[test]
    fn wire_frame_roundtrips_sampling_and_penalties() {
        let frame = penalty_frame();
        let dec = PpWireFrame::decode(&frame.encode()).unwrap();
        assert_eq!(dec.mode, STEP_MODE_VERIFY6_DSPARK);
        assert_eq!(dec.micro_batch_id, 2);
        assert!(dec.prefix_deltas.is_empty());
        assert_eq!(dec.step.temperatures, vec![0.8]);
        assert_eq!(dec.step.min_ps, vec![0.05]);
        assert_eq!(dec.step.repetition_penalties, vec![1.15]);
        assert_eq!(dec.step.presence_penalties, vec![0.2]);
        assert_eq!(dec.step.frequency_penalties, vec![0.1]);
        let csr = dec.step.penalty_csr.as_deref().unwrap();
        assert_eq!(csr.offsets, [0, 2]);
        assert_eq!(csr.ids, [72, 13]);
        assert_eq!(csr.counts, [0, 3]);
        let selected = super::super::stage_sparse_state::build_step_csr(&None, &dec.step, 1);
        assert!(std::ptr::eq(selected.as_ref(), csr));
        assert!(dec.step.logit_bias.is_empty());
        assert!(dec.step.token_mask_bitmasks.is_empty());
        assert!(dec.step.want_logprobs.is_empty());
        assert!(dec.step.top_logprobs.is_empty());
        assert!(!dec.step.is_pure_greedy());
    }

    #[test]
    fn penalty_csr_prefill_and_reordered_micro_batches() {
        let mut step = penalty_frame().step;
        step.input = sample_step_input(4, 4);
        step.repetition_penalties = vec![1.2, 1.0, 1.0, 1.0];
        step.frequency_penalties = vec![0.0, 0.5, 0.0, 0.0];
        step.presence_penalties = vec![0.0, 0.0, 0.0, 0.2];
        step.logit_bias = vec![vec![], vec![], vec![(9, 1.0)], vec![]];
        step.penalty_csr = Some(Arc::new(PenaltyHistoryCsr {
            offsets: vec![0, 2, 2, 3, 4],
            ids: vec![72, 13, 9, 21],
            counts: vec![0, 3, 1, 2],
        }));
        // Row 1 is unfinished, row 2 has bias but no penalties.
        let step = step.for_output_rows([true, false, true, true]);
        assert_eq!(step.frequency_penalties[1], 0.0);
        assert_eq!(step.penalty_csr.as_ref().unwrap().offsets, [0, 2, 2, 2, 3]);
        assert!(step.penalty_subset([1, 2].into_iter()).is_none());
        let sub = step.penalty_subset([3, 2, 0].into_iter()).unwrap();
        assert_eq!(sub.offsets, [0, 1, 1, 3]);
        assert_eq!(sub.ids, [21, 72, 13]);
        assert_eq!(sub.counts, [2, 0, 3]);

        let step = penalty_frame().step;
        let chunk = step.clone().for_output_rows([false]);
        assert!(!chunk.has_penalties());
        assert!(chunk.penalty_csr.is_none());
        let last = step.clone().for_output_rows([true]);
        assert!(Arc::ptr_eq(
            last.penalty_csr.as_ref().unwrap(),
            step.penalty_csr.as_ref().unwrap()
        ));
    }

    #[test]
    fn penalty_csr_rejects_bad_extents_and_accepts_absent_history() {
        let mut frame = penalty_frame();
        let mut encoded = frame.encode();
        assert!(PpWireFrame::decode(&encoded[..encoded.len() - 1]).is_err());
        encoded.push(0);
        assert!(PpWireFrame::decode(&encoded).is_err());
        frame.step.penalty_csr = None;
        assert!(
            PpWireFrame::decode(&frame.encode())
                .unwrap()
                .step
                .penalty_csr
                .is_none()
        );
        for (offsets, ids, counts) in [
            (vec![0], vec![], vec![]),
            (vec![1, 1], vec![5], vec![0]),
            (vec![0, -1], vec![], vec![]),
            (vec![0, 2], vec![5], vec![0]),
            (vec![0, 1], vec![5], vec![]),
            (vec![0, 1], vec![-1], vec![1]),
            (vec![0, 1], vec![5], vec![-1]),
            (vec![0, i32::MAX], vec![], vec![]),
        ] {
            frame.step.penalty_csr = Some(Arc::new(PenaltyHistoryCsr {
                offsets,
                ids,
                counts,
            }));
            assert!(PpWireFrame::decode(&frame.encode()).is_err());
        }
        frame.step.input.num_seqs = 2;
        frame.step.seeds.push(100);
        frame.step.penalty_csr = Some(Arc::new(PenaltyHistoryCsr {
            offsets: vec![0, 2, 1],
            ids: vec![5],
            counts: vec![0],
        }));
        assert!(PpWireFrame::decode(&frame.encode()).is_err());
    }

    #[test]
    fn wire_frame_roundtrips_logit_bias_bitmasks_and_logprobs_bit_for_bit() {
        let logit_bias = vec![
            vec![(42, -3.5_f32), (100, 1.25_f32)],
            Vec::new(),
            vec![(7, f32::NEG_INFINITY), (9, -0.0_f32)],
        ];
        let token_mask_bitmasks = vec![
            Some(vec![0xDEAD_BEEF, 0x0000_0001, 0x8000_0000]),
            None,
            Some(vec![0, 0xFFFF_FFFF]),
        ];
        let want_logprobs = vec![true, false, false];
        let top_logprobs = vec![5usize, 0, 3];

        let mut input = sample_step_input(3, 3);
        input.is_pure_decode = true;
        input.max_q_len = 1;
        input.query_start_loc = vec![0, 1, 2, 3];

        let frame = PpWireFrame {
            proposal_q: Vec::new(),
            step: PpStepWire {
                input,
                restore_gdn_copies: Vec::new(),
                save_gdn_copies: Vec::new(),
                graph_bucket: Some(4),
                temperatures: vec![0.0, 0.0, 0.0],
                top_ps: vec![1.0, 1.0, 1.0],
                top_ks: vec![-1, -1, -1],
                min_ps: vec![0.0, 0.0, 0.0],
                repetition_penalties: vec![1.0, 1.0, 1.0],
                presence_penalties: vec![0.0, 0.0, 0.0],
                frequency_penalties: vec![0.0, 0.0, 0.0],
                penalty_csr: None,
                logit_bias: logit_bias.clone(),
                token_mask_bitmasks: token_mask_bitmasks.clone(),
                want_logprobs: want_logprobs.clone(),
                top_logprobs: top_logprobs.clone(),
                all_greedy: true,
                seeds: vec![1234, u64::MAX, 987],
                step_offset: 88,
            },
            mode: STEP_MODE_STANDARD,
            micro_batch_id: 1,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        };

        assert!(!frame.step.is_pure_greedy());
        assert!(frame.step.has_logit_bias());
        assert!(frame.step.has_token_masks());
        assert!(frame.step.requests_logprobs());
        assert_eq!(frame.step.max_top_logprobs(), 5);

        let encoded = frame.encode();
        let dec = PpWireFrame::decode(&encoded).unwrap();
        assert!(!dec.step.is_pure_greedy());
        assert_eq!(dec.step.seeds, vec![1234, u64::MAX, 987]);
        assert_eq!(dec.step.token_mask_bitmasks, token_mask_bitmasks);
        assert_eq!(dec.step.want_logprobs, want_logprobs);
        assert_eq!(dec.step.top_logprobs, top_logprobs);
        assert_eq!(dec.step.logit_bias.len(), logit_bias.len());
        for (got_seq, exp_seq) in dec.step.logit_bias.iter().zip(logit_bias.iter()) {
            assert_eq!(got_seq.len(), exp_seq.len());
            for (&(gid, gval), &(eid, eval)) in got_seq.iter().zip(exp_seq.iter()) {
                assert_eq!(gid, eid);
                assert_eq!(gval.to_bits(), eval.to_bits());
            }
        }

        // Truncated extension payload must fail closed.
        assert!(PpWireFrame::decode(&encoded[..encoded.len() - 3]).is_err());
    }

    #[test]
    fn wire_frame_and_reply_zero_overhead_empty_fast_path_and_fail_closed() {
        let mut input = sample_step_input(1, 1);
        input.is_pure_decode = true;
        input.max_q_len = 1;
        let frame = PpWireFrame {
            proposal_q: Vec::new(),
            step: PpStepWire {
                input,
                restore_gdn_copies: Vec::new(),
                save_gdn_copies: Vec::new(),
                graph_bucket: Some(1),
                temperatures: Vec::new(),
                top_ps: Vec::new(),
                top_ks: Vec::new(),
                min_ps: Vec::new(),
                repetition_penalties: Vec::new(),
                presence_penalties: Vec::new(),
                frequency_penalties: Vec::new(),
                penalty_csr: None,
                logit_bias: Vec::new(),
                token_mask_bitmasks: Vec::new(),
                want_logprobs: Vec::new(),
                top_logprobs: Vec::new(),
                all_greedy: true,
                seeds: vec![42],
                step_offset: 1,
            },
            mode: STEP_MODE_STANDARD,
            micro_batch_id: 0,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        };
        assert!(frame.step.is_pure_greedy());
        let mut extensions = WireWriter::with_capacity(0);
        super::super::wire_ext::encode_step_extensions(&mut extensions, &frame.step);
        assert!(extensions.buf.is_empty());
        let encoded = frame.encode();
        let dec = PpWireFrame::decode(&encoded).unwrap();
        assert!(dec.step.is_pure_greedy());
        assert!(dec.step.logit_bias.is_empty());
        assert!(dec.step.token_mask_bitmasks.is_empty());
        assert!(dec.step.want_logprobs.is_empty());
        assert!(dec.step.top_logprobs.is_empty());

        // Appending an unknown extension flag byte must fail closed.
        let mut bad_flags = encoded.clone();
        bad_flags.push(0x80);
        assert!(PpWireFrame::decode(&bad_flags).is_err());

        // Appending zero flag byte (empty extensions) is accepted cleanly.
        let mut zero_flags = encoded;
        zero_flags.push(0x00);
        let dec_z = PpWireFrame::decode(&zero_flags).unwrap();
        assert!(dec_z.step.is_pure_greedy());

        // StageStepReply empty logprobs fast-path writes 0 trailing bytes.
        let std_empty = StageStepReply::Standard {
            tokens: vec![10, 20],
            logprobs: Vec::new(),
        };
        let std_raw = std_empty.encode_tagged(1);
        assert_eq!(std_raw.len(), 1 + 4 + 4 + 2 * 4);
        assert_eq!(
            StageStepReply::decode_tagged(&std_raw).unwrap(),
            (1, std_empty)
        );

        let prefill_empty = StageStepReply::PrefillDspark {
            tokens: vec![10],
            drafts: vec![1, 2],
            logprobs: Vec::new(),
        };
        let prefill_raw = prefill_empty.encode_tagged(2);
        assert_eq!(prefill_raw.len(), 1 + 4 + (4 + 4) + (4 + 8));
        assert_eq!(
            StageStepReply::decode_tagged(&prefill_raw).unwrap(),
            (2, prefill_empty)
        );

        let verify_empty = StageStepReply::Verify6Dspark {
            groups: Vec::new(),
            paired_horizon: false,
            accepted_counts: vec![2],
            accepted_tokens: vec![1, 2],
            new_drafts: vec![3],
            logprobs: Vec::new(),
        };
        let verify_raw = verify_empty.encode_tagged(3);
        assert_eq!(verify_raw.len(), 1 + 4 + (4 + 4) + (4 + 8) + (4 + 4));
        assert_eq!(
            StageStepReply::decode_tagged(&verify_raw).unwrap(),
            (3, verify_empty)
        );
    }

    #[test]
    fn stage_step_reply_roundtrips_logprobs_bit_for_bit() {
        let lp_a = TokenLogprobInfo {
            logprob: -0.125_f32,
            top_logprobs: vec![(101, -0.125_f32), (202, -2.5_f32), (303, -0.0_f32)],
        };
        let lp_b = TokenLogprobInfo {
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
        let replies = [
            (
                1u32,
                StageStepReply::Standard {
                    tokens: vec![101, 202, 303],
                    logprobs: vec![Some(lp_a.clone()), None, Some(lp_b.clone())],
                },
            ),
            (
                2u32,
                StageStepReply::PrefillDspark {
                    tokens: vec![101, 202],
                    drafts: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    logprobs: vec![Some(lp_a.clone()), Some(lp_b.clone())],
                },
            ),
            (
                3u32,
                StageStepReply::Verify6Dspark {
                    groups: Vec::new(),
                    paired_horizon: false,
                    accepted_counts: vec![2, 1],
                    accepted_tokens: vec![11, 12, 21],
                    new_drafts: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    logprobs: vec![Some(lp_a), Some(lp_b), None],
                },
            ),
        ];

        for (mb_id, rep) in replies {
            let raw = rep.encode_tagged(mb_id);
            let (dec_id, dec_rep) = StageStepReply::decode_tagged(&raw).unwrap();
            assert_eq!(dec_id, mb_id);
            assert_eq!(dec_rep, rep);
            // Truncated trailing logprobs payload must fail closed.
            assert!(StageStepReply::decode_tagged(&raw[..raw.len() - 2]).is_err());
        }
    }
}

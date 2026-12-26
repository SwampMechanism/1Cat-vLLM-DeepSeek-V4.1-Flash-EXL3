// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Node-shared CPU Engram host (TP4 deduped async prefetch & DSpark5 history rollback).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, Weak};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::{DeviceBuffer, OnecatStream, PinnedBuf};
use onecat_plan::model_config::ModelSources;
use onecat_weights::{SafetensorsSource, WeightSource};
use tracing::info;

use crate::StepInput;

use super::engram_io::{
    EngramPreadPool, EngramRowRamCache, EngramRows, engram_paths, fill_engram_rows_cached,
    open_engram_rows,
};
use super::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PAD_TOKEN_ID, DSV41_ENGRAM_PREAD_THREADS,
    DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID,
};

#[cfg(feature = "engram-fast-prep")]
#[path = "engram_fast.rs"]
mod fast;

#[cfg(feature = "engram-early-anchor")]
#[path = "engram_early_anchor.rs"]
mod early;
#[cfg(feature = "engram-early-anchor")]
pub use early::prefetch_verified_anchor;

const DSV41_ENGRAM_PINNED_TOKENS: usize = 2048;
const DSV41_ENGRAM_PINNED_SLOTS: usize = 4;

#[derive(Clone)]
pub(super) enum EngramPayload {
    Pinned { buf: Arc<PinnedBuf<u8>>, len: usize },
    Heap(Arc<Vec<u8>>),
}

impl EngramPayload {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            EngramPayload::Pinned { buf, len } => &buf.as_slice()[..*len],
            EngramPayload::Heap(v) => v.as_slice(),
        }
    }
}

pub(super) enum EngramTicketState {
    Pending,
    Ready(EngramPayload),
    Err(String),
}

pub(super) type EngramTicket = Arc<(Mutex<EngramTicketState>, Condvar)>;

fn publish(ticket: &EngramTicket, result: Result<EngramPayload>) {
    let (mu, cv) = &**ticket;
    if let Ok(mut state) = mu.lock() {
        *state = match result {
            Ok(payload) => EngramTicketState::Ready(payload),
            Err(e) => EngramTicketState::Err(e.to_string()),
        };
    }
    cv.notify_all();
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FetchMode {
    Inline,
    Background,
    Short,
}

impl FetchMode {
    pub(super) fn short_step(input: &StepInput, padded_tokens: usize) -> bool {
        // A standard PP decode has one output index. Do not infer it from
        // the row count: prefill tails and padded graphs use the old path.
        input.num_seqs == 1
            && input.max_q_len == input.num_tokens
            && padded_tokens == input.num_tokens as usize
            && input.query_start_loc == [0, input.num_tokens]
            && match (input.is_pure_decode, input.num_tokens) {
                (true, 1) => cfg!(feature = "engram-b1-prep") && input.logit_token_indices == [0],
                (false, 5 | 6) => input.logit_token_indices.is_empty(),
                _ => false,
            }
    }
}

struct PendingEngramTicket {
    seen_ranks_mask: u8,
    ticket: EngramTicket,
}

struct EngramChannelCache {
    base_seq: u64,
    rank_seq: [u64; 8],
    pending: VecDeque<PendingEngramTicket>,
    histories: Vec<[i64; 3]>,
    // Saved pre-verify history & compressed tokens per slot for exact DSpark5 rollback.
    verify_prev_hist: Vec<[i64; 3]>,
    verify_comp: Vec<[i64; 8]>,
    verify_len: Vec<usize>,
    next_pinned_slot: usize,
    pinned_slots: Vec<Arc<PinnedBuf<u8>>>,
    // The last submission on each rank can still be reading its source
    // after every TP peer has consumed the shared queue entry.
    dma: [Option<EngramTicket>; 8],
    #[cfg(feature = "engram-fast-prep")]
    short: fast::ShortState,
    #[cfg(feature = "engram-early-anchor")]
    anchor: Option<early::Anchor>,
}

pub(super) struct SharedEngramHost {
    token_map: Vec<i32>,
    primes: [i64; DSV41_ENGRAM_HEADS],
    offsets: [i64; DSV41_ENGRAM_HEADS],
    multipliers: [i64; 4],
    pad_compressed: i64,
    sources: Arc<ModelSources>,
    channel: usize,
    row_file: Arc<EngramRows>,
    pub(super) row_bias: i32,
    pub(super) small_path: PathBuf,
    pread_pool: Arc<EngramPreadPool>,
    ram_cache: Arc<Mutex<EngramRowRamCache>>,
    cache: Mutex<EngramChannelCache>,
}

/// Ranks of one engine share a host. Dropping the last rank releases the
/// row cache, pinned buffers and I/O workers. Failed loads never poison a retry.
pub(super) fn load_shared_engram_host(
    sources: &Arc<ModelSources>,
    channel: usize,
    max_slots: usize,
) -> Result<Arc<SharedEngramHost>> {
    load_host(sources, channel, max_slots, DSV41_ENGRAM_PINNED_SLOTS)
}

static HOSTS: Mutex<Vec<Weak<SharedEngramHost>>> = Mutex::new(Vec::new());

// The CPU-only split-table benchmark requests no CUDA pinned allocations.
fn load_host(
    sources: &Arc<ModelSources>,
    channel: usize,
    max_slots: usize,
    pinned_count: usize,
) -> Result<Arc<SharedEngramHost>> {
    let mut hosts = HOSTS
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram registry poisoned"))?;
    hosts.retain(|host| host.strong_count() > 0);
    if let Some(host) = hosts
        .iter()
        .filter_map(Weak::upgrade)
        .find(|h| h.channel == channel && Arc::ptr_eq(&h.sources, sources))
    {
        return Ok(host);
    }
    let layer = [1, 14][channel];
    let (hash_path, small_path, row_path) = engram_paths(sources, layer)?;
    let hf = SafetensorsSource::open(&hash_path)?;
    let tm_bytes = hf.read_tensor_vec("model.engram_token_map")?;
    ensure!(
        tm_bytes.len().is_multiple_of(4) && tm_bytes.len() / 4 > DSV41_ENGRAM_PAD_TOKEN_ID,
        "invalid Engram token map in {}",
        hash_path.display()
    );
    let mut token_map: Vec<i32> = tm_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    fn channel_vector<const N: usize>(
        hf: &SafetensorsSource,
        name: &str,
        channel: usize,
    ) -> Result<[i64; N]> {
        let raw = hf.read_row_slice(name, channel, 1)?;
        ensure!(raw.len() == 8 * N, "invalid {name} row width");
        let (bytes, _) = raw.as_chunks::<8>();
        Ok(std::array::from_fn(|i| i64::from_le_bytes(bytes[i])))
    }
    let primes = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_primes", channel)?;
    let offsets = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_offsets", channel)?;
    let multipliers = channel_vector(&hf, "model.engram_multipliers", channel)?;
    let pad_compressed = token_map[DSV41_ENGRAM_PAD_TOKEN_ID];
    // Block n-grams across images, including prefix seeds and short-step history.
    // A text-only map may end before the image ID; keep its other OOV entries padded.
    let image = DSV41_IMAGE_TOKEN_ID as usize;
    token_map.resize(token_map.len().max(image + 1), pad_compressed);
    token_map[image] = -1;
    let mut rows = 0i64;
    for (&offset, &prime) in offsets.iter().zip(&primes) {
        ensure!(
            prime > 0 && offset >= 0,
            "invalid Engram offset or prime for layer {layer}"
        );
        rows = rows.max(
            offset
                .checked_add(prime)
                .context("Engram row count overflow")?,
        );
    }
    let (row_file, row_bias) = open_engram_rows(&row_path, layer, rows as u64)?;
    let slots_cap = max_slots.max(128) + 8;
    let pinned_bytes = DSV41_ENGRAM_PINNED_TOKENS * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
    let mut pinned_slots = Vec::with_capacity(pinned_count);
    for _ in 0..pinned_count {
        if let Ok(b) = PinnedBuf::filled(pinned_bytes, 0u8) {
            pinned_slots.push(Arc::new(b));
        }
    }
    let cache = Mutex::new(EngramChannelCache {
        base_seq: 0,
        rank_seq: [0u64; 8],
        pending: VecDeque::new(),
        histories: vec![[-1i64; 3]; slots_cap],
        verify_prev_hist: vec![[-1i64; 3]; slots_cap],
        verify_comp: vec![[-1i64; 8]; slots_cap],
        verify_len: vec![0usize; slots_cap],
        next_pinned_slot: 0,
        pinned_slots,
        dma: Default::default(),
        #[cfg(feature = "engram-fast-prep")]
        short: fast::ShortState::default(),
        #[cfg(feature = "engram-early-anchor")]
        anchor: None,
    });
    info!(layer, row_bias, rows, path = %row_path.display(), "loaded DeepSeek-V4.1 Engram");
    let host = Arc::new(SharedEngramHost {
        token_map,
        primes,
        offsets,
        multipliers,
        pad_compressed: i64::from(pad_compressed),
        sources: Arc::clone(sources),
        channel,
        row_file,
        row_bias,
        small_path,
        cache,
        pread_pool: Arc::new(EngramPreadPool::new(DSV41_ENGRAM_PREAD_THREADS)?),
        ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new())),
    });
    hosts.push(Arc::downgrade(&host));
    Ok(host)
}

impl SharedEngramHost {
    pub(super) fn is_split(&self) -> bool {
        matches!(&*self.row_file, EngramRows::Split(..))
    }

    pub(super) fn start_fetch_for_step(
        &self,
        rank: usize,
        tp_size: usize,
        input: &StepInput,
        padded_tokens: usize,
        mode: FetchMode,
    ) -> Result<EngramTicket> {
        ensure!(
            (1..=8).contains(&tp_size) && rank < tp_size,
            "invalid Engram TP rank/size: rank={rank}, tp_size={tp_size}"
        );
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram channel mutex poisoned"))?;
        // PP0 retires this rank's ev_prep_done (or drains eager compute)
        // before re-entry. Another rank's arrival is NOT a DMA fence.
        guard.dma[rank] = None;
        let full_mask: u8 = if tp_size >= 8 {
            0xFF
        } else {
            ((1u16 << tp_size) - 1) as u8
        };
        let seq = guard.rank_seq[rank];
        let idx = seq.checked_sub(guard.base_seq).ok_or_else(|| {
            anyhow::anyhow!(
                "Engram rank {rank} step seq {seq} behind queue base_seq {}",
                guard.base_seq
            )
        })? as usize;
        ensure!(
            idx <= guard.pending.len(),
            "Engram rank {rank} step seq {seq} skipped ahead (base={}, pending={})",
            guard.base_seq,
            guard.pending.len()
        );

        if idx == guard.pending.len() {
            for &slot in &input.reset_state_slots {
                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    guard.histories[slot as usize] = [-1i64; 3];
                }
            }

            let num_tokens = input.num_tokens as usize;
            let total_tokens = padded_tokens.max(num_tokens);
            let count = num_tokens * DSV41_ENGRAM_HEADS;
            #[cfg(feature = "engram-fast-prep")]
            let mut row_ids = if mode == FetchMode::Short {
                let mut ids = std::mem::take(&mut guard.short.ids);
                ids.resize(count, 0);
                ids
            } else {
                vec![0; count]
            };
            #[cfg(not(feature = "engram-fast-prep"))]
            let mut row_ids = vec![0u64; count];
            let vocab = self.token_map.len();
            let pad_c = self.pad_compressed;

            for s in 0..(input.num_seqs as usize) {
                let first = input.query_start_loc[s] as usize;
                let end = input.query_start_loc[s + 1] as usize;
                if end <= first {
                    continue;
                }
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                let start_pos = input.positions[first];
                let hist = if start_pos <= 0 || slot < 0 || (slot as usize) >= guard.histories.len()
                {
                    [-1i64; 3]
                } else {
                    let stored = guard.histories[slot as usize];
                    if stored == [-1i64; 3]
                        && let Some(&seed_toks) = input.engram_prefix_seeds.get(s)
                    {
                        let map_tok = |tid: i32| -> i64 {
                            if tid < 0 {
                                -1i64
                            } else if (tid as usize) < vocab {
                                self.token_map[tid as usize] as i64
                            } else {
                                pad_c
                            }
                        };
                        [
                            map_tok(seed_toks[0]),
                            map_tok(seed_toks[1]),
                            map_tok(seed_toks[2]),
                        ]
                    } else {
                        stored
                    }
                };

                let seq_n = end - first;
                let compressed = input.token_ids[first..end].iter().map(|&tid| {
                    if tid >= 0 && (tid as usize) < vocab {
                        self.token_map[tid as usize] as i64
                    } else {
                        pad_c
                    }
                });
                let mut small = [0i64; 8];
                let large;
                let comp = if mode == FetchMode::Short && seq_n <= small.len() {
                    for (dst, c) in small.iter_mut().zip(compressed) {
                        *dst = c;
                    }
                    &small[..seq_n]
                } else {
                    large = compressed.collect::<Vec<_>>();
                    large.as_slice()
                };

                // Save pre-verify history & compressed tokens for exact DSpark5 rollback (seq_n <= 8).
                if slot >= 0 && (slot as usize) < guard.histories.len() && seq_n <= 8 {
                    let su = slot as usize;
                    guard.verify_prev_hist[su] = hist;
                    guard.verify_len[su] = seq_n;
                    guard.verify_comp[su][..seq_n].copy_from_slice(comp);
                }

                for i in 0..seq_n {
                    let base = (first + i) * DSV41_ENGRAM_HEADS;
                    self.hash_token(hist, comp, i, &mut row_ids[base..base + DSV41_ENGRAM_HEADS]);
                }

                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    let new_hist: [i64; 3] = std::array::from_fn(|col| {
                        let at = (seq_n as isize) - 3 + (col as isize);
                        if at >= 0 {
                            comp[at as usize]
                        } else if at >= -3 {
                            hist[(at + 3) as usize]
                        } else {
                            -1
                        }
                    });
                    guard.histories[slot as usize] = new_hist;
                }
            }

            let total_bytes = total_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
            let pinned_slot =
                if !guard.pinned_slots.is_empty() && total_bytes <= guard.pinned_slots[0].len() {
                    let n_slots = guard.pinned_slots.len();
                    let chosen = (0..n_slots).find_map(|off| {
                        let slot_idx = (guard.next_pinned_slot + off) % n_slots;
                        (Arc::strong_count(&guard.pinned_slots[slot_idx]) == 1).then_some(slot_idx)
                    });
                    if let Some(slot_idx) = chosen {
                        guard.next_pinned_slot = (slot_idx + 1) % n_slots;
                        Some(Arc::clone(&guard.pinned_slots[slot_idx]))
                    } else {
                        None
                    }
                } else {
                    None
                };

            let ticket: EngramTicket =
                Arc::new((Mutex::new(EngramTicketState::Pending), Condvar::new()));
            #[cfg(feature = "engram-early-anchor")]
            let warm = guard.take_anchor(input, mode, &row_ids);
            #[cfg(feature = "engram-fast-prep")]
            let submitted = mode == FetchMode::Short
                && guard.short.submit(
                    self,
                    &ticket,
                    &row_ids,
                    pinned_slot.as_ref(),
                    total_bytes,
                    #[cfg(feature = "engram-early-anchor")]
                    warm,
                );
            #[cfg(not(feature = "engram-fast-prep"))]
            let submitted = false;
            if !submitted {
                self.fill_standard(
                    Arc::clone(&ticket),
                    std::mem::take(&mut row_ids),
                    pinned_slot,
                    total_bytes,
                    mode != FetchMode::Inline,
                );
            }
            #[cfg(feature = "engram-fast-prep")]
            if submitted {
                #[cfg(feature = "engram-early-anchor")]
                if tp_size == 4 && input.num_seqs == 1 && matches!(num_tokens, 5 | 6) {
                    guard.short.origin = input
                        .state_slots
                        .first()
                        .copied()
                        .zip(input.positions.first().copied());
                }
                guard.short.ids = row_ids;
            }
            guard.pending.push_back(PendingEngramTicket {
                seen_ranks_mask: 0,
                ticket,
            });
        }

        let entry = guard
            .pending
            .get_mut(idx)
            .ok_or_else(|| anyhow::anyhow!("missing Engram prefetch ticket at queue idx {idx}"))?;
        let rank_bit = 1u8 << rank;
        ensure!(
            (entry.seen_ranks_mask & rank_bit) == 0,
            "Engram rank {rank} already consumed step seq {seq}"
        );
        entry.seen_ranks_mask |= rank_bit;
        let out = Arc::clone(&entry.ticket);
        // All modes may borrow the same pinned ring, even when only one
        // allocation succeeded. Hold through this rank's next prep fence.
        guard.dma[rank] = Some(Arc::clone(&out));
        guard.rank_seq[rank] = seq + 1;
        while guard
            .pending
            .front()
            .is_some_and(|front| (front.seen_ranks_mask & full_mask) == full_mask)
        {
            guard.pending.pop_front();
            guard.base_seq += 1;
        }
        Ok(out)
    }

    #[inline]
    fn hash_token(&self, hist: [i64; 3], comp: &[i64], i: usize, ids: &mut [u64]) {
        let mut blocked = false;
        let mut prods = [0i64; 4];
        for (lag, prod) in prods.iter_mut().enumerate() {
            let cur = if lag <= i {
                comp[i - lag]
            } else {
                hist[3 + i - lag]
            };
            blocked |= cur == -1;
            let eff = if blocked { self.pad_compressed } else { cur };
            *prod = eff.wrapping_mul(self.multipliers[lag]);
        }
        for (h, id) in ids.iter_mut().enumerate() {
            let mut val = prods[0] ^ prods[1];
            if h >= 8 {
                val ^= prods[2];
            }
            if h >= 16 {
                val ^= prods[3];
            }
            *id = (val.rem_euclid(self.primes[h]) + self.offsets[h]) as u64;
        }
    }

    fn fill_standard(
        &self,
        ticket: EngramTicket,
        row_ids: Vec<u64>,
        pinned_slot: Option<Arc<PinnedBuf<u8>>>,
        total_bytes: usize,
        async_bg: bool,
    ) {
        let pool = Arc::clone(&self.pread_pool);
        let cache = Arc::clone(&self.ram_cache);
        let file = Arc::clone(&self.row_file);
        let run_fill = move || {
            let result = if let Some(buf) = pinned_slot {
                let dst = buf.as_host_mut_ptr().write_slice::<u8>(total_bytes);
                fill_engram_rows_cached(&pool, &cache, &file, &row_ids, dst).map(|()| {
                    EngramPayload::Pinned {
                        buf,
                        len: total_bytes,
                    }
                })
            } else {
                let mut raw = vec![0u8; total_bytes];
                fill_engram_rows_cached(&pool, &cache, &file, &row_ids, &mut raw)
                    .map(|()| EngramPayload::Heap(Arc::new(raw)))
            };
            publish(&ticket, result);
        };
        if async_bg {
            self.pread_pool.spawn(run_fill);
        } else {
            run_fill();
        }
    }

    pub(super) fn commit_verify_accept(&self, state_slots: &[i32], accept_lens: &[usize]) {
        let Ok(mut guard) = self.cache.lock() else {
            return;
        };
        #[cfg(feature = "engram-early-anchor")]
        guard.confirm_anchor(state_slots, accept_lens);
        for (&slot, &acc_len) in state_slots.iter().zip(accept_lens.iter()) {
            if slot < 0 || (slot as usize) >= guard.histories.len() {
                continue;
            }
            let su = slot as usize;
            let eff = acc_len.min(guard.verify_len[su]);
            guard.histories[su] = guard.accepted_history(su, eff);
        }
    }
}

impl EngramChannelCache {
    fn accepted_history(&self, slot: usize, count: usize) -> [i64; 3] {
        std::array::from_fn(|col| {
            if count + col >= 3 {
                self.verify_comp[slot][count + col - 3]
            } else {
                self.verify_prev_hist[slot][count + col]
            }
        })
    }
}

pub(super) fn wait_engram_ticket_and_upload(
    ticket: &EngramTicket,
    d_engram_raw: &DeviceBuffer,
    stream: OnecatStream,
    concurrent: bool,
) -> Result<()> {
    let (mu, cv) = &**ticket;
    let mut guard = mu
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram ticket mutex poisoned"))?;
    loop {
        match &*guard {
            EngramTicketState::Pending => {
                guard = cv
                    .wait(guard)
                    .map_err(|_| anyhow::anyhow!("Engram ticket condvar poisoned"))?;
            }
            EngramTicketState::Ready(payload) => {
                if concurrent {
                    // Ready is immutable. Hold an Arc (not a row copy) while the
                    // driver enqueues or stages pageable input, without blocking
                    // the other TP ranks. The caller still owns the original
                    // ticket; this lock never fenced asynchronous DMA completion.
                    let rows = payload.clone();
                    drop(guard);
                    d_engram_raw.copy_from_host_slice(rows.as_slice(), stream)?;
                } else {
                    d_engram_raw.copy_from_host_slice(payload.as_slice(), stream)?;
                }
                return Ok(());
            }
            EngramTicketState::Err(msg) => {
                bail!("Engram async fetch failed: {msg}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) struct TempFileGuard(pub(super) PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    pub(super) fn make_single_token_step(token_id: i32, pos: i32, slot: i32) -> StepInput {
        StepInput {
            token_ids: vec![token_id],
            positions: vec![pos],
            slot_mapping: vec![0],
            block_table: vec![0],
            max_blocks_per_seq: 1,
            seq_lens: vec![pos + 1],
            query_start_loc: vec![0, 1],
            state_slots: vec![slot],
            reset_state_slots: Vec::new(),
            logit_token_indices: vec![0],
            num_seqs: 1,
            num_tokens: 1,
            max_q_len: 1,
            max_kv_len: pos + 1,
            is_pure_decode: pos > 0,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        }
    }

    pub(super) fn make_synthetic_host(tag: &str) -> (SharedEngramHost, TempFileGuard) {
        let num_rows = 64usize;
        let mut raw = vec![0u8; num_rows * DSV41_ENGRAM_ROW_BYTES];
        for r in 0..num_rows {
            let off = r * DSV41_ENGRAM_ROW_BYTES;
            raw[off..off + 8].copy_from_slice(&(r as u64).to_le_bytes());
            raw[off + 8] = (r as u8) ^ 0xA5;
        }
        let path = std::env::temp_dir().join(format!(
            "onecat_engram_fifo_test_{}_{tag}.rows",
            std::process::id()
        ));
        std::fs::write(&path, &raw).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let host = SharedEngramHost {
            token_map: (0..16).collect(),
            primes: [31; DSV41_ENGRAM_HEADS],
            offsets: [0; DSV41_ENGRAM_HEADS],
            multipliers: [1, 3, 5, 7],
            pad_compressed: 2,
            sources: Arc::new(ModelSources {
                model_dir: PathBuf::new(),
                pack_dir: PathBuf::new(),
            }),
            channel: 0,
            row_file: Arc::new(EngramRows::Packed(file)),
            row_bias: 0,
            small_path: PathBuf::new(),
            pread_pool: Arc::new(EngramPreadPool::new(2).unwrap()),
            ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new())),
            cache: Mutex::new(EngramChannelCache {
                base_seq: 0,
                rank_seq: [0u64; 8],
                pending: VecDeque::new(),
                histories: vec![[-1i64; 3]; 16],
                verify_prev_hist: vec![[-1i64; 3]; 16],
                verify_comp: vec![[-1i64; 8]; 16],
                verify_len: vec![0usize; 16],
                next_pinned_slot: 0,
                pinned_slots: Vec::new(),
                dma: Default::default(),
                #[cfg(feature = "engram-fast-prep")]
                short: fast::ShortState::default(),
                #[cfg(feature = "engram-early-anchor")]
                anchor: None,
            }),
        };
        (host, TempFileGuard(path))
    }

    fn read_ticket_bytes(ticket: &EngramTicket) -> Vec<u8> {
        let (mu, cv) = &**ticket;
        let mut st = mu.lock().unwrap();
        loop {
            match &*st {
                EngramTicketState::Pending => st = cv.wait(st).unwrap(),
                EngramTicketState::Ready(p) => return p.as_slice().to_vec(),
                EngramTicketState::Err(e) => panic!("unexpected Engram ticket error: {e}"),
            }
        }
    }

    #[test]
    fn fifo_queue_prevents_tp_desync_when_rank0_runs_next_microbatch_before_rank3() {
        let (host, _guard) = make_synthetic_host("ooo_tp4");
        let tp = 4usize;

        let step0 = make_single_token_step(4, 0, 0);
        let step1 = make_single_token_step(9, 1, 0);
        let step2 = make_single_token_step(13, 2, 0);

        // Micro-batch N (seq 0): ranks 0, 1, 2 arrive first.
        let fetch = |rank, step| {
            host.start_fetch_for_step(rank, tp, step, 1, FetchMode::Inline)
                .unwrap()
        };
        let t0_r0 = fetch(0, &step0);
        let t0_r1 = fetch(1, &step0);
        let t0_r2 = fetch(2, &step0);
        assert!(Arc::ptr_eq(&t0_r0, &t0_r1));
        assert!(Arc::ptr_eq(&t0_r0, &t0_r2));

        // Out-of-order skew: Rank 0 already starts micro-batch N+1 (and N+2!) BEFORE Rank 3
        // arrives for micro-batch N. Previously, single-slot `seen_ranks_mask` returned stale t0!
        let t1_r0 = fetch(0, &step1);
        let t2_r0 = fetch(0, &step2);
        assert!(!Arc::ptr_eq(&t1_r0, &t0_r0));
        assert!(!Arc::ptr_eq(&t2_r0, &t1_r0));
        {
            let st = host.cache.lock().unwrap();
            assert_eq!(st.base_seq, 0);
            assert_eq!(st.pending.len(), 3);
            assert_eq!(st.rank_seq[0], 3);
            assert_eq!(st.rank_seq[3], 0);
        }

        // Rank 3 finally arrives for micro-batch N: MUST receive exact t0 and pop front.
        let t0_r3 = fetch(3, &step0);
        assert!(Arc::ptr_eq(&t0_r3, &t0_r0));
        {
            let st = host.cache.lock().unwrap();
            assert_eq!(st.base_seq, 1);
            assert_eq!(st.pending.len(), 2);
        }

        // Ranks 1, 2, 3 complete micro-batch N+1 and N+2; all ranks share exact tickets & payloads.
        let t1_r1 = fetch(1, &step1);
        let t1_r2 = fetch(2, &step1);
        let t1_r3 = fetch(3, &step1);
        assert!(Arc::ptr_eq(&t1_r0, &t1_r1));
        assert!(Arc::ptr_eq(&t1_r0, &t1_r2));
        assert!(Arc::ptr_eq(&t1_r0, &t1_r3));

        let t2_r1 = fetch(1, &step2);
        let t2_r2 = fetch(2, &step2);
        let t2_r3 = fetch(3, &step2);
        assert!(Arc::ptr_eq(&t2_r0, &t2_r1));
        assert!(Arc::ptr_eq(&t2_r0, &t2_r2));
        assert!(Arc::ptr_eq(&t2_r0, &t2_r3));

        let b0 = read_ticket_bytes(&t0_r0);
        let b1 = read_ticket_bytes(&t1_r0);
        let b2 = read_ticket_bytes(&t2_r0);
        assert_ne!(b0, b1);
        assert_ne!(b1, b2);

        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 3);
        assert!(st.pending.is_empty());
        assert_eq!(&st.rank_seq[..tp], [3, 3, 3, 3].as_slice());
    }
}

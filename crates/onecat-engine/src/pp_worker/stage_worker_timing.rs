// SPDX-License-Identifier: Apache-2.0
//! Rank-zero production samples only. First and every 16th prefill block or
//! 64th decode/verify step thereafter, counted separately by target path.
//! One record sums the actual layer calls of one microbatch, not a window mean.

use std::rc::Rc;
use std::time::Instant;

use anyhow::Result;
use onecat_models::DeepseekV41Rank;
use onecat_models::pp_timing::LayerTimer;
use onecat_ops::{Event, OnecatStream, Session};
use tracing::{Level, enabled, info, warn};

use crate::pp_worker::wire::{PpWireFrame, STEP_MODE_VERIFY6_DSPARK};

const PREFILL_INTERVAL: u64 = 16;
const DECODE_INTERVAL: u64 = 64;

// An extra instrumented graph has the same row layout, KV stride and
// collectives. All ordinary keys have a positive i32 horizon or no high word.
const PROFILE_BIT: u64 = 1 << 63;

#[derive(Default)]
pub struct GraphProfiles(Vec<(u64, Rc<LayerTimer>)>);

impl GraphProfiles {
    pub fn key(key: u64) -> u64 {
        key | PROFILE_BIT
    }

    pub fn install(&mut self, key: u64, timer: LayerTimer) {
        self.0.push((key, Rc::new(timer)));
    }
}

#[derive(Clone, Copy)]
pub enum Mark {
    Prep,
    Prepared,
    Received,
    Broadcast,
    Target,
    ForwardDone,
    Send,
    Sent,
    Draft,
    DraftDone,
}
use Mark::*;

// A ring send is NOT complete when the host returns. On slot reuse the
// existing compute-stream wait covers Sent (recorded before ev_send_done).
// The NEXT prep event then covers that wait, and its existing host sync
// licenses elapsed-time reads. A full two-stream drain also suffices.
#[derive(Clone, Copy)]
enum Fence {
    // The next eager pack waits for this send before its compute sync.
    // On a path transition the host waits on the same send event instead.
    FullSend,
    Slot(usize),
    NextPrep,
    PrepSync,
}

struct Sample {
    seq: u64,
    phase: &'static str,
    graph: bool,
    graph_limit: Option<i32>,
    sampled_verify: bool,
    // Holds the recorded event bank through the existing completion fence.
    profile: Option<Rc<LayerTimer>>,
    prefill_handoff: bool,
    recv_permit_used: bool,
    phase_drain_host_us: f64,
    batch: i32,
    tokens: i32,
    xfer: i32,
    max_kv: i32,
    verify_k: i32,
    draft_bucket: Option<usize>,
    has_draft: bool,
    entry: Instant,
    host_mark: Instant,
    prep_wait_us: f64,
    prep_host_us: f64,
    gate_host_us: f64,
    host_us: f64,
    fence: Option<Fence>,
    valid: bool,
}

struct Bank {
    events: Vec<Event>,
    sample: Option<Sample>,
}

impl Bank {
    fn new(sess: &Session) -> Result<Self> {
        let mut events = Vec::with_capacity(DraftDone as usize + 1);
        for _ in 0..=DraftDone as usize {
            events.push(Event::new(sess, true)?);
        }
        Ok(Self {
            events,
            sample: None,
        })
    }

    fn us(&self, from: Mark, to: Mark) -> Option<f64> {
        let us = Event::elapsed_us(&self.events[from as usize], &self.events[to as usize]).ok()?;
        (us.is_finite() && us >= 0.0).then_some(f64::from(us))
    }

    fn report(&mut self, stage: usize, last: bool, layers: &LayerTimer) -> Option<()> {
        let s = self.sample.take()?;
        if !s.valid {
            return None;
        }
        let components = if let Some(profile) = &s.profile {
            // Timing nodes are diagnostic. Missing markers must not suppress
            // the outer target and transfer measurements or use stale data.
            profile.totals_after_sync()
        } else if s.phase == "prefill" && !s.graph {
            Some(layers.totals_after_sync()?)
        } else {
            None
        };
        let (recv, broadcast) = if stage > 0 {
            (self.us(Prepared, Received)?, self.us(Broadcast, Target)?)
        } else {
            (0.0, 0.0)
        };
        let (handoff, send) = if last {
            (0.0, 0.0)
        } else {
            (self.us(ForwardDone, Send)?, self.us(Send, Sent)?)
        };
        let (post_verify, draft, draft_path) = if s.has_draft {
            let path = if s.draft_bucket.is_some() {
                "graph"
            } else {
                "eager"
            };
            (
                self.us(ForwardDone, Draft)?,
                self.us(Draft, DraftDone)?,
                path,
            )
        } else {
            (0.0, 0.0, "none")
        };
        let end = if !last {
            Sent
        } else if s.has_draft {
            DraftDone
        } else {
            ForwardDone
        };
        let stream_span_us = self.us(Prep, end)?;
        let prep_us = self.us(Prep, Prepared)?;
        let target_us = self.us(Target, ForwardDone)?;
        if let (Some(c), true) = (&components, s.profile.is_some()) {
            info!(
                pp_stage = stage,
                step_seq = s.seq,
                verify_k = s.verify_k,
                graph_kv_limit = s.graph_limit,
                owner_layer_rows = c.owner_rows,
                compact_layer_rows = c.compact_rows,
                indexer_incl_reduce_us = c.indexer_us,
                index_score_exchange_us = c.index_score_exchange_us,
                index_select_us = c.index_select_us,
                index_compact_us = c.index_compact_us,
                mla_output_reduce_us = c.attention_reduce_us,
                moe_output_reduce_us = c.moe_reduce_us,
                "pp_verify_subsets"
            );
        } else if let Some(c) = &components {
            info!(
                pp_stage = stage,
                step_seq = s.seq,
                indexer_incl_reduce_us = c.indexer_us,
                mla_output_reduce_us = c.attention_reduce_us,
                moe_output_reduce_us = c.moe_reduce_us,
                compact_layer_rows = c.compact_rows,
                shared_prefill_forks = c.shared_forks,
                reuse_wait_us = c.reuse_wait_us,
                "pp_prefill_subsets"
            );
        }
        // Stream span starts at metadata prep and ends at send, draft D2H,
        // or target completion. Host time includes step entry and all tails;
        // on async senders it is submission time, NOT device latency.
        info!(
            pp_stage = stage,
            tp_rank = 0,
            step_seq = s.seq,
            phase = s.phase,
            target_graph = s.graph,
            graph_kv_limit = s.graph_limit,
            sampled_verify = s.sampled_verify,
            graph_profile = s.profile.is_some(),
            prefill_handoff = s.prefill_handoff,
            recv_permit_used = s.recv_permit_used,
            phase_drain_host_us = s.phase_drain_host_us,
            batch = s.batch,
            tokens = s.tokens,
            xfer_tokens = s.xfer,
            max_kv_len = s.max_kv,
            verify_k = s.verify_k,
            draft_path,
            draft_bucket = s.draft_bucket,
            host_step_us = s.host_us,
            prep_wait_host_us = s.prep_wait_us,
            prep_host_us = s.prep_host_us,
            gate_host_us = s.gate_host_us,
            stream_span_us,
            prep_us,
            recv_exposed_us = recv,
            broadcast_us = broadcast,
            target_us,
            send_handoff_us = handoff,
            send_us = send,
            verify_to_draft_us = post_verify,
            draft_us = draft,
            mla_indexer_us = components.as_ref().map(|c| c.mla_indexer_us),
            moe_us = components.as_ref().map(|c| c.moe_us),
            engram_us = components.as_ref().map(|c| c.engram_us),
            engram_host_us = components
                .as_ref()
                .filter(|_| !s.graph)
                .map(|c| c.engram_host_us),
            mla_calls = components.as_ref().map(|c| c.mla_calls),
            moe_calls = components.as_ref().map(|c| c.moe_calls),
            "pp_component_timing"
        );
        Some(())
    }
}

struct Recorder {
    stage: usize,
    last: bool,
    counts: [u64; 6],
    entry: Instant,
    prep_wait_us: f64,
    layers: LayerTimer,
    current: Bank,
    pending: Option<Bank>,
}

#[derive(Default)]
pub struct Timings(Option<Box<Recorder>>);

impl Timings {
    pub fn new(rank: usize, stage: usize, sess: &Session, runner: &DeepseekV41Rank) -> Self {
        if rank != 0 || !enabled!(Level::INFO) {
            return Self::default();
        }
        let (start, end) = runner.stage_layer_range();
        let last = runner.is_last_stage();
        let init = || -> Result<Recorder> {
            Ok(Recorder {
                stage,
                last,
                counts: [0; 6],
                entry: Instant::now(),
                prep_wait_us: 0.0,
                layers: LayerTimer::new(sess, end - start)?,
                current: Bank::new(sess)?,
                pending: (!last).then(|| Bank::new(sess)).transpose()?,
            })
        };
        match init() {
            Ok(r) => Self(Some(Box::new(r))),
            Err(error) => {
                warn!(pp_stage = stage, %error, "PP component timing unavailable");
                Self::default()
            }
        }
    }

    pub fn enter(&mut self) {
        if let Some(r) = &mut self.0 {
            r.entry = Instant::now();
            r.prep_wait_us = 0.0;
        }
    }

    pub fn begin(
        &mut self,
        seq: u64,
        frame: &PpWireFrame,
        graph_limit: Option<i32>,
        xfer: i32,
        stream: OnecatStream,
        prefill_handoff: bool,
    ) {
        let Some(r) = &mut self.0 else { return };
        let graph = graph_limit.is_some();
        let input = &frame.step.input;
        let (phase, index, interval) = if frame.mode == STEP_MODE_VERIFY6_DSPARK {
            ("verify", 4, DECODE_INTERVAL)
        } else if input.is_pure_decode {
            ("decode", 2, DECODE_INTERVAL)
        } else {
            ("prefill", 0, PREFILL_INTERVAL)
        };
        let count = &mut r.counts[index + usize::from(graph)];
        let due = count.is_multiple_of(interval);
        // Never overwrite a pending send sample. Retry a newly encountered
        // graph path on the next step; eager work has its own event bank.
        if due && graph && r.pending.as_ref().is_some_and(|b| b.sample.is_some()) {
            return;
        }
        *count = count.wrapping_add(1);
        if !due {
            return;
        }
        r.current.sample = Some(Sample {
            seq,
            phase,
            graph,
            graph_limit,
            sampled_verify: false,
            profile: None,
            prefill_handoff,
            recv_permit_used: false,
            phase_drain_host_us: 0.0,
            batch: input.num_seqs,
            tokens: input.num_tokens,
            xfer,
            max_kv: input.max_kv_len,
            verify_k: if phase == "verify" {
                input.max_q_len
            } else {
                0
            },
            draft_bucket: None,
            has_draft: false,
            entry: r.entry,
            host_mark: Instant::now(),
            prep_wait_us: r.prep_wait_us,
            prep_host_us: 0.0,
            gate_host_us: 0.0,
            host_us: 0.0,
            fence: None,
            valid: true,
        });
        self.mark(Prep, stream);
    }

    // Only root has a recorder. The other TP ranks can use the identical
    // unmarked graph. begin() excludes pending senders, so no second replay
    // can overwrite a bank before the sample has been retired. Alternate
    // instrumented and plain samples for an in-run estimate of observer cost.
    pub fn graph_key(&mut self, key: u64, profiles: &GraphProfiles) -> u64 {
        let Some(r) = self.0.as_mut() else { return key };
        let Some(s) = &mut r.current.sample else {
            return key;
        };
        // Before adding PROFILE_BIT: the upper word is zero for base verify
        // keys, including the full-size fallback at the same KV limit.
        s.sampled_verify = s.phase == "verify" && key >> 32 != 0;
        if s.phase != "verify" || !s.graph || r.counts[5] % (2 * DECODE_INTERVAL) != 1 {
            return key;
        }
        if let Some((_, timer)) = profiles.0.iter().find(|(k, _)| *k == key) {
            s.profile = Some(Rc::clone(timer));
            return GraphProfiles::key(key);
        }
        key
    }

    pub fn layers(&mut self) -> Option<&mut LayerTimer> {
        let r = self.0.as_mut()?;
        let s = r.current.sample.as_ref()?;
        (s.phase == "prefill" && !s.graph).then_some(&mut r.layers)
    }

    pub fn mark(&mut self, mark: Mark, stream: OnecatStream) {
        let Some(r) = &mut self.0 else { return };
        let Some(s) = &mut r.current.sample else {
            return;
        };
        s.valid = s.valid && r.current.events[mark as usize].record(stream).is_ok();
        if matches!(mark, Prepared) {
            s.prep_host_us = s.host_mark.elapsed().as_secs_f64() * 1e6;
        }
    }

    fn sample(&mut self) -> Option<&mut Sample> {
        self.0.as_mut()?.current.sample.as_mut()
    }

    pub fn gate_start(&mut self) {
        if let Some(s) = self.sample() {
            s.host_mark = Instant::now();
        }
    }

    pub fn gate_done(&mut self) {
        if let Some(s) = self.sample() {
            s.gate_host_us = s.host_mark.elapsed().as_secs_f64() * 1e6;
        }
    }

    pub fn draft(&mut self, runner: &DeepseekV41Rank, batch: usize, stream: OnecatStream) {
        if let Some(s) = self.sample() {
            s.has_draft = batch > 0;
            s.draft_bucket = runner.dspark_draft_graph_bucket(batch);
            self.mark(Draft, stream);
        }
    }

    pub fn phase_drain(&mut self, elapsed: std::time::Duration) {
        if let Some(s) = self.sample() {
            s.phase_drain_host_us = elapsed.as_secs_f64() * 1e6;
        }
    }

    pub fn full_receive(&mut self, early: bool) {
        if let Some(s) = self.sample() {
            s.recv_permit_used = early;
        }
    }

    pub fn full_sent(&mut self) {
        if let Some(s) = self.sample() {
            s.fence = Some(Fence::FullSend);
        }
    }

    pub fn ring_sent(&mut self, slot: usize) {
        if let Some(s) = self.sample() {
            s.fence = Some(Fence::Slot(slot));
        }
    }

    fn pending(&mut self) -> Option<&mut Sample> {
        self.0.as_mut()?.pending.as_mut()?.sample.as_mut()
    }

    pub fn slot_waited(&mut self, slot: usize) {
        if let Some(s) = self.pending()
            && matches!(s.fence, Some(Fence::Slot(i)) if i == slot)
        {
            s.fence = Some(Fence::NextPrep);
        }
    }

    pub fn prep_recorded(&mut self) {
        if let Some(s) = self.pending()
            && matches!(s.fence, Some(Fence::NextPrep))
        {
            s.fence = Some(Fence::PrepSync);
        }
    }

    pub fn prep_synced(&mut self) {
        if let Some(r) = &mut self.0 {
            r.prep_wait_us = r.entry.elapsed().as_secs_f64() * 1e6;
        }
        if self
            .pending()
            .is_some_and(|s| matches!(s.fence, Some(Fence::PrepSync)))
        {
            self.drained();
        }
    }

    pub fn drained(&mut self) {
        if let Some(r) = &mut self.0
            && let Some(bank) = &mut r.pending
        {
            let _ = bank.report(r.stage, r.last, &r.layers);
        }
    }

    pub fn finish(&mut self, ok: bool) {
        if !ok {
            self.0 = None;
            return;
        }
        let Some(r) = &mut self.0 else { return };
        let Some(s) = &mut r.current.sample else {
            return;
        };
        s.host_us = s.entry.elapsed().as_secs_f64() * 1e6;
        if s.fence.is_some()
            && let Some(bank) = &mut r.pending
        {
            std::mem::swap(&mut r.current, bank);
        } else {
            // Rank zero's eager sends and final-stage readbacks already synced.
            let _ = r.current.report(r.stage, r.last, &r.layers);
        }
    }
}

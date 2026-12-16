// SPDX-License-Identifier: Apache-2.0
//! PP eager-forward component timing. Events bracket only the named calls on
//! compute. Indexer and output AllReduce are nested subsets, not extra time.

use std::time::Instant;

use anyhow::Result;
use onecat_ops::{Event, OnecatStream, Session};

#[derive(Clone, Copy)]
pub(crate) enum Component {
    MlaIndexer,
    Moe,
    Engram,
    Indexer,
    IndexScoreExchange,
    IndexSelect,
    IndexCompact,
    AttentionReduce,
    MoeReduce,
    EgressWait,
}

struct Interval {
    component: Component,
    parent: Option<usize>,
    start: Event,
    end: Event,
}

/// Reused by a single production PP rank; never installed on the model or in TLS.
pub struct LayerTimer {
    intervals: Vec<Interval>,
    used: usize,
    active: Option<usize>,
    pub(crate) compact_rows: usize,
    pub(crate) owner_rows: usize,
    pub(crate) shared_forks: usize,
    valid: bool,
    engram_start: Option<Instant>,
    engram_host_us: f64,
}

#[derive(Default)]
pub struct LayerTotals {
    pub mla_indexer_us: f64,
    pub moe_us: f64,
    pub indexer_us: f64,
    pub index_score_exchange_us: f64,
    pub index_select_us: f64,
    pub index_compact_us: f64,
    pub attention_reduce_us: f64,
    pub moe_reduce_us: f64,
    pub reuse_wait_us: f64,
    pub compact_rows: usize,
    pub owner_rows: usize,
    pub shared_forks: usize,
    pub engram_us: f64,
    pub engram_host_us: f64,
    pub mla_calls: usize,
    pub moe_calls: usize,
}

impl LayerTimer {
    /// Five outer spans per layer, up to two nested verify spans, two
    /// Engram calls and one egress wait. No allocation during replay.
    pub fn new(sess: &Session, layers: usize) -> Result<Self> {
        let capacity = 7 * layers + 3;
        let mut intervals = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            intervals.push(Interval {
                component: Component::MlaIndexer,
                parent: None,
                start: Event::new(sess, true)?,
                end: Event::new(sess, true)?,
            });
        }
        Ok(Self {
            intervals,
            used: 0,
            active: None,
            compact_rows: 0,
            owner_rows: 0,
            shared_forks: 0,
            valid: false,
            engram_start: None,
            engram_host_us: 0.0,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.used = 0;
        self.active = None;
        self.compact_rows = 0;
        self.owner_rows = 0;
        self.shared_forks = 0;
        self.valid = true;
        self.engram_start = None;
        self.engram_host_us = 0.0;
    }

    pub(crate) fn begin(&mut self, component: Component, stream: OnecatStream) {
        let Some(span) = self.intervals.get_mut(self.used) else {
            self.valid = false;
            return;
        };
        span.component = component;
        span.parent = self.active.replace(self.used);
        self.used += 1;
        self.valid = self.valid && span.start.record(stream).is_ok();
        if matches!(component, Component::Engram) {
            self.engram_start = Some(Instant::now());
        }
    }

    pub(crate) fn end(&mut self, stream: OnecatStream) {
        if let Some(start) = self.engram_start.take() {
            self.engram_host_us += start.elapsed().as_secs_f64() * 1e6;
        }
        let Some(span) = self.active.and_then(|i| self.intervals.get(i)) else {
            self.valid = false;
            return;
        };
        self.valid = self.valid && span.end.record(stream).is_ok();
        self.active = span.parent;
    }

    /// Read only after the caller's existing completion fence. Discard the
    /// whole sample on a failed marker instead of reporting partial totals.
    pub fn totals_after_sync(&self) -> Option<LayerTotals> {
        if !self.valid || self.active.is_some() || self.used == 0 {
            return None;
        }
        let mut totals = LayerTotals {
            compact_rows: self.compact_rows,
            owner_rows: self.owner_rows,
            shared_forks: self.shared_forks,
            engram_host_us: self.engram_host_us,
            ..Default::default()
        };
        for span in &self.intervals[..self.used] {
            let us = f64::from(Event::elapsed_us(&span.start, &span.end).ok()?);
            if !us.is_finite() || us < 0.0 {
                return None;
            }
            match span.component {
                Component::MlaIndexer => {
                    totals.mla_indexer_us += us;
                    totals.mla_calls += 1;
                }
                Component::Moe => {
                    totals.moe_us += us;
                    totals.moe_calls += 1;
                }
                Component::Engram => totals.engram_us += us,
                Component::Indexer => totals.indexer_us += us,
                Component::IndexScoreExchange => totals.index_score_exchange_us += us,
                Component::IndexSelect => totals.index_select_us += us,
                Component::IndexCompact => totals.index_compact_us += us,
                Component::AttentionReduce => totals.attention_reduce_us += us,
                Component::MoeReduce => totals.moe_reduce_us += us,
                Component::EgressWait => totals.reuse_wait_us += us,
            }
        }
        Some(totals)
    }
}

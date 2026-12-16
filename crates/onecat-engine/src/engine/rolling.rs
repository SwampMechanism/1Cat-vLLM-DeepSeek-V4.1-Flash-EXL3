// SPDX-License-Identifier: Apache-2.0
// Rolling engine telemetry. Only the coordinator publishes; scrapes never advance the window.

use std::time::{Duration, Instant};

use super::{EngineStats, SpecTelemetryStats};

const WINDOW: Duration = Duration::from_secs(10);
const BUCKET_MS: u64 = 250;
// The trailing interval can intersect partial buckets at both ends.
const SLOTS: usize = (WINDOW.as_millis() as u64 / BUCKET_MS) as usize + 1;

/// Wall rates include idle time. Round means use only completed speculative work;
/// zero rounds yield zero, not a stale last value or a non-finite gauge.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RollingThroughput {
    pub coverage_seconds: f64,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub spec_batch_rounds: u64,
    pub spec_seq_rounds: u64,
    pub spec_ms_per_batch_round: f64,
    pub spec_tokens_per_batch_round: f64,
    pub spec_tokens_per_seq_round: f64,
}

impl RollingThroughput {
    pub const WINDOW_SECONDS: u64 = WINDOW.as_secs();
}

/// Just the monotonic counters we need, not the full per-width histograms.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Totals {
    prefill: u64,
    decode: u64,
    batches: u64,
    sequences: u64,
    wall_us: u64,
    delivered: u64,
}

impl Totals {
    fn from_stats(st: &EngineStats) -> Self {
        Self {
            prefill: st.total_prompt_tokens,
            decode: st.total_completion_tokens,
            batches: st.spec.spec_batch_rounds,
            sequences: st.spec.spec_seq_rounds,
            wall_us: st.spec.spec_round_wall_us,
            delivered: st.spec.delivered_tokens,
        }
    }

    fn since(self, base: Self, coverage_seconds: f64) -> RollingThroughput {
        let batches = self.batches.saturating_sub(base.batches);
        let sequences = self.sequences.saturating_sub(base.sequences);
        let delivered = self.delivered.saturating_sub(base.delivered) as f64;
        let wall_ms = self.wall_us.saturating_sub(base.wall_us) as f64 / 1000.0;
        let prefill = self.prefill.saturating_sub(base.prefill) as f64;
        let decode = self.decode.saturating_sub(base.decode) as f64;
        let ratio = |n: f64, d: f64| if d > 0.0 { n / d } else { 0.0 };
        RollingThroughput {
            coverage_seconds,
            prefill_tps: ratio(prefill, coverage_seconds),
            decode_tps: ratio(decode, coverage_seconds),
            spec_batch_rounds: batches,
            spec_seq_rounds: sequences,
            spec_ms_per_batch_round: ratio(wall_ms, batches as f64),
            spec_tokens_per_batch_round: ratio(delivered, batches as f64),
            spec_tokens_per_seq_round: ratio(delivered, sequences as f64),
        }
    }
}

#[derive(Clone, Copy)]
struct Bucket {
    before: Totals,
    last_change: Duration,
}

/// Kept under the existing stats lock so counters and window always agree.
/// A snapshot clones only EngineStats, never the ring.
pub(super) struct PublishedStats {
    current: EngineStats,
    started: Instant,
    buckets: [Option<Bucket>; SLOTS],
}

impl std::ops::Deref for PublishedStats {
    type Target = EngineStats;

    fn deref(&self) -> &Self::Target {
        &self.current
    }
}

impl PublishedStats {
    pub(super) fn new(current: EngineStats) -> Self {
        Self {
            current,
            started: Instant::now(),
            buckets: [None; SLOTS],
        }
    }

    pub(super) fn update_counters(
        &mut self,
        prefill: u64,
        decode: u64,
        spec: &SpecTelemetryStats,
    ) -> &mut EngineStats {
        self.update_at(self.started.elapsed(), prefill, decode, spec);
        &mut self.current
    }

    // Store the baseline *before* the first change in each bucket. Repeated
    // publications without work must not extend the lifetime of an idle burst.
    fn update_at(
        &mut self,
        elapsed: Duration,
        prefill: u64,
        decode: u64,
        spec: &SpecTelemetryStats,
    ) {
        let before = Totals::from_stats(self);
        self.current.total_prompt_tokens = prefill;
        self.current.total_completion_tokens = decode;
        self.current.spec.clone_from(spec);
        if before == Totals::from_stats(self) {
            return;
        }
        let tick = |t: Duration| t.as_millis() as u64 / BUCKET_MS;
        let index = (tick(elapsed) % SLOTS as u64) as usize;
        let slot = &mut self.buckets[index];
        if let Some(bucket) = slot
            && tick(bucket.last_change) == tick(elapsed)
        {
            bucket.last_change = elapsed;
        } else {
            *slot = Some(Bucket {
                before,
                last_change: elapsed,
            });
        }
    }

    // Include a boundary bucket until its last change expires (at most one
    // bucket of extra history). Long idle gaps need no timer or catch-up loop.
    fn rolling_at(&self, elapsed: Duration) -> RollingThroughput {
        let now = Totals::from_stats(self);
        let base = self
            .buckets
            .iter()
            .flatten()
            .filter(|b| elapsed.saturating_sub(b.last_change) < WINDOW)
            .min_by_key(|b| b.last_change)
            .map_or(now, |b| b.before);
        now.since(base, elapsed.min(WINDOW).as_secs_f64())
    }

    pub(super) fn snapshot(&self) -> EngineStats {
        let mut st = self.current.clone();
        st.rolling = self.rolling_at(self.started.elapsed());
        st
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(value: u64) -> Duration {
        Duration::from_millis(value)
    }

    #[test]
    fn coordinator_publish_feeds_snapshots_without_changing_last_steps() {
        use crate::engine::types::{SharedState, update_stats};
        use crate::scheduler::ContinuousScheduler;
        use onecat_kv::PagedKvPool;
        use std::sync::Arc;

        let shared = Arc::new(SharedState::new(EngineStats::default()));
        let kv = PagedKvPool::new(32, 4, true);
        let scheduler = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 0, 0, vec![63]);
        let mut spec = SpecTelemetryStats::default();
        spec.record_spec_batch(2, 3, 2, 6, 4, 4, 6, 6, 12_500);
        update_stats(
            &shared, &scheduler, 120, 6, 1500.0, 480.0, 3, 2, 6, &spec, false,
        );
        let st = shared.snapshot_stats();
        assert_eq!((st.last_prefill_tps, st.last_decode_tps), (1500.0, 480.0));
        assert_eq!(
            (st.total_prompt_tokens, st.total_completion_tokens),
            (120, 6)
        );
        assert_eq!(st.rolling.spec_ms_per_batch_round, 12.5);
        assert_eq!(st.rolling.spec_tokens_per_seq_round, 3.0);
    }

    #[test]
    fn first_read_includes_every_publish_and_uses_wall_coverage() {
        let mut stats = PublishedStats::new(EngineStats::default());
        let mut spec = SpecTelemetryStats::default();
        stats.update_at(Duration::ZERO, 40, 0, &spec);
        assert_eq!(
            stats.rolling_at(Duration::ZERO),
            RollingThroughput::default()
        );
        stats.update_at(ms(100), 60, 0, &spec);
        spec.record_spec_batch(3, 4, 3, 12, 9, 7, 12, 10, 25_000);
        stats.update_at(ms(750), 60, 10, &spec);
        spec.record_spec_batch(1, 2, 1, 2, 1, 1, 2, 2, 15_000);
        stats.update_at(ms(800), 60, 12, &spec);
        spec.record_regular_decode_step(4, 4, 30_000);
        stats.update_at(ms(900), 60, 16, &spec);

        let r = stats.rolling_at(ms(2000));
        assert_eq!(r.coverage_seconds, 2.0);
        assert_eq!((r.prefill_tps, r.decode_tps), (30.0, 8.0));
        assert_eq!((r.spec_batch_rounds, r.spec_seq_rounds), (2, 4));
        assert_eq!(r.spec_ms_per_batch_round, 20.0);
        assert_eq!(r.spec_tokens_per_batch_round, 6.0);
        assert_eq!(r.spec_tokens_per_seq_round, 3.0);
        assert_eq!(stats.rolling_at(ms(2000)), r);
        assert_eq!(stats.rolling_at(ms(4000)).decode_tps, 4.0);
    }

    #[test]
    fn idle_publishes_do_not_refresh_old_work_and_no_timer_is_needed() {
        let mut stats = PublishedStats::new(EngineStats::default());
        let mut spec = SpecTelemetryStats::default();
        stats.update_at(ms(100), 500, 0, &spec);
        spec.record_spec_batch(1, 3, 1, 3, 2, 2, 3, 3, 11_000);
        stats.update_at(ms(900), 500, 3, &spec);
        stats.update_at(ms(9900), 500, 3, &spec);
        let partial = stats.rolling_at(ms(10_100));
        assert_eq!((partial.prefill_tps, partial.decode_tps), (0.0, 0.3));
        assert_eq!(partial.spec_ms_per_batch_round, 11.0);
        let idle = RollingThroughput {
            coverage_seconds: 10.0,
            ..Default::default()
        };
        assert_eq!(stats.rolling_at(ms(10_900)), idle);
        assert_eq!(stats.rolling_at(ms(600_000)), idle);
        stats.update_at(ms(600_001), 510, 3, &spec);
        let resumed = stats.rolling_at(ms(600_002));
        assert_eq!(resumed.prefill_tps, 1.0);
        assert_eq!(resumed.spec_batch_rounds, 0);
    }

    #[test]
    fn ring_wraps_without_scrapes_and_expires_speculative_baselines() {
        let mut stats = PublishedStats::new(EngineStats::default());
        let mut spec = SpecTelemetryStats::default();
        for i in 1..=100 {
            let wall_us = if i <= 60 { 90_000 } else { 12_000 };
            spec.record_spec_batch(1, 2, 1, 2, 1, 1, 2, 2, wall_us);
            stats.update_at(ms(i * 250), 0, i * 2, &spec);
        }
        let r = stats.rolling_at(ms(25_000));
        assert_eq!(r.decode_tps, 8.0);
        assert_eq!(r.spec_batch_rounds, 40);
        assert_eq!(r.spec_ms_per_batch_round, 12.0);
        assert_eq!(r.spec_tokens_per_batch_round, 2.0);
    }
}

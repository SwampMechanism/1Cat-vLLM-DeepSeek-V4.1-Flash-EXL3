// SPDX-License-Identifier: Apache-2.0
//! Optional CPU-only OpenAI chat experiment. No scheduler, KV or wire-format changes.

mod peer;
mod pin;
mod slot;
pub use peer::Peer;

#[cfg(feature = "warm-token-timing")]
use std::fmt::Write as _;
use std::sync::Arc;
#[cfg(feature = "warm-token-timing")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
#[cfg(feature = "warm-token-timing")]
use std::time::Instant;

use anyhow::Result;
use onecat_engine::OnecatEngine;

use crate::ServeState;
use crate::chat_template::TemplateFamily;
use crate::parsers::ParserFamily;
use slot::Slot;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encode {
    Full,
    Suffix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Hit,
    Miss,
    Bypass,
    Mismatch,
}

pub(super) struct Experiment {
    slot: Option<Arc<Slot>>,
    #[cfg(feature = "warm-token-timing")]
    totals: Totals,
}

fn private_scope(opt_in: bool, key: Option<&str>) -> bool {
    opt_in && key.is_some_and(|s| !s.trim().is_empty())
}

fn ds41(family: &str, architecture: &str, model_type: &str) -> bool {
    family == "deepseek_v41"
        && architecture.eq_ignore_ascii_case("DeepseekV41ForCausalLM")
        && matches!(model_type, "deepseek_v41" | "deepseek_v41_text")
}

/// Called only inside build_router_from_state behind the unchanged ops layer.
/// Router-wide sharing requires configured auth AND an operator guarantee of
/// one owner. Direct mode requires a dedicated non-proxied HTTP/1 connection
/// and never treats user/session/address/header values as identity.
pub(super) fn attach(mut state: ServeState) -> ServeState {
    let model = state.engine.model_config();
    if !ds41(
        model.family.as_str(),
        &model.architecture,
        &model.model_type,
    ) || state.parser_family != ParserFamily::DeepSeekV41
        || state.chat_renderer.fallback_family() != TemplateFamily::DeepSeekV41
    {
        return state;
    }
    let isolated = cfg!(all(
        feature = "warm-token-cache",
        feature = "warm-token-private"
    ));
    let direct = cfg!(feature = "warm-token-direct");
    let slot =
        if private_scope(isolated, state.ops.config.api_key.as_deref()) || (isolated && direct) {
            pin::qualify(&state).and_then(Slot::with_expiry)
        } else {
            None
        };
    tracing::info!(
        qualified = slot.is_some(),
        direct,
        shadow = cfg!(feature = "warm-token-shadow"),
        "DS41 text boundary qualification"
    );
    if slot.is_some() || cfg!(feature = "warm-token-timing") {
        state.warm_tokens = Some(Arc::new(Experiment {
            slot,
            #[cfg(feature = "warm-token-timing")]
            totals: Totals::default(),
        }));
    }
    state
}

impl Experiment {
    pub(super) fn encode(
        &self,
        engine: &OnecatEngine,
        text: &str,
        render: Duration,
        socket: Option<Peer>,
    ) -> Result<Vec<i32>> {
        #[cfg(feature = "warm-token-timing")]
        let start = Instant::now();
        let run = |kind: Encode, input: &str| match kind {
            Encode::Full => engine.encode(input),
            Encode::Suffix => engine.encode_raw(input),
        };
        #[cfg(feature = "warm-token-timing")]
        let run = |kind: Encode, input: &str| {
            let t = Instant::now();
            let ids = run(kind, input);
            self.totals.encoded(kind, t.elapsed());
            ids
        };
        let (ids, outcome) = match &self.slot {
            Some(slot) if !cfg!(feature = "warm-token-direct") || socket.is_some() => slot
                .encode_in(
                    socket,
                    text,
                    |s| engine.model_config().family.format_prompt(s).into_owned(),
                    cfg!(feature = "warm-token-shadow"),
                    run,
                )?,
            _ => (run(Encode::Full, text)?, Outcome::Bypass),
        };
        #[cfg(feature = "warm-token-timing")]
        self.totals.record(render, start.elapsed(), outcome);
        #[cfg(not(feature = "warm-token-timing"))]
        let _ = (render, outcome);
        Ok(ids)
    }

    #[cfg(feature = "warm-token-timing")]
    pub(super) fn append_metrics(&self, mut body: String) -> String {
        self.totals.append(&mut body);
        body
    }
}

// Per router, no labels, logs, prompt hashes, request identifiers or token counts.
#[cfg(feature = "warm-token-timing")]
#[derive(Default)]
struct Totals {
    render_ns: AtomicU64,
    prepare_ids_ns: AtomicU64,
    full_ns: AtomicU64,
    suffix_ns: AtomicU64,
    full: AtomicU64,
    suffix: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    bypasses: AtomicU64,
    mismatches: AtomicU64,
}

#[cfg(feature = "warm-token-timing")]
impl Totals {
    fn encoded(&self, kind: Encode, elapsed: Duration) {
        let (time, count) = match kind {
            Encode::Full => (&self.full_ns, &self.full),
            Encode::Suffix => (&self.suffix_ns, &self.suffix),
        };
        time.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        count.fetch_add(1, Ordering::Relaxed);
    }

    fn record(&self, render: Duration, elapsed: Duration, outcome: Outcome) {
        self.render_ns
            .fetch_add(render.as_nanos() as u64, Ordering::Relaxed);
        self.prepare_ids_ns
            .fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        let counter = match outcome {
            Outcome::Hit => &self.hits,
            Outcome::Miss => &self.misses,
            Outcome::Bypass => &self.bypasses,
            Outcome::Mismatch => &self.mismatches,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn append(&self, out: &mut String) {
        for (name, value) in [
            ("render_ns", &self.render_ns),
            ("prepare_ids_ns", &self.prepare_ids_ns),
            ("full_ns", &self.full_ns),
            ("suffix_ns", &self.suffix_ns),
            ("full", &self.full),
            ("suffix", &self.suffix),
            ("hits", &self.hits),
            ("misses", &self.misses),
            ("bypasses", &self.bypasses),
            ("mismatches", &self.mismatches),
        ] {
            let value = value.load(Ordering::Relaxed);
            let _ = writeln!(out, "onecat_warm_token_{name}_total {value}");
        }
    }
}

#[cfg(test)]
mod paired;
#[cfg(test)]
mod tests;

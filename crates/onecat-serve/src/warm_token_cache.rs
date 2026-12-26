// SPDX-License-Identifier: Apache-2.0
//! Optional CPU-only OpenAI chat experiment. No scheduler, KV or wire-format changes.

mod peer;
mod pin;
#[cfg(any(test, not(feature = "warm-token-spans")))]
mod slot;
#[cfg(feature = "warm-token-spans")]
mod spans;
pub use peer::Peer;
#[cfg(feature = "warm-token-spans")]
pub(crate) use pin::pinned_template;
#[cfg(feature = "warm-token-spans")]
pub(crate) use spans::{Controls, witness};

#[cfg(feature = "warm-token-timing")]
use std::fmt::Write as _;
use std::sync::Arc;
#[cfg(feature = "warm-token-timing")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use onecat_engine::OnecatEngine;

use crate::ServeState;
use crate::chat_template::TemplateFamily;
use crate::parsers::ParserFamily;
use crate::vision_input::vision_expand::encode_rendered_text_safe;
#[cfg(not(feature = "warm-token-spans"))]
use crate::vision_input::vision_expand::needs_ordinary_encoding;
#[cfg(test)]
use slot::Slot;
#[cfg(not(feature = "warm-token-spans"))]
use slot::Slot as ActiveSlot;
#[cfg(feature = "warm-token-spans")]
use spans::SpanCache as ActiveSlot;

const MAX_BYTES: usize = 2_000_000;
const MAX_IDS: usize = 262_144;
const TTL: Duration = Duration::from_secs(120);

pub(crate) struct RenderInfo {
    pub elapsed: Duration,
    #[cfg(feature = "warm-token-spans")]
    pub controls: Controls,
}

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
    slot: Option<Arc<ActiveSlot>>,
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
            pin::qualify(&state).and_then(|markers| {
                #[cfg(feature = "warm-token-spans")]
                let slot = {
                    if !state.chat_renderer.can_record_controls() {
                        return None;
                    }
                    ActiveSlot::new(markers, state.engine.loaded_hf_tokenizer()?)?
                };
                #[cfg(not(feature = "warm-token-spans"))]
                let slot = ActiveSlot::new(markers);
                with_expiry(slot)
            })
        } else {
            None
        };
    tracing::info!(
        qualified = slot.is_some(),
        direct,
        spans = cfg!(feature = "warm-token-spans"),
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

/// One weak timer per qualified router. Lookup checks age independently of Tokio.
fn with_expiry(slot: ActiveSlot) -> Option<Arc<ActiveSlot>> {
    let runtime = tokio::runtime::Handle::try_current().ok()?;
    let slot = Arc::new(slot);
    let weak = Arc::downgrade(&slot);
    runtime.spawn(async move {
        let mut delay = TTL;
        loop {
            tokio::time::sleep(delay).await;
            let Some(slot) = weak.upgrade() else {
                break;
            };
            delay = slot.expire(Instant::now());
        }
    });
    Some(slot)
}

impl Experiment {
    fn timed<T>(&self, kind: Encode, encode: impl FnOnce() -> T) -> T {
        #[cfg(feature = "warm-token-timing")]
        let t = Instant::now();
        let result = encode();
        #[cfg(feature = "warm-token-timing")]
        self.totals.encoded(kind, t.elapsed());
        #[cfg(not(feature = "warm-token-timing"))]
        let _ = kind;
        result
    }

    pub(super) fn encode(
        &self,
        engine: &OnecatEngine,
        text: &str,
        render: RenderInfo,
        socket: Option<Peer>,
    ) -> Result<Vec<i32>> {
        #[cfg(feature = "warm-token-timing")]
        let start = Instant::now();
        let full = || {
            self.timed(Encode::Full, || {
                encode_rendered_text_safe(engine, text, true)
            })
        };
        #[cfg(feature = "warm-token-spans")]
        let (ids, outcome) = match (&self.slot, socket, engine.loaded_hf_tokenizer()) {
            (Some(slot), Some(peer), Some(hf)) if text.len() <= MAX_BYTES => {
                let formatted = engine.model_config().family.format_prompt(text);
                if formatted != text {
                    (full()?, Outcome::Bypass)
                } else {
                    // Use the pinned live encoder, not a shared text-piece cache. Offsets
                    // are needed to prove that each renderer mark is one atomic token.
                    slot.encode(
                        peer,
                        formatted.into_owned(),
                        render.controls,
                        cfg!(feature = "warm-token-shadow"),
                        |kind, s| self.timed(kind, || hf.encode(s, false).ok()),
                        full,
                    )?
                }
            }
            _ => (full()?, Outcome::Bypass),
        };
        #[cfg(not(feature = "warm-token-spans"))]
        let (ids, outcome) = match &self.slot {
            Some(slot)
                if (!cfg!(feature = "warm-token-direct") || socket.is_some())
                    && !needs_ordinary_encoding(text) =>
            {
                slot.encode_in(
                    socket,
                    text,
                    |s| engine.model_config().family.format_prompt(s).into_owned(),
                    cfg!(feature = "warm-token-shadow"),
                    |kind, s| match kind {
                        Encode::Full => full(),
                        Encode::Suffix => self.timed(kind, || engine.encode_raw(s)),
                    },
                )?
            }
            _ => (full()?, Outcome::Bypass),
        };
        #[cfg(feature = "warm-token-timing")]
        self.totals.record(render.elapsed, start.elapsed(), outcome);
        #[cfg(not(feature = "warm-token-timing"))]
        let _ = (render.elapsed, outcome);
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

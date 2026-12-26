// SPDX-License-Identifier: Apache-2.0
//! Branching cache for the built-in 1214 renderer. The identity of a prefix is
//! (live connection, rendered bytes, renderer control ranges), never spelling alone.
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use tokenizers::{Encoding, Tokenizer};

use super::pin::{Markers, cut_ids};
use super::{Encode, MAX_BYTES, MAX_IDS, Outcome, Peer, TTL};
use crate::vision_input::vision_expand::needs_ordinary_encoding;

const MAX_CHAINS: usize = 8;
const MIN_REUSE: usize = 1024;
const MAX_CONTROLS: usize = 16_384;

/// HF is authoritative. Attest offsets on the same input using the built-in
/// renderer, never by finding marker text in model, tool or user data. A
/// different render (e.g. JSON formatting) leaves no marks and forces a miss.
pub(crate) fn witness(
    rendered: &str,
    messages: &[crate::chat_template::TemplateMessage],
    opts: &crate::chat_template::RenderOptions<'_>,
    record: impl FnMut(Range<usize>),
) {
    if !(MIN_REUSE..=MAX_BYTES).contains(&rendered.len())
        || !opts.add_generation_prompt
        || opts.extra_kwargs.is_some_and(|m| !m.is_empty())
    {
        return;
    }
    let mut controls = Controls::default();
    let (reference, _) =
        crate::chat_templates_deepseek::render_deepseek_v41_chat(messages, opts, |r| {
            controls.push(r)
        });
    if !controls.overflow && reference == rendered {
        controls.ranges.into_iter().for_each(record);
    }
}

#[derive(Default)]
pub(crate) struct Controls {
    ranges: Vec<Range<usize>>,
    overflow: bool,
}

impl Controls {
    pub(crate) fn push(&mut self, range: Range<usize>) {
        if self.ranges.len() == MAX_CONTROLS {
            self.overflow = true;
        } else {
            self.ranges.push(range);
        }
    }

    fn eligible(&self, text: &str) -> bool {
        let [first, .., assistant, end] = self.ranges.as_slice() else {
            return false;
        };
        !self.overflow
            && text.len() <= MAX_BYTES
            && first.start == 0
            && text.get(first.clone()) == Some("<｜begin▁of▁sentence｜>")
            && text.get(assistant.clone()) == Some("<｜Assistant｜>")
            && assistant.end == end.start
            && end.end == text.len()
            && matches!(text.get(end.clone()), Some("<think>" | "</think>"))
            && self.ranges.windows(2).all(|w| w[0].end <= w[1].start)
            && !needs_ordinary_encoding(text)
    }
}

#[derive(Clone)]
struct Mark {
    range: Range<usize>,
    // Zero for controls not independently qualified. Keep them for provenance checks.
    ids_through: usize,
}

struct Chain {
    peer: Peer,
    text: Box<str>,
    marks: Box<[Mark]>,
    ids: Box<[i32]>,
    saved: Instant,
}

#[derive(Default)]
struct History {
    generation: u64,
    disabled: bool,
    chains: VecDeque<Arc<Chain>>,
}

#[derive(Clone, Copy)]
struct Hit<'a> {
    chain: &'a Arc<Chain>,
    marks: usize,
    bytes: usize,
    ids: usize,
}

/// Compare disjoint successive byte ranges, stopping at the first different span or
/// byte. A literal control word cannot extend the match past a provenance difference.
fn best<'a>(
    candidates: &'a [Arc<Chain>],
    text: &str,
    controls: &[Range<usize>],
) -> Option<Hit<'a>> {
    let mut chosen = None;
    let mut most = MIN_REUSE - 1;
    for chain in candidates {
        let mut start = 0;
        for (j, (mark, span)) in chain.marks.iter().zip(controls).enumerate() {
            if mark.range != *span || chain.text.get(start..span.end) != text.get(start..span.end) {
                break;
            }
            start = span.end;
            if mark.ids_through > most {
                most = mark.ids_through;
                chosen = Some(Hit {
                    chain,
                    marks: j + 1,
                    bytes: span.end,
                    ids: most,
                });
                if span.end == text.len() {
                    return chosen;
                }
            }
        }
    }
    chosen
}

pub(super) struct SpanCache {
    markers: Markers,
    cuts: HashMap<&'static str, u32>,
    state: Mutex<History>,
}

impl SpanCache {
    pub(super) fn new(markers: Markers, live: &Tokenizer) -> Option<Self> {
        let cuts = cut_ids(live);
        if !cuts.contains_key("<think>") || !cuts.contains_key("</think>") {
            return None;
        }
        Some(Self {
            markers,
            cuts,
            state: Mutex::default(),
        })
    }

    pub(super) fn expire(&self, now: Instant) -> Duration {
        let mut delay = TTL;
        if let Ok(mut state) = self.state.lock() {
            state.chains.retain(|chain| {
                let age = now.saturating_duration_since(chain.saved);
                if age >= TTL {
                    return false;
                }
                delay = delay.min(TTL - age);
                true
            });
        }
        delay
    }

    // Only take references belonging to this connection. No text comparisons,
    // allocation of token arrays or HF calls under the shared lock.
    fn snapshot(&self, peer: &Peer) -> Option<(u64, Vec<Arc<Chain>>)> {
        let mut state = self.state.try_lock().ok()?;
        if state.disabled {
            return None;
        }
        state.generation = state.generation.checked_add(1)?;
        let chains = state
            .chains
            .iter()
            .rev()
            .filter(|chain| chain.peer == *peer && chain.saved.elapsed() < TTL)
            .cloned()
            .collect();
        Some((state.generation, chains))
    }

    fn publish(&self, generation: u64, hit: Option<Hit<'_>>, chain: Chain) {
        if let Ok(mut state) = self.state.try_lock()
            && !state.disabled
            && state.generation == generation
        {
            // A continuation replaces its parent; a fork leaves the other branch live.
            if let Some(hit) = hit
                && hit.bytes == hit.chain.text.len()
            {
                state.chains.retain(|c| !Arc::ptr_eq(c, hit.chain));
            }
            if state.chains.len() == MAX_CHAINS {
                state.chains.pop_front();
            }
            state.chains.push_back(Arc::new(chain));
        }
    }

    fn disable(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.disabled = true;
            state.chains.clear();
        }
    }

    /// Match template byte ranges against the actual HF output, not a search for
    /// marker IDs (the same IDs may occur in data). The verified added token is a
    /// hard separator on both sides, so the next encode starts *after* it.
    fn assemble(
        &self,
        text: &str,
        controls: &[Range<usize>],
        hit: Option<Hit<'_>>,
        encode: impl FnOnce(Encode, &str) -> Option<Encoding>,
    ) -> Option<(Vec<i32>, Vec<Mark>)> {
        let mut marks = Vec::with_capacity(controls.len());
        let (kind, base, prefix) = if let Some(hit) = hit {
            marks.extend_from_slice(hit.chain.marks.get(..hit.marks)?);
            (Encode::Suffix, hit.bytes, hit.chain.ids.get(..hit.ids)?)
        } else {
            (Encode::Full, 0, &[][..])
        };
        let tail = text.get(base..)?;
        if tail.is_empty() {
            return (marks.len() == controls.len()).then(|| (prefix.to_vec(), marks));
        }
        let enc = encode(kind, tail)?;
        let tokens = enc.get_ids();
        let offsets = enc.get_offsets();
        if tokens.is_empty()
            || tokens.len() != offsets.len()
            || prefix.len().saturating_add(tokens.len()) > MAX_IDS
            || !enc.get_overflowing().is_empty()
        {
            return None;
        }
        let mut i = 0;
        for range in controls.get(marks.len()..)? {
            let word = text.get(range.clone())?;
            let mut ids_through = 0;
            if let Some(expected) = self.cuts.get(word) {
                let start = range.start.checked_sub(base)?;
                let end = range.end.checked_sub(base)?;
                while offsets.get(i)?.0 < start {
                    i += 1;
                }
                if *offsets.get(i)? != (start, end) || tokens.get(i)? != expected {
                    return None;
                }
                i += 1;
                ids_through = prefix.len() + i;
            }
            marks.push(Mark {
                range: range.clone(),
                ids_through,
            });
        }
        let mut ids = Vec::with_capacity(prefix.len() + tokens.len());
        ids.extend_from_slice(prefix);
        ids.extend(tokens.iter().map(|&id| id as i32));
        Some((ids, marks))
    }

    pub(super) fn encode(
        &self,
        peer: Peer,
        text: String,
        controls: Controls,
        shadow: bool,
        encode: impl FnOnce(Encode, &str) -> Option<Encoding>,
        full: impl FnOnce() -> Result<Vec<i32>>,
    ) -> Result<(Vec<i32>, Outcome)> {
        let Some(end) = self.markers.end(&text).filter(|_| controls.eligible(&text)) else {
            return Ok((full()?, Outcome::Bypass));
        };
        let Some((generation, candidates)) = self.snapshot(&peer) else {
            return Ok((full()?, Outcome::Bypass));
        };
        let hit = best(&candidates, &text, &controls.ranges);
        let Some((ids, marks)) = self.assemble(&text, &controls.ranges, hit, encode) else {
            return Ok((full()?, Outcome::Bypass));
        };
        if !self.markers.valid(&ids, end) {
            self.disable();
            return Ok((full()?, Outcome::Mismatch));
        }
        if shadow && hit.is_some() {
            let reference = full()?;
            if ids != reference {
                self.disable();
                return Ok((reference, Outcome::Mismatch));
            }
        }
        if ids.len() >= MIN_REUSE {
            self.publish(
                generation,
                hit,
                Chain {
                    peer,
                    text: text.into_boxed_str(),
                    marks: marks.into_boxed_slice(),
                    ids: ids.clone().into_boxed_slice(),
                    saved: Instant::now(),
                },
            );
        }
        let outcome = if hit.is_some() {
            Outcome::Hit
        } else {
            Outcome::Miss
        };
        Ok((ids, outcome))
    }
}

#[cfg(test)]
#[path = "spans_tests.rs"]
mod tests;

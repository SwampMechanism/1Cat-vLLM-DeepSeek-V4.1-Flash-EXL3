// SPDX-License-Identifier: Apache-2.0
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

use super::pin::Markers;
use super::{Encode, Outcome, Peer};

const MAX_BYTES: usize = 2_000_000;
const MAX_IDS: usize = 262_144;
const TTL: Duration = Duration::from_secs(120);

struct Prefix {
    peer: Option<Peer>,
    text: Box<str>,
    ids: Vec<i32>,
    saved: Instant,
}

#[derive(Default)]
struct State {
    generation: u64,
    previous: Option<Prefix>,
    disabled: bool,
}

pub(super) struct Slot {
    markers: Markers,
    state: Mutex<State>,
}

impl Slot {
    pub(super) fn new(markers: Markers) -> Self {
        Self {
            markers,
            state: Mutex::default(),
        }
    }

    /// One weak timer per qualified router, not a task per request. An idle router must
    /// drop the last prompt too. Lookup independently checks age even if Tokio is delayed.
    pub(super) fn with_expiry(markers: Markers) -> Option<Arc<Self>> {
        let runtime = tokio::runtime::Handle::try_current().ok()?;
        let slot = Arc::new(Self::new(markers));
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

    fn expire(&self, now: Instant) -> Duration {
        if let Ok(mut state) = self.state.lock()
            && let Some(previous) = &state.previous
        {
            let age = now.saturating_duration_since(previous.saved);
            if age < TTL {
                return TTL - age;
            }
            state.previous = None;
        }
        TTL
    }

    // Move the slot out before comparing bytes or calling HF. Overlapping requests may
    // miss, but a slower, older encode can never replace a newer reservation.
    fn checkout(&self) -> Option<(u64, Option<Prefix>)> {
        let mut state = self.state.try_lock().ok()?;
        if state.disabled {
            return None;
        }
        state.generation = state.generation.checked_add(1)?;
        Some((state.generation, state.previous.take()))
    }

    fn publish(&self, generation: u64, peer: Option<Peer>, text: String, ids: Vec<i32>) {
        let prefix = Prefix {
            peer,
            text: text.into_boxed_str(),
            ids,
            saved: Instant::now(),
        };
        if let Ok(mut state) = self.state.try_lock()
            && !state.disabled
            && generation == state.generation
        {
            state.previous = Some(prefix);
        }
    }

    fn disable(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.disabled = true;
            state.previous = None;
        }
    }

    #[cfg(test)]
    pub(super) fn encode(
        &self,
        text: &str,
        format: impl FnOnce(&str) -> String,
        shadow: bool,
        run: impl FnMut(Encode, &str) -> Result<Vec<i32>>,
    ) -> Result<(Vec<i32>, Outcome)> {
        self.encode_in(None, text, format, shadow, run)
    }

    pub(super) fn encode_in(
        &self,
        peer: Option<Peer>,
        text: &str,
        format: impl FnOnce(&str) -> String,
        shadow: bool,
        mut run: impl FnMut(Encode, &str) -> Result<Vec<i32>>,
    ) -> Result<(Vec<i32>, Outcome)> {
        let Some(end) = self.markers.end(text).filter(|_| text.len() <= MAX_BYTES) else {
            return Ok((run(Encode::Full, text)?, Outcome::Bypass));
        };
        let Some((generation, previous)) = self.checkout() else {
            return Ok((run(Encode::Full, text)?, Outcome::Bypass));
        };
        // Use the same family formatter as engine.encode. Only identity is qualified;
        // keep its owned bytes for the next turn rather than copying the prompt again.
        let formatted = format(text);
        if formatted != text {
            return Ok((run(Encode::Full, text)?, Outcome::Bypass));
        }
        if let Some(mut old) = previous
            && old.peer == peer
            && old.saved.elapsed() < TTL
            && let Some(rest) = formatted.strip_prefix(old.text.as_ref())
        {
            if !rest.is_empty() {
                let Ok(extra) = run(Encode::Suffix, rest) else {
                    return Ok((run(Encode::Full, text)?, Outcome::Bypass));
                };
                let total = old.ids.len().saturating_add(extra.len());
                if extra.is_empty() || total > MAX_IDS {
                    return Ok((run(Encode::Full, text)?, Outcome::Bypass));
                }
                // Grow the checked-out buffer in place. Keep at most MAX_IDS capacity;
                // steady-state hits need just one history copy for the scheduler.
                if total > old.ids.capacity() {
                    old.ids
                        .reserve_exact(total.next_power_of_two() - old.ids.len());
                }
                old.ids.extend_from_slice(&extra);
            }
            if !self.markers.valid(&old.ids, end) {
                self.disable();
                return Ok((run(Encode::Full, text)?, Outcome::Mismatch));
            }
            let ids = if shadow {
                let reference = run(Encode::Full, text)?;
                if reference != old.ids {
                    self.disable();
                    return Ok((reference, Outcome::Mismatch));
                }
                reference
            } else {
                old.ids.clone()
            };
            self.publish(generation, peer, formatted, old.ids);
            return Ok((ids, Outcome::Hit));
        }
        let ids = run(Encode::Full, text)?;
        if ids.len() > MAX_IDS {
            return Ok((ids, Outcome::Bypass));
        }
        if !self.markers.valid(&ids, end) {
            self.disable();
            return Ok((ids, Outcome::Mismatch));
        }
        self.publish(generation, peer, formatted, ids.clone());
        Ok((ids, Outcome::Miss))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKERS: Markers = Markers {
        bos: 1,
        assistant: 2,
        think: [3, 4],
    };
    const FIRST: &str = "<｜begin▁of▁sentence｜>x<｜Assistant｜><think>";

    #[test]
    fn expiry_and_contention_do_not_reuse_or_block() {
        let slot = Slot::new(MARKERS);
        let run = || {
            slot.encode(FIRST, str::to_owned, false, |kind, _| {
                assert_eq!(kind, Encode::Full);
                Ok(vec![1, 2, 3])
            })
            .unwrap()
            .1
        };
        assert_eq!(run(), Outcome::Miss);
        let mut guard = slot.state.lock().unwrap();
        assert_eq!(run(), Outcome::Bypass);
        let saved = guard.previous.as_ref().unwrap().saved;
        drop(guard);
        assert_eq!(
            slot.expire(saved + TTL - Duration::from_secs(1)),
            Duration::from_secs(1)
        );
        slot.expire(saved + TTL);
        assert_eq!(run(), Outcome::Miss);
        guard = slot.state.lock().unwrap();
        guard.previous.as_mut().unwrap().saved = Instant::now() - TTL;
        drop(guard);
        assert_eq!(run(), Outcome::Miss);
    }

    #[test]
    fn exact_limits_and_neighbours() {
        let slot = Slot::new(MARKERS);
        for (bytes, count, want) in [
            (MAX_BYTES + 1, 3, Outcome::Bypass),
            (MAX_BYTES, MAX_IDS + 1, Outcome::Bypass),
            (MAX_BYTES, MAX_IDS, Outcome::Miss),
            (MAX_BYTES, MAX_IDS, Outcome::Hit),
        ] {
            let text = FIRST.replace('x', &"a".repeat(bytes - FIRST.len() + 1));
            let (_, outcome) = slot
                .encode(&text, str::to_owned, false, |_, _| {
                    let mut ids = vec![1; count];
                    ids[count - 2..].copy_from_slice(&[2, 3]);
                    Ok(ids)
                })
                .unwrap();
            assert_eq!(outcome, want);
        }
    }
}

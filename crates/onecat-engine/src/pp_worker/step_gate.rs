// SPDX-License-Identifier: Apache-2.0
//! A rank may fail before it ever reaches a step barrier. Unlike a plain
//! Barrier this gate can release waiters without the missing participant.

use std::sync::{Condvar, Mutex};

use anyhow::{Result, bail};

#[derive(Default)]
struct State {
    generation: u64,
    arrived: usize,
    error: Option<String>,
}

pub(super) struct StepGate {
    ranks: usize,
    state: Mutex<State>,
    changed: Condvar,
}

impl StepGate {
    pub(super) fn new(ranks: usize) -> Self {
        Self {
            ranks,
            state: Mutex::default(),
            changed: Condvar::new(),
        }
    }

    /// Terminal for this pool. Keep the original cause for late ranks too.
    pub(super) fn abort(&self, reason: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.error.get_or_insert_with(|| reason.to_owned());
        self.changed.notify_all();
    }

    pub(super) fn wait(&self) -> Result<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let generation = state.generation;
        if let Some(error) = &state.error {
            bail!("PP step cancelled: {error}");
        }
        state.arrived += 1;
        if state.arrived == self.ranks {
            state.arrived = 0;
            state.generation = generation.wrapping_add(1);
            self.changed.notify_all();
        }
        // An error in the *next* phase must not revoke a completed vote:
        // some peers may already have enqueued that collective.
        while state.generation == generation {
            if let Some(error) = &state.error {
                bail!("PP step cancelled: {error}");
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::StepGate;

    #[test]
    fn cancelled_generation_does_not_revoke_its_predecessor() {
        let gate = StepGate::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(gate.wait().is_ok());
                gate.abort("staging failed");
                gate.abort("secondary failure");
            });
            assert!(gate.wait().is_ok());
            assert!(
                gate.wait()
                    .is_err_and(|e| e.to_string().contains("staging failed"))
            );
        });
        assert!(
            gate.wait()
                .is_err_and(|e| e.to_string().contains("staging failed"))
        );
    }
}

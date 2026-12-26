// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Keep ownership of Atlas rank threads through every fallible stage startup operation.

use std::sync::mpsc::Sender;
use std::thread::JoinHandle;

use super::StageRankCmd;
use crate::engine::teardown_watchdog::TeardownWatchdog;

pub(super) struct StartingStage {
    pub(super) stage: usize,
    pub(super) txs: Vec<Sender<StageRankCmd>>,
    pub(super) threads: Vec<JoinHandle<()>>,
}

impl Drop for StartingStage {
    fn drop(&mut self) {
        // On success both vectors have been handed to LocalPpStagePool. On
        // failure release ranks waiting for commands before joining any peer.
        if self.threads.is_empty() {
            return;
        }
        TeardownWatchdog::bounded(self.stage, true, || {
            for tx in &self.txs {
                let _ = tx.send(StageRankCmd::Shutdown);
            }
            for rank in self.threads.drain(..) {
                let _ = rank.join();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use anyhow::{Result, bail, ensure};

    use super::*;
    use crate::engine::teardown_watchdog::tests as watchdog;

    const CHILD: &str = "pp_worker::stage_worker::stage_start::tests::failed_start_child";
    const GPU_CHILD: &str = "pp_worker::stage_worker::stage_start::tests::failed_gpu_start_child";

    fn failed_start(mut threads: Vec<JoinHandle<()>>) {
        let (tx, rx) = mpsc::channel();
        threads.push(thread::spawn(move || {
            assert!(matches!(rx.recv(), Ok(StageRankCmd::Shutdown)));
        }));
        drop(StartingStage {
            stage: 0,
            txs: vec![tx],
            threads,
        });
    }

    #[test]
    fn failed_start_child() -> Result<()> {
        match watchdog::child_case().as_deref() {
            None => Ok(()),
            Some("hangs") => {
                failed_start(vec![thread::spawn(watchdog::hang)]);
                bail!("the watchdog did not end the process")
            }
            Some("comes_back") => {
                failed_start(Vec::new());
                thread::sleep(watchdog::LIVES_ON);
                Ok(())
            }
            other => bail!("unknown case {other:?}"),
        }
    }

    #[test]
    fn failed_start_bounds_stuck_rank_join() -> Result<()> {
        watchdog::run_child(CHILD, "hangs")?.ended_with(1, Duration::from_secs(5))
    }

    #[test]
    fn failed_start_disarms_after_join() -> Result<()> {
        watchdog::run_child(CHILD, "comes_back")?.ended_with(0, watchdog::LIVES_ON)
    }

    #[test]
    #[ignore = "requires two SM70 cards; the child process of the test below"]
    fn failed_gpu_start_child() -> Result<()> {
        if watchdog::child_case().is_none() {
            return Ok(());
        }
        failed_start(watchdog::ranks_of_a_failed_start()?);
        bail!("rank 0 was not stuck")
    }

    #[test]
    #[ignore = "requires two SM70 cards"]
    fn failed_start_bounds_driver_hang() -> Result<()> {
        let run = watchdog::run_gpu_child(GPU_CHILD, "failed_start")?;
        ensure!(run.rank_0_alone_was_stuck(), "rank 0 was not stuck");
        run.ended_with(1, Duration::from_secs(5))
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Short-step direct reads. The command owns the slot; only disjoint, borrowed
//! rows enter the parallel iterator. No pointer or row borrow enters the queue.

use anyhow::Context;
use rayon::prelude::*;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

impl Readers {
    pub(super) fn start_direct(&mut self, channel: usize, count: usize) -> Result<()> {
        // Keep real join handles: dropping a Rayon pool alone does not wait
        // for the last command (including a pending anchor join) to publish.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .spawn_handler(|worker| {
                let handle = thread::Builder::new()
                    .name(format!("engram-v{channel}-{}", worker.index()))
                    .stack_size(256 * 1024)
                    .spawn(move || worker.run())?;
                self.workers.push(handle);
                Ok(())
            })
            .build()?;
        let mut q = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        q.direct = Some(pool);
        Ok(())
    }
}

impl Shared {
    pub(super) fn run_direct(&self) {
        let mut q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        while let Some(mut batch) = q.batch.take() {
            // Leave only the identity for busy rejection / dependent demand.
            q.running = Some(Arc::clone(&batch.ticket));
            let misses = std::mem::take(&mut q.misses);
            #[cfg(feature = "engram-early-anchor")]
            let prefix = q.overlap.prefix.clone();
            #[cfg(not(feature = "engram-early-anchor"))]
            let prefix: Option<EngramPayload> = None;
            #[cfg(test)]
            let counts = (0..q.reads.len())
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>();
            drop(q);

            let pinned = matches!(batch.payload, EngramPayload::Pinned { .. });
            batch.error = fill(
                batch.dst(),
                &misses,
                prefix.as_ref().map(EngramPayload::as_slice),
                |id, row| {
                    #[cfg(test)]
                    if let Some(i) = rayon::current_thread_index() {
                        counts[i].fetch_add(1, Ordering::Relaxed);
                    }
                    self.file.read(id, row)
                },
            )
            .err();
            // Emit at most one confirmation per process, with no token or
            // row IDs. A scheduled hint alone is not evidence of adoption.
            if pinned && batch.error.is_none() {
                static DIRECT: std::sync::Once = std::sync::Once::new();
                static ADOPTED: std::sync::Once = std::sync::Once::new();
                if prefix.is_none() {
                    DIRECT.call_once(|| tracing::info!("Engram direct pinned miss filled"));
                } else if !ADOPTED.is_completed()
                    && misses.iter().any(|&(_, i)| i < DSV41_ENGRAM_HEADS)
                {
                    ADOPTED.call_once(|| tracing::info!("Engram early prefix miss reused"));
                }
            }

            q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
            #[cfg(test)]
            for (total, n) in q.reads.iter_mut().zip(counts) {
                *total += n.into_inner();
            }
            q.running = None;
            q.misses = misses;
            q.finish(batch, &self.cache);
            #[cfg(feature = "engram-early-anchor")]
            self.advance(&mut q);
        }
    }
}

pub(super) fn fill(
    dst: &mut [u8],
    misses: &[(u64, usize)],
    prefix: Option<&[u8]>,
    read: impl Fn(u64, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    // The plan is sorted by (id, destination). Take the first occurrence
    // exactly once, preserving ascending file order in the work list.
    let mut chunks = dst.chunks_exact_mut(WIDTH);
    let mut rows: [_; MAX_ROWS] = std::array::from_fn(|_| chunks.next());
    let mut jobs = [const { None }; MAX_ROWS];
    let mut n = 0;
    for group in misses.chunk_by(|a, b| a.0 == b.0) {
        let (id, i) = group[0];
        let row = rows
            .get_mut(i)
            .and_then(Option::take)
            .context("invalid Engram miss destination")?;
        if i < DSV41_ENGRAM_HEADS
            && let Some(anchor) = prefix
        {
            let src = anchor
                .get(i * WIDTH..(i + 1) * WIDTH)
                .context("short Engram anchor")?;
            row.copy_from_slice(src);
        } else {
            jobs[n] = Some((id, row));
            n += 1;
        }
    }
    // Even on failure, try_for_each drains all started reads before the
    // owner gets the buffer back. No speculative scatter or cache updates.
    jobs[..n]
        .par_iter_mut()
        .filter_map(Option::take)
        .try_for_each(|(id, row)| read(id, row))?;
    for group in misses.chunk_by(|a, b| a.0 == b.0) {
        let src = group[0].1 * WIDTH;
        for &(_, i) in &group[1..] {
            dst.copy_within(src..src + WIDTH, i * WIDTH);
        }
    }
    Ok(())
}

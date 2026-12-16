// SPDX-License-Identifier: Apache-2.0
//! B1 short-step Engram reads. One reusable command per split table, shared
//! by the TP ranks. Bulk prefill still uses the original Rayon pools.

use std::ops::Range;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

use anyhow::{Result, ensure};
use onecat_ops::PinnedBuf;

use super::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES as WIDTH, EngramPayload, EngramRowRamCache,
    EngramRows, EngramTicket, SharedEngramHost, publish,
};

// PP0 issues both tables together. Bound blocking reads across the two
// shards to 16, not 2 x 32 work-stealing threads for at most 288 rows.
const READERS: usize = 8;
const MAX_ROWS: usize = 6 * DSV41_ENGRAM_HEADS;

#[derive(Default)]
pub(super) struct ShortState {
    pub(super) ids: Vec<u64>,
    readers: OnceLock<Option<Readers>>,
}

impl ShortState {
    // False means nothing was submitted; the caller owns the fallback.
    pub(super) fn submit(
        &self,
        host: &SharedEngramHost,
        ticket: &EngramTicket,
        ids: &[u64],
        pinned: Option<&Arc<PinnedBuf<u8>>>,
        bytes: usize,
    ) -> bool {
        let readers = self.readers.get_or_init(|| {
            Readers::new(host, READERS)
                .inspect_err(|e| {
                    tracing::warn!("Engram short readers unavailable, using Rayon: {e}")
                })
                .ok()
        });
        readers
            .as_ref()
            .is_some_and(|r| r.submit(ticket, ids, pinned, bytes))
    }
}

struct Readers {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

struct Shared {
    file: Arc<EngramRows>,
    cache: Arc<Mutex<EngramRowRamCache>>,
    queue: Mutex<Queue>,
    posted: Condvar,
}

#[derive(Default)]
struct Queue {
    closing: bool,
    batch: Option<Batch>,
    misses: Vec<(u64, usize)>, // sorted (row id, destination row), duplicates adjacent
    next: usize,
    in_flight: usize,
    #[cfg(test)]
    reads: Vec<usize>,
}

struct Batch {
    ticket: EngramTicket,
    payload: EngramPayload,
    error: Option<anyhow::Error>,
}

impl Batch {
    // The host leased this pinned slot exclusively before submitting.
    // Only the queue lock holder writes; no slice survives publication.
    fn dst(&mut self) -> &mut [u8] {
        match &mut self.payload {
            EngramPayload::Pinned { buf, len } => buf.as_host_mut_ptr().write_slice::<u8>(*len),
            EngramPayload::Heap(v) => Arc::make_mut(v).as_mut_slice(),
        }
    }
}

impl Readers {
    fn new(host: &SharedEngramHost, count: usize) -> Result<Self> {
        ensure!(count > 0, "empty Engram read team");
        let mut readers = Self {
            shared: Arc::new(Shared {
                file: Arc::clone(&host.row_file),
                cache: Arc::clone(&host.ram_cache),
                queue: Mutex::new(Queue {
                    misses: Vec::with_capacity(MAX_ROWS),
                    #[cfg(test)]
                    reads: vec![0; count],
                    ..Default::default()
                }),
                posted: Condvar::new(),
            }),
            workers: Vec::with_capacity(count),
        };
        for i in 0..count {
            let shared = Arc::clone(&readers.shared);
            let worker = thread::Builder::new()
                .name(format!("engram-v{}-{i}", host.channel))
                .stack_size(256 * 1024)
                .spawn(move || shared.run(i))?;
            readers.workers.push(worker);
        }
        tracing::info!(
            channel = host.channel,
            readers = count,
            "activated Engram short-step readers"
        );
        Ok(readers)
    }

    fn submit(
        &self,
        ticket: &EngramTicket,
        ids: &[u64],
        pinned: Option<&Arc<PinnedBuf<u8>>>,
        bytes: usize,
    ) -> bool {
        let mut q = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // A skewed producer must never overwrite an earlier live command.
        if q.batch.is_some() || q.closing || ids.len() > MAX_ROWS || bytes < ids.len() * WIDTH {
            return false;
        }
        let payload = match pinned {
            Some(buf) if bytes <= buf.len() => EngramPayload::Pinned {
                buf: Arc::clone(buf),
                len: bytes,
            },
            _ => EngramPayload::Heap(Arc::new(vec![0; bytes])),
        };
        let mut batch = Batch {
            ticket: Arc::clone(ticket),
            payload,
            error: None,
        };
        q.misses.clear();
        q.next = 0;
        if let Err(e) = self.shared.plan(&mut q.misses, ids, batch.dst()) {
            publish(ticket, Err(e));
        } else if q.misses.is_empty() {
            publish(ticket, Ok(batch.payload));
        } else {
            q.batch = Some(batch);
            let wake = q
                .misses
                .chunk_by(|a, b| a.0 == b.0)
                .take(self.workers.len())
                .count();
            drop(q);
            if wake == self.workers.len() {
                self.shared.posted.notify_all();
            } else {
                for _ in 0..wake {
                    self.shared.posted.notify_one();
                }
            }
        }
        true
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        // Also covers partial construction. Workers own neither the host
        // nor the join handles. Drain any posted ticket before exiting.
        self.shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .closing = true;
        self.shared.posted.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

impl Shared {
    fn plan(&self, misses: &mut Vec<(u64, usize)>, ids: &[u64], dst: &mut [u8]) -> Result<()> {
        let cache = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        for (i, &id) in ids.iter().enumerate() {
            if let EngramRows::Split(_, table) = &*self.file {
                ensure!(
                    id < table.rows,
                    "Engram row {id} outside layer {}",
                    table.layer
                );
            }
            if let Some(hit) = cache.get(id) {
                dst[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(hit);
            } else {
                misses.push((id, i));
            }
        }
        drop(cache);
        dst[ids.len() * WIDTH..].fill(0);
        misses.sort_unstable();
        Ok(())
    }

    fn run(&self, _worker: usize) {
        let mut row = [0u8; WIDTH];
        let mut q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            // Return the previous row and claim the next group under one
            // lock acquisition. No shard/TP/cache/queue lock during pread.
            if let Some((id, positions)) = q.claim() {
                #[cfg(test)]
                {
                    q.reads[_worker] += 1;
                }
                drop(q);
                let result = self.file.read(id, &mut row);
                q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
                q.complete(positions, &row, result, &self.cache);
            } else if q.closing {
                return;
            } else {
                q = self.posted.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        }
    }
}

impl Queue {
    fn claim(&mut self) -> Option<(u64, Range<usize>)> {
        self.batch.as_ref()?;
        let start = self.next;
        let id = self.misses.get(start)?.0;
        self.next += 1;
        while self.misses.get(self.next).is_some_and(|p| p.0 == id) {
            self.next += 1;
        }
        self.in_flight += 1;
        Some((id, start..self.next))
    }

    fn complete(
        &mut self,
        positions: Range<usize>,
        row: &[u8; WIDTH],
        result: Result<()>,
        cache: &Mutex<EngramRowRamCache>,
    ) {
        self.in_flight -= 1;
        if let Some(batch) = &mut self.batch {
            if let Err(e) = result {
                // Cancel unclaimed rows, but do not return the slot while
                // another reader is out. Never cache a partial batch.
                self.next = self.misses.len();
                batch.error.get_or_insert(e);
            } else {
                let dst = batch.dst();
                for &(_, i) in &self.misses[positions] {
                    dst[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(row);
                }
            }
        }
        if self.next == self.misses.len()
            && self.in_flight == 0
            && let Some(batch) = self.batch.take()
        {
            let result = match batch.error {
                Some(e) => Err(e),
                None => self.store(cache, batch.payload),
            };
            publish(&batch.ticket, result);
        }
    }

    fn store(
        &self,
        cache: &Mutex<EngramRowRamCache>,
        payload: EngramPayload,
    ) -> Result<EngramPayload> {
        let mut cache = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram RAM cache mutex poisoned"))?;
        // Match the standard reader's ascending insertion order even for
        // direct-map collisions, independent of I/O completion order.
        let dst = payload.as_slice();
        for group in self.misses.chunk_by(|a, b| a.0 == b.0) {
            let (id, i) = group[0];
            cache.put(id, &dst[i * WIDTH..(i + 1) * WIDTH]);
        }
        Ok(payload)
    }
}

#[cfg(test)]
#[path = "engram_fast_tests.rs"]
mod tests;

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

#[cfg(feature = "engram-direct-miss")]
#[path = "engram_fast_direct.rs"]
mod direct;

#[derive(Default)]
pub(super) struct ShortState {
    pub(super) ids: Vec<u64>,
    #[cfg(feature = "engram-early-anchor")]
    pub(super) origin: Option<(i32, i32)>,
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
        #[cfg(feature = "engram-early-anchor")] warm: Option<EngramTicket>,
    ) -> bool {
        let readers = self.readers.get_or_init(|| {
            Readers::new(host, READERS)
                .inspect_err(|e| {
                    tracing::warn!("Engram short readers unavailable, using Rayon: {e}")
                })
                .ok()
        });
        let Some(r) = readers else { return false };
        #[cfg(feature = "engram-early-anchor")]
        if let Some(anchor) = warm {
            return r.post(ticket, ids, pinned, bytes, Read::Join(anchor));
        }
        r.submit(ticket, ids, pinned, bytes)
    }

    #[cfg(feature = "engram-early-anchor")]
    pub(super) fn read_anchor(&self, ids: &[u64; DSV41_ENGRAM_HEADS]) -> Option<EngramTicket> {
        let readers = self.readers.get()?.as_ref()?;
        let t = Arc::new((
            Mutex::new(super::EngramTicketState::Pending),
            Condvar::new(),
        ));
        readers
            .post(&t, ids, None, ids.len() * WIDTH, Read::Anchor)
            .then_some(t)
    }
}

#[cfg(feature = "engram-early-anchor")]
enum Read {
    Normal,
    Anchor,
    Join(EngramTicket),
}

#[cfg(feature = "engram-early-anchor")]
#[derive(Default)]
struct Overlap {
    private: bool,
    prefix: Option<EngramPayload>,
    // A single dependent demand, never a second producer or a new read team.
    after: Option<(Batch, Vec<u64>, EngramTicket)>,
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
    #[cfg(feature = "engram-direct-miss")]
    direct: Option<rayon::ThreadPool>,
    #[cfg(feature = "engram-direct-miss")]
    running: Option<EngramTicket>,
    misses: Vec<(u64, usize)>, // sorted (row id, destination row), duplicates adjacent
    next: usize,
    in_flight: usize,
    #[cfg(feature = "engram-early-anchor")]
    overlap: Overlap,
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
    // Either the queue or a single scoped fill owns the entire batch.
    // No slice survives publication.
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
        // Replace, never supplement, the reader team. A single reader
        // doesn't need a parallel executor.
        #[cfg(feature = "engram-direct-miss")]
        if count > 1 {
            readers.start_direct(host.channel, count)?;
        }
        for i in readers.workers.len()..count {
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
        self.post(
            ticket,
            ids,
            pinned,
            bytes,
            #[cfg(feature = "engram-early-anchor")]
            Read::Normal,
        )
    }

    fn post(
        &self,
        ticket: &EngramTicket,
        ids: &[u64],
        pinned: Option<&Arc<PinnedBuf<u8>>>,
        bytes: usize,
        #[cfg(feature = "engram-early-anchor")] read: Read,
    ) -> bool {
        let mut q = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // A skewed producer must never overwrite an earlier live command.
        let active = q.batch.as_ref().map(|b| &b.ticket);
        #[cfg(feature = "engram-direct-miss")]
        let active = active.or(q.running.as_ref());
        #[cfg(feature = "engram-early-anchor")]
        let follow = matches!((active, &read), (Some(b), Read::Join(t))
            if q.overlap.private && q.overlap.after.is_none() && Arc::ptr_eq(b, t));
        #[cfg(not(feature = "engram-early-anchor"))]
        let follow = false;
        if (active.is_some() && !follow)
            || q.closing
            || ids.len() > MAX_ROWS
            || bytes < ids.len() * WIDTH
        {
            return false;
        }
        let payload = match pinned {
            Some(buf) if bytes <= buf.len() => EngramPayload::Pinned {
                buf: Arc::clone(buf),
                len: bytes,
            },
            _ => EngramPayload::Heap(Arc::new(vec![0; bytes])),
        };
        let batch = Batch {
            ticket: Arc::clone(ticket),
            payload,
            error: None,
        };
        #[cfg(feature = "engram-early-anchor")]
        if follow && let Read::Join(t) = read {
            q.overlap.after = Some((batch, ids.to_vec(), t));
            tracing::debug!("engram_early_pending");
            return true;
        }
        #[cfg(feature = "engram-early-anchor")]
        q.overlap.begin(read);
        if self.shared.activate(&mut q, batch, ids) {
            #[cfg(feature = "engram-direct-miss")]
            if let Some(pool) = &q.direct {
                let shared = Arc::clone(&self.shared);
                pool.spawn(move || shared.run_direct());
                return true;
            }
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
        let mut q = self
            .shared
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        q.closing = true;
        #[cfg(feature = "engram-direct-miss")]
        let pool = q.direct.take();
        drop(q);
        #[cfg(feature = "engram-direct-miss")]
        drop(pool); // Retire the pool before joining its threads.
        self.shared.posted.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(feature = "engram-early-anchor")]
impl Overlap {
    fn begin(&mut self, read: Read) {
        self.private = matches!(read, Read::Anchor);
        self.prefix = match read {
            Read::Join(t) => t.0.try_lock().ok().and_then(|state| match &*state {
                super::EngramTicketState::Ready(p) => Some(p.clone()),
                _ => None, // Failed hint: retry through the ordinary demand path.
            }),
            _ => None,
        };
    }
}

impl Shared {
    fn activate(&self, q: &mut Queue, mut batch: Batch, ids: &[u64]) -> bool {
        q.misses.clear();
        q.next = 0;
        if let Err(e) = self.plan(q, ids, batch.dst()) {
            publish(&batch.ticket, Err(e));
            return false;
        }
        #[cfg(feature = "engram-early-anchor")]
        if (q.overlap.private || q.overlap.prefix.is_some())
            && let EngramRows::Split(_, table) = &*self.file
        {
            tracing::debug!(
                layer = table.layer,
                early = q.overlap.private,
                anchor_misses = q
                    .misses
                    .chunk_by(|a, b| a.0 == b.0)
                    .filter(|group| group[0].1 < DSV41_ENGRAM_HEADS)
                    .count(),
                "engram_early_plan"
            );
        }
        if q.misses.is_empty() {
            publish(&batch.ticket, Ok(batch.payload));
        } else {
            q.batch = Some(batch);
            return true;
        }
        false
    }

    fn plan(&self, q: &mut Queue, ids: &[u64], dst: &mut [u8]) -> Result<()> {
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
            #[cfg(all(feature = "engram-early-anchor", feature = "engram-assoc4"))]
            let hit = if q.overlap.private {
                cache.peek(id)
            } else {
                cache.get(id)
            };
            #[cfg(not(all(feature = "engram-early-anchor", feature = "engram-assoc4")))]
            let hit = cache.get(id);
            if let Some(hit) = hit {
                dst[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(hit);
            } else {
                q.misses.push((id, i));
            }
        }
        drop(cache);
        dst[ids.len() * WIDTH..].fill(0);
        q.misses.sort_unstable();
        Ok(())
    }

    #[cfg(feature = "engram-early-anchor")]
    fn advance(&self, q: &mut Queue) -> bool {
        if q.batch.is_none()
            && let Some((batch, ids, t)) = q.overlap.after.take()
        {
            q.overlap.begin(Read::Join(t));
            return self.activate(q, batch, &ids);
        }
        false
    }

    fn run(&self, _worker: usize) {
        let mut row = [0u8; WIDTH];
        let mut q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            // Return the previous row and claim the next group under one
            // lock acquisition. No shard/TP/cache/queue lock during pread.
            if let Some((id, positions)) = q.claim() {
                // Sorted by (id, destination): a prefix occurrence is always
                // first, even when later draft rows also need the same bytes.
                #[cfg(feature = "engram-early-anchor")]
                let reuse = q.overlap.prefix.as_ref().is_some_and(|p| {
                    let i = q.misses[positions.start].1;
                    if i >= DSV41_ENGRAM_HEADS {
                        return false;
                    }
                    row.copy_from_slice(&p.as_slice()[i * WIDTH..(i + 1) * WIDTH]);
                    true
                });
                #[cfg(not(feature = "engram-early-anchor"))]
                let reuse = false;
                let result = if reuse {
                    Ok(())
                } else {
                    #[cfg(test)]
                    {
                        q.reads[_worker] += 1;
                    }
                    drop(q);
                    let result = self.file.read(id, &mut row);
                    q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
                    result
                };
                q.complete(positions, &row, result, &self.cache);
                #[cfg(feature = "engram-early-anchor")]
                if self.advance(&mut q) {
                    self.posted.notify_all();
                }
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
            self.finish(batch, cache);
        }
    }

    fn finish(&self, batch: Batch, cache: &Mutex<EngramRowRamCache>) {
        let result = match batch.error {
            Some(e) => Err(e),
            #[cfg(feature = "engram-early-anchor")]
            None if self.overlap.private => Ok(batch.payload),
            None => self.store(cache, batch.payload),
        };
        publish(&batch.ticket, result);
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

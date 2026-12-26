// SPDX-License-Identifier: Apache-2.0
//! CPU only: real positioned reads, no pinned allocation or GPU calls.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::time::Duration;

use super::super::tests::{TempFileGuard, make_single_token_step, make_synthetic_host};
use super::super::{EngramTicketState, FetchMode};
use super::*;
use crate::StepInput;
use crate::deepseek_v41::engram_io::split::{TABLES, Table};

#[cfg(target_os = "linux")]
#[path = "engram_bench_tests.rs"]
mod bench;

#[cfg(feature = "engram-early-anchor")]
#[path = "engram_early_anchor_tests.rs"]
mod early_anchor;

const COLLISION: u64 = 514_229; // Same direct-mapped slot as 0 at 20 bits.

fn code(id: u64) -> u8 {
    (id % 117) as u8 + 1
}

fn scale(id: u64) -> u8 {
    (id % 22) as u8 + 112
}

fn fixture(tag: &str, channel: usize) -> Result<(SharedEngramHost, TempFileGuard)> {
    let (mut host, tmp) = make_synthetic_host(tag);
    let f = File::options()
        .read(true)
        .write(true)
        .truncate(true)
        .open(&tmp.0)?;
    let t = TABLES[channel];
    // Sparse test file with the original page offsets for codes and scales.
    let table = Table {
        rows: COLLISION + 1,
        scales: (t.codes + (COLLISION + 1) * 256).next_multiple_of(4096) + t.scales % 4096,
        ..t
    };
    for id in (0..160).chain([COLLISION]) {
        let c = match id {
            150 => 0x7f,
            151 => 0xff,
            _ => code(id),
        };
        let s = match id {
            152 => 111,
            153 => 134,
            _ => scale(id),
        };
        f.write_all_at(&[c; 256], table.codes + id * 256)?;
        f.write_all_at(&[s; 8], table.scales + id * 8)?;
    }
    host.channel = channel;
    host.row_file = Arc::new(EngramRows::Split(f, table));
    Ok((host, tmp))
}

fn ticket() -> EngramTicket {
    Arc::new((Mutex::new(EngramTicketState::Pending), Condvar::new()))
}

fn wait(t: &EngramTicket) -> Result<EngramPayload> {
    let (mu, cv) = &**t;
    let (state, _) = cv
        .wait_timeout_while(mu.lock().unwrap(), Duration::from_secs(10), |s| {
            matches!(s, EngramTicketState::Pending)
        })
        .unwrap();
    match &*state {
        EngramTicketState::Ready(p) => Ok(p.clone()),
        EngramTicketState::Err(e) => anyhow::bail!("{e}"),
        EngramTicketState::Pending => anyhow::bail!("stuck Engram ticket"),
    }
}

fn submit(pool: &Readers, ids: &[u64]) -> EngramTicket {
    let t = ticket();
    assert!(pool.submit(&t, ids, None, MAX_ROWS * WIDTH));
    t
}

fn check(p: &EngramPayload, ids: &[u64]) {
    for (&id, row) in ids.iter().zip(p.as_slice().chunks_exact(WIDTH)) {
        assert_eq!(&row[..256], &[code(id); 256]);
        assert_eq!(&row[256..], &[scale(id); 8]);
    }
    assert!(p.as_slice()[ids.len() * WIDTH..].iter().all(|&x| x == 0));
}

fn reads(pool: &Readers) -> usize {
    pool.shared.queue.lock().unwrap().reads.iter().sum()
}

#[cfg(feature = "engram-direct-miss")]
#[test]
fn direct_pread_uses_first_final_address_and_only_scatters_after_success() -> Result<()> {
    let (host, _tmp) = fixture("direct_address", 0)?;
    let mut dst = vec![0xa5; (MAX_ROWS + 1) * WIDTH];
    let base = dst.as_ptr() as usize;
    let misses = [(1, 2), (1, 3), (7, 0), (7, MAX_ROWS - 1)];
    let seen = Mutex::new(Vec::new());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    pool.install(|| {
        direct::fill(&mut dst, &misses, None, |id, row| {
            assert_eq!(row.len(), WIDTH);
            let offset = row.as_ptr() as usize - base;
            seen.lock().unwrap().push((id, offset));
            host.row_file.read(id, row)
        })
    })?;
    let mut seen = seen.into_inner().unwrap();
    seen.sort_unstable();
    assert_eq!(seen, [(1, 2 * WIDTH), (7, 0)]);
    for (i, row) in dst.chunks_exact(WIDTH).enumerate() {
        if let Some(&(id, _)) = misses.iter().find(|p| p.1 == i) {
            assert_eq!(row[..256], [code(id); 256]);
            assert_eq!(row[256..], [scale(id); 8]);
        } else {
            assert_eq!(row, [0xa5; WIDTH]);
        }
    }
    dst.fill(0xa5);
    let bad = [(150, 0), (150, 1)];
    let result =
        pool.install(|| direct::fill(&mut dst, &bad, None, |id, r| host.row_file.read(id, r)));
    assert!(result.is_err());
    assert_eq!(dst[0], 0x7f); // file wrote to the final row before validation failed
    assert_eq!(dst[WIDTH..2 * WIDTH], [0xa5; WIDTH]);
    Ok(())
}

#[cfg(all(feature = "engram-direct-miss", feature = "engram-early-anchor"))]
#[test]
fn direct_pending_join_survives_shutdown_and_reads_only_the_tail() -> Result<()> {
    let (host, _tmp) = fixture("direct_join", 1)?;
    let readers = Readers::new(&host, 2)?;
    // Keep the executor occupied until both posts. No sleeps or timing races.
    let (started, ready) = std::sync::mpsc::channel();
    let mut release = Vec::new();
    {
        let q = readers.shared.queue.lock().unwrap();
        let pool = q.direct.as_ref().unwrap();
        for _ in 0..2 {
            let (tx, gate) = std::sync::mpsc::channel::<()>();
            release.push(tx);
            let started = started.clone();
            pool.spawn(move || {
                let _ = started.send(());
                let _ = gate.recv_timeout(Duration::from_secs(5));
            });
            ready.recv_timeout(Duration::from_secs(5))?;
        }
    }
    let (anchor, full) = (ticket(), ticket());
    let mut ids: Vec<_> = (0..24).collect();
    assert!(readers.post(&anchor, &ids, None, ids.len() * WIDTH, Read::Anchor));
    ids.extend([3, 1, 24, 24, 25]);
    assert!(readers.post(
        &full,
        &ids,
        None,
        MAX_ROWS * WIDTH,
        Read::Join(anchor.clone())
    ));
    assert!(!readers.submit(&ticket(), &ids, None, MAX_ROWS * WIDTH));
    let shared = Arc::clone(&readers.shared);
    drop(release);
    drop(readers);
    check(&wait(&anchor)?, &ids[..24]);
    check(&wait(&full)?, &ids);
    assert_eq!(shared.queue.lock().unwrap().reads.iter().sum::<usize>(), 26);
    Ok(())
}

#[test]
fn split_cold_unique_reads_warm_hits_sorted_collisions_and_shutdown() -> Result<()> {
    for ch in 0..2 {
        let (host, _tmp) = fixture("cold", ch)?;
        let pool = Readers::new(&host, READERS)?;
        let ids = (0..MAX_ROWS as u64).rev().collect::<Vec<_>>();
        check(&wait(&submit(&pool, &ids))?, &ids);
        assert_eq!(reads(&pool), 144);
        check(&wait(&submit(&pool, &ids[..120]))?, &ids[..120]);
        assert_eq!(reads(&pool), 144);
        let mix = [13, 144, 144, 13, 147, 1, 147, 147];
        check(&wait(&submit(&pool, &mix))?, &mix);
        assert_eq!(reads(&pool), 146);
        assert!(!pool.submit(&ticket(), &[1; MAX_ROWS + 1], None, (MAX_ROWS + 1) * WIDTH));
        assert!(!pool.submit(&ticket(), &[1], None, WIDTH - 1));
        // Only the direct map evicts 0. Keep a cold row through shutdown in both modes.
        check(&wait(&submit(&pool, &[COLLISION]))?, &[COLLISION]);
        let associative = cfg!(feature = "engram-assoc4");
        assert_eq!(host.ram_cache.lock().unwrap().get(0).is_some(), associative);
        let ids = [COLLISION, 0, 0, COLLISION, 13, 145];
        let t = submit(&pool, &ids);
        drop(pool);
        check(&wait(&t)?, &ids);
        // The copied hit survives even when the direct map replaces it with 0.
        let cache = host.ram_cache.lock().unwrap();
        assert!(cache.get(0).is_some());
        assert_eq!(cache.get(COLLISION).is_some(), associative);
    }
    Ok(())
}

#[test]
fn failures_do_not_cache_partial_batches_or_poison_retry() -> Result<()> {
    let (host, tmp) = fixture("errors", 1)?;
    let pool = Readers::new(&host, 2)?;
    for id in [150, 151, 152, 153, COLLISION + 1, u64::MAX] {
        assert!(wait(&submit(&pool, &[12, id, 13])).is_err());
        assert!(host.ram_cache.lock().unwrap().get(12).is_none());
    }
    check(&wait(&submit(&pool, &[13]))?, &[13]);
    File::options().write(true).open(&tmp.0)?.set_len(0)?;
    assert!(wait(&submit(&pool, &[12, 13])).is_err());
    check(&wait(&submit(&pool, &[13]))?, &[13]);
    Ok(())
}

#[test]
fn busy_command_rejects_overwrite_and_failure_drains_outstanding_reads() -> Result<()> {
    let (host, _tmp) = fixture("busy", 0)?;
    let t = ticket();
    // Claim manually so an error can be delivered before the last reader returns.
    let pool = Readers::new(&host, 1)?;
    let mut q = pool.shared.queue.lock().unwrap();
    q.batch = Some(Batch {
        ticket: Arc::clone(&t),
        payload: EngramPayload::Heap(Arc::new(vec![0; 3 * WIDTH])),
        error: None,
    });
    q.misses.extend([(1, 0), (2, 1), (3, 2)]);
    let (_, a) = q.claim().unwrap();
    let (_, b) = q.claim().unwrap();
    q.complete(
        a,
        &[1; WIDTH],
        Err(anyhow::anyhow!("failed")),
        &host.ram_cache,
    );
    assert!(q.claim().is_none());
    drop(q);
    assert!(!pool.submit(&ticket(), &[1], None, WIDTH));
    assert!(matches!(*t.0.lock().unwrap(), EngramTicketState::Pending));
    let mut q = pool.shared.queue.lock().unwrap();
    q.complete(b, &[2; WIDTH], Ok(()), &host.ram_cache);
    drop(q);
    assert!(wait(&t).is_err());
    // Both miss. Ascending insertion keeps the higher ID (both IDs with four ways).
    let ids = [COLLISION, 0, 1, 2, 3];
    check(&wait(&submit(&pool, &ids))?, &ids);
    let cache = host.ram_cache.lock().unwrap();
    assert_eq!(cache.get(0).is_some(), cfg!(feature = "engram-assoc4"));
    assert!(cache.get(COLLISION).is_some());
    Ok(())
}

#[test]
fn racing_ranks_share_one_ticket_and_fast_producer_cannot_skip_fifo() -> Result<()> {
    let (host, _tmp) = fixture("racing", 0)?;
    let a = step(&[1, 3, 2, 5, 4, 7], 0, 1);
    let b = step(&[8, 1, 9, 9, 3], 6, 1);
    let arrival = std::sync::Barrier::new(3);
    let first = thread::scope(|s| {
        let mut threads = Vec::new();
        for rank in 0..3 {
            let (host, a, arrival) = (&host, &a, &arrival);
            threads.push(s.spawn(move || {
                arrival.wait();
                let t = host.start_fetch_for_step(rank, 4, a, 6, FetchMode::Short)?;
                wait(&t)?;
                Ok::<_, anyhow::Error>(t)
            }));
        }
        threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Result<Vec<_>>>()
    })?;
    let second = host.start_fetch_for_step(0, 4, &b, 5, FetchMode::Short)?;
    let late = host.start_fetch_for_step(3, 4, &a, 6, FetchMode::Short)?;
    assert!(first.iter().all(|t| Arc::ptr_eq(t, &late)));
    assert!(!Arc::ptr_eq(&late, &second));
    for rank in 1..4 {
        let t = host.start_fetch_for_step(rank, 4, &b, 5, FetchMode::Short)?;
        assert!(Arc::ptr_eq(&second, &t));
    }
    drop(host);
    assert_eq!(wait(&second)?.as_slice().len(), 120 * WIDTH);
    Ok(())
}

fn step(tokens: &[i32], pos: i32, slot: i32) -> StepInput {
    let k = tokens.len() as i32;
    let mut x = make_single_token_step(0, pos, slot);
    x.token_ids = tokens.to_vec();
    x.positions = (pos..pos + k).collect();
    x.query_start_loc = vec![0, k];
    x.seq_lens = vec![pos + k];
    x.max_kv_len = pos + k;
    x.max_q_len = k;
    x.num_tokens = k;
    x.slot_mapping.clear();
    x.logit_token_indices.clear();
    x.is_pure_decode = false;
    x
}

#[test]
fn short_admission_rejects_prefill_output_padding_and_shape_neighbors() {
    for k in [1, 4, 5, 6, 7, 32, 33, 1024] {
        let mut x = step(&vec![1; k], 8, 2);
        assert_eq!(FetchMode::short_step(&x, k), matches!(k, 5 | 6));
        assert!(!FetchMode::short_step(&x, k + 1));
        x.logit_token_indices.push(k as i32 - 1);
        assert!(!FetchMode::short_step(&x, k));
        x.logit_token_indices.clear();
        x.num_seqs = 2;
        assert!(!FetchMode::short_step(&x, k));
    }
}

#[test]
fn ordinary_requires_exact_pp_decode_layout() {
    let x = make_single_token_step(3, 260_999, 1);
    assert_eq!(
        FetchMode::short_step(&x, 1),
        cfg!(feature = "engram-b1-prep")
    );
    assert!(!FetchMode::short_step(&x, 2));
    for i in 0..6 {
        let mut bad = x.clone();
        match i {
            0 => bad.is_pure_decode = false,
            1 => bad.logit_token_indices.clear(),
            2 => bad.logit_token_indices[0] = 1,
            3 => bad.num_seqs = 2,
            4 => bad.query_start_loc[1] = 2,
            _ => bad.max_q_len = 2,
        }
        assert!(!FetchMode::short_step(&bad, 1));
    }
}

#[cfg(feature = "engram-b1-prep")]
#[test]
fn ordinary_matches_serial_rows_across_verify_commit_and_slot_reuse() -> Result<()> {
    for channel in 0..2 {
        let (host, _tmp) = fixture("b1", channel)?;
        let (serial, _ref_tmp) = fixture("b1_ref", channel)?;
        for (i, k) in [1, 1, 6, 1, 5, 1, 1, 1].into_iter().enumerate() {
            let mut x = if k == 1 {
                make_single_token_step(i as i32, 65_530 + i as i32, 2)
            } else {
                step(&[2, 0, 7, -1, 5, 9][..k], 65_530 + i as i32, 2)
            };
            if i == 0 || i == 6 {
                x.reset_state_slots.push(2);
                x.engram_prefix_seeds.push([8, -1, 6]);
            }
            assert!(FetchMode::short_step(&x, k));
            let reference = serial.start_fetch_for_step(0, 1, &x, k, FetchMode::Inline)?;
            let ticket = host.start_fetch_for_step(2, 4, &x, k, FetchMode::Short)?;
            for r in [3, 0, 1] {
                let t = host.start_fetch_for_step(r, 4, &x, k, FetchMode::Short)?;
                assert!(Arc::ptr_eq(&ticket, &t));
            }
            let got = wait(&ticket)?;
            assert_eq!(got.as_slice().len(), k * DSV41_ENGRAM_HEADS * WIDTH);
            assert_eq!(got.as_slice(), wait(&reference)?.as_slice());
            if k > 1 {
                for h in [&host, &serial] {
                    h.commit_verify_accept(&[2], &[1]);
                }
            }
            let g = host.cache.lock().unwrap();
            assert_eq!(g.histories, serial.cache.lock().unwrap().histories);
            assert!(g.pending.is_empty());
            assert_eq!(g.short.ids.len(), k * DSV41_ENGRAM_HEADS);
        }
    }
    Ok(())
}

#[test]
fn bulk_prefill_between_short_steps_keeps_history_and_rotates_dma_leases() -> Result<()> {
    let (host, _tmp) = fixture("prefill", 1)?;
    let (reference, _ref_tmp) = fixture("prefill_ref", 1)?;
    let mut pos = 0;
    let mut scratch = None;
    for (k, mode) in [
        (6, FetchMode::Short),
        (1024, FetchMode::Background),
        (5, FetchMode::Short),
    ] {
        let tokens = (0..k).map(|i| (i % 15) as i32).collect::<Vec<_>>();
        let x = step(&tokens, pos, 3);
        let baseline = reference.start_fetch_for_step(0, 1, &x, k, FetchMode::Inline)?;
        let first = host.start_fetch_for_step(0, 4, &x, k, mode)?;
        for rank in 1..4 {
            let t = host.start_fetch_for_step(rank, 4, &x, k, mode)?;
            assert!(Arc::ptr_eq(&t, &first));
        }
        assert_eq!(wait(&first)?.as_slice(), wait(&baseline)?.as_slice());
        let g = host.cache.lock().unwrap();
        let rows = g.short.ids.as_ptr();
        assert_eq!(rows, *scratch.get_or_insert(rows));
        for lease in &g.dma[..4] {
            assert!(Arc::ptr_eq(lease.as_ref().unwrap(), &first));
        }
        if mode == FetchMode::Background {
            assert_eq!(g.short.ids.len(), MAX_ROWS);
        }
        pos += k as i32;
    }
    Ok(())
}

#[test]
fn non_short_payload_survives_until_last_tp_rank_reenters() -> Result<()> {
    for mode in [FetchMode::Inline, FetchMode::Background] {
        let (host, _tmp) = fixture("dma", 1)?;
        let a = step(&[1; 12], 0, 0);
        let b = step(&[2; 6], 12, 0);
        let ticket = host.start_fetch_for_step(0, 4, &a, 12, mode)?;
        for rank in 1..4 {
            let other = host.start_fetch_for_step(rank, 4, &a, 12, mode)?;
            assert!(Arc::ptr_eq(&ticket, &other));
        }
        // The weak payload handle does not itself keep a DMA slot leased.
        let EngramPayload::Heap(bytes) = wait(&ticket)? else {
            panic!("fixture uses host memory");
        };
        let weak = Arc::downgrade(&bytes);
        drop(bytes);
        drop(ticket);
        for rank in [2, 1, 3, 0] {
            assert!(weak.upgrade().is_some());
            let next = host.start_fetch_for_step(rank, 4, &b, 6, FetchMode::Short)?;
            wait(&next)?;
        }
        assert!(weak.upgrade().is_none());
    }
    Ok(())
}

#[test]
fn tp4_fifo_leases_seed_reset_and_rollback_match_inline() -> Result<()> {
    let (host, _tmp) = fixture("ranks", 0)?;
    let (reference, _ref_tmp) = fixture("reference", 0)?;
    let mut expected = [-1, 4, 2];
    let mut last: Option<EngramTicket> = None;
    for (i, accepted) in [0, 1, 2, 3, 4, 5, 6, 8].into_iter().enumerate() {
        let k = 6 - i % 2;
        let mut input = step(&[9, 7, 5, -1, 22, 1][..k], 30 + i as i32, 2);
        input.engram_prefix_seeds.push([-1, 4, 99]);
        if i == 0 || i == 4 {
            input.reset_state_slots = vec![2];
            expected = [-1, 4, 2];
        }
        let baseline = reference.start_fetch_for_step(0, 1, &input, k, FetchMode::Inline)?;
        let first = host.start_fetch_for_step(3, 4, &input, k, FetchMode::Short)?;
        if let Some(old) = last.take() {
            let g = host.cache.lock().unwrap();
            assert!(Arc::ptr_eq(g.dma[0].as_ref().unwrap(), &old));
            assert!(Arc::ptr_eq(g.dma[3].as_ref().unwrap(), &first));
        }
        for rank in [1, 0, 2] {
            let t = host.start_fetch_for_step(rank, 4, &input, k, FetchMode::Short)?;
            assert!(Arc::ptr_eq(&t, &first));
        }
        assert_eq!(wait(&first)?.as_slice(), wait(&baseline)?.as_slice());
        last = Some(first);
        let snapshot = host.cache.lock().unwrap().verify_prev_hist[2];
        assert_eq!(snapshot, expected);
        for h in [&host, &reference] {
            h.commit_verify_accept(&[-1, 2, 500], &[6, accepted, 6]);
        }
        for c in [9, 7, 5, 2, 2, 1].into_iter().take(accepted.min(k)) {
            expected = [expected[1], expected[2], c];
        }
        let g = host.cache.lock().unwrap();
        assert_eq!(g.histories[2], expected);
        assert_eq!(g.histories[0], [-1; 3]);
        assert!(g.pending.is_empty());
        assert_eq!(g.base_seq, i as u64 + 1);
    }
    Ok(())
}

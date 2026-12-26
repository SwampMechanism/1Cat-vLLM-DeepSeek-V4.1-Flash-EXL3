// SPDX-License-Identifier: Apache-2.0
//! Synthetic split files; no driver, pinned allocations or actual weights.

use super::*;
use crate::deepseek_v41::engram_host::{HOSTS, prefetch_verified_anchor};

fn tp4(h: &SharedEngramHost, x: &StepInput) -> Result<EngramPayload> {
    let fetch = |rank| h.start_fetch_for_step(rank, 4, x, x.num_tokens as usize, FetchMode::Short);
    let t = fetch(3)?;
    for rank in [2, 0, 1] {
        assert!(Arc::ptr_eq(&t, &fetch(rank)?));
    }
    wait(&t)
}

#[test]
fn all_prefixes_both_tables_width_changes_and_rollback_match_inline() -> Result<()> {
    let mut hosts: Vec<Arc<SharedEngramHost>> = Vec::new();
    let mut files = Vec::new();
    let mut refs = Vec::new();
    for ch in 0..2 {
        let (mut h, file) = fixture(&format!("early_{ch}"), ch)?;
        let (mut r, reference) = fixture(&format!("serial_{ch}"), ch)?;
        if ch == 1 {
            h.sources = Arc::clone(&hosts[0].sources);
            h.multipliers = [i64::MAX, -2, 3, -4];
            r.multipliers = h.multipliers;
        }
        files.extend([file, reference]);
        refs.push(r);
        hosts.push(Arc::new(h));
    }
    HOSTS
        .lock()
        .unwrap()
        .extend(hosts.iter().map(Arc::downgrade));
    let sources = &hosts[0].sources;
    for k in [5, 6] {
        for n in 1..=k {
            let mut x = step(&[3, 4, 5, 6, 7, 8][..k], 4090, 2);
            x.reset_state_slots.push(2);
            x.engram_prefix_seeds.push([4, -1, 15]);
            for (h, r) in hosts.iter().zip(&refs) {
                tp4(h, &x)?;
                r.start_fetch_for_step(0, 1, &x, k, FetchMode::Inline)?;
            }
            let lease = Arc::new(());
            let pos = x.positions[0] + n as i32;
            let warm = || prefetch_verified_anchor(sources, &lease, 2, pos, &x.token_ids[..n], 13);
            assert_eq!(warm(), 2);
            assert_eq!(warm(), 0);
            let next = step(&[13, 11, 3, 9, 9, 1][..11 - k], pos, 2);
            for (h, r) in hosts.iter().zip(&refs) {
                {
                    let g = h.cache.lock().unwrap();
                    let old = r.cache.lock().unwrap();
                    assert_eq!(g.histories, old.histories);
                    assert_eq!(g.verify_prev_hist, old.verify_prev_hist);
                    assert_eq!(g.verify_comp, old.verify_comp);
                    assert!(g.pending.is_empty());
                    assert_eq!(g.rank_seq[..4], [g.base_seq; 4]);
                    assert!(g.dma[..4].iter().all(Option::is_some));
                }
                h.commit_verify_accept(&[2], &[n]);
                r.commit_verify_accept(&[2], &[n]);
                let baseline = r.start_fetch_for_step(0, 1, &next, 11 - k, FetchMode::Inline)?;
                let got = tp4(h, &next)?;
                assert_eq!(got.as_slice(), wait(&baseline)?.as_slice());
                if h.channel == 0 && n == 1 {
                    // Independent [13,3,15,pad=2] × [1,3,5,7], XOR mod 31.
                    for (head, id) in [(0, 4), (8, 17), (16, 3)] {
                        assert_eq!(got.as_slice()[head * WIDTH], code(id));
                    }
                }
                let g = h.cache.lock().unwrap();
                assert!(g.anchor.is_none());
                assert_eq!(g.histories, r.cache.lock().unwrap().histories);
                let team = g.short.readers.get().unwrap().as_ref().unwrap();
                assert!(team.shared.queue.lock().unwrap().overlap.prefix.is_some());
            }
        }
    }
    Ok(())
}

#[test]
fn stale_generation_changed_context_and_missing_or_wrong_commit_cannot_join() -> Result<()> {
    let (h, _file) = fixture("early_stale", 0)?;
    let mut x = step(&[3, 4, 5, 6, 7], 25, 2);
    x.reset_state_slots.push(2);
    for case in 0..10 {
        tp4(&h, &x)?;
        let lease = Arc::new(());
        for (slot, prefix, tok) in [
            (-1, &[3][..], 9),
            (2, &[], 9),
            (2, &[3], -1),
            (2, &[3], 16),
            (2, &[3, 1], 9),
            (2, &[3, 4, 5, 6, 7, 8], 9),
        ] {
            assert!(h.start_anchor(&lease, slot, 27, prefix, tok).is_none());
        }
        assert!(h.start_anchor(&lease, 2, 27, &[3, 4], 9).is_some());
        let mut y = step(&[9, 6, 14, 13, 0], 27, 2);
        if case != 0 {
            h.commit_verify_accept(&[2], &[if case == 1 { 3 } else { 2 }]);
        }
        match case {
            2 => drop(lease),
            3 => y.positions[0] += 1,
            4 => y.token_ids[0] += 1,
            5 => y.reset_state_slots.push(2),
            6 => y.state_slots[0] = 1,
            7 => y.engram_prefix_seeds.push([1; 3]),
            8 => h.cache.lock().unwrap().histories[2] = [11; 3],
            9 => h.commit_verify_accept(&[2], &[2]),
            _ => {}
        }
        tp4(&h, &y)?;
        let g = h.cache.lock().unwrap();
        assert!(g.anchor.is_none());
        let team = g.short.readers.get().unwrap().as_ref().unwrap();
        assert!(team.shared.queue.lock().unwrap().overlap.prefix.is_none());
    }
    Ok(())
}

#[test]
fn pending_join_deduplicates_across_prefix_and_tail_and_drains_on_close() -> Result<()> {
    let (h, _file) = fixture("early_pending", 0)?;
    // Hold the reader until both commands have been posted. No sleeps or I/O races.
    let pool = Readers {
        shared: Arc::new(Shared {
            file: Arc::clone(&h.row_file),
            cache: Arc::clone(&h.ram_cache),
            queue: Mutex::new(Queue {
                reads: vec![0],
                ..Default::default()
            }),
            posted: Condvar::new(),
        }),
        workers: vec![],
    };
    let (t, full) = (ticket(), ticket());
    let mut ids: Vec<_> = (0..24).collect();
    assert!(pool.post(&t, &ids, None, ids.len() * WIDTH, Read::Anchor));
    ids.extend([3, 0, 23, 0, 24, 25, 24]);
    assert!(pool.post(&full, &ids, None, MAX_ROWS * WIDTH, Read::Join(t.clone())));
    assert!(!pool.submit(&ticket(), &ids, None, MAX_ROWS * WIDTH));
    pool.shared.queue.lock().unwrap().closing = true;
    pool.shared.run(0);
    check(&wait(&t)?, &ids[..24]);
    check(&wait(&full)?, &ids);
    assert_eq!(reads(&pool), 26);
    Ok(())
}

#[cfg(feature = "engram-assoc4")]
#[test]
fn cancelled_hit_does_not_promote_the_lru_victim() -> Result<()> {
    let (h, _file) = fixture("early_lru", 0)?;
    let pool = Readers::new(&h, 1)?;
    // Five keys in the same set, with zero least recently used.
    for id in [0, 196_418, 514_229, 710_647] {
        h.ram_cache.lock().unwrap().put(id, &[code(id); WIDTH]);
    }
    let t = ticket();
    let ids = [0; DSV41_ENGRAM_HEADS];
    assert!(pool.post(&t, &ids, None, ids.len() * WIDTH, Read::Anchor));
    assert_eq!(wait(&t)?.as_slice(), &[code(0); DSV41_ENGRAM_HEADS * WIDTH]);
    drop(t);
    assert_eq!(reads(&pool), 0);
    let mut cache = h.ram_cache.lock().unwrap();
    cache.put(1_028_458, &[7; WIDTH]);
    assert!(cache.get(0).is_none());
    assert!(cache.get(196_418).is_some());
    Ok(())
}

#[test]
fn private_reads_do_not_publish_on_cancel_or_poison_retry() -> Result<()> {
    let (h, _file) = fixture("early_error", 1)?;
    let pool = Readers::new(&h, 2)?;
    let ids = [5; DSV41_ENGRAM_HEADS];
    let t = ticket();
    assert!(pool.post(&t, &ids, None, ids.len() * WIDTH, Read::Anchor));
    check(&wait(&t)?, &ids);
    drop(t);
    assert!(h.ram_cache.lock().unwrap().get(5).is_none());
    let t = ticket();
    let bad = [150; DSV41_ENGRAM_HEADS];
    assert!(pool.post(&t, &bad, None, bad.len() * WIDTH, Read::Anchor));
    assert!(wait(&t).is_err());
    let full = ticket();
    assert!(pool.post(&full, &bad, None, MAX_ROWS * WIDTH, Read::Join(t)));
    assert!(wait(&full).is_err());
    assert_eq!(reads(&pool), 3); // Cancelled row, failed hint, authoritative retry.
    check(&wait(&submit(&pool, &ids))?, &ids);
    Ok(())
}

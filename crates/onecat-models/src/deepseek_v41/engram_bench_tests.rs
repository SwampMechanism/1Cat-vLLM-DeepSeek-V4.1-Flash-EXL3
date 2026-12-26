// SPDX-License-Identifier: Apache-2.0
//! Opt-in CPU diagnostic for a verified immutable split view. No CUDA,
//! fadvise, cache eviction, table scan, weight mutation or server required.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Context;
use onecat_plan::model_config::ModelSources;

use super::*;
use crate::deepseek_v41::engram_host::load_host;
use crate::deepseek_v41::engram_io::split::INDEX;

const ROUNDS: usize = 32;
type Hosts = [Arc<SharedEngramHost>; 2];

fn counters() -> Result<(u64, u64)> {
    let io = std::fs::read_to_string("/proc/self/io")?;
    let get = |key: &str| -> Result<u64> {
        let field = io
            .lines()
            .find_map(|line| line.strip_prefix(key))
            .context("missing I/O counter")?;
        Ok(field.trim().parse()?)
    };
    Ok((get("syscr:")?, get("read_bytes:")?))
}

fn pair(hosts: &Hosts, x: &StepInput, short: bool) -> Result<[EngramPayload; 2]> {
    let modes = if short {
        [FetchMode::Short; 2]
    } else {
        [FetchMode::Background, FetchMode::Inline]
    };
    let begin = |ch: usize, rank| {
        hosts[ch].start_fetch_for_step(rank, 4, x, x.num_tokens as usize, modes[ch])
    };
    // Simulate rank arrivals, not GPU DMA or the actual rank barrier.
    let tickets = [begin(0, 0)?, begin(1, 0)?];
    for rank in 1..4 {
        for (ch, t) in tickets.iter().enumerate() {
            ensure!(Arc::ptr_eq(t, &begin(ch, rank)?), "rank mismatch");
        }
    }
    Ok([wait(&tickets[0])?, wait(&tickets[1])?])
}

fn worker_counts(host: &SharedEngramHost) -> Vec<usize> {
    let g = host.cache.lock().unwrap();
    let Some(Some(pool)) = g.short.readers.get() else {
        return Vec::new();
    };
    let mut q = pool.shared.queue.lock().unwrap();
    std::mem::replace(&mut q.reads, vec![0; pool.workers.len()])
}

fn measure(hosts: &Hosts, steps: &[StepInput], lanes: usize, pass: &str) -> Result<u64> {
    let mut times = Vec::with_capacity(ROUNDS);
    let mut hash = DefaultHasher::new();
    let mut last = None;
    let before = counters()?;
    for x in steps {
        // Park readers between steps as on a single active long request.
        thread::sleep(Duration::from_millis(30));
        let start = Instant::now();
        let rows = pair(hosts, x, lanes != 0)?;
        times.push(start.elapsed().as_micros());
        for payload in &rows {
            payload.as_slice().hash(&mut hash);
        }
        last = Some(rows);
    }
    let after = counters()?;
    times.sort_unstable();
    let workers = hosts.each_ref().map(|host| worker_counts(host));
    if lanes != 0 {
        // Outside the timer/counter interval, check the last scatter against
        // the original split-file reader, bypassing the RAM cache.
        for (host, payload) in hosts.iter().zip(last.context("empty benchmark")?) {
            let g = host.cache.lock().unwrap();
            let data = payload.as_slice();
            assert_eq!(g.short.ids.len() * WIDTH, data.len());
            let mut row = [0; WIDTH];
            for (&id, got) in g.short.ids.iter().zip(data.chunks_exact(WIDTH)) {
                host.row_file.read(id, &mut row)?;
                assert_eq!(got, row.as_slice());
            }
        }
    }
    eprintln!(
        "B1x{} {pass} lanes/shard={lanes} (0=baseline) n={ROUNDS} p50/p95_us={}/{} \
         syscr/round={:.1} read_KiB/round={:.1} rows/worker={workers:?}",
        steps[0].num_tokens,
        (times[ROUNDS / 2 - 1] + times[ROUNDS / 2]) / 2,
        times[ROUNDS * 95 / 100],
        (after.0 - before.0) as f64 / ROUNDS as f64,
        (after.1 - before.1) as f64 / (1024 * ROUNDS) as f64,
    );
    Ok(hash.finish())
}

#[test]
#[ignore = "requires ONECAT_ENGRAM_DIR, immutable 1214 shards and isolated CPU/I/O"]
fn bench_engram_1214_short() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("ONECAT_ENGRAM_DIR").context("missing 1214 view")?);
    ensure!(
        root.join(INDEX).is_file(),
        "point directly at the 1214 view"
    );
    let sources = Arc::new(ModelSources {
        model_dir: root,
        pack_dir: PathBuf::new(),
    });
    let hosts = [load_host(&sources, 0, 4, 0)?, load_host(&sources, 1, 4, 0)?];
    ensure!(hosts.iter().all(|h| h.is_split()), "not split 1214");
    let mut seed = 1214_u64;
    let mut token = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 32) as usize % hosts[0].token_map.len()) as i32
    };
    for k in [6, 5] {
        for lanes in [0, 4, READERS, 12] {
            for h in &hosts {
                let mut g = h.cache.lock().unwrap();
                drop(g.short.readers.take());
                if lanes != 0 {
                    let team = Readers::new(h, lanes)?;
                    assert!(g.short.readers.set(Some(team)).is_ok());
                }
            }
            // Disjoint random streams per team, followed by exact repeats.
            // Fresh row ids do not imply a cold OS page cache: see read_bytes.
            let steps: Vec<_> = (0..ROUNDS)
                .map(|_| {
                    let ids: [i32; 6] = std::array::from_fn(|_| token());
                    let mut x = step(&ids[..k], 65_216, 0);
                    x.reset_state_slots.push(0);
                    x.engram_prefix_seeds.push([token(), token(), token()]);
                    x
                })
                .collect();
            let fresh = measure(&hosts, &steps, lanes, "fresh")?;
            let repeat = measure(&hosts, &steps, lanes, "repeat")?;
            assert_eq!(fresh, repeat);
        }
    }
    Ok(())
}

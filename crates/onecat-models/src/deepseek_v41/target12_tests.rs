// SPDX-License-Identifier: Apache-2.0
//! Synthetic real-shape test; no checkpoint, PP peer or NCCL required.

use super::*;
use crate::deepseek_v41::types::{linear_forward_fast, prepack_fp8_qpn8_in_place};
use onecat_ops::mem;
use onecat_ops::{Event, GraphCache, OnecatDtype, device_query};

const N: usize = H as usize;
const D: usize = K as usize;
const OUT: usize = MAX_M * N + 8;

#[test]
fn target12_contract() {
    let rows: Vec<_> = (-1..=9).filter(|&m| eligible_rows(m)).collect();
    assert_eq!(rows, [1, 5, 6]);
    let mut w = LinearWeight::Fp8 {
        codes: DevicePtr::from_raw_u64(16),
        scales: DevicePtr::from_raw_u64(32),
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        block_n: 32,
        block_k: 32,
        n: H,
        k: K,
    };
    assert!(eligible_weight(&w));
    if let LinearWeight::Fp8 { block_k, .. } = &mut w {
        *block_k = 128;
    }
    assert!(!eligible_weight(&w));
    let mut mb = DirectPushMailbox {
        slot0: [DeviceMutPtr::from_raw_u64(16); 3],
        slot1: [DeviceMutPtr::from_raw_u64(32); 3],
        push_gen: DevicePtr::from_raw_u64(4),
        rank: 2,
        world_size: 4,
        max_elems: (MAX_M * N) as i64,
    };
    assert!(eligible_mailbox(&mb, 2));
    assert!(!eligible_mailbox(&mb, 1));
    mb.max_elems -= 1;
    assert!(!eligible_mailbox(&mb, 2));
    mb.max_elems += 1;
    mb.slot1[2] = DeviceMutPtr::null();
    assert!(!eligible_mailbox(&mb, 2));
}

fn random(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

struct Rank {
    graphs: GraphCache,
    weight: LinearWeight,
    _codes: DeviceBuffer,
    _scales: DeviceBuffer,
    input: DeviceBuffer,
    reference: DeviceBuffer,
    actual: DeviceBuffer,
    comm: Comm,
    sess: Session,
}

impl Rank {
    fn new(sess: Session, comm: Comm) -> Result<Self> {
        sess.bind_thread()?;
        let stream = sess.compute_stream();
        let mut seed = 1214 + comm.rank() as u32;
        let mut codes = vec![0u8; N * D];
        for row in codes.chunks_exact_mut(D).skip(3) {
            for c in &mut row[3..] {
                *c = 0x20 | (random(&mut seed) as u8 & 0x9f);
            }
        }
        // The first three outputs select the exact cancellation and tie inputs.
        for i in 0..3 {
            codes[i * D + i] = 0x38; // E4M3 +1
        }
        let mut scales = vec![1.0f32; (N / 32) * (D / 32)];
        for s in &mut scales[1..] {
            *s = (1 + random(&mut seed) % 64) as f32 / 997.0;
        }
        let w = sess.alloc_buffer(codes.len())?;
        let s = sess.alloc_buffer(scales.len() * 4)?;
        mem::memcpy_h2d_slice_async((&w).into(), &codes, stream)?;
        mem::memcpy_h2d_slice_async((&s).into(), &scales, stream)?;
        let mut weight = LinearWeight::Fp8 {
            codes: (&w).into(),
            scales: (&s).into(),
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
            block_n: 32,
            block_k: 32,
            n: H,
            k: K,
        };
        let ws = sess.alloc_buffer(codes.len())?;
        ensure!(prepack_fp8_qpn8_in_place(&mut weight, &ws, stream)?);
        mem::stream_sync(stream)?;
        ensure!(eligible_weight(&weight));
        Ok(Self {
            graphs: GraphCache::new(&sess)?,
            weight,
            _codes: w,
            _scales: s,
            input: sess.alloc_buffer(MAX_M * D * 2)?,
            reference: sess.alloc_buffer(OUT * 2)?,
            actual: sess.alloc_buffer(OUT * 2)?,
            comm,
            sess,
        })
    }

    fn fill(&self, round: u32) -> Result<()> {
        self.sess.bind_thread()?;
        let stream = self.sess.compute_stream();
        let rank = self.comm.rank() as usize;
        let mut seed = 1214 + 13 * round + rank as u32;
        let mut input = vec![0u16; MAX_M * D];
        for row in input.chunks_exact_mut(D) {
            // ((4096 + 2^-13) - 4096) + 0 = 0 in FP32, whereas the
            // symmetric (0+2)+(1+3) receiver would return 2^-13.
            row[0] = [0x6c00, 0x0800, 0xec00, 0][rank];
            row[1] = [0x3c00, 0x1000, 0, 0][rank]; // 1 + 2^-11
            row[2] = [0x3c01, 0x1000, 0, 0][rank]; // next half + 2^-11
            for x in &mut row[3..] {
                *x = 0x2000 | (random(&mut seed) as u16 & 0x8fff);
            }
        }
        mem::memcpy_h2d_slice_async((&self.input).into(), &input, stream)?;
        mem::memset_async((&self.actual).into(), 0x5a, OUT * 2, stream)?;
        mem::stream_sync(stream)
    }

    fn baseline(&self, m: i32) -> Result<()> {
        self.sess.bind_thread()?;
        let stream = self.sess.compute_stream();
        let y = DeviceMutPtr::from_buf(&self.reference);
        linear_forward_fast(
            &self.weight,
            &self.sess,
            (&self.input).into(),
            y,
            m,
            DeviceMutPtr::null(),
            0,
            stream,
        )?;
        ops_comm::all_reduce(
            &self.comm,
            y.as_const(),
            y,
            m as usize * N,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    fn candidate(&self, m: i32) -> Result<()> {
        WoBPush::prepare(
            &self.comm,
            self.comm.rank() as usize,
            &self.input,
            &self.actual,
            eligible_weight(&self.weight),
            m,
            self.sess.compute_stream(),
        )?
        .context("unexpected fallback: test must run the real DirectPush path")?
        .project(&self.sess, &self.weight, None)
    }

    fn check(&self, m: i32, generation: u32) -> Result<()> {
        self.sess.bind_thread()?;
        let stream = self.sess.compute_stream();
        let rank = self.comm.rank();
        let len = m as usize * N;
        let expected = mem::read_device_vec::<u16>((&self.reference).into(), len, stream)?;
        let got = mem::read_device_vec::<u16>((&self.actual).into(), OUT, stream)?;
        for row in expected.chunks_exact(N) {
            ensure!(row[..3] == [0, 0x3c00, 0x3c02], "invalid LL reference");
        }
        for (i, (&a, &b)) in expected.iter().zip(&got).enumerate() {
            ensure!(
                a == b && a & 0x7c00 != 0x7c00,
                "TP{rank} M{m} gen{generation} i={i}: LL={a:04x} push={b:04x}"
            );
        }
        ensure!(got[len..].iter().all(|&v| v == 0x5a5a), "overrun TP{rank}");
        let mb = ops_comm::get_direct_push_mailbox(&self.comm)?;
        let counter = mem::read_device_vec::<u32>(mb.push_gen, 1, stream)?;
        ensure!(
            counter == [generation],
            "bad DirectPush generation TP{rank}"
        );
        Ok(())
    }
}

// Only the cold vote needs four host workers. Submit each subsequent operation
// to all four streams before reading ANY rank; a parity failure must not strand
// the others in the next collective.
fn vote(ranks: &mut [Rank], rejected: Option<Vec<Comm>>) -> Result<()> {
    let veto = rejected.is_some();
    let mut other = rejected.unwrap_or_default().into_iter();
    std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for r in ranks {
            let alt = other.next();
            workers.push(scope.spawn(move || -> Result<()> {
                r.sess.bind_thread()?;
                let comm = alt.as_ref().unwrap_or(&r.comm);
                let rank = comm.rank() as usize;
                let stream = r.sess.compute_stream();
                let mb = ops_comm::get_direct_push_mailbox(comm)?;
                for m in [1, 6] {
                    let ok = !veto || rank != 2 || m != 1;
                    let p = WoBPush::prepare(comm, rank, &r.input, &r.actual, ok, m, stream)?;
                    ensure!(p.is_none() == veto, "inconsistent TP{rank} vote at M{m}");
                }
                ensure!(DirectPushMailbox::query(comm).is_none() == veto);
                ensure!(mem::read_device_vec::<u32>(mb.push_gen, 1, stream)? == [0]);
                Ok(())
            }));
        }
        for w in workers {
            w.join().map_err(|_| anyhow::anyhow!("vote panicked"))??;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires four full-mesh SM70 GPUs and matching lib1cat_sm70"]
fn target12_tp4_parity() -> Result<()> {
    let mut sessions = Vec::new();
    for id in 0..4 {
        let dev = device_query(id)?;
        ensure!((dev.sm_major, dev.sm_minor) == (7, 0));
        sessions.push(Session::new(id)?);
    }
    let rejected = Comm::create_local_p2p(&sessions)?;
    let comms = Comm::create_local_p2p(&sessions)?;
    ensure!(comms.iter().all(Comm::has_nvlink_p2p));
    let mut ranks = sessions
        .into_iter()
        .zip(comms)
        .map(|(s, c)| Rank::new(s, c))
        .collect::<Result<Vec<_>>>()?;
    vote(&mut ranks, Some(rejected))?;
    vote(&mut ranks, None)?;

    let mut generation = 0;
    for m in [1, 5, 6] {
        for r in &ranks {
            r.fill(generation)?;
        }
        for r in &ranks {
            r.baseline(m)?;
        }
        for r in &ranks {
            r.sess.bind_thread()?;
            r.candidate(m)?;
        }
        generation += 1;
        for r in &ranks {
            r.check(m, generation)?;
            let stream = r.sess.compute_stream();
            r.graphs.begin_capture(stream)?;
            let recorded = r.candidate(m);
            let ended = r.graphs.end_capture(m as u64, stream);
            recorded?;
            ended?;
            r.check(m, generation)?; // capture must not consume a slot
        }
    }

    // Reuse both slots across shrinking/growing graph buckets, changing the
    // activations each time. Also queue many replays with no intervening fence.
    for (last, burst) in [(6, 1), (5, 1), (1, 1), (5, 1), (6, 1), (1, 1), (6, 97)] {
        for r in &ranks {
            r.fill(generation)?;
        }
        for i in 1..=burst {
            let m = if i == burst { last } else { [6, 5, 1][i % 3] };
            for r in &ranks {
                r.sess.bind_thread()?;
                r.graphs.launch(m as u64, r.sess.compute_stream())?;
            }
            generation += 1;
        }
        for r in &ranks {
            r.baseline(last)?;
        }
        for r in &ranks {
            r.check(last, generation)?;
        }
    }
    eprintln!("TP4 wo_b: veto + M1/5/6 bit parity, {generation} DirectPush generations");
    for m in [1, 5, 6] {
        paired_replays(&ranks, m, &mut generation)?;
    }
    Ok(())
}

// Capture a burst per rank so stream submission from one host thread does
// not serialize every projection. Time the slowest local stream in each
// ABBA leg, without subtracting timestamps belonging to different devices.
fn paired_replays(ranks: &[Rank], m: i32, generation: &mut u32) -> Result<()> {
    const REPS: u32 = 32;
    let a = 100 + m as u64;
    let b = 200 + m as u64;
    let mut events = Vec::new();
    for r in ranks {
        r.sess.bind_thread()?;
        let stream = r.sess.compute_stream();
        events.push((Event::new(&r.sess, true)?, Event::new(&r.sess, true)?));
        for key in [a, b] {
            r.graphs.begin_capture(stream)?;
            let recorded = (0..REPS).try_for_each(|_| {
                if key == a {
                    r.baseline(m)
                } else {
                    r.candidate(m)
                }
            });
            let ended = r.graphs.end_capture(key, stream);
            recorded?;
            ended?;
        }
    }
    for sample in -3..15 {
        for r in ranks {
            r.fill(*generation)?;
        }
        let mut times = [0.0_f32; 4];
        for (duration, key) in times.iter_mut().zip([a, b, b, a]) {
            for (r, (start, end)) in ranks.iter().zip(&events) {
                r.sess.bind_thread()?;
                let stream = r.sess.compute_stream();
                start.record(stream)?;
                r.graphs.launch(key, stream)?;
                end.record(stream)?;
            }
            for (r, (start, end)) in ranks.iter().zip(&events) {
                r.sess.bind_thread()?;
                mem::stream_sync(r.sess.compute_stream())?;
                let us = Event::elapsed_us(start, end)? / REPS as f32;
                ensure!(us.is_finite() && us > 0.0);
                *duration = duration.max(us);
            }
        }
        *generation += 2 * REPS;
        for r in ranks {
            r.check(m, *generation)?;
        }
        if sample >= 0 {
            let [a0, b0, b1, a1] = times;
            eprintln!("PUSH_ABBA m={m} sample={sample} reps={REPS} us={a0},{b0},{b1},{a1}");
        }
    }
    Ok(())
}

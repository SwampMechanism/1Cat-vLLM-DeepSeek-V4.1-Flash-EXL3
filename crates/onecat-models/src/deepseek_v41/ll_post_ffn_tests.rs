// SPDX-License-Identifier: Apache-2.0
//! Real TP4 LL transports, with separate in-place states on the same communicator.
//! No checkpoint, PP peer, mock collective or CPU implementation of mHC.

use super::*;
use anyhow::ensure;
use onecat_ops::{DeviceBuffer, GraphCache, device_query};

const H: usize = 5120;
const M: usize = 6;
const WS_OFFSET: usize = 1024; // floats, as in the target's d_hc_mixes_ws
const SPLITS: usize = 26 * 80;

#[derive(Clone, Copy, Debug)]
enum Case {
    Transition,
    #[cfg(feature = "ll-pp-boundary")]
    Boundary,
}

fn random(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| random(&mut s) as i32 as f32 / 4_294_967_296.0)
        .collect()
}

fn partial(rank: usize, generation: u32) -> Vec<f32> {
    let mut v = values(M * H, 1214 + 11 * generation + rank as u32);
    for row in v.chunks_exact_mut(H) {
        // Rank order cancels to zero. A symmetric (0+2)+(1+3) sum does not.
        row[0] = [4096.0, 1.0 / 8192.0, -4096.0, 0.0][rank];
        row[1] = (rank + 1) as f32;
        // Also distinguish rank order from (0+1)+(2+3).
        row[2] = [4096.0, 0.0, -4096.0, 1.0 / 8192.0][rank];
    }
    v
}

struct State {
    block: DeviceBuffer,
    hidden: DeviceBuffer,
    post: DeviceBuffer,
    comb: DeviceBuffer,
    pre_b: DeviceBuffer,
    out: DeviceBuffer,
    cbuf: DeviceBuffer,
    ws: DeviceBuffer,
}

impl State {
    fn new(s: &Session) -> Result<Self> {
        Ok(Self {
            block: s.alloc_buffer(M * H * 4)?,
            hidden: s.alloc_buffer(M * 4 * H * 4)?,
            post: s.alloc_buffer(M * 4 * 4)?,
            comb: s.alloc_buffer(M * 16 * 4)?,
            pre_b: s.alloc_buffer(M * 4 * 4)?,
            out: s.alloc_buffer(M * H * 2)?,
            cbuf: s.alloc_buffer(M * H * 4)?,
            ws: s.alloc_buffer((WS_OFFSET + M * SPLITS) * 4)?,
        })
    }
}

struct Rank {
    graphs: GraphCache,
    reference: State,
    fused: State,
    pre_a: DeviceBuffer,
    norm: DeviceBuffer,
    weight: DeviceBuffer,
    scale: DeviceBuffer,
    base: DeviceBuffer,
    comm: Comm,
    sess: Session,
}

impl Rank {
    fn new(sess: Session, comm: Comm) -> Result<Self> {
        sess.bind_thread()?;
        let r = Self {
            graphs: GraphCache::new(&sess)?,
            reference: State::new(&sess)?,
            fused: State::new(&sess)?,
            pre_a: sess.alloc_buffer(M * 4 * 4)?,
            norm: sess.alloc_buffer(H * 2)?,
            weight: sess.alloc_buffer(24 * 4 * H * 2)?,
            scale: sess.alloc_buffer(3 * 4)?,
            base: sess.alloc_buffer(24 * 4)?,
            comm,
            sess,
        };
        let stream = r.sess.compute_stream();
        let mut seed = 1214;
        let norm: Vec<u16> = (0..H)
            .map(|_| 0x3800 | (random(&mut seed) as u16 & 0x07ff))
            .collect();
        let weight: Vec<u16> = (0..24 * 4 * H)
            .map(|_| 0x1800 | (random(&mut seed) as u16 & 0x87ff))
            .collect();
        let scale = [0.125_f32, -0.25, 0.375];
        let base = values(24, 45);
        r.norm.copy_from_host_slice(&norm, stream)?;
        r.weight.copy_from_host_slice(&weight, stream)?;
        r.scale.copy_from_host_slice(&scale, stream)?;
        r.base.copy_from_host_slice(&base, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(r)
    }

    fn reset(&self, m: usize, generation: u32) -> Result<()> {
        self.sess.bind_thread()?;
        let stream = self.sess.compute_stream();
        let block = partial(self.comm.rank() as usize, generation);
        let hidden = values(m * 4 * H, 1001 + generation);
        let pre = values(m * 4, 2001 + generation);
        let post = values(m * 4, 3001 + generation);
        let comb = values(m * 16, 4001 + generation);
        self.fused.block.copy_from_host_slice(&block, stream)?;
        self.pre_a.memset(0xff, stream)?;
        self.pre_a.copy_from_host_slice(&pre, stream)?;
        for s in [&self.reference, &self.fused] {
            // NaN poison also guards the unused sixth row of M5.
            for buf in [
                &s.hidden, &s.post, &s.comb, &s.pre_b, &s.out, &s.cbuf, &s.ws,
            ] {
                buf.memset(0xff, stream)?;
            }
            s.hidden.copy_from_host_slice(&hidden, stream)?;
            s.post.copy_from_host_slice(&post, stream)?;
            s.comb.copy_from_host_slice(&comb, stream)?;
        }
        ops_mem::stream_sync(stream)
    }

    fn enqueue(&self, m: usize, fused: bool, case: Case) -> Result<()> {
        let stream = self.sess.compute_stream();
        let s = if fused { &self.fused } else { &self.reference };
        if !fused {
            // Restore local input on every replay before the in-place reference AR.
            let y = DeviceMutPtr::from_buf(&s.block);
            ops_mem::memcpy_d2d_async(y, (&self.fused.block).into(), m * H * 4, stream)?;
            ops_comm::all_reduce(
                &self.comm,
                y.as_const(),
                y,
                m * H,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
        }
        match case {
            Case::Transition => self.transition(s, m, fused, stream),
            #[cfg(feature = "ll-pp-boundary")]
            Case::Boundary => self.expand_and_read(s, m, fused, stream),
        }
    }

    #[cfg(feature = "ll-pp-boundary")]
    fn expand_and_read(
        &self,
        s: &State,
        m: usize,
        fused: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let d = OnecatHcCollapseExpandDesc {
            block_out: s.block.as_ptr(),
            hidden_inout_fp32: s.hidden.as_mut_ptr().cast(),
            post_fp32: s.post.as_ptr().cast(),
            comb_fp32: s.comb.as_ptr().cast(),
            num_tokens: m as i32,
            hidden_size: H as i32,
            block_out_fp32: true,
            ..Default::default()
        };
        if fused {
            boundary::expand(&self.comm, &d, stream)?;
        } else {
            ops_mhc::hc_expand_fp32(&d, stream)?;
        }
        // Both consumers read the expanded hidden and the untouched delayed A.
        // No PP copy here: check its FP32 payload as well as the FP16 head input.
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: s.hidden.as_ptr().cast(),
                pre_fp32: self.pre_a.as_ptr().cast(),
                norm_w_fp16: self.norm.as_ptr(),
                out_fp16: s.out.as_mut_ptr(),
                num_tokens: m as i32,
                hidden_size: H as i32,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )
    }

    fn transition(&self, s: &State, m: usize, fused: bool, stream: OnecatStream) -> Result<()> {
        let desc = OnecatHcTransitionDesc {
            prev_block_out: s.block.as_ptr(),
            hidden_inout_fp32: s.hidden.as_mut_ptr().cast(),
            prev_post_fp32: s.post.as_ptr().cast(),
            prev_comb_fp32: s.comb.as_ptr().cast(),
            collapse_pre_fp32: self.pre_a.as_ptr().cast(),
            collapse_norm_w_fp16: self.norm.as_ptr(),
            collapse_out_fp16: s.out.as_mut_ptr(),
            collapse_cbuf_fp32: s.cbuf.as_mut_ptr().cast(),
            collapse_inv_rms_fp32: s.ws.as_mut_ptr().cast(),
            next_fn_weight_fp16: self.weight.as_ptr(),
            next_scale_fp32: self.scale.as_ptr().cast(),
            next_base_fp32: self.base.as_ptr().cast(),
            out_pre_fp32: s.pre_b.as_mut_ptr().cast(),
            out_post_fp32: s.post.as_mut_ptr().cast(),
            out_comb_fp32: s.comb.as_mut_ptr().cast(),
            ws_mixes_fp32: s.ws.offset_mut_ptr(WS_OFFSET * 4).cast(),
            num_tokens: m as i32,
            hidden_size: H as i32,
            prev_block_out_fp32: true,
            norm_eps: DSV41_RMS_EPS,
            hc_eps: DSV41_HC_EPS,
            sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
        };
        if fused {
            return ops_mhc::comm_ll_ar_mhc_transition_fp32(&self.comm, &desc, stream);
        }
        ops_mhc::hc_transition_fp32(&desc, stream)
    }

    fn check(&self, m: usize, generation: u32, case: Case) -> Result<()> {
        self.sess.bind_thread()?;
        let stream = self.sess.compute_stream();
        let rank = self.comm.rank() as usize;
        let a = &self.reference;
        let b = &self.fused;
        let sum = ops_mem::read_device_vec::<f32>((&a.block).into(), m * H, stream)?;
        ensure!(
            sum.chunks_exact(H)
                .all(|row| row[..3] == [0.0, 10.0, 1.0 / 8192.0])
        );
        let pre = ops_mem::read_device_vec::<u32>((&self.pre_a).into(), M * 4, stream)?;
        let mut expected = values(m * 4, 2001 + generation);
        expected.resize(M * 4, f32::from_bits(u32::MAX));
        ensure!(
            pre.into_iter().eq(expected.into_iter().map(f32::to_bits)),
            "pre_a changed"
        );
        let local = ops_mem::read_device_vec::<u32>((&b.block).into(), M * H, stream)?;
        ensure!(
            local
                .into_iter()
                .eq(partial(rank, generation).into_iter().map(f32::to_bits)),
            "fused path overwrote the partial on TP{rank}"
        );
        let mixes = if matches!(case, Case::Transition) {
            m
        } else {
            0
        };
        for (name, x, y, cols, offset, rows) in [
            ("hidden", &a.hidden, &b.hidden, 4 * H, 0, m),
            ("post", &a.post, &b.post, 4, 0, m),
            ("comb", &a.comb, &b.comb, 16, 0, m),
            ("pre_b", &a.pre_b, &b.pre_b, 4, 0, mixes),
            ("collapse", &a.cbuf, &b.cbuf, H, 0, mixes),
            ("proj80", &a.ws, &b.ws, SPLITS, WS_OFFSET, mixes),
        ] {
            let read = |buf: &DeviceBuffer| {
                let p = DevicePtr::from_buf_offset(buf, offset * 4);
                ops_mem::read_device_vec::<u32>(p, M * cols, stream)
            };
            for (i, (u, v)) in read(x)?.into_iter().zip(read(y)?).enumerate() {
                let valid = if i < rows * cols {
                    f32::from_bits(u).is_finite()
                } else {
                    u == u32::MAX
                };
                ensure!(
                    valid && u == v,
                    "TP{rank} M{m} gen{generation} {name}[{i}]: ref={u:08x} LL={v:08x}"
                );
            }
        }
        let x = ops_mem::read_device_vec::<u16>((&a.out).into(), M * H, stream)?;
        let y = ops_mem::read_device_vec::<u16>((&b.out).into(), M * H, stream)?;
        for (i, (u, v)) in x.into_iter().zip(y).enumerate() {
            let valid = if i < m * H {
                u & 0x7c00 != 0x7c00
            } else {
                u == u16::MAX
            };
            ensure!(
                valid && u == v,
                "TP{rank} M{m} gen{generation} fp16[{i}]: ref={u:04x} LL={v:04x}"
            );
        }
        Ok(())
    }
}

fn key(m: usize, fused: bool) -> u64 {
    2 * m as u64 + u64::from(fused)
}

#[test]
#[ignore = "requires four full-mesh SM70 GPUs and matching lib1cat_sm70"]
fn ll_post_ffn_tp4_parity() -> Result<()> {
    parity(Case::Transition)
}

#[cfg(feature = "ll-pp-boundary")]
#[test]
#[ignore = "requires four full-mesh SM70 GPUs and matching lib1cat_sm70"]
fn ll_pp_boundary_tp4_parity() -> Result<()> {
    parity(Case::Boundary)
}

fn parity(case: Case) -> Result<()> {
    onecat_ops::verify_abi_version()?;
    let mut sessions = Vec::new();
    for id in 0..4 {
        let dev = device_query(id)?;
        ensure!((dev.sm_major, dev.sm_minor, dev.sm_count) == (7, 0, 80));
        ensure!((dev.nvlink_peers_mask & 0xf) == (0xf ^ (1_u32 << id)));
        sessions.push(Session::new(id)?);
    }
    let comms = Comm::create_local_p2p(&sessions)?;
    ensure!(comms.len() == 4 && comms.iter().all(Comm::has_nvlink_p2p));
    let ranks = sessions
        .into_iter()
        .zip(comms)
        .map(|(s, c)| Rank::new(s, c))
        .collect::<Result<Vec<_>>>()?;

    #[cfg(feature = "ll-pp-boundary")]
    if matches!(case, Case::Boundary) {
        for r in &ranks {
            r.sess.bind_thread()?;
            ops_mhc::comm_ll_ar_mhc_transition_fp32(
                &r.comm,
                &Default::default(),
                r.sess.compute_stream(),
            )?;
        }
    }
    for m in [5, 6] {
        for r in &ranks {
            r.reset(m, 0)?;
        }
        // Complete submission on all peers before any synchronous readback.
        for fused in [false, true] {
            for r in &ranks {
                r.sess.bind_thread()?;
                r.enqueue(m, fused, case)?;
            }
        }
        for r in &ranks {
            r.check(m, 0, case)?;
        }
        for r in &ranks {
            r.sess.bind_thread()?;
            let stream = r.sess.compute_stream();
            for fused in [false, true] {
                r.graphs.begin_capture(stream)?;
                let recorded = r.enqueue(m, fused, case);
                let ended = r.graphs.end_capture(key(m, fused), stream);
                recorded?;
                ended?;
            }
        }
    }

    // AB and BA put each operation on both device parity slots. Refill the
    // same addresses between shapes; burst replays evolve hidden/post/comb
    // in place without a host fence, including consecutive fused collectives.
    for (i, (m, reps)) in [(6, 1), (5, 1), (5, 1), (6, 1), (5, 17), (6, 19)]
        .into_iter()
        .enumerate()
    {
        let generation = i as u32 + 1;
        for r in &ranks {
            r.reset(m, generation)?;
        }
        for j in 0..reps {
            let first = (i + j).is_multiple_of(2);
            for fused in [first, !first] {
                for r in &ranks {
                    r.sess.bind_thread()?;
                    r.graphs.launch(key(m, fused), r.sess.compute_stream())?;
                }
            }
        }
        for r in &ranks {
            r.check(m, generation, case)?;
        }
    }
    eprintln!(
        "TP4 LL post-FFN {case:?} M5/M6: eager + graph bit parity, both slots and mixed bursts"
    );
    Ok(())
}

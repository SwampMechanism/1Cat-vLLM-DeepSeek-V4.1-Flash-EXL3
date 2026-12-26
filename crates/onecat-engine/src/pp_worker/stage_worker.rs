// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Local TP4 PP Stage Worker Pool, Dedicated IB Streams & Async Recv Queue.

use std::collections::VecDeque;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{MlaPeers, PP_RING_SLOTS};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, Event, GraphCache, ONECAT_NCCL_ID_BYTES, PinnedBuf, Session,
    Stream, stream_sync,
};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadTimings, WeightArena};
use tracing::info;

use super::adaptive_verify::resolve_step_graph_and_xfer;
use super::ib_ring::{PpIbRecvShared, PpIbRecvWorker, PpRingSlotTracker, create_pp_link_comms};
use super::radix_sync::StageRadixReplica;
use super::stage_step::execute_pp_rank_step;
use super::stage_worker_init::{locate_dspark_dir, stage_rank_init};
use super::step_gate::StepGate;
use super::wire::{PpWireFrame, StageReadyReport, StageStepReply};
use super::wire_ext::StageReadiness;

#[path = "stage_start.rs"]
mod stage_start;
#[path = "stage_worker_timing.rs"]
pub(super) mod timing;

pub(super) type RecvRingInfo = ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize, usize);

enum StageRankCmd {
    Step {
        #[cfg(feature = "engram-early-anchor")]
        early: bool,
        step_seq: u64,
        async_recv_gen: Option<u64>,
        frame: Arc<PpWireFrame>,
    },
    Shutdown,
}

pub(super) struct StageRankInit {
    pub(super) rank: usize,
    pub(super) timings: LoadTimings,
    pub(super) graph_s: f64,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) c4_ready: bool,
    #[cfg(feature = "pp-adaptive-b1")]
    pub(super) paired_horizons: &'static [i32],
    pub(super) has_dspark: bool,
    pub(super) has_vision_tower: bool,
    pub(super) usable_kv_blocks: usize,
    pub(super) window_slots: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) recv_ring_info: Option<RecvRingInfo>,
}

pub(super) struct PinnedI32Buf {
    buf: PinnedBuf<i32>,
    pub(super) len: usize,
}

impl PinnedI32Buf {
    pub(super) fn new_zeroed(len: usize) -> Result<Self> {
        let len = len.max(1);
        let buf = PinnedBuf::zeroed(len)?;
        Ok(Self { buf, len })
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn as_slice(&self) -> &[i32] {
        self.buf.as_slice()
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [i32] {
        self.buf.as_mut_slice()
    }
}

pub(super) struct StageSamplerBufs {
    pub(super) profiles: timing::GraphProfiles,
    #[cfg(feature = "pp-greedy-next")]
    pub(super) greedy_limit: Option<i32>,
    #[cfg(feature = "pp-sparse-q")]
    pub(super) group_draft: super::group_draft::Scratch,
    #[cfg(feature = "pp-proposal-shadow")]
    pub(super) proposals: super::proposal_shadow::Shadow,
    pub(super) sampled_horizons: &'static [i32],
    pub(super) sampled_k5_horizons: &'static [i32],
    pub(super) short_decode_ready: bool,
    pub(super) local_verify_ready: bool,
    pub(super) d_out_tokens: DeviceBuffer,
    pub(super) h_out_tokens: PinnedI32Buf,
}

/// Per-rank CUDA event & double-buffered `[2]` ring handoff state:
/// - `pp_recv_stream` (owned by `PpIbRecvWorker`) overlaps IB recv of micro-batch `m+1`
/// - `compute_stream` computes micro-batch `m`
/// - `pp_send_stream` (owned by Rank 0) overlaps IB send of micro-batch `m-1`
/// - Stage 3 overlaps `ctx_commit` on `compute_stream` with `copy_stream` verify-token D2H!
pub(super) struct StageAsyncState {
    pub(super) timings: timing::Timings,
    pub(super) ev_prep_done: Event,
    pub(super) ev_verify_done: Event,
    pub(super) ev_vtoks_ready: Event,
    pub(super) ev_compute_done: [Event; PP_RING_SLOTS],
    pub(super) ev_send_done: [Event; PP_RING_SLOTS],
    // Present on rank zero of the PP2 text path only. PP0 records a final
    // reader event; PP1 has a separate ingress fence owned by the receiver.
    pub(super) prefill_handoff: bool,
    pub(super) full_send_done: Option<Event>,
    pub(super) full_send_pending: bool,
    pub(super) ring_tracker: PpRingSlotTracker,
    pub(super) prep_pending: bool,
    /// Lockstep replicated KV/MLA RadixCache metadata updated from piggybacked `PrefixControlDelta`.
    pub(super) radix_replica: StageRadixReplica,
}

pub(super) enum RankDone {
    Step(usize, Result<StageStepReply>),
    #[cfg(feature = "engram-early-anchor")]
    Anchor(super::early_anchor::Hint),
}

/// A shared channel must not hide a lost rank behind the remaining senders.
struct RankReplies(usize, std_mpsc::Sender<RankDone>);

impl Drop for RankReplies {
    fn drop(&mut self) {
        if thread::panicking() {
            let _ = self.1.send(RankDone::Step(
                self.0,
                Err(anyhow::anyhow!("rank panicked")),
            ));
        }
    }
}

/// Any rank can report a terminal error even if an earlier rank is stuck in
/// a collective. Successful replies stay FIFO per rank across overlapping steps.
pub(super) struct StageReplyCollector {
    done_rx: std_mpsc::Receiver<RankDone>,
    queued: Vec<VecDeque<StageStepReply>>,
    failed: Option<String>,
}

impl StageReplyCollector {
    pub(super) fn new(done_rx: std_mpsc::Receiver<RankDone>, ranks: usize) -> Self {
        Self {
            done_rx,
            queued: (0..ranks).map(|_| VecDeque::new()).collect(),
            failed: None,
        }
    }

    pub(super) fn collect_next(&mut self) -> Result<StageStepReply> {
        self.collect_with(
            #[cfg(feature = "engram-early-anchor")]
            |_| bail!("unexpected local anchor"),
        )
    }

    pub(super) fn collect_with(
        &mut self,
        #[cfg(feature = "engram-early-anchor")] mut emit: impl FnMut(
            super::early_anchor::Hint,
        ) -> Result<()>,
    ) -> Result<StageStepReply> {
        if let Some(first) = &self.failed {
            bail!("the PP stage failed in an earlier step: {first}");
        }
        while self.queued.iter().any(VecDeque::is_empty) {
            let message = match self.done_rx.recv() {
                #[cfg(feature = "engram-early-anchor")]
                Ok(RankDone::Anchor(h)) => match emit(h) {
                    Ok(()) => continue,
                    Err(e) => format!("PP anchor write failed: {e}"),
                },
                Ok(RankDone::Step(rank, Ok(reply))) if rank < self.queued.len() => {
                    self.queued[rank].push_back(reply);
                    continue;
                }
                Ok(RankDone::Step(rank, Ok(_))) => format!("unexpected PP stage rank {rank}"),
                Ok(RankDone::Step(rank, Err(error))) => format!("PP stage rank {rank}: {error:#}"),
                Err(_) => "every PP stage rank worker ended".to_owned(),
            };
            self.failed = Some(message.clone());
            bail!(message);
        }
        let mut replies = self.queued.iter_mut().filter_map(VecDeque::pop_front);
        let first = replies.next().context("missing PP rank zero reply")?;
        replies.for_each(drop);
        Ok(first)
    }
}

fn prefill_handoff_enabled(plan: &SM70ExecutionPlan) -> bool {
    cfg!(feature = "pp-prefill-handoff") && plan.pp_size == 2 && plan.exl3_partition.is_some()
}

pub(super) struct LocalPpStagePool {
    txs: Vec<std_mpsc::Sender<StageRankCmd>>,
    gate: Arc<StepGate>,
    collector: Option<StageReplyCollector>,
    ib_recv_worker: Option<PpIbRecvWorker>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    recv_bytes_per_tok: usize,
    recv_async_slot_bytes: usize,
    next_step_seq: u64,
    next_async_recv_gen: u64,
    threads: Vec<JoinHandle<()>>,
    pub(super) report: StageReadiness,
    pub(super) has_vision_tower: bool,
    #[cfg(feature = "pp-adaptive-b1")]
    pub(super) paired_horizons: &'static [i32],
}

impl LocalPpStagePool {
    pub(super) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
        t_boot: Instant,
    ) -> Result<Self> {
        if !model_cfg.family.supports_pipeline_parallel() {
            bail!(
                "multi-node PP worker is not supported for model family {:?}",
                model_cfg.family
            );
        }

        let devices = plan.devices.clone();
        let world_size = devices.len();
        WeightArena::validate_pack(
            &config.pack_dir,
            world_size,
            config.pp_size,
            config.pp_stage,
        )?;
        // All TP ranks must agree on the same sidecar before entering collectives.
        let dspark_dir = if config.mtp_steps > 0 && config.pp_stage + 1 == config.pp_size {
            if plan.exl3_partition.is_some() {
                Some(crate::packed_plan::admitted_dspark_dir(config, plan)?)
            } else {
                locate_dspark_dir(&config.pack_dir)
            }
        } else {
            None
        };
        if let Some(dir) = &dspark_dir {
            WeightArena::validate_pack(dir, world_size, 1, 0)?;
        }
        let mut sessions = Vec::with_capacity(world_size);
        for &dev_id in &devices {
            sessions.push(Session::new(dev_id)?);
        }
        let mut tp_comms: Vec<Option<Comm>> = if world_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };

        // Rank 0 initializes dedicated per-link 2-rank IB NCCL communicators on dedicated
        // high-priority `pp_recv_stream` and `pp_send_stream` (100% full-duplex IB overlap!).
        let dev0 = sessions[0].device_id();
        info!(
            pp_stage = config.pp_stage,
            pp_size = config.pp_size,
            dev = dev0,
            "initializing rank-0 full-duplex IB NCCL PP link communicators"
        );
        let pp_recv_stream = Stream::new(&sessions[0], true)?;
        let pp_send_stream = Stream::new(&sessions[0], true)?;
        let (pp_recv_comm, pp_send_comm) = create_pp_link_comms(
            &sessions[0],
            config.pp_stage,
            config.pp_size,
            link_uids,
            pp_recv_stream.raw(),
            pp_send_stream.raw(),
        )?;
        let boot_s = t_boot.elapsed().as_secs_f64();
        info!(
            pp_stage = config.pp_stage,
            boot_s = format!("{boot_s:.3}"),
            has_recv = pp_recv_comm.is_some(),
            has_send = pp_send_comm.is_some(),
            "PP full-duplex IB NCCL link communicators ready"
        );

        let ib_recv_shared = if config.pp_stage > 0 {
            Some(Arc::new(PpIbRecvShared::new(
                &sessions[0],
                prefill_handoff_enabled(plan),
            )?))
        } else {
            None
        };

        let mut pp_send_comms: Vec<Option<Comm>> = (0..world_size).map(|_| None).collect();
        let mut pp_send_streams: Vec<Option<Stream>> = (0..world_size).map(|_| None).collect();
        pp_send_comms[0] = pp_send_comm;
        if config.pp_stage + 1 < config.pp_size {
            pp_send_streams[0] = Some(pp_send_stream);
        } else {
            drop(pp_send_stream);
        }

        let peers = Arc::new(MlaPeers::default());
        let tp_barrier = Arc::new(Barrier::new(world_size));
        let graph_abort = Arc::new(AtomicBool::new(false));
        let gate = Arc::new(StepGate::new(world_size));
        let (init_tx, init_rx) = std_mpsc::channel::<Result<StageRankInit>>();
        let mut starting = stage_start::StartingStage {
            stage: config.pp_stage,
            txs: Vec::with_capacity(world_size),
            threads: Vec::with_capacity(world_size),
        };
        let (all_done_tx, done_rx) = std_mpsc::channel::<RankDone>();

        for rank in 0..world_size {
            let sess = sessions.remove(0);
            let tp_comm = tp_comms.remove(0);
            let send_comm = pp_send_comms.remove(0);
            let send_stream = pp_send_streams.remove(0);
            // Any local failure must also wake rank 0 waiting on an IB post.
            let recv_shared = ib_recv_shared.clone();
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<StageRankCmd>();
            let replies = RankReplies(rank, all_done_tx.clone());
            starting.txs.push(cmd_tx);

            let cfg_c = config.clone();
            let dspark_dir = dspark_dir.clone();
            let mcfg_c = model_cfg.clone();
            let plan_c = plan.clone();
            let peers_c = Arc::clone(&peers);
            let barrier_c = Arc::clone(&tp_barrier);
            let abort_c = Arc::clone(&graph_abort);
            let gate_c = Arc::clone(&gate);
            let init_tx_c = init_tx.clone();

            let h = thread::Builder::new()
                .name(format!("onecat-pp{}-r{rank}", config.pp_stage))
                .spawn(move || {
                    // Never enter a fixed-size initialization barrier on partial spawn.
                    if gate_c.wait().is_err() {
                        return;
                    }
                    stage_rank_worker_main(
                        rank,
                        world_size,
                        sess,
                        tp_comm,
                        send_comm,
                        send_stream,
                        recv_shared,
                        cfg_c,
                        dspark_dir,
                        mcfg_c,
                        plan_c,
                        peers_c,
                        barrier_c,
                        abort_c,
                        gate_c,
                        init_tx_c,
                        cmd_rx,
                        replies,
                    );
                })
                .inspect_err(|_| gate.abort("PP worker spawn failed"))
                .with_context(|| format!("failed to spawn PP stage rank {rank} thread"))?;
            starting.threads.push(h);
        }
        drop(init_tx);
        drop(all_done_tx);

        let mut reports = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let rep = init_rx
                .recv()
                .context("PP stage rank worker closed unexpectedly during init")
                .and_then(|report| report)
                .inspect_err(|cause| {
                    tracing::error!(pp_stage = config.pp_stage, error = %format_args!("{cause:#}"), "PP stage start failed; stopping its ranks");
                })?;
            reports.push(rep);
        }
        reports.sort_by_key(|r| r.rank);

        let mut recv_bytes_per_tok = 0usize;
        let mut recv_async_slot_bytes = 0usize;
        let ib_recv_worker = if config.pp_stage > 0 {
            let (ring_ptrs, full_ptr, slot_bytes, bpt) = reports[0]
                .recv_ring_info
                .take()
                .ok_or_else(|| anyhow::anyhow!("rank 0 missing PP recv ring info"))?;
            let recv_comm = pp_recv_comm.ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing pp_recv_comm", config.pp_stage)
            })?;
            let shared = ib_recv_shared.as_ref().ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing ib_recv_shared", config.pp_stage)
            })?;
            let bind_sess = if dev0 != 0 {
                Some(Session::new(dev0)?)
            } else {
                None
            };
            recv_bytes_per_tok = bpt;
            recv_async_slot_bytes = slot_bytes;
            Some(PpIbRecvWorker::spawn(
                config.pp_stage,
                bind_sess,
                recv_comm,
                pp_recv_stream,
                ring_ptrs,
                full_ptr,
                slot_bytes,
                0,
                Arc::clone(shared),
            )?)
        } else {
            drop(pp_recv_comm);
            drop(pp_recv_stream);
            None
        };

        let pread_h2d_s = reports
            .iter()
            .map(|r| r.timings.pread_h2d_s)
            .fold(0.0_f64, f64::max);
        let broadcast_s = reports
            .iter()
            .map(|r| r.timings.broadcast_s)
            .fold(0.0_f64, f64::max);
        let repack_s = reports
            .iter()
            .map(|r| r.timings.repack_s)
            .fold(0.0_f64, f64::max);
        let graph_s = reports.iter().map(|r| r.graph_s).fold(0.0_f64, f64::max);
        let total_file_bytes: u64 = reports.iter().map(|r| r.timings.file_bytes_read).sum();
        let usable_kv_blocks = reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16);
        let usable_gdn_slots = reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(plan.max_concurrency);
        let graph_max_kv_len = reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384);
        let captured_buckets = reports[0].captured_buckets.clone();
        let captured_verify_buckets = reports[0].captured_verify_buckets.clone();
        let captured_verify_shapes = reports[0].captured_verify_shapes.clone();
        let has_dspark = reports.iter().all(|r| r.has_dspark);

        Ok(Self {
            txs: std::mem::take(&mut starting.txs),
            gate,
            collector: Some(StageReplyCollector::new(done_rx, world_size)),
            ib_recv_worker,
            ib_recv_shared,
            recv_bytes_per_tok,
            recv_async_slot_bytes,
            next_step_seq: 0,
            next_async_recv_gen: 0,
            threads: std::mem::take(&mut starting.threads),
            #[cfg(feature = "pp-adaptive-b1")]
            paired_horizons: reports[0].paired_horizons,
            has_vision_tower: reports.iter().all(|r| r.has_vision_tower),
            report: StageReadyReport {
                c4_ready: reports.iter().all(|r| r.c4_ready),
                usable_kv_blocks,
                usable_gdn_slots,
                graph_max_kv_len,
                captured_buckets,
                captured_verify_buckets,
                captured_verify_shapes,
                has_dspark,
                boot_s,
                pread_h2d_s,
                broadcast_s,
                repack_s,
                graph_s,
                total_file_bytes,
            }
            .with_window_slots(reports.iter().map(|r| r.window_slots).min().unwrap_or(0)),
        })
    }

    #[cfg(any(feature = "pp-c1-timing", feature = "engram-early-anchor"))]
    pub(super) fn next_step_seq(&self) -> u64 {
        self.next_step_seq
    }

    pub(super) fn take_reply_collector(&mut self) -> Result<StageReplyCollector> {
        self.collector
            .take()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))
    }

    pub(super) fn ib_recv_shared(&self) -> Option<Arc<PpIbRecvShared>> {
        self.ib_recv_shared.clone()
    }

    pub(super) fn abort_ib_recv(&self, msg: &str) {
        if let Some(ref shared) = self.ib_recv_shared {
            shared.abort(msg);
        }
    }

    /// Non-blocking submission: immediately posts upstream IB `ncclRecv` onto `PpIbRecvWorker`
    /// (Stages `1..PP-1`) and enqueues the step across all local TP rank threads without blocking.
    pub(super) fn submit_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<u32> {
        self.submit_with(
            frame,
            #[cfg(feature = "engram-early-anchor")]
            false,
        )
    }

    pub(super) fn submit_with(
        &mut self,
        frame: Arc<PpWireFrame>,
        #[cfg(feature = "engram-early-anchor")] early: bool,
    ) -> Result<u32> {
        super::verify_contract::validate_frame(
            &frame,
            self.report.usable_gdn_slots,
            self.report.usable_kv_blocks,
        )?;
        // An optional recording can have failed on only some ranks. Reject
        // unadvertised base keys before the IB worker or any TP rank sees one.
        if frame.mode == super::wire::STEP_MODE_VERIFY6_DSPARK
            && let Some(b) = frame.step.graph_bucket
            && !self
                .report
                .captured_verify_shapes
                .contains(&(b, frame.step.input.max_q_len as usize))
        {
            bail!("PP verify graph not admitted on all local ranks");
        }
        let mb_id = frame.micro_batch_id;
        let step_seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.wrapping_add(1);
        let async_recv_gen = if let Some(ref recv_w) = self.ib_recv_worker {
            let (_, xfer_tokens, is_async) = resolve_step_graph_and_xfer(
                &frame,
                |b| self.report.captured_buckets.contains(&b),
                |vb, vk| self.report.captured_verify_shapes.contains(&(vb, vk)),
            );
            let nbytes = (xfer_tokens.max(0) as usize) * self.recv_bytes_per_tok;
            let use_async = is_async && nbytes > 0 && nbytes <= self.recv_async_slot_bytes;
            let agen = if use_async {
                let g = self.next_async_recv_gen;
                self.next_async_recv_gen = self.next_async_recv_gen.wrapping_add(1);
                Some(g)
            } else {
                None
            };
            recv_w.post_recv(
                step_seq,
                nbytes,
                agen,
                super::stream_prefill::is_rolling_block(&frame),
            )?;
            agen
        } else {
            None
        };
        for tx in &self.txs {
            tx.send(StageRankCmd::Step {
                #[cfg(feature = "engram-early-anchor")]
                early,
                step_seq,
                async_recv_gen,
                frame: Arc::clone(&frame),
            })
            .map_err(|_| {
                let reason = "PP stage rank thread disconnected";
                self.gate.abort(reason);
                self.abort_ib_recv(reason);
                anyhow::anyhow!(reason)
            })?;
        }
        Ok(mb_id)
    }

    pub(super) fn execute_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        let _ = self.submit_local_step(frame)?;
        self.collect_local_step()
    }

    pub(super) fn collect_local_step(&mut self) -> Result<StageStepReply> {
        self.collector
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))?
            .collect_next()
    }

    pub(super) fn shutdown(&mut self) {
        // Strict drop order: stop & join IB receiver thread FIRST while Rank 0's `d_pp_recv_ring`
        // and `d_pp_recv` VRAM buffers are still alive, then stop all TP rank worker threads!
        if let Some(mut recv_w) = self.ib_recv_worker.take() {
            recv_w.shutdown();
        }
        for tx in &self.txs {
            let _ = tx.send(StageRankCmd::Shutdown);
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for LocalPpStagePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_rank_worker_main(
    rank: usize,
    world_size: usize,
    sess: Session,
    tp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_send_stream: Option<Stream>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    config: EngineConfig,
    dspark_dir: Option<std::path::PathBuf>,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    peers: Arc<MlaPeers>,
    tp_barrier: Arc<Barrier>,
    graph_abort: Arc<AtomicBool>,
    gate: Arc<StepGate>,
    init_tx: std_mpsc::Sender<Result<StageRankInit>>,
    cmd_rx: std_mpsc::Receiver<StageRankCmd>,
    replies: RankReplies,
) {
    let init_res = stage_rank_init(
        rank,
        world_size,
        &sess,
        tp_comm.as_ref(),
        pp_send_comm,
        &config,
        dspark_dir.as_deref(),
        &model_cfg,
        &plan,
        &peers,
        &tp_barrier,
        &graph_abort,
    );
    let (mut runner, graph_cache, mut sampler_bufs, report) = match init_res {
        Ok(ok) => ok,
        Err(e) => {
            if let Some(ref shared) = ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    // All workers passed the final TP init vote. Even an event creation
    // failure or a closed init channel must participate in peer retirement.
    let retire = |graphs: GraphCache| {
        let _ = stream_sync(sess.compute_stream());
        drop(graphs);
        if plan.exl3_partition.is_some() {
            tp_barrier.wait();
        }
    };
    let mut async_state = match (|| -> Result<StageAsyncState> {
        let prefill_handoff = rank == 0 && prefill_handoff_enabled(&plan);
        Ok(StageAsyncState {
            prefill_handoff,
            full_send_done: (prefill_handoff && runner.is_first_stage())
                .then(|| Event::new(&sess, false))
                .transpose()?,
            full_send_pending: false,
            ev_prep_done: Event::new(&sess, false)?,
            ev_verify_done: Event::new(&sess, false)?,
            ev_vtoks_ready: Event::new(&sess, false)?,
            ev_compute_done: [Event::new(&sess, false)?, Event::new(&sess, false)?],
            ev_send_done: [Event::new(&sess, false)?, Event::new(&sess, false)?],
            ring_tracker: PpRingSlotTracker::default(),
            prep_pending: false,
            radix_replica: StageRadixReplica::default(),
            timings: timing::Timings::new(rank, config.pp_stage, &sess, &runner),
        })
    })() {
        Ok(st) => st,
        Err(e) => {
            if let Some(ref shared) = ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = init_tx.send(Err(e));
            retire(graph_cache);
            return;
        }
    };
    if init_tx.send(Ok(report)).is_err() {
        retire(graph_cache);
        return;
    }

    drop(init_tx);
    let stream = sess.compute_stream();
    let raw_send_stream = pp_send_stream.as_ref().map(Stream::raw);
    let vocab_size = model_cfg.vocab_size as i32;
    let mut failed = false;
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            StageRankCmd::Shutdown => break,
            // Keep rank 0's borrowed IB buffers alive but never use an aborted group again.
            StageRankCmd::Step { .. } if failed => continue,
            StageRankCmd::Step {
                #[cfg(feature = "engram-early-anchor")]
                early,
                step_seq,
                async_recv_gen,
                frame,
            } => {
                let res = execute_pp_rank_step(
                    rank,
                    world_size,
                    &sess,
                    tp_comm.as_ref(),
                    &mut runner,
                    &graph_cache,
                    &mut sampler_bufs,
                    &mut async_state,
                    &gate,
                    #[cfg(feature = "engram-early-anchor")]
                    (early && rank == 0).then_some(&replies.1),
                    step_seq,
                    async_recv_gen,
                    ib_recv_shared.as_deref(),
                    &frame,
                    vocab_size,
                    stream,
                    raw_send_stream,
                );
                async_state.timings.finish(res.is_ok());
                if let Err(e) = &res {
                    let reason = format!("rank {rank}, step {step_seq}: {e:#}");
                    gate.abort(&reason);
                    // A peer can already be waiting in the failed step's collective.
                    if let Some(comm) = tp_comm.as_ref()
                        && let Err(error) = onecat_ops::comm::abort(comm)
                    {
                        tracing::error!(rank, %error, "PP TP group abort failed");
                    }
                    if let Some(shared) = &ib_recv_shared {
                        shared.abort(&reason);
                    }
                }
                failed = res.is_err();
                if replies.1.send(RankDone::Step(rank, res)).is_err() {
                    failed = true;
                    gate.abort("PP reply collector closed");
                }
            }
        }
    }
    retire(graph_cache);
    if let Some(s) = raw_send_stream
        && stream_sync(s).is_ok()
    {
        async_state.timings.drained();
    }
    drop(pp_send_stream);
}

#[cfg(test)]
#[path = "stage_reply_tests.rs"]
mod reply_tests;

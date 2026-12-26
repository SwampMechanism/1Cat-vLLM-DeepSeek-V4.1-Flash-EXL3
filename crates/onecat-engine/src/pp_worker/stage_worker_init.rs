// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::stage_worker::timing::GraphProfiles;
use anyhow::{Context, Result, ensure};
use onecat_models::deepseek_v41::{
    DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K, MlaPeers, PipelineStageConfig, PpForwardOptions,
};
use onecat_models::pp_timing::LayerTimer;
use onecat_models::{DeepseekV41Rank, ModelRunner};
use onecat_ops::{Comm, GraphCache, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, WeightArena};
use tracing::{info, warn};

use super::RankCacheEvictor;
use super::adaptive_verify::{
    B1_SHORT_K, SAMPLED_HORIZONS, add_b1_shape, sampled_verify_graph_key, stage_verify_shapes,
    verify_graph_key,
};
use super::decode_b1::{HORIZONS, TARGET, key as decode_key};
use super::stage_worker::{PinnedI32Buf, StageRankInit, StageSamplerBufs};
use super::wire::VERIFY_BATCH_BUCKETS;

pub(super) fn locate_dspark_dir(pack_dir: &std::path::Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = explicit {
        if dir.join("rank0.1cw").is_file() {
            return Some(dir);
        }
        warn!(
            dir = %dir.display(),
            "ONECAT_DSPARK_DIR does not contain rank0.1cw; falling back to relative DSpark paths"
        );
    }
    let mut dirs = vec![pack_dir.join("dspark"), pack_dir.join("dsv41_dspark")];
    if let Some(parent) = pack_dir.parent() {
        dirs.push(parent.join("dspark"));
        dirs.push(parent.join("dsv41_dspark"));
    }
    dirs.into_iter().find(|d| d.join("rank0.1cw").is_file())
}

struct TpInit<'a> {
    barrier: &'a Barrier,
    abort: &'a AtomicBool,
}

impl TpInit<'_> {
    fn all(&self, ready: bool) -> bool {
        if !ready {
            self.abort.store(true, Ordering::Release);
        }
        self.barrier.wait();
        let ok = !self.abort.load(Ordering::Acquire);
        // Every rank must read this vote before a reset or the next phase's first write.
        let leader = self.barrier.wait().is_leader();
        if !ok {
            if leader {
                self.abort.store(false, Ordering::Release);
            }
            self.barrier.wait();
        }
        ok
    }

    fn staged(&self, broadcast: Option<bool>) -> bool {
        self.all(broadcast == Some(true)) || self.all(broadcast == Some(false))
    }

    fn check<T>(&self, local: Result<T>) -> Result<T> {
        let ok = self.all(local.is_ok());
        let value = local?;
        ensure!(ok, "peer TP rank failed during PP stage initialization");
        Ok(value)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    pp_send_comm: Option<Comm>,
    config: &EngineConfig,
    dspark_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    peers: &MlaPeers,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
) -> Result<(DeepseekV41Rank, GraphCache, StageSamplerBufs, StageRankInit)> {
    let tp = TpInit {
        barrier: tp_barrier,
        abort: graph_abort,
    };
    tp.check(sess.bind_thread().context("binding PP rank thread"))?;
    // Resolve GEMM code before weight allocation and, crucially, outside capture.
    tp.check(
        onecat_ops::linear::load_gemm_code(sess, sess.compute_stream())
            .context("preloading PP GEMM code"),
    )?;
    let local_p2p = world_size == 1 || tp_comm.is_some_and(Comm::has_nvlink_p2p);
    let have_p2p = tp.all(local_p2p);
    ensure!(
        have_p2p || tp.all(!local_p2p),
        "inconsistent P2P connectivity across local TP ranks"
    );
    ensure!(
        plan.exl3_partition.is_none() || (have_p2p && world_size == 4),
        "TP4 striped MLA requires peer access on every rank, including eager mode"
    );
    let enable_graphs = plan.enable_cudagraph && have_p2p;
    if plan.enable_cudagraph && !have_p2p {
        ensure!(
            !config.strict_plan,
            "PP CUDA Graphs require full TP P2P connectivity"
        );
        if rank == 0 {
            warn!(
                pp_stage = config.pp_stage,
                "TP P2P unavailable; using eager PP execution"
            );
        }
    }
    let load_opts = LoadOptions {
        loader_threads: config.loader_threads,
        ring_slots: 4,
        chunk_bytes: 16 * 1024 * 1024,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
    };
    let _evictor = RankCacheEvictor::maybe_start(&config.pack_dir, rank, world_size);
    let arena = tp.check(WeightArena::load_rank_coordinated(
        sess,
        tp_comm,
        &config.pack_dir,
        rank,
        world_size,
        &load_opts,
        |vote| tp.staged(vote),
    ))?;
    drop(_evictor);
    let timings = arena.timings.clone();

    let pp_cfg = PipelineStageConfig {
        pp_recv_comm: None,
        pp_send_comm,
        pp_recv_peer: 0,
        pp_send_peer: 1,
        pp_stage: config.pp_stage,
        pp_size: config.pp_size,
    };
    let mut runner = tp.check(DeepseekV41Rank::new_with_pp(
        sess,
        arena,
        model_cfg,
        plan,
        rank,
        Some(pp_cfg),
    ))?;
    // External PP I/O: local stage forward executes inside CUDA Graphs while IB send/recv stays outside!
    runner.set_pp_external_io(true);
    if let Some(partition) = &plan.exl3_partition {
        // Bind once before draft setup, warmup or capture. Each check includes
        // a host rendezvous; no rank consumes partially published addresses.
        tp.check(runner.publish_mla(peers, tp_comm))?;
        tp.check(runner.bind_mla(peers))?;
        let expected = DeepseekV41Rank::exl3_boundary_bytes(partition.split);
        let actual = if config.pp_stage == 0 {
            runner.pp_send_nbytes(1)
        } else {
            runner.pp_recv_bytes_per_token()
        };
        ensure!(
            tp.all(actual == expected),
            "PP payload disagrees with EXL3 admission: rank {rank} has {actual} bytes/token, expected {expected}"
        );
    }

    // Run after peer binding and before any warmup. Every local TP rank must
    // vote on the same collective path, including ranks that cannot use it.
    tp.check(runner.configure_mla_collectives(sess, tp_comm, |local| tp.all(local)))?;

    // Draft and verify must not mix P2P-LL top1x with the AllGather fallback across ranks.
    if have_p2p {
        let ready = tp.check(runner.ensure_lm_head_p2p_ll_ready(tp_comm))?;
        ensure!(
            tp.all(ready) || tp.all(!ready),
            "inconsistent TP P2P-LL readiness"
        );
    }

    let stream = sess.compute_stream();
    let enable_dspark_cfg = config.mtp_steps > 0;
    // Vote on ordinary captures independently of DSpark, verify features and
    // the short-graph MoE tuning. Never change the runner's K5/K6 decisions.
    let decode_layout = plan
        .exl3_partition
        .as_ref()
        .is_some_and(|p| !p.ep && p.split == 20)
        && plan.kv_codec == onecat_plan::KvCodecKind::Fp16;
    let request_decode = TARGET && enable_graphs && decode_layout;
    let decode_plan = if request_decode && plan.graph_buckets.contains(&1) {
        let owner = cfg!(feature = "pp-target12-owner");
        runner.preflight_b1_decode(tp_comm, stream, owner, |ok| tp.all(ok))
    } else {
        None
    };
    let bounded = cfg!(feature = "pp-verify-horizons")
        && enable_graphs
        && enable_dspark_cfg
        && tp.all(runner.can_bound_sampled_verify())
        && (!cfg!(feature = "pp-yield-b1")
            || (plan.spec_dynamic && decode_layout && tp.all(runner.can_capture_short_decode())));
    if cfg!(feature = "pp-compact-verify") && config.pp_stage == 1 {
        // Stage TP uses create_local_p2p, never an inter-stage NCCL comm.
        // Freeze one vote for warmup, capture and optional profiling graphs.
        let compact = runner.configure_compact_verify(|ready| tp.all(bounded && ready));
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage,
                compact, "PP FP32 verify scoring"
            );
        }
    }
    if (cfg!(feature = "pp-owner-c1") && config.pp_stage == 1)
        || (cfg!(feature = "pp-owner-c2") && config.pp_stage == 0)
    {
        // Preflight the actual TP communicator and capture stream before any
        // warmup. Even a local failure must reach the same stage-wide vote.
        let owner = runner.configure_owner_verify(
            tp_comm.filter(|_| bounded),
            stream,
            SAMPLED_HORIZONS,
            |ready| tp.all(ready),
        );
        if rank == 0 {
            info!(pp_stage = config.pp_stage, owner, "PP owner verify scoring");
        }
    }
    let adaptive_b1 = cfg!(feature = "pp-adaptive-b1")
        && bounded
        && plan.spec_dynamic
        && plan.exl3_partition.is_some()
        && plan.mtp_steps == DSPARK_BLOCK_SIZE;
    let mut verify_shapes =
        stage_verify_shapes(plan.pp_size, plan.max_concurrency, plan.spec_dynamic);
    let extra_b1 = add_b1_shape(&mut verify_shapes, adaptive_b1);
    if let Some(dspark_dir) = dspark_dir {
        let loaded = tp.check(runner.load_dspark_coordinated(
            sess,
            tp_comm,
            dspark_dir,
            config.loader_threads,
            |vote| tp.staged(vote),
        ))?;
        ensure!(
            tp.all(loaded),
            "DSpark not loaded on all final-stage TP ranks"
        );
        let mut ctx_buckets: Vec<_> = verify_shapes
            .iter()
            .filter(|(b, _)| *b <= plan.max_concurrency)
            .map(|(b, k)| b * k)
            .collect();
        ctx_buckets.sort_unstable();
        ctx_buckets.dedup();
        let mut buckets: Vec<_> = VERIFY_BATCH_BUCKETS
            .into_iter()
            .filter(|&b| b <= plan.max_concurrency)
            .collect();
        if plan.pp_size == 2 && plan.max_concurrency >= 3 {
            buckets.insert(2, 3);
        }
        let draft_buckets = if enable_graphs {
            let result = tp.check(runner.capture_dspark_draft_graphs(
                sess,
                tp_comm,
                &buckets,
                &ctx_buckets,
                |ok| tp.all(ok),
                stream,
            ));
            // Never advertise a partial graph as successful. In particular a
            // failed warmup is not recoverable just by retrying the same kernel.
            result.context(
                "DSpark CUDA graphs failed; restart both stages with --no-cudagraph for diagnosis",
            )?
        } else {
            ctx_buckets.clear();
            Vec::new()
        };
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage,
                dir = %dspark_dir.display(),
                draft_buckets = ?draft_buckets,
                context_buckets = ?ctx_buckets,
                "DSpark5 speculative drafter ready on final PP stage"
            );
        }
    }

    let mut graph_cache = tp.check(GraphCache::new(sess).context("creating PP graph cache"))?;
    let max_batch = plan
        .graph_buckets
        .iter()
        .copied()
        .max()
        .unwrap_or(plan.max_concurrency)
        .max(plan.max_concurrency)
        .max(1);
    let max_out_tokens = (max_batch * DSPARK_VERIFY_K).max(64);
    let mut sampler_bufs = StageSamplerBufs {
        profiles: GraphProfiles::default(),
        #[cfg(feature = "pp-greedy-next")]
        greedy_limit: None,
        #[cfg(feature = "pp-sparse-q")]
        group_draft: tp.check(super::group_draft::Scratch::new(sess, stream))?,
        #[cfg(feature = "pp-proposal-shadow")]
        proposals: super::proposal_shadow::Shadow::new(
            rank == 0 && world_size == 4 && runner.is_last_stage() && runner.has_dspark(),
        ),
        sampled_horizons: &[],
        sampled_k5_horizons: &[],
        short_decode_ready: false,
        local_verify_ready: false,
        d_out_tokens: tp.check(
            sess.alloc_zeroed(max_out_tokens * 4, stream)
                .context("allocating PP output tokens"),
        )?,
        h_out_tokens: tp.check(PinnedI32Buf::new_zeroed(max_out_tokens))?,
    };

    // Never enter a TP warmup or start recording if a peer failed the preceding phase.
    let t_graph = Instant::now();
    let capture = |runner: &mut DeepseekV41Rank,
                   key: u64,
                   prepared,
                   horizon: Option<i32>,
                   markers: Option<&mut LayerTimer>|
     -> Result<bool> {
        let mut dims: onecat_models::GraphCaptureDims =
            tp.check(prepared).context("preparing PP graph capture")?;
        if let Some(h) = horizon {
            // Keep max_blocks_per_seq at the allocated graph stride.
            dims.max_kv_len = h;
        }
        let forward = |runner: &mut DeepseekV41Rank, layers: Option<&mut LayerTimer>| {
            let ordinary = horizon.is_some_and(|h| key == decode_key(h));
            let bounded_decode = decode_plan.filter(|_| ordinary);
            let options = PpForwardOptions {
                layers,
                logits_only: horizon.is_some() && bounded_decode.is_none(),
                short_decode: ordinary && bounded_decode.is_none(),
                bounded_decode,
                ..Default::default()
            };
            runner
                .forward_prepared_pp(sess, tp_comm, dims, None, None, stream, options)
                .map(|_| ())
        };
        tp.check(forward(runner, None))
            .context("warming up PP graph capture")?;
        tp.check(stream_sync(stream).context("synchronizing PP graph warmup"))?;

        let started = graph_cache.begin_capture(stream);
        let all_started = tp.all(started.is_ok());
        let result = match started {
            Err(e) => Err(e.into()),
            Ok(()) => {
                let forward = if all_started {
                    forward(runner, markers)
                } else {
                    Ok(())
                };
                // End even a failed or peer-aborted recording before propagating either error.
                let end = graph_cache.end_capture(key, stream);
                forward.and(end.context("ending PP graph capture"))
            }
        };
        if let Err(e) = tp.check(result) {
            if config.strict_plan {
                return Err(e).with_context(|| format!("capturing PP graph {key} on rank {rank}"));
            }
            if let Some(h) = horizon {
                // Optional keys never enter the base-key lookup. Only an
                // all-rank successful prefix can be considered at replay.
                tp.check(stream_sync(stream).context("draining failed optional capture"))?;
                warn!(pp_stage = config.pp_stage, rank, horizon = h, error = %e,
                    "PP optional capture failed; retaining previously captured graphs");
                return Ok(false);
            }
            warn!(
                pp_stage = config.pp_stage,
                rank,
                key,
                error = %e,
                "PP graph capture failed; using eager decode and verify on all local ranks"
            );
            return Ok(false);
        }
        runner.note_b1_graph_captured(key);
        Ok(true)
    };

    let mut capture_failed = false;
    let mut captured_buckets = Vec::new();
    if enable_graphs {
        for &bucket in &plan.graph_buckets {
            let prepared = runner.prepare_graph_capture(sess, bucket, stream);
            if !capture(&mut runner, bucket as u64, prepared, None, None)? {
                capture_failed = true;
                break;
            }
            captured_buckets.push(bucket);
        }
    }

    // Capture DSpark5 verify CUDA Graphs across all Track A Fixed-K (vk=6) and Track B #1690
    // adaptive shapes (`C=1,2,4,8,16`, micro-batch sizes `1,2,4,8`) in lockstep across all stages.
    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if enable_graphs && enable_dspark_cfg && !capture_failed {
        for &(vb, vk) in &verify_shapes {
            if !tp.all(vb <= runner.max_batch_cap()) {
                continue;
            }
            let prepared = runner.prepare_verify_capture(sess, vb, vk, stream);
            let captured = capture(&mut runner, verify_graph_key(vb, vk), prepared, None, None);
            runner.end_verify_capture();
            if !captured? {
                if extra_b1 && (vb, vk) == (1, B1_SHORT_K) {
                    // Appended after all required graphs. Do not advertise a
                    // partial extra key, or discard the ordinary K6 path.
                    tp.check(stream_sync(stream).context("draining optional B1 capture"))?;
                    break;
                }
                capture_failed = true;
                break;
            }
            captured_verify_shapes.push((vb, vk));
            if vk == DSPARK_VERIFY_K {
                captured_verify_buckets.push(vb);
            }
        }
    }
    // Preserve the entire K6 prefix first. K5 is a subset of it, never a
    // replacement. end_capture may leave a key on just one TP rank, so only
    // publish voted prefixes. The wire still transfers exactly verify_k rows.
    if bounded && !capture_failed && captured_verify_shapes.contains(&(1, DSPARK_VERIFY_K)) {
        for verify_k in [DSPARK_VERIFY_K, B1_SHORT_K] {
            let horizons = if verify_k == DSPARK_VERIFY_K {
                SAMPLED_HORIZONS
            } else if adaptive_b1 && captured_verify_shapes.contains(&(1, B1_SHORT_K)) {
                super::adaptive_verify::k5_targets(sampler_bufs.sampled_horizons)
            } else {
                break;
            };
            let mut prefix = 0;
            for &h in horizons {
                let key = sampled_verify_graph_key(h, verify_k);
                let prepared = runner.prepare_verify_capture(sess, 1, verify_k, stream);
                let captured = capture(&mut runner, key, prepared, Some(h), None);
                runner.end_verify_capture();
                if !captured? {
                    break;
                }
                ensure!(
                    tp.all(graph_cache.has(key)),
                    "missing sampled graph on PP peer"
                );
                prefix += 1;
            }
            if verify_k == DSPARK_VERIFY_K {
                sampler_bufs.sampled_horizons = &horizons[..prefix];
            } else {
                sampler_bufs.sampled_k5_horizons = &horizons[..prefix];
            }
        }
    }
    // A physical pair is always a logits-only target. Its two logical rows
    // still require the same B1 K5/K6 capabilities on both PP endpoints.
    let mut c4_ready = false;
    if cfg!(feature = "pp-c4-target")
        && adaptive_b1
        && !capture_failed
        && plan.max_concurrency == 4
        && plan.pp_size == 2
        && world_size == 4
        && [5, 6]
            .iter()
            .all(|&k| captured_verify_shapes.contains(&(2, k)))
        && super::paired_rows::TIERS
            .iter()
            .all(|h| sampler_bufs.sampled_k5_horizons.contains(h))
    {
        'pairs: for k in [5, 6] {
            for h in super::paired_rows::TIERS {
                let key = super::paired_rows::key(h, k);
                let prepared = runner.prepare_verify_capture(sess, 2, k, stream);
                let ok = capture(&mut runner, key, prepared, Some(h), None);
                runner.end_verify_capture();
                if !ok? || !tp.all(graph_cache.has(key)) {
                    break 'pairs;
                }
            }
            c4_ready = k == 6;
        }
        if c4_ready {
            info!(
                pp_stage = config.pp_stage,
                rank, "C4 isolated target graphs ready"
            );
        }
    }
    // Instrumented replays never replace normal graphs. Record timestamps on
    // rank zero only, and only install shadows for fully qualified shapes.
    if cfg!(feature = "pp-graph-profile") && !capture_failed {
        let (start, end) = runner.stage_layer_range();
        for (vk, horizons) in [
            (DSPARK_VERIFY_K, sampler_bufs.sampled_horizons),
            (B1_SHORT_K, sampler_bufs.sampled_k5_horizons),
        ] {
            for &h in horizons {
                let key = sampled_verify_graph_key(h, vk);
                let shadow = GraphProfiles::key(key);
                let markers = (rank == 0)
                    .then(|| LayerTimer::new(sess, end - start))
                    .transpose();
                if !tp.all(markers.is_ok()) {
                    warn!(rank, vk, h, "skipping optional graph timing: no event bank");
                    break;
                }
                let mut markers = markers?;
                let prepared = runner.prepare_verify_capture(sess, 1, vk, stream);
                let captured = capture(&mut runner, shadow, prepared, Some(h), markers.as_mut());
                runner.end_verify_capture();
                if !captured? || !tp.all(graph_cache.has(shadow)) {
                    break;
                }
                if let Some(bank) = markers {
                    sampler_bufs.profiles.install(key, bank);
                }
            }
        }
    }
    // Capture AFTER all pre-existing graphs, including the verify timer shadows.
    // Each TP group can independently fall back to its original bucket-1 graph:
    // the PP payload, peer transfer and sampler contract are unchanged.
    let legacy_short = !TARGET
        && cfg!(feature = "pp-decode-b1")
        && bounded
        && decode_layout
        && tp.all(runner.can_capture_short_decode());
    if !capture_failed && captured_buckets.contains(&1) && (decode_plan.is_some() || legacy_short) {
        // A partially installed key is not sufficient: publish the set only
        // if every rank captured every tier. Otherwise use the base graph.
        let mut ready = true;
        for &h in HORIZONS {
            let prepared = runner.prepare_graph_capture(sess, 1, stream);
            if !capture(&mut runner, decode_key(h), prepared, Some(h), None)?
                || !tp.all(graph_cache.has(decode_key(h)))
            {
                ready = false;
                break;
            }
        }
        sampler_bufs.short_decode_ready = ready;
        if rank == 0 {
            info!(pp_stage=config.pp_stage, ready, horizons=?HORIZONS, ?decode_plan,
                "PP ordinary B1 decode graphs");
        }
    }
    if rank == 0 && TARGET && !sampler_bufs.short_decode_ready {
        warn!(
            pp_stage = config.pp_stage,
            "PP bounded B1 decode unavailable; using base path"
        );
    }
    // Only the C2 stages below the split can reduce the physical stride
    // without crossing the 8192-column scoring threshold. PP1 keeps its
    // normal graph. Require the vote for BOTH widths before switching any.
    if cfg!(feature = "pp-local-b1")
        && config.pp_stage == 0
        && plan.pp_size == 2
        && bounded
        && adaptive_b1
        && !capture_failed
        && world_size == 4
        && plan
            .exl3_partition
            .as_ref()
            .is_some_and(|p| !p.ep && p.split == 20)
        && sampler_bufs.sampled_k5_horizons.contains(&8192)
    {
        let h = super::adaptive_verify::LOCAL_VERIFY;
        let mut ready = true;
        for k in [DSPARK_VERIFY_K, B1_SHORT_K] {
            let key = sampled_verify_graph_key(h, k);
            let prepared = runner.prepare_verify_capture(sess, 1, k, stream);
            let captured = capture(&mut runner, key, prepared, Some(h), None);
            runner.end_verify_capture();
            if !captured? || !tp.all(graph_cache.has(key)) {
                ready = false;
                break;
            }
        }
        sampler_bufs.local_verify_ready = ready;
        info!(
            pp_stage = config.pp_stage,
            rank, ready, h, "PP local verify graphs"
        );
    }
    if rank == 0 && cfg!(feature = "pp-verify-horizons") {
        info!(pp_stage = config.pp_stage, horizons = ?sampler_bufs.sampled_horizons,
            k5_horizons = ?sampler_bufs.sampled_k5_horizons,
            "PP sampled verify graphs (B1, logits only)");
    }
    if capture_failed {
        // end_capture can install a partial graph even when forward failed. Rank workers
        // query the cache directly, so clearing only the advertised lists is insufficient.
        tp.check(stream_sync(stream).context("draining PP stream after capture failure"))?;
        graph_cache = tp.check(GraphCache::new(sess).context("resetting PP graph cache"))?;
        captured_buckets.clear();
        captured_verify_buckets.clear();
        captured_verify_shapes.clear();
    }
    let cache_ready = captured_buckets.iter().all(|&b| graph_cache.has(b as u64))
        && captured_verify_shapes
            .iter()
            .all(|&(b, k)| graph_cache.has(verify_graph_key(b, k)));
    ensure!(tp.all(cache_ready), "missing captured graph on a PP rank");
    #[cfg(feature = "pp-greedy-next")]
    if tp.all(
        decode_layout
            && plan.mtp_steps == DSPARK_BLOCK_SIZE
            && runner.has_dspark()
            && captured_verify_shapes.contains(&(1, DSPARK_VERIFY_K)),
    ) {
        sampler_bufs.greedy_limit =
            tp.check(runner.capture_dspark_greedy_next(sess, tp_comm, |ok| tp.all(ok), stream))?;
    }
    if !capture_failed {
        runner.report_b1_graphs();
    }
    let graph_s = t_graph.elapsed().as_secs_f64();

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        let (ring_ptrs, full_ptr, slot_bytes) = runner.pp_recv_ring_ptrs();
        Some((
            ring_ptrs,
            full_ptr,
            slot_bytes,
            runner.pp_recv_bytes_per_token(),
        ))
    } else {
        None
    };

    let report = StageRankInit {
        c4_ready,
        rank,
        timings,
        graph_s,
        captured_buckets,
        captured_verify_buckets,
        captured_verify_shapes,
        #[cfg(feature = "pp-adaptive-b1")]
        paired_horizons: sampler_bufs.sampled_k5_horizons,
        has_dspark: runner.has_dspark(),
        has_vision_tower: runner.has_vision_tower(),
        usable_kv_blocks: runner.usable_kv_blocks(),
        window_slots: runner.mla_window_slots(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
    };
    Ok((runner, graph_cache, sampler_bufs, report))
}

#[test]
fn owner_preflight_one_rank_declines_without_poisoning_next_phase() {
    let tp = TpInit {
        barrier: &Barrier::new(4),
        abort: &AtomicBool::new(false),
    };
    std::thread::scope(|scope| {
        let tp = &tp;
        for rank in 0..4 {
            scope.spawn(move || {
                let owner = tp.all(rank != 2);
                let next_phase = tp.all(true);
                assert!(!owner);
                assert!(next_phase);
            });
        }
    });
}

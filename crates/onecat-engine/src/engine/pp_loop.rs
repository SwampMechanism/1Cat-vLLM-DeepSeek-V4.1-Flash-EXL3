// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Multi-Node Pipeline-Parallel Coordinator Scheduler Loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use tracing::error;

use crate::pp_worker::{PpCoordinator, PpStepResult, PpStepWire};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};
use crate::tokenizer::OnecatTokenizer;

use super::pd_api::{flush_newly_held_prefills, handle_pp_control_cmd};
use super::single_node_control::CoordinatorExitGuard;
use super::types::take_control_cmd;
use super::{SharedState, update_stats};

pub(super) fn pp_coordinator_loop(
    mut scheduler: ContinuousScheduler,
    shared: Arc<SharedState>,
    tokenizer: Arc<OnecatTokenizer>,
    mut pp_coord: PpCoordinator,
    captured_buckets: Vec<usize>,
    graph_max_kv_len: i32,
    mtp_steps: usize,
) {
    let exit_guard = CoordinatorExitGuard::new(&shared);
    let mut failed = false;
    let mut last_pd_sweep = Instant::now();
    let vocab_size = pp_coord.vocab_size();
    let mut total_prompt_tokens = 0u64;
    let mut total_completion_tokens = 0u64;
    let mut last_prefill_tps = 0.0f64;
    let mut last_decode_tps = 0.0f64;
    let mut mtp_rounds = 0u64;
    let mut mtp_accepted_tokens = 0u64;
    let mut spec_telemetry = super::telemetry::SpecTelemetryStats::default();

    loop {
        while let Some(cmd) = take_control_cmd(&shared) {
            #[cfg(feature = "pp-tail-shadow")]
            scheduler.discard_private_tail();
            handle_pp_control_cmd(cmd, &mut scheduler, &mut pp_coord, &tokenizer);
        }
        if last_pd_sweep.elapsed() >= Duration::from_secs(1) {
            last_pd_sweep = Instant::now();
            if scheduler.pd_expire_stale_holds(Duration::from_secs(120)) > 0 {
                for slot in scheduler.take_released_gdn_slots() {
                    pp_coord.release_finished_slot(slot);
                }
            }
        }
        {
            let mut inc = shared.incoming.lock();
            if inc.is_empty()
                && !scheduler.has_work()
                && !shared.has_control.load(Ordering::Acquire)
            {
                if shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                shared.wake.wait_for(&mut inc, Duration::from_millis(5));
                if shared.shutdown.load(Ordering::Acquire) && inc.is_empty() {
                    break;
                }
            }
            // Match submit::enqueue_if_accepting under the same lock. Otherwise
            // the last arrival stays charged after the PP scheduler admits it.
            shared.has_incoming.store(false, Ordering::Release);
            shared.incoming_reqs.store(0, Ordering::Release);
            for req in inc.drain(..) {
                scheduler.enqueue(req);
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }

        let Some(work) = scheduler.schedule_next() else {
            if scheduler.running_count() == 0 && scheduler.waiting_count() > 0 {
                let _ = scheduler.reject_unadmittable_waiting();
            }
            for slot in scheduler.take_released_gdn_slots() {
                pp_coord.release_finished_slot(slot);
            }
            update_stats(
                &shared,
                &scheduler,
                total_prompt_tokens,
                total_completion_tokens,
                last_prefill_tps,
                last_decode_tps,
                mtp_steps,
                mtp_rounds,
                mtp_accepted_tokens,
                &spec_telemetry,
                true,
            );
            continue;
        };

        let ScheduledWork::Standard(mut scheduled) = work else {
            error!("MTP round scheduled unexpectedly on PP coordinator");
            failed = true;
            break;
        };

        // Release speculative histories before slot reuse, including when a
        // cancellation and a new admission happen in the same scheduling turn.
        for slot in scheduled.released_gdn_slots.drain(..) {
            pp_coord.release_finished_slot(slot);
        }
        let make_wire = |scheduled: &ScheduledStep| {
            let graph_bucket = if scheduled.input.is_pure_decode
                && scheduled.input.max_kv_len <= graph_max_kv_len
            {
                let b = scheduled.input.num_seqs as usize;
                captured_buckets.iter().copied().find(|&cap| cap >= b)
            } else {
                None
            };

            let temperatures: Vec<f32> = scheduled
                .seqs
                .iter()
                .map(|s| s.sampling.temperature)
                .collect();
            let top_ps: Vec<f32> = scheduled.seqs.iter().map(|s| s.sampling.top_p).collect();
            let top_ks: Vec<i32> = scheduled.seqs.iter().map(|s| s.sampling.top_k).collect();
            let min_ps: Vec<f32> = scheduled.seqs.iter().map(|s| s.sampling.min_p).collect();
            let repetition_penalties: Vec<f32> = scheduled
                .seqs
                .iter()
                .map(|s| s.sampling.repetition_penalty)
                .collect();
            let presence_penalties: Vec<f32> = scheduled
                .seqs
                .iter()
                .map(|s| s.sampling.presence_penalty)
                .collect();
            let frequency_penalties: Vec<f32> = scheduled
                .seqs
                .iter()
                .map(|s| s.sampling.frequency_penalty)
                .collect();
            let all_greedy = scheduled.seqs.iter().all(|s| s.sampling.is_greedy());
            let seeds = scheduled.seqs.iter().map(|s| s.seed).collect();

            let any_logit_bias = scheduled
                .seqs
                .iter()
                .any(|s| s.produces_output && !s.sampling.logit_bias.is_empty());
            let logit_bias = if any_logit_bias {
                scheduled
                    .seqs
                    .iter()
                    .map(|s| {
                        if s.produces_output {
                            s.sampling.logit_bias.clone()
                        } else {
                            Vec::new()
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let any_token_mask_provider = scheduled.seqs.iter().any(|s| s.token_mask.is_some());
            let token_mask_bitmasks = if any_token_mask_provider {
                let mut any_active = false;
                let mut masks = Vec::with_capacity(scheduled.seqs.len());
                for s in &scheduled.seqs {
                    if s.produces_output
                        && let Some(ref provider) = s.token_mask
                        && let Some(bits) =
                            provider.allowed_token_bitmask(&s.generated_prefix, vocab_size)
                    {
                        any_active = true;
                        masks.push(Some(bits));
                    } else {
                        masks.push(None);
                    }
                }
                if any_active { masks } else { Vec::new() }
            } else {
                Vec::new()
            };

            let any_logprobs = scheduled
                .seqs
                .iter()
                .any(|s| s.produces_output && (s.sampling.logprobs || s.sampling.top_logprobs > 0));
            let (want_logprobs, top_logprobs) = if any_logprobs {
                let want = scheduled
                    .seqs
                    .iter()
                    .map(|s| {
                        s.produces_output && (s.sampling.logprobs || s.sampling.top_logprobs > 0)
                    })
                    .collect();
                let tops = scheduled
                    .seqs
                    .iter()
                    .map(|s| {
                        if s.produces_output {
                            s.sampling.top_logprobs
                        } else {
                            0
                        }
                    })
                    .collect();
                (want, tops)
            } else {
                (Vec::new(), Vec::new())
            };

            let allow_dspark = !any_token_mask_provider && !any_logprobs;

            let wire = PpStepWire {
                input: scheduled.input.clone(),
                restore_gdn_copies: scheduled.restore_gdn_copies.clone(),
                save_gdn_copies: scheduled.save_gdn_copies.clone(),
                graph_bucket,
                temperatures,
                top_ps,
                top_ks,
                min_ps,
                repetition_penalties,
                presence_penalties,
                frequency_penalties,
                penalty_csr: scheduled.penalty_csr.clone(),
                logit_bias,
                token_mask_bitmasks,
                want_logprobs,
                top_logprobs,
                all_greedy,
                seeds,
                step_offset: 0,
            }
            .for_output_rows(scheduled.seqs.iter().map(|s| s.produces_output));
            (wire, allow_dspark)
        };

        if pp_coord.can_stream_prompt() && scheduler.pp_can_look_ahead(&scheduled) {
            let result = pp_coord.stream_prefill(
                scheduled,
                &mut scheduler,
                &tokenizer,
                |step| make_wire(step).0,
                || {
                    shared.shutdown.load(Ordering::Acquire)
                        || shared.has_incoming.load(Ordering::Acquire)
                        || shared.has_control.load(Ordering::Acquire)
                },
                |sched, tokens, seconds, verified| {
                    shared.record_progress(true);
                    if let Some((cs, tail, latency)) = verified {
                        // The exposed tail is for non-overlapping accounting,
                        // not throughput: delivery waited for the full reply.
                        if !latency.is_zero() && cs.decode_tokens > 0 {
                            last_decode_tps = cs.decode_tokens as f64 / latency.as_secs_f64();
                        }
                        total_completion_tokens += cs.decode_tokens as u64;
                        mtp_rounds += cs.mtp_rounds as u64;
                        mtp_accepted_tokens += cs.mtp_accepted_tokens as u64;
                        spec_telemetry.record_spec_batch(
                            cs.mtp_rounds,
                            cs.mtp_draft_proposed,
                            cs.mtp_rounds,
                            cs.mtp_draft_proposed,
                            cs.mtp_draft_accepted,
                            cs.mtp_draft_delivered,
                            cs.mtp_verified_tokens,
                            cs.mtp_accepted_tokens,
                            tail.as_micros() as u64,
                        );
                    }
                    total_prompt_tokens += tokens as u64;
                    if seconds > 0.0 {
                        last_prefill_tps = tokens as f64 / seconds;
                    }
                    update_stats(
                        &shared,
                        sched,
                        total_prompt_tokens,
                        total_completion_tokens,
                        last_prefill_tps,
                        last_decode_tps,
                        mtp_steps,
                        mtp_rounds,
                        mtp_accepted_tokens,
                        &spec_telemetry,
                        true,
                    );
                },
            );
            if let Err(e) = result {
                error!(error = %e, "PP streaming prefill failed");
                failed = true;
                break;
            }
            flush_newly_held_prefills(&mut scheduler, &pp_coord);
            continue;
        }

        let (wire, allow_dspark) = make_wire(&scheduled);
        #[cfg(feature = "pp-tail-shadow")]
        let solo_issue = pp_coord.begin_tail_issue(&scheduled);
        let t_step = Instant::now();
        let PpStepResult {
            accepted_per_seq,
            logprobs,
            draft_widths,
        } = match pp_coord.execute_step_multi(wire, allow_dspark, &scheduled, &scheduler, None) {
            Ok(res) => res,
            Err(e) => {
                error!(error = %e, "PP multi-node step failed");
                failed = true;
                break;
            }
        };
        let elapsed = t_step.elapsed();
        let step_s = elapsed.as_secs_f64();
        if cfg!(feature = "pp-fair-turns") && pp_coord.is_two_stage() {
            scheduler.observe_pp_turn(&scheduled, elapsed);
        }

        let is_dspark_round = draft_widths.iter().any(|&width| width > 0);
        let has_multi_token = is_dspark_round || accepted_per_seq.iter().any(|v| v.len() > 1);
        #[cfg(feature = "pp-tail-shadow")]
        if scheduled.input.is_pure_decode {
            let receipt = if solo_issue {
                pp_coord.tail_receipt(&scheduled, &draft_widths, &accepted_per_seq)
            } else {
                None
            };
            scheduler.record_private_verify(&scheduled, &accepted_per_seq, receipt);
        }
        let commit_stats = if scheduled.input.is_pure_decode && has_multi_token {
            let cs = scheduler.commit_pp_spec_step_with_widths(
                &scheduled,
                &accepted_per_seq,
                &draft_widths,
                logprobs.as_deref(),
                &tokenizer,
            );
            if is_dspark_round {
                mtp_rounds += cs.mtp_rounds as u64;
                mtp_accepted_tokens += cs.mtp_accepted_tokens as u64;
                // A physical PP batch may contain multiple producing K values.
                // Count its wall time once; don't invent a uniform batch width.
                let mut widths = draft_widths.iter().copied().filter(|&k| k > 0);
                let first = widths.next().unwrap_or(0);
                let uniform = widths.all(|k| k == first);
                if !uniform {
                    for &k in draft_widths.iter().filter(|&k| (1..=8).contains(k)) {
                        spec_telemetry.rounds_by_k[k - 1] += 1;
                    }
                }
                spec_telemetry.record_spec_batch(
                    cs.mtp_rounds,
                    if uniform { first } else { 0 },
                    cs.mtp_rounds,
                    cs.mtp_draft_proposed,
                    cs.mtp_draft_accepted,
                    cs.mtp_draft_delivered,
                    cs.mtp_verified_tokens,
                    cs.mtp_accepted_tokens,
                    (step_s.max(0.0) * 1_000_000.0).round() as u64,
                );
            }
            cs
        } else {
            let sampled_tokens: Vec<i32> = accepted_per_seq
                .into_iter()
                .map(|v| v.first().copied().unwrap_or(0))
                .collect();
            let cs = if scheduled.needs_sync_detok() {
                scheduler.commit_step_with_logprobs(
                    &scheduled,
                    &sampled_tokens,
                    logprobs.as_deref(),
                    &tokenizer,
                )
            } else {
                let (cs, deferred) = scheduler.commit_step_fast_with_logprobs(
                    &scheduled,
                    &sampled_tokens,
                    logprobs.as_deref(),
                );
                scheduler.flush_emissions(deferred, &tokenizer);
                cs
            };
            if cs.prefill_tokens == 0 && cs.decode_tokens > 0 {
                spec_telemetry.record_regular_decode_step(
                    scheduled.seqs.len(),
                    cs.decode_tokens,
                    (step_s.max(0.0) * 1_000_000.0).round() as u64,
                );
            }
            cs
        };
        flush_newly_held_prefills(&mut scheduler, &pp_coord);
        for (i, meta) in scheduled.seqs.iter().enumerate() {
            if scheduler.active_generated_len(meta.seq_id).is_none()
                && let Some(&slot) = scheduled.input.state_slots.get(i)
                && slot >= 0
            {
                pp_coord.release_finished_slot(slot);
            }
        }
        total_prompt_tokens += commit_stats.prefill_tokens as u64;
        total_completion_tokens += commit_stats.decode_tokens as u64;
        shared.record_progress(true);
        if step_s > 0.0 {
            scheduler.observe_step_timing(
                scheduled.input.is_pure_decode,
                (step_s * 1e6).round() as u64,
            );
            if commit_stats.prefill_tokens > 0 {
                scheduler.observe_prefill(commit_stats.prefill_tokens, step_s);
                last_prefill_tps = commit_stats.prefill_tokens as f64 / step_s;
            }
            if commit_stats.decode_tokens > 0 {
                last_decode_tps = commit_stats.decode_tokens as f64 / step_s;
            }
        }

        update_stats(
            &shared,
            &scheduler,
            total_prompt_tokens,
            total_completion_tokens,
            last_prefill_tps,
            last_decode_tps,
            mtp_steps,
            mtp_rounds,
            mtp_accepted_tokens,
            &spec_telemetry,
            true,
        );
    }

    end_pp_coordinator(&exit_guard, || {
        let aborted = scheduler.abort_all_requests();
        if aborted > 0 {
            error!(aborted, "aborted in-flight PP requests on coordinator exit");
        }
        update_stats(
            &shared,
            &scheduler,
            total_prompt_tokens,
            total_completion_tokens,
            last_prefill_tps,
            last_decode_tps,
            mtp_steps,
            mtp_rounds,
            mtp_accepted_tokens,
            &spec_telemetry,
            true,
        );
        if failed {
            pp_coord.abort();
        } else {
            pp_coord.shutdown();
        }
    });
}

/// The end of the coordinator loop. It is marked as ended before its teardown, as in the
/// single-process loop: a coordinator that failed and then hangs in the teardown of its stage is
/// seen as dead by the server, and the engine shutdown counts it as a failure.
pub(super) fn end_pp_coordinator(
    exit_guard: &super::single_node_control::CoordinatorExitGuard<'_>,
    teardown: impl FnOnce(),
) {
    exit_guard.mark_exited_and_drain();
    teardown();
}

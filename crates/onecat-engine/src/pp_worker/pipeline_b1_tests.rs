// SPDX-License-Identifier: Apache-2.0
//! CPU-only checks for the producing width, shape intersection and wire contract.

use std::collections::HashSet;

use onecat_models::DeepseekV41Rank;
use onecat_ops::spec::{SPARSE_TOPK_MAX_K, sparse_topk_packed_u32_stride};

use super::make_test_step;
use crate::pp_worker::adaptive_verify::{
    SAMPLED_HORIZONS, SpecSlotState, add_b1_shape, resolve_step_graph_and_xfer, sampled_horizon,
    sampled_verify_graph_key, stage_verify_shapes, verify_graph_key,
};
#[cfg(feature = "pp-sparse-q")]
use crate::pp_worker::q_layout::{GROUPS, OTHER_WORDS, PACKET, STRIDE, WINNERS, WORDS};
use crate::pp_worker::radix_sync::DistributedRadixTracker;
use crate::pp_worker::verify_contract::{validate_frame, validate_reply};
use crate::pp_worker::wire::{
    B1_TRIAL_ID, PpWireFrame, PrefixControlDelta, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
    SlotPenaltyHistory, StageStepReply, pack_verify_accepts,
};
use crate::pp_worker::wire_codec::VerifySend;

fn frame(k: i32, end: i32) -> PpWireFrame {
    let pages = (end + 15) / 16;
    let mut step = make_test_step(
        false,
        vec![2],
        vec![],
        (end - k..end).collect(),
        vec![end],
        vec![0, k],
        (0..pages).collect(),
        pages,
        vec![],
    );
    step.input.logit_token_indices.clear();
    step.graph_bucket = Some(1);
    step.temperatures = vec![1.0];
    step.top_ks = vec![64];
    step.top_ps = vec![1.0];
    step.min_ps = vec![0.0];
    step.all_greedy = false;
    PpWireFrame {
        proposal_q: Vec::new(),
        step,
        mode: STEP_MODE_VERIFY6_DSPARK,
        micro_batch_id: B1_TRIAL_ID,
        commit_slots: vec![],
        commit_accept_idx: vec![],
        kv_copy_src: vec![],
        kv_copy_dst: vec![],
        prefix_deltas: vec![],
    }
}

#[test]
fn b1_radix_skips_no_growth_but_preserves_growth_and_resets() {
    use PrefixControlDelta::{AllocateBlocks, EvictBlocks, ReleaseSeq};

    let mut tracker = DistributedRadixTracker::new(16);
    let mut observe = |len, blocks, resets| {
        tracker.observe_step(&make_test_step(
            true,
            vec![2],
            resets,
            vec![len - 1],
            vec![len],
            vec![0, 1],
            blocks,
            2,
            vec![],
        ))
    };
    let alloc = |seq_id, block_ids| AllocateBlocks { seq_id, block_ids };
    assert_eq!(observe(15, vec![10, -1], vec![]), [alloc(1, vec![10])]);
    // A changed physical ID at the same length is not a new allocation.
    assert!(observe(16, vec![12, -1], vec![]).is_empty());
    assert!(observe(17, vec![10, -1], vec![]).is_empty());
    assert_eq!(observe(17, vec![10, 11], vec![]), [alloc(1, vec![11])]);
    assert_eq!(
        observe(17, vec![12, 11], vec![2]),
        [
            ReleaseSeq { seq_id: 1 },
            EvictBlocks {
                block_ids: vec![11],
            },
            alloc(2, vec![12, 11]),
        ]
    );
}

#[test]
fn only_b1_trials_use_preframed_steps() {
    let mut f = frame(6, 65_536);
    let enabled = cfg!(feature = "pp-adaptive-b1");
    for (mode, id, framed) in [
        (STEP_MODE_VERIFY6_DSPARK, B1_TRIAL_ID, enabled),
        (STEP_MODE_VERIFY6_DSPARK, 0, false),
        (STEP_MODE_STANDARD, B1_TRIAL_ID, false),
    ] {
        f.mode = mode;
        f.micro_batch_id = id;
        match f.encode_verify_send().unwrap() {
            VerifySend::B1Frame(_) => assert!(framed),
            VerifySend::Payload(bytes) => {
                assert!(!framed);
                assert_eq!(bytes, f.encode());
            }
        }
    }
}

#[cfg(feature = "pp-sparse-q")]
pub(in crate::pp_worker) fn sparse_frame(k: i32, end: i32) -> PpWireFrame {
    let mut f = frame(k, end);
    f.step.step_offset = 0;
    // The verify builder sends all seven sampling vectors, even without penalties.
    f.step.repetition_penalties = vec![1.0];
    f.step.presence_penalties = vec![0.0];
    f.step.frequency_penalties = vec![0.0];
    for _ in 0..5 {
        for i in 0..WINNERS as u32 {
            let base = 32_320 * (i / GROUPS);
            let id = if cfg!(feature = "pp-wide-q") {
                // Rank zero spans 40..=47, so 42 occurs exactly once, in stripe 2.
                base + 40 + i % GROUPS
            } else if i == 0 {
                42
            } else {
                base + 404 * (i % GROUPS)
            };
            f.proposal_q
                .extend([id, if id == 42 { 1 << 23 } else { 0 }]);
        }
    }
    f
}

#[cfg(feature = "pp-sparse-q")]
#[test]
fn b1_sparse_q_tcp_matches_payload_without_growth() {
    use crate::pp_worker::wire::TAG_STEP;

    for k in [5, 6] {
        let mut f = sparse_frame(k, 65_536);
        f.commit_slots = vec![2];
        f.commit_accept_idx = vec![5];
        f.kv_copy_src = vec![8192];
        f.kv_copy_dst = vec![4095];
        let payload = f.encode();
        assert!(payload.len() > 4096 && payload.len() <= f.payload_capacity());
        let VerifySend::B1Frame(bytes) = f.encode_verify_send().unwrap() else {
            panic!("B1 verify should already include the TCP header");
        };
        assert_eq!(bytes[0], TAG_STEP);
        assert_eq!(&bytes[1..5], &(payload.len() as u32).to_le_bytes());
        assert_eq!(&bytes[5..], payload.as_slice());
        let decoded = PpWireFrame::decode(&bytes[5..]).unwrap();
        validate_frame(&decoded, 4, 16_384).unwrap();
        assert_eq!(decoded.proposal_q, f.proposal_q);
        assert_eq!(
            decoded.proposal_q.len(),
            if cfg!(feature = "pp-wide-q") {
                320
            } else {
                160
            }
        );
        assert_eq!(decoded.encode(), payload);
    }
}

#[cfg(feature = "pp-sparse-q")]
#[test]
fn sparse_proposal_frame_is_fail_closed() {
    use crate::pp_worker::sparse_q;

    for k in [5, 6] {
        let mut f = sparse_frame(k, 1024);
        let wire = f.encode();
        let mut incoming = PpWireFrame::decode(&wire).unwrap();
        assert_eq!(f.proposal_q, incoming.proposal_q);
        validate_frame(&incoming, 4, 16_384).unwrap();
        incoming.step.top_ps = vec![0.8];
        assert!(validate_frame(&incoming, 4, 16_384).is_err());
        incoming.step.top_ps = vec![1.0];
        let hot = if cfg!(feature = "pp-wide-q") { 2 } else { 0 };
        for row in incoming.proposal_q.chunks_exact(STRIDE) {
            let bins = row.as_chunks::<2>().0;
            assert_eq!(bins[hot], [42, 1 << 23]);
            assert_eq!(bins.iter().filter(|p| p[0] == 42).count(), 1);
        }
        incoming.proposal_q[2 * hot + 1] -= 1;
        assert!(validate_frame(&incoming, 4, 16_384).is_err());
        f.micro_batch_id = 0;
        assert!(PpWireFrame::decode(&f.encode()).is_err());
        f.micro_batch_id = B1_TRIAL_ID;
        for n in [WORDS - 1, WORDS + 1, OTHER_WORDS] {
            f.proposal_q.resize(n, 0);
            assert!(PpWireFrame::decode(&f.encode()).is_err());
            assert!(validate_frame(&f, 4, 16_384).is_err());
        }
        let (groups, drafts) = sparse_q::test_packet(f.step.seeds[0], 18);
        assert_eq!(groups.len(), PACKET);
        let reply = StageStepReply::Verify6Dspark {
            groups,
            paired_horizon: true,
            accepted_counts: vec![1],
            accepted_tokens: vec![18],
            new_drafts: drafts.to_vec(),
            logprobs: Vec::new(),
        };
        let encoded = reply.encode_tagged(B1_TRIAL_ID);
        assert_eq!(StageStepReply::decode(&encoded).unwrap(), reply);
        assert!(StageStepReply::decode(&reply.encode_tagged(0)).is_err());
        assert!(StageStepReply::decode(&encoded[..encoded.len() - 8]).is_err());
        for n in [PACKET - 1, PACKET + 1, 2 + OTHER_WORDS] {
            let mut bad = reply.clone();
            let StageStepReply::Verify6Dspark { groups, .. } = &mut bad else {
                unreachable!()
            };
            groups.resize(n, 0);
            assert!(StageStepReply::decode(&bad.encode_tagged(B1_TRIAL_ID)).is_err());
        }
        if cfg!(feature = "pp-wide-q") {
            // Change only the header: even a full-sized, otherwise valid old Q32 must fail.
            for magic in [0, 0x5747_3136, 0x5747_3137, 0x5747_3138] {
                let mut bad = reply.clone();
                let StageStepReply::Verify6Dspark { groups, .. } = &mut bad else {
                    unreachable!()
                };
                groups[0] = magic;
                assert!(StageStepReply::decode(&bad.encode_tagged(B1_TRIAL_ID)).is_err());
            }
        }
    }
}

#[test]
fn short_decode_preserves_wire_and_only_legacy_graphs_exclude_argmax() {
    use crate::pp_worker::decode_b1::{TARGET, key, resolve};
    let base = Some((1, 1));
    for (end, want) in [
        (1, Some(512)),
        (512, Some(512)),
        (513, Some(1024)),
        (1024, Some(1024)),
        (1025, TARGET.then_some(32_768)),
    ] {
        let mut f = frame(1, end);
        f.mode = STEP_MODE_STANDARD;
        f.micro_batch_id = 0;
        f.step.input.is_pure_decode = true;
        let mut peer = PpWireFrame::decode(&f.encode()).unwrap();
        let (actual, xfer, _) = resolve_step_graph_and_xfer(&peer, |b| b == 1, |_, _| false);
        assert_eq!((actual, xfer), (base, 1));
        assert_eq!(resolve(&peer, actual, true), want);
        assert_eq!(resolve(&peer, actual, false), None);
        assert_eq!(resolve(&peer, None, true), None);
        assert_eq!(resolve(&peer, Some((2, 2)), true), None);
        if let Some(h) = want {
            for k in [5, 6] {
                assert_ne!(key(h), sampled_verify_graph_key(h, k));
            }
            assert_ne!(key(h), 1);
            assert_eq!(key(h) >> 63, 0);
        }
        peer.step.input.positions[0] += 1;
        assert_eq!(resolve(&peer, base, true), None);
        peer.step.input.positions[0] -= 1;
        peer.step.input.is_pure_decode = false;
        assert_eq!(resolve(&peer, base, true), None);
        peer.step.input.is_pure_decode = true;
        let ordinary = want.filter(|_| TARGET);
        peer.step.all_greedy = true;
        assert_eq!(resolve(&peer, base, true), ordinary);
        peer.step.all_greedy = false;
        peer.step.temperatures = vec![0.0];
        assert_eq!(resolve(&peer, base, true), ordinary);
        peer.step.temperatures = vec![1.0];
        peer.step.top_ks = vec![1];
        assert_eq!(resolve(&peer, base, true), ordinary);
        peer.step.top_ks = vec![64];
        peer.step.want_logprobs = vec![true];
        assert_eq!(resolve(&peer, base, true), ordinary);
    }
    for k in [1, 5, 6] {
        assert_eq!(resolve(&frame(k, 400), base, true), None);
    }
}

#[cfg(feature = "pp-target12-decode")]
#[test]
fn b1_decode_without_verify_graphs_keeps_one_row_and_base_fallback() {
    use crate::pp_worker::decode_b1::{HORIZONS, key, resolve};
    let mut previous = 0;
    for &h in HORIZONS {
        assert!(previous < h);
        for end in [previous + 1, h - 1, h] {
            let mut f = frame(1, end);
            f.mode = STEP_MODE_STANDARD;
            f.micro_batch_id = 0;
            f.step.input.is_pure_decode = true;
            let mut peer = PpWireFrame::decode(&f.encode()).unwrap();
            let resolved = resolve_step_graph_and_xfer(&peer, |b| b == 1, |_, _| false);
            assert_eq!(resolved, (Some((1, 1)), 1, true));
            let base = resolved.0;
            assert_eq!(resolve(&peer, base, false), None);
            assert_eq!(resolve(&peer, base, true), Some(h));
            assert_eq!(peer.step.seeds, f.step.seeds);
            assert_eq!(peer.step.input.block_table, f.step.input.block_table);
            assert_ne!(key(h), 1);
            for k in [5, 6] {
                assert_ne!(key(h), sampled_verify_graph_key(h, k));
            }
            peer.step.all_greedy = true;
            peer.step.temperatures = vec![0.0];
            assert!(peer.step.is_pure_greedy());
            assert_eq!(resolve(&peer, base, true), Some(h));
            peer.step.input.seq_lens[0] -= 1;
            assert_eq!(resolve(&peer, base, true), None);
            peer.step.input.seq_lens[0] += 1;
            peer.step.input.num_tokens = 2;
            assert_eq!(resolve(&peer, base, true), None);
        }
        previous = h;
    }
    assert_eq!(previous, 262_144);
    let mut f = frame(1, previous + 1);
    f.mode = STEP_MODE_STANDARD;
    f.step.input.is_pure_decode = true;
    assert_eq!(resolve(&f, Some((1, 1)), true), None);
}

#[test]
fn pp2_caps_one_to_sixteen_keep_the_base_plan_and_add_exact_context_shapes() {
    for cap in 1..=16 {
        for dynamic in [false, true] {
            let base = stage_verify_shapes(2, cap, dynamic);
            let mut shapes = base.clone();
            assert!(!add_b1_shape(&mut shapes, false));
            assert_eq!(base, shapes);
            assert_eq!(add_b1_shape(&mut shapes, dynamic), dynamic && cap < 4);
            assert!(!add_b1_shape(&mut shapes, dynamic));
            assert!(shapes.starts_with(&base));
            assert_eq!(shapes.contains(&(1, 5)), dynamic);
            assert!(shapes.contains(&(1, 6)));
            let ctx: Vec<_> = shapes.iter().map(|(b, k)| b * k).collect();
            assert_eq!(ctx.contains(&5), dynamic);
            assert!(ctx.contains(&6));
        }
    }
}

#[cfg(feature = "pp-adaptive-b1")]
#[test]
fn b1_requires_both_unpadded_shapes_in_the_cluster_intersection() {
    let mut s = frame(1, 17).step;
    let pair = [(1, 6), (1, 5)];
    assert!(!s.b1_candidate(true, &pair));
    s.input.is_pure_decode = true;
    assert!(!s.b1_candidate(false, &pair));
    assert!(s.b1_candidate(true, &pair));
    for wrong in [[(1, 6), (2, 5)], [(1, 5), (2, 6)]] {
        assert!(!s.b1_candidate(true, &wrong));
    }
}

#[test]
fn sampled_keys_do_not_alias_base_or_each_other_and_tp4_counts_are_aligned() {
    let mut keys = HashSet::new();
    for (b, k) in stage_verify_shapes(2, 16, true) {
        assert!(keys.insert(verify_graph_key(b, k)));
    }
    for k in [5usize, 6] {
        for bytes in [k * 5120 * size_of::<f32>(), k * 5120 * size_of::<u16>()] {
            assert!(bytes.is_multiple_of(16) && bytes <= 256 * 1024);
        }
        // Include mirrors: pre_a contributes 16 B per token, not 16 B per frame.
        for split in 1..40 {
            let payload = k * DeepseekV41Rank::exl3_boundary_bytes(split);
            assert!(payload.is_multiple_of(16) && payload < 16 * 1024 * 1024);
        }
        let packed = k * sparse_topk_packed_u32_stride(SPARSE_TOPK_MAX_K) * 4;
        // Odd K5 has only 8-byte alignment per rank. LL AllGather uses uint2.
        assert_eq!(packed, k * 520);
        assert!(packed.is_multiple_of(8) && packed / 8 <= 6 * 1152);
        assert_eq!(packed.is_multiple_of(16), k == 6);
        for &h in SAMPLED_HORIZONS {
            let key = sampled_verify_graph_key(h, k);
            assert!(keys.insert(key));
            assert_eq!(key >> 32, h as u64);
            assert_eq!(key as u32, verify_graph_key(1, k) as u32);
            for ratio in [1, 2] {
                let live = h as usize / ratio;
                if live <= 512 {
                    assert!(h <= 1024); // all visible keys, no score reduction
                    continue;
                }
                let scores = if h == 8192 {
                    assert!(k * live <= 4 * 6 * 80 * 256);
                    k * live
                } else {
                    k * live.max(if k == 5 { 16_384 } else { 12_288 })
                };
                assert!(scores.is_multiple_of(4 * 4)); // uint4 on each TP4 slice
                assert!(scores * 4 <= 6 * 262_144 * 4);
            }
        }
    }
}

#[test]
fn k5_sampling_is_not_a_greedy_penalty_full_vocab_or_micro_batch_path() {
    let mut f = frame(5, 17);
    assert!(f.step.b1_sampling());
    for k in [-1, 0, 1, 2, 63, 64, 65] {
        f.step.top_ks = vec![k];
        assert_eq!(f.step.b1_sampling(), (2..=64).contains(&k));
    }
    f.step.top_ks = vec![64];
    // These truncate the explicit top-k distribution, not the full-vocab LSE.
    f.step.top_ps = vec![0.9];
    f.step.min_ps = vec![0.05];
    assert!(f.step.b1_sampling());
    for t in [0.0, 0.7, 1.1, f32::NAN] {
        f.step.temperatures = vec![t];
        assert!(!f.step.b1_sampling());
    }
    f.step.temperatures = vec![1.0];
    f.step.all_greedy = true;
    assert!(!f.step.b1_sampling());
    f.step.all_greedy = false;
    f.step.input.num_seqs = 2;
    assert!(!f.step.b1_sampling());
    f.step.input.num_seqs = 1;
    f.step.presence_penalties = vec![0.25];
    assert!(!f.step.b1_sampling());
    f.step.presence_penalties.clear();
    f.step.logit_bias = vec![vec![(11, 2.0)]];
    assert!(!f.step.b1_sampling());
    f.step.logit_bias.clear();
    f.step.top_logprobs = vec![1];
    assert!(!f.step.b1_sampling());
    f.step.top_logprobs.clear();
    f.step.want_logprobs = vec![true];
    assert!(!f.step.b1_sampling());
    f.step.want_logprobs.clear();
    f.step.token_mask_bitmasks = vec![Some(vec![1])];
    assert!(!f.step.b1_sampling());
    f.step.token_mask_bitmasks.clear();
    f.micro_batch_id = 0; // ordinary one-row tail of a larger batch
    let base = Some((verify_graph_key(1, 5), 1));
    assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), None);
}

#[cfg(feature = "pp-long-verify")]
#[test]
fn long_verify_requires_sampled_b1_and_a_real_capture() {
    let base = Some((verify_graph_key(1, 6), 1));
    let mut f = frame(6, 98_305);
    f.micro_batch_id = 0; // K6-only arm has no paired trial beyond 98,304.
    assert_eq!(sampled_horizon(&f, base, &SAMPLED_HORIZONS[..6]), None);
    assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), Some(131_072));
    f.step.temperatures = vec![0.7];
    assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), None);
    f.step.temperatures = vec![1.0];
    f.step.want_logprobs = vec![true];
    assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), None);
}

#[test]
fn b1_wire_horizon_uses_all_proposals_and_never_changes_transfer_or_rng() {
    for k in [5, 6] {
        for &h in SAMPLED_HORIZONS {
            for end in h - 1..=h + 1 {
                let f = frame(k, end);
                let decoded = PpWireFrame::decode(&f.encode()).unwrap();
                if end > 262_144 {
                    // One past the last tier needs a page outside this pool.
                    assert!(validate_frame(&decoded, 4, 16_384).is_err());
                    continue;
                }
                validate_frame(&decoded, 4, 16_384).unwrap();
                assert_eq!(decoded.micro_batch_id, B1_TRIAL_ID);
                assert_eq!(decoded.step.seeds, f.step.seeds);
                assert_eq!(decoded.step.step_offset, f.step.step_offset);
                assert_eq!(decoded.step.temperatures, f.step.temperatures);
                assert_eq!(decoded.step.top_ks, f.step.top_ks);
                let base = Some((verify_graph_key(1, k as usize), 1));
                let enabled = k == 6 || cfg!(feature = "pp-adaptive-b1");
                let want = SAMPLED_HORIZONS
                    .iter()
                    .copied()
                    .find(|&x| enabled && x >= end);
                for row in [&f, &decoded] {
                    let resolved = resolve_step_graph_and_xfer(row, |_| false, |_, _| true);
                    assert_eq!(resolved, (base, k, true));
                    assert_eq!(sampled_horizon(row, base, SAMPLED_HORIZONS), want);
                    assert_eq!(sampled_horizon(row, base, &[]), None);
                    assert_eq!(sampled_horizon(row, None, SAMPLED_HORIZONS), None);
                    let wrong = Some((verify_graph_key(1, 11 - k as usize), 1));
                    assert_eq!(sampled_horizon(row, wrong, SAMPLED_HORIZONS), None);
                    let padded = Some((verify_graph_key(2, k as usize), 2));
                    assert_eq!(sampled_horizon(row, padded, SAMPLED_HORIZONS), None);
                }
            }
        }
    }
}

#[test]
fn peer_must_positively_ack_the_synchronous_probe() {
    for paired_horizon in [false, true] {
        let reply = StageStepReply::Verify6Dspark {
            groups: Vec::new(),
            paired_horizon,
            accepted_counts: vec![1],
            accepted_tokens: vec![9],
            new_drafts: vec![1, 2, 3, 4, 5],
            logprobs: vec![],
        };
        let bytes = reply.encode_tagged(B1_TRIAL_ID);
        let decoded = StageStepReply::decode_tagged(&bytes).unwrap();
        assert_eq!(decoded, (B1_TRIAL_ID, reply.clone()));
        assert_eq!(
            StageStepReply::decode_tagged(&reply.encode_tagged(0)).is_err(),
            paired_horizon
        );
    }
}

#[test]
fn k5_staged_page_survives_only_when_its_first_row_was_verified() {
    for accepted in 1..=5 {
        let mut st = SpecSlotState::default();
        assert!(st.can_prelaunch_blocks(11, 4, 16, 0, &[9]));
        assert!(!st.can_prelaunch_blocks(11, 5, 16, 0, &[9]));
        let page = st.allocate_staging_block(100, 2, 4, 1).unwrap();
        st.prune_unreached(12 + accepted - 1, 16);
        let (mut src, mut dst) = (vec![], vec![]);
        st.drain_ready_copies(&[9, 10], &mut src, &mut dst);
        if accepted == 5 {
            assert_eq!((src, dst), (vec![page], vec![10]));
        } else {
            assert!(src.is_empty() && dst.is_empty());
        }
        assert_eq!(st.free_staging_blocks(4), 4);
    }
}

#[test]
fn k6_k5_k6_consumes_matching_anchors_and_keeps_packed_commit_and_history() {
    let mut pos = 11;
    let mut tok = 7;
    let mut st = SpecSlotState::default();
    let mut history = SlotPenaltyHistory::default();
    let mut last_index = None;
    for (k, count) in [(6, 6), (5, 5), (6, 2), (5, 1)] {
        let pending = Some((pos, tok, [10, 11, 12, 13, 14]));
        st.pending_drafts = pending;
        let (mut ids, mut positions) = (vec![], vec![]);
        assert!(
            st.append_verify_row(pos + 1, tok, k, &mut ids, &mut positions)
                .is_err()
        );
        assert_eq!(st.pending_drafts, pending);
        let end = st
            .append_verify_row(pos, tok, k, &mut ids, &mut positions)
            .unwrap();
        assert_eq!(end, pos + k as i32);
        assert_eq!(ids.as_slice(), &[tok, 10, 11, 12, 13, 14][..k]);
        assert!(st.pending_drafts.is_none());
        let mut f = frame(k as i32, end);
        assert_eq!(positions, f.step.input.positions);
        f.step.input.token_ids = ids;
        if let Some(i) = last_index {
            f.commit_slots = vec![2];
            f.commit_accept_idx = vec![i]; // 5 is valid on the incoming K5 frame
        }
        validate_frame(&f, 4, 8).unwrap();
        let mut raw = vec![-1; k];
        raw[..count].fill(42);
        let counts = [count as i32];
        let (c, tokens, anchors, next, slots, ctx, ctx_pos) =
            pack_verify_accepts(&f.step, &counts, &raw, 1, k);
        validate_reply(1, k, &c, &tokens, &[8; 5], 100).unwrap();
        assert_eq!(tokens, vec![42; count]);
        assert_eq!(anchors, [42]);
        assert_eq!(slots, [2]);
        assert_eq!(next, [pos + count as i32]);
        assert_eq!(ctx.len(), k);
        assert!(ctx[..count].iter().all(|&slot| slot == 2));
        assert!(ctx[count..].iter().all(|&slot| slot == -1));
        assert_eq!(ctx_pos[..count], positions[..count]);
        history.record_verify_accepts(&slots, &counts, &raw, k);
        last_index = Some(c[0] - 1);
        pos = next[0];
        tok = anchors[0];
    }
    assert_eq!(history.build_csr(&[2]), (vec![0, 1], vec![42], vec![14]));
    assert!(validate_reply(1, 5, &[6], &[42; 6], &[8; 5], 100).is_err());
    let mut f = frame(5, 17);
    f.step.input.block_table[1] = -1;
    assert!(validate_frame(&f, 4, 8).is_err());
}

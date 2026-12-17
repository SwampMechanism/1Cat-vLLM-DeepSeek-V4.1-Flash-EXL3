// SPDX-License-Identifier: Apache-2.0
//! Rank-local MLA checkpoint commands, independent of replica deltas and sampling extensions.

use super::make_test_step;
use crate::pp_worker::PpCoordinator;
use crate::pp_worker::wire::{
    PpStepWire, PpWireFrame, PrefixControlDelta, STEP_MODE_PREFILL_DSPARK,
    STEP_MODE_PREFILL_DSPARK_CTX_ONLY, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
};

fn frame(step: PpStepWire) -> PpWireFrame {
    PpWireFrame {
        proposal_q: Vec::new(),
        step,
        mode: STEP_MODE_STANDARD,
        micro_batch_id: 0,
        commit_slots: Vec::new(),
        commit_accept_idx: Vec::new(),
        kv_copy_src: Vec::new(),
        kv_copy_dst: Vec::new(),
        prefix_deltas: Vec::new(),
    }
}

#[test]
fn sampled_verify_caps_all_six_positions_and_never_replaces_greedy() {
    use crate::pp_worker::adaptive_verify::{
        SAMPLED_HORIZONS, sampled_graph_key, sampled_horizon, verify_graph_key,
    };
    let base = Some((verify_graph_key(1, 6), 1));
    let mut f = frame(make_test_step(
        false,
        vec![0],
        vec![],
        (0..6).collect(),
        vec![6],
        vec![0, 6],
        vec![0],
        1,
        vec![],
    ));
    f.mode = STEP_MODE_VERIFY6_DSPARK;
    f.step.graph_bucket = Some(1);
    f.step.input.logit_token_indices.clear();
    assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), None);
    f.step.all_greedy = false;
    f.step.temperatures = vec![1.0];
    f.step.top_ks = vec![64];
    assert_eq!(sampled_horizon(&f, base, &[]), None);
    assert_eq!(sampled_horizon(&f, None, SAMPLED_HORIZONS), None);
    assert_eq!(
        sampled_horizon(&f, Some((verify_graph_key(2, 6), 2)), SAMPLED_HORIZONS),
        None
    );
    for (i, &h) in SAMPLED_HORIZONS.iter().enumerate() {
        assert_ne!(sampled_graph_key(h), verify_graph_key(1, 6));
        assert_eq!(sampled_graph_key(h) >> 32, h as u64);
        for end in h - 1..=h + 1 {
            f.step.input.max_kv_len = end;
            f.step.input.seq_lens = vec![end];
            f.step.input.positions = (end - 6..end).collect();
            let want = if end <= h {
                Some(h)
            } else {
                SAMPLED_HORIZONS.get(i + 1).copied()
            };
            assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), want);
            f.step.input.positions[0] += 1;
            assert_eq!(sampled_horizon(&f, base, SAMPLED_HORIZONS), None);
        }
    }
}

#[test]
fn only_tagged_rolling_blocks_can_lend_the_full_buffer() {
    use crate::pp_worker::stream_prefill::is_rolling_block;
    let mut f = frame(make_test_step(
        false,
        vec![0],
        vec![0],
        (0..128).collect(),
        vec![128],
        vec![0, 128],
        (0..8).collect(),
        8,
        vec![],
    ));
    f.step.input.logit_token_indices.clear();
    assert!(!is_rolling_block(&f));
    f.micro_batch_id = 128;
    // PP0 must reject local-only metadata before encoding a rolling frame.
    f.step.input.mrope_positions = Some(vec![[0; 3]; 128]);
    assert!(!is_rolling_block(&f));
    f.step.input.mrope_positions = None;
    let rgb = onecat_vision::RgbImage::solid(32, 32, [1, 2, 3]).unwrap();
    f.step.input.vision_inputs = vec![onecat_models::VisionStepInput {
        image: rgb.into(),
        video_frames: Vec::new(),
        content_hash: 7,
        grid_thw: None,
        step_token_positions: vec![127],
    }];
    assert!(!is_rolling_block(&f));
    f.step.input.vision_inputs.clear();
    assert!(is_rolling_block(&PpWireFrame::decode(&f.encode()).unwrap()));
    for mode in [
        STEP_MODE_PREFILL_DSPARK,
        STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
        STEP_MODE_VERIFY6_DSPARK,
    ] {
        f.mode = mode;
        assert!(!is_rolling_block(&f));
    }
    f.mode = STEP_MODE_STANDARD;
    f.step.input.logit_token_indices.push(127);
    assert!(!is_rolling_block(&f));
}

#[test]
fn wire_keeps_slot_pairs_separate_from_radix_pins_and_sampling() {
    let mut step = make_test_step(
        false,
        vec![2, 0],
        vec![2, 0],
        (128..144).chain(128..160).collect(),
        vec![144, 160],
        vec![0, 16, 48],
        vec![0; 20],
        10,
        vec![[7, 8, 9]; 2],
    );
    // One snapshot can serve two followers. Active 0 and snapshot 0 are distinct.
    step.restore_gdn_copies = vec![(0, 2), (0, 0)];
    step.save_gdn_copies = vec![(0, 15), (2, 1)];
    step.logit_bias = vec![vec![(42, 1.25)], vec![]];
    let mut f = frame(step);
    f.prefix_deltas.push(PrefixControlDelta::PinPrefixHit {
        seq_id: 8,
        cached_block_ids: (0..8).collect(),
        cached_tokens: 128,
        engram_seeds: [7, 8, 9],
    });
    for mode in [
        STEP_MODE_STANDARD,
        STEP_MODE_PREFILL_DSPARK,
        STEP_MODE_PREFILL_DSPARK_CTX_ONLY,
    ] {
        f.mode = mode;
        let got = PpWireFrame::decode(&f.encode()).unwrap();
        assert_eq!(got.prefix_deltas, f.prefix_deltas);
        assert_eq!(got.step.restore_gdn_copies, [(0, 2), (0, 0)]);
        assert_eq!(got.step.save_gdn_copies, [(0, 15), (2, 1)]);
        assert_eq!(got.step.logit_bias, f.step.logit_bias);
        assert_eq!(got.step.input.reset_state_slots, [2, 0]);
        assert_eq!(got.step.input.engram_prefix_seeds, [[7, 8, 9]; 2]);
        assert_eq!(got.step.input.query_start_loc, [0, 16, 48]);
        assert_eq!(got.step.input.seq_lens, [144, 160]);
    }

    f.step.logit_bias.clear();
    let bytes = f.encode();
    assert!(PpWireFrame::decode(&bytes[..bytes.len() - 1]).is_err());
    f.mode = STEP_MODE_VERIFY6_DSPARK;
    assert!(PpWireFrame::decode(&f.encode()).is_err());
    f.mode = STEP_MODE_STANDARD;
    f.step.input.is_pure_decode = true;
    assert!(PpWireFrame::decode(&f.encode()).is_err());
    f.step.input.is_pure_decode = false;
    f.step.save_gdn_copies.push((2, 3));
    assert!(PpWireFrame::decode(&f.encode()).is_err());
}

#[test]
fn split_prompt_only_restores_once_and_saves_at_the_absolute_end() {
    let mut step = make_test_step(
        false,
        vec![3],
        vec![3],
        (128..3232).collect(),
        vec![3232],
        vec![0, 3104],
        (0..202).collect(),
        202,
        vec![[125, 126, 127]],
    );
    step.input.logit_token_indices.clear();
    step.restore_gdn_copies = vec![(4, 3)];
    step.save_gdn_copies = vec![(3, 5)];
    for stages in [2, 3] {
        let chunks = PpCoordinator::prefill_chunks(&step, stages, true);
        assert_eq!(chunks.len(), stages);
        let mut start = 128;
        for (i, (remaining, sub)) in chunks.enumerate() {
            let got = PpWireFrame::decode(&frame(sub).encode()).unwrap().step;
            let end = 3232 - remaining as i32;
            assert_eq!(got.input.positions[0], start);
            assert_eq!(got.input.query_start_loc, [0, end - start]);
            assert_eq!(got.input.seq_lens, [end]);
            assert_eq!(end % 2, 0);
            assert!(got.input.logit_token_indices.is_empty());
            if i == 0 {
                assert_eq!(got.restore_gdn_copies, [(4, 3)]);
                assert_eq!(got.input.reset_state_slots, [3]);
                assert_eq!(got.input.engram_prefix_seeds, [[125, 126, 127]]);
            } else {
                assert!(got.restore_gdn_copies.is_empty());
                assert!(got.input.reset_state_slots.is_empty());
                assert!(got.input.engram_prefix_seeds.is_empty());
            }
            if i + 1 == stages {
                assert_eq!(got.save_gdn_copies, [(3, 5)]);
            } else {
                assert!(got.save_gdn_copies.is_empty());
            }
            start = end;
        }
        assert_eq!(start, 3232);
    }
}

#[test]
fn odd_pp2_split_keeps_the_c2_pair_but_not_on_legacy_steps() {
    let step = make_test_step(
        false,
        vec![0],
        vec![0],
        (0..2049).collect(),
        vec![2049],
        vec![0, 2049],
        (0..129).collect(),
        129,
        Vec::new(),
    );
    for (aligned, boundary) in [(true, 1026), (false, 1025)] {
        let mut chunks = PpCoordinator::prefill_chunks(&step, 2, aligned);
        let (_, first) = chunks.next().unwrap();
        let (_, last) = chunks.next().unwrap();
        assert_eq!(first.input.seq_lens, [boundary]);
        assert!(first.input.logit_token_indices.is_empty());
        assert_eq!(last.input.positions[0], boundary);
        assert_eq!(last.input.logit_token_indices, [2048 - boundary]);
        assert_eq!(last.input.seq_lens, [2049]);
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Host scheduler tests. Fake outputs model the accepted token contract, not GPU values.
use super::*;
use crate::request::{SamplingParams, TokenOutput};
use crate::scheduler::{ScheduledStep, ScheduledWork};
use crate::tokenizer::TokenizerDecode;
use onecat_kv::PagedKvPool;
use tokio::sync::mpsc;

struct CpuDecoder;
impl TokenizerDecode for CpuDecoder {
    fn decode_ids(&self, ids: &[u32], _: bool) -> anyhow::Result<String> {
        Ok("x".repeat(ids.len()))
    }
    fn id_to_token_str(&self, _: u32) -> Option<String> {
        Some("x".into())
    }
}

fn request(
    id: u64,
    len: usize,
    budget: usize,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            id,
            prompt_tokens: (0..len as i32).collect(),
            sampling: SamplingParams {
                max_tokens: budget,
                temperature: 1.0,
                top_k: 64,
                ..Default::default()
            },
            lora_adapter: None,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            prefix_leader_id: None,
            token_mask: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn next(s: &mut ContinuousScheduler) -> ScheduledStep {
    let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
        panic!("missing PP work")
    };
    step
}

fn finish(rows: usize, final_count: usize, grant: bool) -> ContinuousScheduler {
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(320, 16, true),
        rows,
        rows,
        1024,
        4096,
        true,
        0,
        0,
        Vec::new(),
    )
    .with_pp_stages(2)
    .with_prefix_replay(WINDOW)
    .with_pp_mla_windows(32);
    s.enable_private_observation();
    let (req, _rx) = request(1, 512, 321 + final_count);
    s.enqueue(req);
    for _ in 0..2 {
        let frame = next(&mut s);
        assert!(!frame.input.is_pure_decode);
        s.commit_step(&frame, &[512], &CpuDecoder);
    }
    for _ in 0..=64 {
        let step = next(&mut s);
        let pos = step.input.positions[0] as usize;
        assert!(step.input.is_pure_decode && (512..=832).contains(&pos));
        let n = if pos == 832 { 6 } else { 5 };
        let ids: Vec<_> = (pos as i32 + 1..=pos as i32 + n).collect();
        let slot = step.input.state_slots[0];
        // A single missing reply in the middle must poison the rest of the chain.
        let receipt = (grant || pos != 617).then_some((1, slot, (pos - 16) / 16 * 16));
        s.record_private_verify(&step, std::slice::from_ref(&ids), receipt);
        s.commit_pp_spec_step_with_widths(&step, &[ids], &[5], None, &CpuDecoder);
    }
    assert!(!s.has_work());
    assert_eq!(s.tail.previous.is_some(), grant);
    s
}

#[test]
fn excludes_unwritten_final_tokens_and_requires_exact_ids() {
    for z in 1..=6 {
        let s = finish(4, z, true);
        let l = s.tail.previous.as_ref().unwrap();
        assert_eq!(l.ids.len(), 816);
        for offset in 0..=8 {
            let end = 816 - 16 * offset;
            let (mut q, _rx) = request(2, end + 128, 1);
            assert_eq!(l.matching_end(&q), Some(end));
            q.prompt_tokens[end - 1] += 1;
            assert_eq!(l.matching_end(&q), (offset != 8).then_some(end - 16));
            q.prompt_tokens[0] += 1;
            assert_eq!(l.matching_end(&q), None);
        }
    }
    assert_eq!(finish(4, 1, false).kv_pool.free_blocks(), 320);
}

#[test]
fn private_hit_keeps_replay_and_ownership_or_observes_only() {
    let mut s = finish(4, 3, true);
    let previous = s.tail.previous.as_ref().unwrap();
    let slot = previous.slot;
    let public = s.kv_pool.radix_cached_blocks();
    let table = s.kv_pool.block_table(1).map(<[i32]>::to_vec);
    let (req, _rx) = request(2, 1055, 1);
    s.enqueue(req);
    let mut step = next(&mut s);
    assert!(s.tail.previous.is_none());
    if cfg!(feature = "pp-tail-reuse") {
        assert_eq!(step.input.positions[0], 816);
        assert_eq!(step.input.state_slots, [slot]);
        assert_eq!(step.input.reset_state_slots, [slot]);
        assert_eq!(step.input.engram_prefix_seeds, [[813, 814, 815]]);
        assert!(step.restore_gdn_copies.is_empty());
        assert!(step.pinned_restore_hashes.is_empty());
        assert!(step.pending_gdn_saves.is_empty() && step.save_gdn_copies.is_empty());
        assert_eq!(step.input.block_table[..51], table.unwrap()[..51]);
        assert!(s.kv_pool.block_table(1).is_none());
    } else {
        assert!(table.is_none());
        assert_eq!(step.input.positions[0], 384);
        assert_eq!(step.pinned_restore_hashes.len(), 1);
    }
    let mut replay = 0;
    while s.has_work() {
        replay = step.seqs[0].chunk_tokens;
        s.commit_step(&step, &[1055], &CpuDecoder);
        if s.has_work() {
            step = next(&mut s);
        }
    }
    assert!((128..144).contains(&replay));
    if cfg!(feature = "pp-tail-reuse") {
        assert_eq!(public, s.kv_pool.radix_cached_blocks());
    }
    assert_eq!(s.kv_pool.free_blocks(), 320);
    assert_eq!(s.free_gdn_slots.len(), 4);
}

#[test]
fn stale_cross_scope_or_contended_owner_releases_the_table() {
    for case in 0..9 {
        let rows = if case == 5 { 1 } else { 4 };
        let mut s = finish(rows, 4, true);
        let (mut q, _rx) = request(2, 1055, 1);
        let (peer, _other) = request(3, 1024, 1);
        match case {
            0 => q.sampling.session_id = Some(7),
            1 => q.prompt_tokens[650] += 1,
            2 => s.tail.previous.as_mut().unwrap().created -= TTL,
            3 => s.tail.previous.as_ref().unwrap().cancel.cancel(),
            4 => s.enqueue(peer),
            5 => {}
            6 => q.sampling.n = 2,
            7 => q.sampling.logprobs = true,
            _ => {
                s.discard_private_tail();
                s.discard_private_tail();
            }
        }
        s.enqueue(q);
        let step = next(&mut s);
        assert!(s.tail.previous.is_none());
        assert!(s.kv_pool.block_table(1).is_none());
        assert_eq!(step.input.positions[0], 384, "case={case}");
        s.commit_step(&step, &[1055], &CpuDecoder);
        s.abort_all_requests();
        assert_eq!(s.free_gdn_slots.len(), rows);
        assert_eq!(s.kv_pool.free_blocks(), 320);
    }
}

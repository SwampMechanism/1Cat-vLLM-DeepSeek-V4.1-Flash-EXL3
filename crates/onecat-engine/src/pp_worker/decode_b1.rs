// SPDX-License-Identifier: Apache-2.0
//! Optional refinements of the existing one-token decode graph, local to a TP group.
//! No special wire tag, KV stride, token transfer, draft or verification state.

use super::wire::{PpWireFrame, STEP_MODE_STANDARD};

pub(super) const HORIZONS: [i32; 2] = [512, 1024];

// Low word remains bucket 1. Verify has its own nonzero base, and profiling
// occupies bit 63. Only the two voted decode captures can use these keys.
pub(super) const fn key(h: i32) -> u64 {
    ((h as u64) << 32) | 1
}

pub(super) fn resolve(frame: &PpWireFrame, base: Option<(u64, usize)>, ready: bool) -> Option<i32> {
    let s = &frame.step;
    let x = &s.input;
    if !ready
        || frame.mode != STEP_MODE_STANDARD
        || base != Some((1, 1))
        || s.graph_bucket != Some(1)
        || !x.is_pure_decode
        || x.num_seqs != 1
        || x.num_tokens != 1
        || x.max_q_len != 1
        || x.max_kv_len < 1
        || x.seq_lens != [x.max_kv_len]
        || x.positions != [x.max_kv_len - 1]
        || s.all_greedy
        || s.temperatures != [1.0]
        || s.top_ks != [64]
        || s.requests_logprobs()
    {
        return None;
    }
    // Masks and penalties are still applied by run_standard_sample to the
    // projected logits, outside the graph. No local argmax is consumed.
    HORIZONS.into_iter().find(|&h| x.max_kv_len <= h)
}

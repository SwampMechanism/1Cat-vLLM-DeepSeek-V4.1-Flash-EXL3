// SPDX-License-Identifier: Apache-2.0
//! Fuse only the forward pass. Every scheduler row remains a standalone B1
//! trial, including its proposal, acceptance, rollback, draft and FIFO reply.
use super::coordinator::{InFlightMb, PpCoordinator};
use super::dspark_launch::VerifyWindow;
use super::wire::{B1_TRIAL_ID, PpWireFrame, StageStepReply, TAG_TOKENS, write_frame};
use anyhow::{Result, ensure};
use std::{collections::VecDeque, net::TcpStream, sync::Arc};

#[cfg(all(test, feature = "pp-c4-target"))]
#[path = "paired_rows_tests.rs"]
mod tests;

pub(super) const PAIR_ID: u32 = B1_TRIAL_ID | 1;
const WORDS: usize = 160;
const PACKET: usize = 162;
#[cfg(feature = "pp-near-verify")]
pub(super) const TIERS: [i32; 4] = [512, 1024, 8192, 32768];
#[cfg(not(feature = "pp-near-verify"))]
pub(super) const TIERS: [i32; 3] = [512, 1024, 32768];
pub(super) fn key(h: i32, k: usize) -> u64 {
    ((h as u64) << 32) | super::adaptive_verify::verify_graph_key(2, k)
}
fn tier(len: i32) -> Option<i32> {
    TIERS.into_iter().find(|&h| len <= h)
}

// One credit per *physical* forward. The first of two logical replies
// cannot, by itself, release a credit. Preserve that boundary on carry.
pub(super) struct Feed {
    window: VerifyWindow<Arc<PpWireFrame>>,
    ends: VecDeque<bool>,
    first: Option<Arc<PpWireFrame>>,
    pair: bool,
}
impl Feed {
    pub(super) fn new(isolated: bool, pair: bool, carried: &VecDeque<InFlightMb>) -> Result<Self> {
        let ends: VecDeque<_> = carried.iter().map(|m| !m.paired_with_next).collect();
        ensure!(
            ends.iter().all(|v| *v) || ends == [false, true],
            "invalid paired verify carry"
        );
        let window = VerifyWindow::new(isolated, ends.iter().filter(|v| **v).count())?;
        Ok(Self {
            window,
            ends,
            first: None,
            pair,
        })
    }
    fn enqueue(&mut self, co: &mut PpCoordinator, f: Arc<PpWireFrame>) -> Result<()> {
        if f.micro_batch_id == PAIR_ID {
            self.ends.push_back(false);
        }
        self.ends.push_back(true);
        if let Some(ready) = self.window.offer(f) {
            co.send_and_run_stage0(ready)?;
        }
        Ok(())
    }
    pub(super) fn offer(&mut self, co: &mut PpCoordinator, f: Arc<PpWireFrame>) -> Result<()> {
        if !self.pair {
            return self.enqueue(co, f);
        }
        if let Some(a) = self.first.take() {
            if compatible(&a, &f) {
                return self.enqueue(co, Arc::new(join(Arc::unwrap_or_clone(a), &f)));
            }
            self.enqueue(co, a)?;
        }
        if candidate(&f) {
            self.first = Some(f);
            Ok(())
        } else {
            self.enqueue(co, f)
        }
    }
    pub(super) fn awaiting_partner(&self) -> bool {
        self.first.is_some()
    }
    pub(super) fn flush(&mut self, co: &mut PpCoordinator) -> Result<()> {
        if let Some(f) = self.first.take() {
            self.enqueue(co, f)?;
        }
        Ok(())
    }
    pub(super) fn completed(&mut self, co: &mut PpCoordinator) -> Result<()> {
        if self
            .ends
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("missing verify credit"))?
            && let Some(f) = self.window.completed()?
        {
            co.send_and_run_stage0(f)?;
        }
        Ok(())
    }
    pub(super) fn finish(self, carried: &mut VecDeque<InFlightMb>) -> Result<()> {
        ensure!(
            self.first.is_none() && self.ends.len() == carried.len(),
            "lost logical verify reply"
        );
        self.window
            .finish(self.ends.iter().filter(|v| **v).count())?;
        for (mb, end) in carried.iter_mut().zip(self.ends) {
            mb.paired_with_next = !end;
        }
        Ok(())
    }
}

fn candidate(f: &PpWireFrame) -> bool {
    let s = &f.step;
    f.b1_trial()
        && f.proposal_q.len() == WORDS
        && matches!(s.input.max_q_len, 5 | 6)
        && tier(s.input.max_kv_len).is_some()
        && s.input.reset_state_slots.is_empty()
        && s.top_ks == [64]
        && s.top_ps == [1.0]
        && s.min_ps == [0.0]
        && s.step_offset == 0
        && s.penalty_csr.is_none()
        && s.repetition_penalties == [1.0]
        && s.presence_penalties == [0.0]
        && s.frequency_penalties == [0.0]
        && s.seeds.len() == 1
}
fn compatible(a: &PpWireFrame, b: &PpWireFrame) -> bool {
    if !candidate(a) || !candidate(b) {
        return false;
    }
    let (x, y) = (&a.step.input, &b.step.input);
    if x.max_q_len != y.max_q_len
        || tier(x.max_kv_len) != tier(y.max_kv_len)
        || x.state_slots == y.state_slots
    {
        return false;
    }
    // Only read-only prefix pages may alias. Both second-frame kinds are
    // legal: no maintenance, or the *other* row's own next-round commit.
    disjoint(
        &x.block_table,
        x.max_kv_len,
        &y.block_table,
        y.max_kv_len,
        x.max_q_len,
    ) && b.commit_slots.iter().all(|s| y.state_slots.contains(s))
        && b.prefix_deltas.is_empty()
        && b.kv_copy_dst.iter().all(|p| !x.block_table.contains(p))
}
fn disjoint(a: &[i32], x: i32, b: &[i32], y: i32, k: i32) -> bool {
    let private = |blocks: &[i32], end: i32, other: &[i32]| {
        end >= k
            && blocks
                .get(((end - k) as usize / 16)..(end as usize).div_ceil(16))
                .is_some_and(|write| write.iter().all(|v| *v >= 0 && !other.contains(v)))
    };
    private(a, x, b) && private(b, y, a)
}
fn join(mut a: PpWireFrame, b: &PpWireFrame) -> PpWireFrame {
    a.micro_batch_id = PAIR_ID;
    a.commit_slots.extend_from_slice(&b.commit_slots);
    a.commit_accept_idx.extend_from_slice(&b.commit_accept_idx);
    a.kv_copy_src.extend_from_slice(&b.kv_copy_src);
    a.kv_copy_dst.extend_from_slice(&b.kv_copy_dst);
    a.proposal_q.extend_from_slice(&b.proposal_q);
    let (s, t) = (&mut a.step, &b.step);
    s.graph_bucket = Some(2);
    s.seeds.push(t.seeds[0]);
    s.temperatures.push(t.temperatures[0]);
    s.top_ks.push(t.top_ks[0]);
    s.top_ps.push(t.top_ps[0]);
    s.min_ps.push(t.min_ps[0]);
    s.repetition_penalties.push(t.repetition_penalties[0]);
    s.frequency_penalties.push(t.frequency_penalties[0]);
    s.presence_penalties.push(t.presence_penalties[0]);
    let (x, y) = (&mut s.input, &t.input);
    x.max_blocks_per_seq = x.max_blocks_per_seq.max(y.max_blocks_per_seq);
    let stride = x.max_blocks_per_seq as usize;
    x.block_table.resize(stride, -1);
    x.block_table.extend_from_slice(&y.block_table);
    x.block_table.resize(2 * stride, -1);
    x.positions.extend_from_slice(&y.positions);
    x.token_ids.extend_from_slice(&y.token_ids);
    x.num_seqs = 2;
    x.num_tokens += y.num_tokens;
    x.query_start_loc.push(x.num_tokens);
    x.state_slots.push(y.state_slots[0]);
    x.seq_lens.push(y.seq_lens[0]);
    x.max_kv_len = x.max_kv_len.max(y.max_kv_len);
    a
}

pub(super) fn validate(f: &PpWireFrame) -> Result<()> {
    let s = &f.step;
    let x = &s.input;
    ensure!(
        cfg!(feature = "pp-c4-target")
            && f.mode == super::wire::STEP_MODE_VERIFY6_DSPARK
            && s.graph_bucket == Some(2)
            && !x.is_pure_decode
            && x.num_seqs == 2
            && matches!(x.max_q_len, 5 | 6)
            && x.num_tokens == 2 * x.max_q_len
            && x.token_ids.len() == x.num_tokens as usize
            && x.reset_state_slots.is_empty()
            && x.seq_lens.len() == 2
            && tier(x.max_kv_len).is_some()
            && x.seq_lens.iter().all(|&v| tier(v) == tier(x.max_kv_len))
            && s.temperatures == [1.0; 2]
            && s.top_ks == [64; 2]
            && s.top_ps == [1.0; 2]
            && s.min_ps == [0.0; 2]
            && !s.all_greedy
            && s.step_offset == 0
            && s.seeds.len() == 2
            && s.penalty_csr.is_none()
            && !s.has_penalties_bias_or_mask()
            && !s.requests_logprobs()
            && f.proposal_q.len() == 2 * WORDS,
        "bad paired target"
    );
    let stride = x.max_blocks_per_seq as usize;
    ensure!(
        stride > 0
            && stride.checked_mul(2) == Some(x.block_table.len())
            && disjoint(
                &x.block_table[..stride],
                x.seq_lens[0],
                &x.block_table[stride..],
                x.seq_lens[1],
                x.max_q_len
            ),
        "paired target page alias"
    );
    #[cfg(feature = "pp-sparse-q")]
    for (q, tokens) in f
        .proposal_q
        .chunks_exact(WORDS)
        .zip(x.token_ids.chunks_exact(x.max_q_len as usize))
    {
        super::sparse_q::validate(q, tokens, 129_280)?;
    }
    Ok(())
}

#[cfg(feature = "pp-c4-target")]
pub(super) fn project(frame: &PpWireFrame, row: usize) -> super::wire::PpStepWire {
    let mut s = frame.step.clone();
    let x = &mut s.input;
    let k = x.max_q_len as usize;
    let stride = x.max_blocks_per_seq as usize;
    x.positions = x.positions[row * k..(row + 1) * k].to_vec();
    x.token_ids = x.token_ids[row * k..(row + 1) * k].to_vec();
    x.block_table = x.block_table[row * stride..(row + 1) * stride].to_vec();
    x.state_slots = vec![x.state_slots[row]];
    x.seq_lens = vec![x.seq_lens[row]];
    x.max_kv_len = x.seq_lens[0];
    x.num_seqs = 1;
    x.num_tokens = k as i32;
    x.query_start_loc.truncate(2);
    s.graph_bucket = Some(1);
    s.seeds = vec![s.seeds[row]];
    s.top_ks.truncate(1);
    s.top_ps.truncate(1);
    s.min_ps.truncate(1);
    s.temperatures.truncate(1);
    s.repetition_penalties.truncate(1);
    s.presence_penalties.truncate(1);
    s.frequency_penalties.truncate(1);
    s
}

fn split(reply: StageStepReply) -> Result<[StageStepReply; 2]> {
    let StageStepReply::Verify6Dspark {
        groups,
        paired_horizon: true,
        accepted_counts,
        accepted_tokens,
        new_drafts,
        logprobs,
    } = reply
    else {
        anyhow::bail!("wrong paired target reply");
    };
    ensure!(
        groups.len() == 2 * PACKET
            && new_drafts.len() == 10
            && logprobs.is_empty()
            && accepted_counts.len() == 2
            && accepted_counts.iter().all(|c| (1..=6).contains(c))
            && accepted_tokens.len() == (accepted_counts[0] + accepted_counts[1]) as usize,
        "malformed paired target reply"
    );
    let cuts = [0, accepted_counts[0] as usize, accepted_tokens.len()];
    Ok(std::array::from_fn(|i| StageStepReply::Verify6Dspark {
        groups: groups[i * PACKET..(i + 1) * PACKET].to_vec(),
        paired_horizon: true,
        accepted_counts: vec![accepted_counts[i]],
        accepted_tokens: accepted_tokens[cuts[i]..cuts[i + 1]].to_vec(),
        new_drafts: new_drafts[i * 5..(i + 1) * 5].to_vec(),
        logprobs: vec![],
    }))
}

pub(super) fn write_reply(sock: &mut TcpStream, id: u32, reply: StageStepReply) -> Result<()> {
    if id == PAIR_ID {
        for part in split(reply)? {
            write_frame(sock, TAG_TOKENS, &part.encode_tagged(B1_TRIAL_ID))?;
        }
        Ok(())
    } else {
        write_frame(sock, TAG_TOKENS, &reply.encode_tagged(id))
    }
}

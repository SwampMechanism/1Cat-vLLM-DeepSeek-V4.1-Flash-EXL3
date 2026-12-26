// SPDX-License-Identifier: Apache-2.0
//! Compact DSpark5 context for one *completed* PP prompt boundary. The PP
//! scheduler owns publication and pins. A local stamp is only a check on a
//! restore command, never a source of hits. All copies use the compute stream.

use anyhow::{Context, Result, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session, mem};
use onecat_plan::exl3::{WINDOW_ROW_BYTES, WINDOW_TOKENS};
use onecat_plan::{KvCodecKind, SM70ExecutionPlan};

use super::super::types::{DSPARK_BLOCK_SIZE, DSPARK_NUM_LAYERS, DSPARK_RING_LEN};
use super::{DeepseekV41Rank, StepInput, window_segments};

// The nonnegative snapshot field travels in the existing PP window-copy
// record. Never tag the active slot or store a ticket in the Radix allocator.
const TAG: i32 = 1 << 30;
const MAX_GENERATION: u32 = (TAG as u32 - 1) >> 8;
const CELLS: usize = 32;
const STRIDE: usize = DSPARK_RING_LEN as usize;
const LAYER_BYTES: usize = WINDOW_TOKENS * WINDOW_ROW_BYTES;
const CELL_BYTES: usize = DSPARK_NUM_LAYERS * LAYER_BYTES;
const AUX_ROWS: usize = 4 * WINDOW_TOKENS;

pub(super) fn tagged(ticket: i32) -> bool {
    ticket >= TAG
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    ticket: i32,
    end: usize,
}

impl Stamp {
    fn slot(self) -> i32 {
        self.ticket & 255
    }

    fn index(self) -> usize {
        self.slot() as usize % CELLS
    }

    fn generation(self) -> u32 {
        (self.ticket as u32 >> 8) & MAX_GENERATION
    }
}

#[derive(Default)]
struct Owners {
    latest: u32,
    cells: [Option<Stamp>; CELLS],
}

impl Owners {
    fn invalidate(&mut self, cp: usize) {
        let cell = &mut self.cells[cp % CELLS];
        if cell.is_some_and(|s| s.slot() as usize == cp) {
            *cell = None;
        }
    }

    fn begin(&mut self, stamp: Stamp) -> Result<()> {
        ensure!(stamp.generation() > self.latest, "stale draft save");
        self.latest = stamp.generation();
        self.cells[stamp.index()] = None;
        Ok(())
    }

    fn finish(&mut self, stamp: Stamp) {
        self.cells[stamp.index()] = Some(stamp);
    }

    fn matches(&self, stamp: Stamp) -> bool {
        self.cells[stamp.index()] == Some(stamp)
    }
}

pub(in crate::deepseek_v41) struct TailStorage {
    buffer: DeviceBuffer,
    owners: Owners,
}

impl TailStorage {
    pub(super) fn invalidate(&mut self, cp: usize) {
        self.owners.invalidate(cp);
    }
}

fn complete_context(active: i32, end: usize, slots: &[i32], positions: &[i32]) -> bool {
    active >= 0
        && end >= WINDOW_TOKENS
        && end.is_multiple_of(16)
        && slots.len() == WINDOW_TOKENS
        && slots.iter().all(|&s| s == active)
        && positions.len() == WINDOW_TOKENS
        && positions
            .iter()
            .enumerate()
            .all(|(i, &pos)| pos >= 0 && pos as usize == end - WINDOW_TOKENS + i)
}

impl DeepseekV41Rank {
    /// Each cell is direct-mapped by physical MLA checkpoint slot. The
    /// scheduler must not replace a different slot's pinned cell on collision.
    pub const DRAFT_TAIL_CELLS: usize = CELLS;

    /// Generation zero and wrap are both refused. Ordinary checkpoints use
    /// untagged IDs in [0, 256); legacy workers cannot accept a tagged copy.
    pub fn draft_tail_ticket(slot: i32, generation: u32) -> Option<i32> {
        ((0..256).contains(&slot) && (1..=MAX_GENERATION).contains(&generation))
            .then_some(TAG | (generation as i32) << 8 | slot)
    }

    pub fn draft_tail_profile(plan: &SM70ExecutionPlan) -> bool {
        plan.exl3_partition
            .as_ref()
            .is_some_and(|p| p.split == 20 && !p.ep)
            && (plan.pp_size, plan.tp_size, plan.dcp_size) == (2, 4, 1)
            && plan.kv_codec == KvCodecKind::Fp16
            && plan.block_size == 16
            && plan.mtp_steps == DSPARK_BLOCK_SIZE
            && plan.prefill_chunk == 1024
            && plan.enable_prefix_cache
            && crate::blocks::resolve_max_batch(plan) <= 4
    }

    /// A four-row PP worker can capture at most 4*128 prefill rows or 4*6
    /// verify rows. Rebudget unused aux capacity, never the history pool or
    /// active/dummy rings. Separate allocations keep graph scratch disjoint.
    pub(in crate::deepseek_v41) fn reserve_draft_tails(
        &self,
        sess: &Session,
        capacity: usize,
        stream: OnecatStream,
    ) -> Result<(usize, Option<TailStorage>)> {
        if (self.pp_size, self.pp_stage, self.tp_size) != (2, 1, 4)
            || (self.start_layer, self.end_layer) != (20, 40)
            || self
                .mla_layout
                .is_none_or(|l| l.packed || l.checkpoints == 0)
            || self.block_size != 16
            || (self.hidden_size, self.head_dim) != (5120, 512)
            || self.step_io.max_batch > 4
            || capacity < 1024
        {
            return Ok((capacity, None));
        }
        let bytes = CELLS * CELL_BYTES;
        ensure!(
            bytes <= (capacity - AUX_ROWS) * 3 * self.hidden_size as usize * 2,
            "draft endpoints exceed aux reserve"
        );
        let bank = TailStorage {
            buffer: sess.alloc_zeroed(bytes, stream)?,
            owners: Owners::default(),
        };
        Ok((AUX_ROWS, Some(bank)))
    }

    fn draft_stamp(&self, ticket: i32, active: i32, x: &StepInput, restore: bool) -> Result<Stamp> {
        let first = usize::try_from(*x.positions.first().context("missing draft position")?)?;
        let end = usize::try_from(x.max_kv_len)?;
        let n = usize::try_from(x.num_tokens)?;
        let boundary = if restore { first } else { end };
        let stamp = Stamp {
            ticket,
            end: boundary,
        };
        let stage = match self.pp_stage {
            0 => {
                (self.start_layer, self.end_layer) == (0, 20) && self.comp_cache_ratios == [2, 2, 2]
            }
            1 => {
                (self.start_layer, self.end_layer) == (20, 40)
                    && self.comp_cache_ratios == [1]
                    && self.layers.iter().map(|l| l.global_id).eq(20..40)
                    && self.has_dspark()
            }
            _ => false,
        };
        ensure!(
            tagged(ticket)
                && stamp.generation() > 0
                && stage
                && self.pp_external_io
                && (self.pp_size, self.tp_size) == (2, 4)
                && self.block_size == 16
                && !self.verify_save_c2
                && self
                    .mla_layout
                    .is_some_and(|l| !l.packed && (stamp.slot() as usize) < l.checkpoints)
                && boundary >= WINDOW_TOKENS
                && boundary.is_multiple_of(16)
                && first.is_multiple_of(16)
                && first.checked_add(n) == Some(end)
                && x.max_kv_len <= self.graph_max_kv_len
                && (self.pp_stage == 0 || x.max_kv_len <= self.max_rope_pos)
                && (0..self.dummy_state_slot).contains(&active)
                && !x.is_pure_decode
                && x.num_seqs == 1
                && x.state_slots == [active]
                && x.query_start_loc == [0, x.num_tokens]
                && x.seq_lens == [x.max_kv_len]
                && x.positions.iter().copied().eq(first as i32..x.max_kv_len)
                && x.vision_inputs.is_empty()
                && x.mrope_positions.is_none()
                && x.rope_pos_deltas.is_empty()
                && x.lora_adapter_ids.is_empty()
                && if restore {
                    (1..WINDOW_TOKENS).contains(&n)
                        && x.reset_state_slots == [active]
                        && x.engram_prefix_seeds.len() == 1
                        && x.logit_token_indices == [x.num_tokens - 1]
                } else {
                    (WINDOW_TOKENS..=1024).contains(&n) && x.logit_token_indices.is_empty()
                },
            "invalid draft endpoint frame"
        );
        Ok(stamp)
    }

    /// Called immediately after forward. A tagged frame is always prompt-only:
    /// consume its actual aux metadata exactly once, then copy the fully written
    /// context. The usual no-logits sync on *every* rank precedes the PP ACK.
    pub fn save_pp_windows(
        &mut self,
        copies: &[(i32, i32)],
        input: &StepInput,
        sess: &Session,
        ctx: &mut Option<(Vec<i32>, Vec<i32>)>,
        stream: OnecatStream,
    ) -> Result<()> {
        let &[(active, ticket)] = copies else {
            return self.save_mla_windows(copies, input, stream);
        };
        if !tagged(ticket) {
            return self.save_mla_windows(copies, input, stream);
        }
        let stamp = self.draft_stamp(ticket, active, input, false)?;
        if self.pp_stage == 1 {
            let (slots, positions) = ctx.take().context("missing draft endpoint aux")?;
            let ds = self.dspark_mut()?;
            ensure!(
                ds.aux_capture_count == WINDOW_TOKENS as i32
                    && ds.aux_capture_direct == (input.num_tokens == WINDOW_TOKENS as i32)
                    && complete_context(active, stamp.end, &slots, &positions),
                "incomplete draft endpoint context"
            );
            ds.draft_tail
                .as_mut()
                .context("missing draft bank")?
                .owners
                .begin(stamp)?;
            self.dspark_commit_context_kv(sess, &slots, &positions, stream)?;
        }
        self.transfer_window(active, stamp.slot(), input, false, stream)?;
        if self.pp_stage == 1 {
            self.copy_draft_tail(stamp, active, false, stream)?;
            self.dspark_mut()?
                .draft_tail
                .as_mut()
                .context("missing draft bank")?
                .owners
                .finish(stamp);
        }
        Ok(())
    }

    pub(super) fn restore_draft_endpoint(
        &mut self,
        ticket: i32,
        active: i32,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let stamp = self.draft_stamp(ticket, active, input, true)?;
        if self.pp_stage == 1 {
            let bank = self
                .dspark_ref()?
                .draft_tail
                .as_ref()
                .context("missing draft bank")?;
            ensure!(
                bank.owners.matches(stamp),
                "draft endpoint generation mismatch"
            );
        }
        self.transfer_window(active, stamp.slot(), input, true, stream)?;
        if self.pp_stage == 1 {
            self.copy_draft_tail(stamp, active, true, stream)?;
        }
        Ok(())
    }

    fn copy_draft_tail(
        &self,
        stamp: Stamp,
        active: i32,
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let ds = self.dspark_ref()?;
        let tails = &ds.draft_tail.as_ref().context("missing draft bank")?.buffer;
        let base = active as usize * STRIDE;
        ensure!(
            ds.layers.len() == DSPARK_NUM_LAYERS
                && ds.ctx_rings.len() == DSPARK_NUM_LAYERS
                && tails.len() >= CELLS * CELL_BYTES
                && ds
                    .ctx_rings
                    .iter()
                    .all(|ring| ring.len() >= (base + STRIDE) * WINDOW_ROW_BYTES),
            "invalid draft endpoint buffers"
        );
        for (layer, ring) in ds.ctx_rings.iter().enumerate() {
            let target = stamp.index() * CELL_BYTES + layer * LAYER_BYTES;
            for (offset, dst, rows) in window_segments(stamp.end, STRIDE) {
                if rows == 0 {
                    continue;
                }
                let from = (ring, (base + offset) * WINDOW_ROW_BYTES);
                let to = (tails, target + dst * WINDOW_ROW_BYTES);
                let (src, dest) = if restore { (to, from) } else { (from, to) };
                mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(dest.0, dest.1),
                    DevicePtr::from_buf_offset(src.0, src.1),
                    rows * WINDOW_ROW_BYTES,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "dspark_tail_tests.rs"]
mod tests;

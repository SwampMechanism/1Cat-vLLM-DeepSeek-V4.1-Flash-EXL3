// SPDX-License-Identifier: Apache-2.0
//! PP1: L20 stores all nonlocal state. Invalidate only the unobservable
//! active windows of this request; never touch any saved or sibling row.

use anyhow::{Context, Result, ensure};
use onecat_ops::{DeviceMutPtr, OnecatStream, mem};
use onecat_plan::exl3::WINDOW_ROW_BYTES;

use super::DeepseekV41Rank;
use crate::GraphCaptureDims;

impl DeepseekV41Rank {
    pub(super) fn reset_unobserved_windows(
        &self,
        slot: i32,
        dims: GraphCaptureDims,
        logits: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<()> {
        let layout = self
            .mla_layout
            .context("history prefill without MLA layout")?;
        let slot = usize::try_from(slot)?;
        ensure!(
            cfg!(feature = "pp-history-prefill")
                && !layout.packed
                && slot + 1 < layout.slots
                && self.pp_external_io
                && (self.pp_size, self.pp_stage, self.tp_size) == (2, 1, 4)
                && (self.start_layer, self.end_layer, self.head_dim) == (20, 40, 512)
                && (dims.num_seqs, dims.num_tokens, dims.max_q_len) == (1, 1024, 1024)
                && matches!(logits, Some([]))
                && !self.verify_save_c2
                && self.step_image_runs.is_empty()
                && self
                    .dspark
                    .as_ref()
                    .is_some_and(|d| d.aux_capture_count == 0)
                && self.win_kv_caches.len() == 20
                && self.layers.len() == 20
                && self.layers.iter().enumerate().all(|(i, layer)| {
                    layer.global_id == 20 + i
                        && layer.win_cache_slot == i
                        && layer.ratio == 1
                        && layer.engram.is_none()
                        && layer.compressor.is_some() == (i == 0)
                        && (i != 0 || layer.indexer.as_ref().is_some_and(|x| x.wk.is_some()))
                }),
            "invalid PP1 history-only frame"
        );
        let bytes = layout.stride * WINDOW_ROW_BYTES;
        for buf in self.win_kv_caches.iter().skip(1) {
            ensure!((slot + 1) * bytes <= buf.len(), "short PP1 ring");
            mem::memset_async(
                DeviceMutPtr::from_buf_offset(buf, slot * bytes),
                0,
                bytes,
                stream,
            )?;
        }
        Ok(())
    }
}

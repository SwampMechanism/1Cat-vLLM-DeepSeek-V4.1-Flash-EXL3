// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GPU Engram weights loader, decode, FP8 wkv, TP4 AllGather, & FP32 gate.

use std::path::Path;
use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp8Desc,
    OnecatNgramGateDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::engram_host::{FetchMode, wait_engram_ticket_and_upload};
use super::types::{DSV41_ENGRAM_HEADS, DSV41_RMS_EPS, V41_QPN8_DIRECT_MAX_M};
use onecat_weights::{SafetensorsSource, WeightSource};

#[cfg(feature = "engram-gate-tp4")]
#[path = "engram_gate_tp4.rs"]
mod gate_tp4;

pub(super) struct EngramGpuWeights {
    #[cfg(feature = "engram-gate-tp4")]
    owner: Option<gate_tp4::Owner>,
    pub(super) channel: usize,
    pub(super) row_bias: i32,
    pub(super) q_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) k_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) wkv_codes_fp8: DeviceBuffer,   // [local_cols, 6144] FP8 E4M3 (prepacked to QPN8)
    pub(super) wkv_scales_fp32: DeviceBuffer, // [local_cols/32, 192] FP32
    pub(super) local_cols: i32,               // 5*H / tp_size = 6400
    pub(super) wkv_qpn8: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_engram_gpu_weights(
    sess: &Session,
    small_path: &Path,
    layer_id: usize,
    channel: usize,
    row_bias: i32,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
    stream: OnecatStream,
) -> Result<EngramGpuWeights> {
    let sf = SafetensorsSource::open(small_path)?;
    let prefix = format!("layers.{layer_id}.engram");
    #[cfg(feature = "engram-gate-tp4")]
    let owner = gate_tp4::Owner::admit(
        small_path,
        tp_size,
        rank,
        layer_id,
        hidden_size,
        row_bias,
        stream,
    )?;
    #[cfg(feature = "engram-gate-tp4")]
    if let Some(layout) = owner {
        layout.check_source(&sf)?;
    }

    let bf16_to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                f32::from_bits(bits << 16)
            })
            .collect()
    };

    let q_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.q_weight"))?);
    let k_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.k_weight"))?);
    anyhow::ensure!(
        q_f32.len() == 4 * hidden_size && k_f32.len() == q_f32.len(),
        "invalid {prefix} gate shape"
    );
    let q_weight_fp32 = sess.alloc_buffer(q_f32.len() * 4)?;
    let k_weight_fp32 = sess.alloc_buffer(k_f32.len() * 4)?;

    let total_cols = 5 * hidden_size; // 25600
    let local_cols = total_cols / tp_size; // 6400
    let read_projection = |suffix: &str, block: usize| {
        let key = format!("{prefix}.wkv.{suffix}");
        #[cfg(feature = "engram-gate-tp4")]
        if let Some(layout) = owner {
            return layout.read(&sf, &key, block);
        }
        let rows = local_cols / block;
        sf.read_row_slice(&key, rank * rows, rows)
    };
    let w_bytes = read_projection("weight", 1)?;
    anyhow::ensure!(
        w_bytes.len() == local_cols * 6144,
        "invalid {prefix} wkv weight shape"
    );
    let wkv_codes_fp8 = sess.alloc_buffer(w_bytes.len())?;

    let local_sn = local_cols / 32; // 200
    let s_u8 = read_projection("scale", 32)?;
    anyhow::ensure!(
        s_u8.len() == local_sn * 192,
        "invalid {prefix} wkv scale shape"
    );
    let s_f32: Vec<f32> = s_u8
        .into_iter()
        .map(|b| {
            if b == 255 {
                f32::NAN
            } else {
                let shifted = (b as i32) - row_bias;
                if shifted <= 0 {
                    f32::from_bits(0x0040_0000) * 2.0f32.powi(shifted)
                } else {
                    f32::from_bits((shifted as u32) << 23)
                }
            }
        })
        .collect();
    let wkv_scales_fp32 = sess.alloc_buffer(s_f32.len() * 4)?;
    let upload = (|| -> Result<()> {
        q_weight_fp32.copy_from_host_slice(&q_f32, stream)?;
        k_weight_fp32.copy_from_host_slice(&k_f32, stream)?;
        wkv_codes_fp8.copy_from_host_slice(&w_bytes, stream)?;
        wkv_scales_fp32.copy_from_host_slice(&s_f32, stream)?;
        Ok(())
    })();
    #[cfg(feature = "engram-gate-tp4")]
    if owner.is_some() {
        // Load only. Keep both host slices and destinations alive on partial failure.
        onecat_ops::mem::stream_sync(stream)?;
    }
    upload?;
    let weights = EngramGpuWeights {
        #[cfg(feature = "engram-gate-tp4")]
        owner,
        channel,
        row_bias,
        q_weight_fp32,
        k_weight_fp32,
        wkv_codes_fp8,
        wkv_scales_fp32,
        local_cols: local_cols as i32,
        wkv_qpn8: false,
    };
    #[cfg(feature = "engram-gate-tp4")]
    if owner.is_some() {
        gate_tp4::preflight(sess, &weights, stream)?;
        if rank == 0 {
            tracing::info!(layer_id, "Engram TP4 gate+V: local Atlas probe passed");
        }
    }
    Ok(weights)
}

impl DeepseekV41Rank {
    pub(super) fn prepare_engram_rows(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        // PP0 owns both 1214 channels (layers 1 and 14). Start the first
        // channel's pread before preparing the second even on graph replay.
        // Both H2Ds remain on compute and precede the prep-complete event.
        let overlap = self.engram_channels.len() > 1;
        // This boundary sees StepInput, not the wire mode. A prompt-only
        // tail matching the exact same shape is safe too (no async prefill).
        let fast = cfg!(feature = "engram-fast-prep")
            && !async_bg
            && self.pp_size == 2
            && self.pp_stage == 0
            && self.tp_size == 4
            && self.mla_layout.is_some()
            && self.engram_channels.len() == 2
            && self.engram_channels.iter().all(|ch| ch.host.is_split())
            && FetchMode::short_step(input, padded_tokens);
        for (i, channel) in self.engram_channels.iter().enumerate() {
            let mode = if fast {
                FetchMode::Short
            } else if async_bg || (overlap && i + 1 < self.engram_channels.len()) {
                FetchMode::Background
            } else {
                FetchMode::Inline
            };
            let ticket = channel.host.start_fetch_for_step(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                mode,
            )?;
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            *pending = Some(ticket);
        }
        if !async_bg {
            for channel in &self.engram_channels {
                let ticket = channel
                    .pending
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("missing Engram graph ticket"))?;
                // Each rank owns its stream and raw buffer. Don't serialize
                // the four H2D submissions on a shared Ready ticket.
                wait_engram_ticket_and_upload(&ticket, &channel.raw, stream, fast)?;
            }
        }
        Ok(())
    }

    pub(super) fn run_engram(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        #[cfg(feature = "engram-gate-tp4")]
        let gate = engram
            .owner
            .map(|layout| layout.bind(self, engram, comm, num_tokens, stream))
            .transpose()?;
        let channel = &self.engram_channels[engram.channel];
        let pending = channel
            .pending
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
            .take();
        if let Some(ticket) = pending {
            // Only eager TP prefills beyond the entire decode/verify staging
            // range. Each rank uploads into its own raw buffer on compute.
            let concurrent = self.tp_size > 1 && num_tokens as usize > self.step_io.max_pad_tokens;
            wait_engram_ticket_and_upload(&ticket, &channel.raw, stream, concurrent)?;
        }
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        ops_mhc::ngram_embed_decode_rows_fp16(
            DevicePtr::from_buf(&channel.raw),
            DeviceMutPtr::from_buf(&self.d_engram_emb),
            num_rows,
            engram.row_bias,
            stream,
        )?;

        let (wkv_layout, wkv_ws, wkv_ws_bytes) = if engram.wkv_qpn8 {
            if num_tokens <= V41_QPN8_DIRECT_MAX_M {
                let bytes = super::types::qpn8_pack_bytes(
                    super::pair_math::width(num_tokens),
                    engram.local_cols,
                    6144,
                    self.d_workspace.len(),
                );
                (
                    OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    if bytes == 0 {
                        ptr::null_mut()
                    } else {
                        self.d_workspace.as_mut_ptr()
                    },
                    bytes,
                )
            } else {
                (
                    OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    self.d_workspace.as_mut_ptr(),
                    self.d_workspace.len(),
                )
            }
        } else {
            (
                OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                self.d_workspace.as_mut_ptr(),
                self.d_workspace.len(),
            )
        };
        let wkv_desc = OnecatGemmFp8Desc {
            input: self.d_engram_emb.as_ptr(),
            weight_codes: engram.wkv_codes_fp8.as_ptr(),
            weight_scales: engram.wkv_scales_fp32.as_ptr(),
            bias: ptr::null(),
            output: self.d_engram_local.as_mut_ptr(),
            workspace: wkv_ws,
            workspace_bytes: wkv_ws_bytes,
            m: num_tokens,
            n: engram.local_cols,
            k: 6144,
            block_n: 32,
            block_k: 32,
            layout: wkv_layout,
        };
        super::pair_math::engram(sess, &wkv_desc, stream)?;

        #[cfg(feature = "engram-gate-tp4")]
        if let Some(gate) = gate {
            // Owner shards cannot be interpreted by the contiguous Atlas path.
            return gate.run();
        }
        let total = num_tokens as usize;
        let local_cols = engram.local_cols as usize;
        let hidden_stride_bytes = (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let gathered_bytes_per_row = self.tp_size * local_cols * 2;
        // Borrow `d_workspace` when prefilling, capped to the 16 MiB NVLink P2P oneshot
        // window when TP > 1 so Engram AllGather never falls back to slow NCCL!
        let max_ws_bytes = if self.tp_size > 1 {
            self.d_workspace.len().min(16 * 1024 * 1024)
        } else {
            self.d_workspace.len()
        };
        let (use_ws_gather, chunk) =
            if total > self.engram_gather_chunk_rows && max_ws_bytes >= gathered_bytes_per_row {
                (true, (max_ws_bytes / gathered_bytes_per_row).max(1))
            } else {
                (false, self.engram_gather_chunk_rows.max(1))
            };

        let gate_span = |mut start: usize, end: usize| -> Result<()> {
            while start < end {
                let rows = (end - start).min(chunk);
                let local_ptr =
                    DevicePtr::from_buf_offset(&self.d_engram_local, start * local_cols * 2);
                let gathered_ptr = if self.tp_size > 1 {
                    let dst_buf = if use_ws_gather {
                        &self.d_workspace
                    } else {
                        &self.d_engram_gathered
                    };
                    ops_comm::all_gather(
                        require_comm(comm, "DeepSeek-V4.1 Engram all_gather")?,
                        local_ptr,
                        DeviceMutPtr::from_buf(dst_buf),
                        rows * local_cols,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    DevicePtr::from_buf(dst_buf)
                } else {
                    local_ptr
                };

                let hidden_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_hidden_fp32, start * hidden_stride_bytes);
                ops_mhc::ngram_embed_gate_fp32(
                    &OnecatNgramGateDesc {
                        key: gathered_ptr.as_ptr(),
                        q_weight_fp32: DevicePtr::from_buf(&engram.q_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        k_weight_fp32: DevicePtr::from_buf(&engram.k_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        hidden_inout_fp32: hidden_ptr.as_typed_mut_ptr::<f32>(),
                        num_tokens: rows as i32,
                        hidden_size: self.hidden_size,
                        tp_size: self.tp_size as i32,
                        local_cols: engram.local_cols,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
                    stream,
                )?;
                start += rows;
            }
            Ok(())
        };
        if self.step_image_runs.is_empty() {
            return gate_span(0, total);
        }
        // Gate = 0 on image rows. Slice before AllGather so the rank stride
        // seen by the gate kernel is the actual number of gathered text rows.
        for (rows, image) in &self.step_image_runs {
            if !*image {
                gate_span(rows.start, rows.end)?;
            }
        }
        Ok(())
    }
}

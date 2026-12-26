// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 per-stage layer weight binding and SM70 QPN / QPN8 prepacking.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMoeMxfp4PrepackDesc,
    OnecatQuantLayout, OnecatStream, Session,
};
use onecat_vision::deepseek_vit::DeepseekV41VisionTower;
use onecat_weights::{SafetensorsSource, WeightArena, WeightSource, pack_ops::bytes_to_f32};

use crate::LinearWeight;

use super::EngramChannel;
use super::engram::load_engram_gpu_weights;
use super::types::{
    CompressorWeights, DSV41_IMAGE_TOKEN_ID, DeepseekV41Layer, Exl3Experts, MhcWeights,
    MlaIndexerWeights, MoeGeometry, MoeWeights, Mxfp4Experts, QpnScales, RoutedExperts,
    dsv41_compress_ratio, dsv41_is_index_source, dsv41_is_kv_source, dsv41_kv_source_of,
    prepack_fp8_qpn8_in_place,
};

// Never infer the sidecar width from a target layer, which may have a rotating
// EXL3 slice. Legacy flat MXFP4 W13 has 2*I rows of H/2 bytes per expert.
fn w13_width(
    shape: &[i64],
    bytes: u64,
    layout: OnecatQuantLayout,
    experts: i32,
    hidden: i32,
) -> Result<i32> {
    let stride = u64::try_from(experts)? * u64::try_from(hidden)?;
    let inter = if let [e, rows, ..] = *shape {
        ensure!(
            e == i64::from(experts) && rows > 0 && rows % 2 == 0,
            "invalid W13 shape {shape:?} for {experts} experts"
        );
        i32::try_from(rows)? / 2
    } else {
        let width = bytes.checked_div(stride).context("invalid W13 stride")?;
        i32::try_from(width)?
    };
    ensure!((1..=i32::MAX / 2).contains(&inter), "invalid W13 width");
    if layout == OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41 {
        ensure!(
            stride.checked_mul(inter as u64) == Some(bytes),
            "invalid MXFP4 W13 byte count"
        );
    }
    Ok(inter)
}

impl Mxfp4Experts {
    pub(super) fn bind(
        arena: &WeightArena,
        lp: &str,
        num_experts: i32,
        hidden_size: i32,
    ) -> Result<Self> {
        let prefix = format!("{lp}.ffn.experts");
        let (w13, ptr) = arena.get(&format!("{prefix}.w13.weight"))?;
        let intermediate_size =
            w13_width(&w13.shape, w13.nbytes, w13.layout, num_experts, hidden_size)
                .with_context(|| format!("invalid {prefix}.w13.weight"))?;
        Ok(Self {
            w13_codes: DevicePtr::from_raw(ptr),
            w13_scales: DevicePtr::from_raw(arena.get(&format!("{prefix}.w13.scale"))?.1),
            w2_codes: DevicePtr::from_raw(arena.get(&format!("{prefix}.w2.weight"))?.1),
            w2_scales: DevicePtr::from_raw(arena.get(&format!("{prefix}.w2.scale"))?.1),
            layout: w13.layout,
            intermediate_size,
            qpn: None,
        })
    }

    pub(super) fn prepack(
        &mut self,
        sess: &Session,
        workspace: &DeviceBuffer,
        num_experts: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let inter = self.intermediate_size;
        if self.layout != OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41
            || hidden_size % 64 != 0
            || inter % 64 != 0
        {
            return Ok(());
        }
        let bytes = usize::try_from(num_experts)? * std::mem::size_of::<f32>();
        let qpn = QpnScales {
            w13: sess.alloc_buffer(bytes)?,
            w2: sess.alloc_buffer(bytes)?,
        };
        for (codes, scales, global, n_rows, k_cols) in [
            (
                self.w13_codes,
                self.w13_scales,
                &qpn.w13,
                2 * inter,
                hidden_size,
            ),
            (self.w2_codes, self.w2_scales, &qpn.w2, hidden_size, inter),
        ] {
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: DeviceMutPtr::from_raw_u64(codes.as_u64()).as_mut_ptr(),
                    scales_inout: DeviceMutPtr::from_raw_u64(scales.as_u64()).as_mut_ptr(),
                    gscales_out: DeviceMutPtr::from_buf(global).as_typed_mut_ptr::<f32>(),
                    workspace: workspace.as_mut_ptr(),
                    workspace_bytes: workspace.len(),
                    num_experts,
                    n_rows,
                    k_cols,
                },
                stream,
            )?;
        }
        self.qpn = Some(qpn);
        Ok(())
    }
}

const REQUIRE_VISION: &str = ".require-dsv41-vision";

// A packed bias is replicated like the text gate. Older EXL3 arenas need a
// rank-owned FP32 copy from the same safetensors source as the native ViT.
fn bind_bias_vl(
    sess: &Session,
    arena: &WeightArena,
    source: Option<&SafetensorsSource>,
    name: &str,
    experts: i32,
    owned: &mut Vec<DeviceBuffer>,
    stream: OnecatStream,
) -> Result<Option<DevicePtr>> {
    if let Some((meta, ptr)) = arena.get_opt(name) {
        ensure!(
            meta.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                && meta.shape == [i64::from(experts)]
                && meta.nbytes == experts as u64 * 4,
            "invalid packed {name}: expected FP32 [{experts}]"
        );
        return Ok(Some(DevicePtr::from_raw(ptr)));
    }
    let Some(sf) = source else {
        return Ok(None);
    };
    let Some(meta) = sf.meta(name) else {
        return Ok(None);
    };
    ensure!(
        meta.shape == [experts as usize],
        "invalid {name}: expected [{experts}], got {:?}",
        meta.shape
    );
    let bytes = bytes_to_f32(meta.dtype, &sf.read_tensor_vec(name)?)
        .with_context(|| format!("cannot convert {name} to FP32"))?;
    ensure!(bytes.len() == experts as usize * 4, "invalid {name} size");
    let buf = sess.alloc_buffer(bytes.len())?;
    buf.copy_from_host_slice(&bytes, stream)?;
    let ptr = DevicePtr::from_buf(&buf);
    owned.push(buf);
    Ok(Some(ptr))
}

pub(super) struct BoundStageLayers {
    pub(super) layers: Vec<DeepseekV41Layer>,
    pub(super) owned_bias_vl: Vec<DeviceBuffer>,
    pub(super) dsv41_vision: Option<Box<DeepseekV41VisionTower>>,
    pub(super) num_c2_states: usize,
    pub(super) local_idx_heads: i32,
    pub(super) idx_dim: i32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_stage_layers(
    sess: &Session,
    arena: &WeightArena,
    model_dir: &Path,
    pp_stage: usize,
    start_layer: usize,
    end_layer: usize,
    rank: usize,
    tp_size: usize,
    geometry: MoeGeometry,
    engram_channels: &[EngramChannel],
    comp_cache_ratios: &mut Vec<i32>,
    kv_source_to_slot: &mut Vec<(usize, usize)>,
    stream: OnecatStream,
) -> Result<BoundStageLayers> {
    let hidden_size = geometry.hidden_size;
    let num_experts = geometry.num_experts;
    let require_vision = !model_dir.as_os_str().is_empty()
        && model_dir
            .join(REQUIRE_VISION)
            .try_exists()
            .with_context(|| format!("cannot check {REQUIRE_VISION} in {}", model_dir.display()))?;
    ensure!(
        !require_vision
            || ((pp_stage == 0) == (start_layer == 0)
                && (start_layer == 0) == arena.has("embed_tokens.weight")),
        "{REQUIRE_VISION}: PP0 must own layer 0 and embed_tokens.weight (stage {pp_stage})"
    );
    let mut owned_bias_vl = Vec::new();
    let source = if model_dir.is_dir()
        && (start_layer..end_layer).any(|l| !arena.has(&format!("layers.{l}.ffn.gate.bias_vl")))
    {
        match SafetensorsSource::open(model_dir) {
            Ok(sf) => Some(sf),
            Err(e) if require_vision => anyhow::bail!(
                "{REQUIRE_VISION}: PP{pp_stage} cannot load gate.bias_vl from {}: {e:#}",
                model_dir.display()
            ),
            Err(_) => None,
        }
    } else {
        None
    };
    let mut layers = Vec::with_capacity(end_layer - start_layer);
    let mut num_c2_states = 0usize;
    let mut local_idx_heads: i32 = 8;
    let mut idx_dim: i32 = 128;

    for (local_i, l) in (start_layer..end_layer).enumerate() {
        let lp = format!("layers.{l}");
        let ratio = dsv41_compress_ratio(l);
        let attn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn_norm.weight"))?.1);
        let ffn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn_norm.weight"))?.1);
        let q_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.q_norm.weight"))?.1);
        let kv_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.kv_norm.weight"))?.1);
        let attn_sink = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.attn_sink"))?.1);

        let hc_attn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_scale"))?.1),
        };
        let hc_ffn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_scale"))?.1),
        };

        let engram = if let Some((ch, channel)) = engram_channels
            .iter()
            .enumerate()
            .find(|(_, c)| c.layer == l)
        {
            let host = &channel.host;
            Some(load_engram_gpu_weights(
                sess,
                &host.small_path,
                l,
                ch,
                host.row_bias,
                rank,
                tp_size,
                hidden_size as usize,
                stream,
            )?)
        } else {
            None
        };

        let compressor = if dsv41_is_kv_source(l) {
            let wkv_w =
                DevicePtr::from_raw(arena.get(&format!("{lp}.attn.compressor.wkv.weight"))?.1);
            let norm_w =
                DevicePtr::from_raw(arena.get(&format!("{lp}.attn.compressor.norm.weight"))?.1);
            let wgate_w = arena
                .get_opt(&format!("{lp}.attn.compressor.wgate.weight"))
                .map(|(_, p)| DevicePtr::from_raw(p));
            let c2_slot = if ratio == 2 {
                let s = num_c2_states;
                num_c2_states += 1;
                Some(s)
            } else {
                None
            };
            let slot = comp_cache_ratios.len();
            comp_cache_ratios.push(ratio);
            kv_source_to_slot.push((l, slot));
            Some(CompressorWeights {
                wkv_weight: wkv_w,
                wgate_weight: wgate_w,
                norm_weight: norm_w,
                c2_state_slot: c2_slot,
                comp_cache_slot: slot,
            })
        } else {
            None
        };

        let comp_cache_slot = dsv41_kv_source_of(l).and_then(|src_l| {
            kv_source_to_slot
                .iter()
                .find(|&&(k, _)| k == src_l)
                .map(|&(_, slot)| slot)
        });

        let indexer = if dsv41_is_index_source(l) {
            if let Some(idx_wqb) =
                LinearWeight::resolve_opt(arena, &format!("{lp}.attn.indexer.wq_b"))?
            {
                let (wp_meta, wp_ptr) =
                    arena.get(&format!("{lp}.attn.indexer.weights_proj.weight"))?;
                local_idx_heads = wp_meta.shape.first().copied().unwrap_or(8) as i32;
                idx_dim = (idx_wqb.out_features() / local_idx_heads.max(1)).max(1);
                let wk = LinearWeight::resolve_opt(arena, &format!("{lp}.attn.indexer.wk"))?;
                let k_norm = arena
                    .get_opt(&format!("{lp}.attn.indexer.k_norm.weight"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let idx_slot = comp_cache_slot.unwrap_or(0);
                Some(MlaIndexerWeights {
                    wq_b: idx_wqb,
                    weights_proj: DevicePtr::from_raw(wp_ptr),
                    wk,
                    k_norm,
                    idx_cache_slot: idx_slot,
                })
            } else {
                None
            }
        } else {
            None
        };

        let (gate, gate_ptr) = arena.get(&format!("{lp}.ffn.gate.weight"))?;
        let (bias, bias_ptr) = arena.get(&format!("{lp}.ffn.gate.bias"))?;
        ensure!(
            gate.dtype == OnecatDtype::ONECAT_DTYPE_FP16
                && gate.shape == [i64::from(num_experts), i64::from(hidden_size)]
                && gate.nbytes == num_experts as u64 * hidden_size as u64 * 2
                && bias.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                && bias.shape == [i64::from(num_experts)]
                && bias.nbytes == num_experts as u64 * 4,
            "{lp}: expected FP16 gate [{num_experts}, {hidden_size}], FP32 bias [{num_experts}]"
        );
        let bias_vl_name = format!("{lp}.ffn.gate.bias_vl");
        let gate_bias_vl = bind_bias_vl(
            sess,
            arena,
            source.as_ref(),
            &bias_vl_name,
            num_experts,
            &mut owned_bias_vl,
            stream,
        )?;
        ensure!(
            !require_vision || gate_bias_vl.is_some(),
            "{REQUIRE_VISION}: PP{pp_stage} missing required {bias_vl_name} in arena and {}",
            model_dir.display()
        );
        let routed = match Exl3Experts::bind(arena, &lp, l, rank, tp_size, geometry)? {
            Some(experts) => RoutedExperts::Exl3(experts),
            None => RoutedExperts::Mxfp4(Mxfp4Experts::bind(arena, &lp, num_experts, hidden_size)?),
        };
        let moe = MoeWeights {
            gate_weight: DevicePtr::from_raw(gate_ptr),
            gate_bias: DevicePtr::from_raw(bias_ptr),
            gate_bias_vl,
            routed,
            shared_gate_up: LinearWeight::resolve(
                arena,
                &format!("{lp}.ffn.shared_experts.gate_up_proj"),
            )?,
            shared_down: LinearWeight::resolve(
                arena,
                &format!("{lp}.ffn.shared_experts.down_proj"),
            )?,
        };

        ensure!(
            moe.shared_gate_up.in_features() == hidden_size
                && moe.shared_gate_up.out_features() == 2 * geometry.shared_inter_local
                && moe.shared_down.in_features() == geometry.shared_inter_local
                && moe.shared_down.out_features() == hidden_size,
            "{lp}: inconsistent shared expert dimensions"
        );

        layers.push(DeepseekV41Layer {
            global_id: l,
            ratio,
            attn_norm,
            ffn_norm,
            hc_attn,
            hc_ffn,
            engram,
            wq_a: LinearWeight::resolve(arena, &format!("{lp}.attn.wq_a"))?,
            q_norm,
            wq_b: LinearWeight::resolve(arena, &format!("{lp}.attn.wq_b"))?,
            wkv: LinearWeight::resolve(arena, &format!("{lp}.attn.wkv"))?,
            kv_norm,
            wo_a: LinearWeight::resolve(arena, &format!("{lp}.attn.wo_a"))?,
            wo_b: LinearWeight::resolve(arena, &format!("{lp}.attn.wo_b"))?,
            attn_sink,
            compressor,
            indexer,
            win_cache_slot: local_i,
            comp_cache_slot,
            moe,
        });
    }

    // Release shard handles before the tower opens its source. All persistent
    // vision allocations must precede the per-rank free-VRAM probe for KV.
    drop(source);
    let dsv41_vision = if start_layer == 0 {
        let tower =
            DeepseekV41VisionTower::try_load_from_model_dir(sess, model_dir, hidden_size, stream)
                .with_context(|| {
                format!(
                    "loading native DeepSeek-V4.1 ViT from {}",
                    model_dir.display()
                )
            })?;
        ensure!(
            !require_vision || tower.is_some(),
            "{REQUIRE_VISION}: PP0 requires native DeepSeek-V4.1 ViT in {}; check config.json \
             (vision_config) and vision.*, aligner.*, image_* safetensors",
            model_dir.display()
        );
        if let Some(tower) = &tower {
            ensure!(
                tower.cfg.image_token_id == DSV41_IMAGE_TOKEN_ID,
                "native ViT image_token_id {} != PP/Engram marker {DSV41_IMAGE_TOKEN_ID}",
                tower.cfg.image_token_id
            );
        }
        tower.map(Box::new)
    } else {
        None
    };
    Ok(BoundStageLayers {
        layers,
        owned_bias_vl,
        dsv41_vision,
        num_c2_states,
        local_idx_heads,
        idx_dim,
    })
}

/// Prepack FP8 projections and eligible MXFP4 experts in place. EXL3 is ready as packed.
pub(super) fn prepack_stage_weights(
    sess: &Session,
    layers: &mut [DeepseekV41Layer],
    d_workspace: &DeviceBuffer,
    local_o_groups: i32,
    o_lora_rank: i32,
    geometry: MoeGeometry,
    stream: OnecatStream,
) -> Result<usize> {
    let can_qpn8_wo_a = local_o_groups <= 1 || (o_lora_rank % 32) == 0;
    let mut qpn8_prepacked_count = 0usize;

    for layer in layers {
        if prepack_fp8_qpn8_in_place(&mut layer.wq_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wq_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wkv, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if can_qpn8_wo_a && prepack_fp8_qpn8_in_place(&mut layer.wo_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wo_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_gate_up, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_down, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if let Some(idx) = &mut layer.indexer {
            if prepack_fp8_qpn8_in_place(&mut idx.wq_b, d_workspace, stream)? {
                qpn8_prepacked_count += 1;
            }
            if let Some(wk) = &mut idx.wk
                && prepack_fp8_qpn8_in_place(wk, d_workspace, stream)?
            {
                qpn8_prepacked_count += 1;
            }
        }
        if let Some(engram) = &mut layer.engram {
            let nbytes = (engram.local_cols as usize) * 6144;
            if (engram.local_cols % 32) == 0 && nbytes > 0 && nbytes <= d_workspace.len() {
                ops_moe::moe_fp8_qpn8_prepack(
                    DevicePtr::from_buf(&engram.wkv_codes_fp8),
                    DeviceMutPtr::from_buf(d_workspace),
                    1,
                    engram.local_cols,
                    6144,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&engram.wkv_codes_fp8),
                    DevicePtr::from_buf(d_workspace),
                    nbytes,
                    stream,
                )?;
                engram.wkv_qpn8 = true;
                qpn8_prepacked_count += 1;
            }
        }
        if let RoutedExperts::Mxfp4(experts) = &mut layer.moe.routed {
            experts.prepack(
                sess,
                d_workspace,
                geometry.num_experts,
                geometry.hidden_size,
                stream,
            )?;
        }
    }

    Ok(qpn8_prepacked_count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_sidecar_uses_its_own_w13_width() -> Result<()> {
        let bytes = 128 * 576 * 5120;
        let shape = [128, 1152, 2560];
        let mx = OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41;
        assert_eq!(w13_width(&shape, bytes, mx, 128, 5120)?, 576);
        assert_eq!(w13_width(&[bytes as i64], bytes, mx, 128, 5120)?, 576);
        assert!(w13_width(&shape, bytes - 1, mx, 128, 5120).is_err());
        assert!(w13_width(&[128, 1280, 2560], bytes, mx, 128, 5120).is_err());
        Ok(())
    }
}

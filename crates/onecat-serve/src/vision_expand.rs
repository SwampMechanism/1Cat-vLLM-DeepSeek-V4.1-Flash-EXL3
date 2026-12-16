// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pure multimodal placeholder splitting, content-hash salting,
// DeepSeek-V4.1 / Qwen-VL / SigLIP grid planning, and span expansion helpers (0 unsafe).

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_engine::VisionImageInput;
use onecat_vision::deepseek_vit::{
    DSV41_DEFAULT_IMAGE_TOKEN_ID, DeepseekV41VisionConfig, plan_deepseek_v41_grid,
};
use onecat_vision::{
    MAX_IMAGE_DIM, MAX_IMAGE_PIXELS, RgbImage, VisionArch, VisionModelMetadata, fnv1a_64_image,
    resize_rgb_bilinear, smart_resize_grid,
};

use super::{AUDIO_PLACEHOLDER, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER};

/// Resolve once, not on the request path. Stage 0 loads the native tower from model_dir only;
/// the generic metadata reader can fall back to the pack or even Qwen defaults on missing fields.
#[derive(Clone, Copy, Default)]
pub(crate) struct VisionAdmission {
    pub(super) max_wh_ratio: Option<usize>,
}

impl VisionAdmission {
    pub(crate) fn resolve(
        family: &str,
        model_dir: &Path,
        vocab_size: usize,
        hidden_size: usize,
        meta: &mut VisionModelMetadata,
    ) -> Result<Self, &'static str> {
        if family != "deepseek_v41" {
            if meta.arch == VisionArch::DeepSeekVl {
                return Err("DeepSeek vision requires a DeepSeek-V4.1 runner");
            }
            return Ok(Self::default());
        }
        // Without strict startup, try_load_from_model_dir can return Ok(None) even when
        // config.json declares a ViT. Mirror deepseek_v41/weights.rs, never probe per image.
        if model_dir.as_os_str().is_empty() || !model_dir.join(".require-dsv41-vision").exists() {
            return Err("native DeepSeek-V4.1 vision was not required at startup");
        }
        let cfg = std::fs::read(model_dir.join("config.json"))
            .ok()
            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
            .filter(|root| root["vision_config"].is_object())
            .and_then(|root| DeepseekV41VisionConfig::from_config_json(&root))
            .ok_or("native DeepSeek-V4.1 vision configuration unavailable in model_dir")?;
        // Engram and VL expert routing identify image rows by this same reserved ID.
        if cfg.image_token_id != DSV41_DEFAULT_IMAGE_TOKEN_ID
            || cfg.image_token_id as usize >= vocab_size
        {
            return Err("unsupported DeepSeek-V4.1 image token ID");
        }
        if cfg.text_hidden_size != hidden_size
            || cfg.head_dim == 0
            || cfg.head_dim > 256
            || !cfg.head_dim.is_multiple_of(4)
            || cfg.head_dim * cfg.num_attention_heads != cfg.hidden_size
            || cfg.max_image_tokens < 4
        {
            return Err("unsupported DeepSeek-V4.1 vision geometry");
        }
        let max_pixels = cfg
            .patch_size
            .checked_mul(cfg.downsample_ratio)
            .and_then(|cell| cell.checked_mul(cell))
            .and_then(|area| area.checked_mul(cfg.max_image_tokens))
            .ok_or("DeepSeek-V4.1 vision geometry overflow")?;
        *meta = VisionModelMetadata {
            arch: VisionArch::DeepSeekVl,
            patch_size: cfg.patch_size,
            temporal_patch_size: 1,
            merge_size: cfg.downsample_ratio,
            min_pixels: cfg.min_pixels,
            max_pixels,
            max_image_tokens: cfg.max_image_tokens,
            // Learned start, row breaks and end are already inside the tower's span.
            vision_start_token_id: -1,
            vision_end_token_id: -1,
            image_token_id: cfg.image_token_id,
        };
        Ok(Self {
            max_wh_ratio: cfg.max_wh_ratio,
        })
    }
}

pub(super) fn split_media_placeholders(text: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let mut rest = text;
    loop {
        let next = [VISION_PLACEHOLDER, VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER]
            .into_iter()
            .filter_map(|ph| rest.find(ph).map(|pos| (pos, ph.len())))
            .min_by_key(|&(pos, _)| pos);
        match next {
            Some((pos, len)) => {
                segments.push(&rest[..pos]);
                rest = &rest[pos + len..];
            }
            None => {
                segments.push(rest);
                return segments;
            }
        }
    }
}

pub(super) fn hash_video_frames(frames: &[RgbImage]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64 ^ (frames.len() as u64);
    for frame in frames {
        acc ^= fnv1a_64_image(frame);
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc
}

fn salt_content_hash(base_hash: u64, width: usize, height: usize, grid_thw: [i32; 3]) -> u64 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = base_hash;
    for v in [
        width as u64,
        height as u64,
        grid_thw[0] as u64,
        grid_thw[1] as u64,
        grid_thw[2] as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
    }
    h
}

fn resize_if_needed(img: RgbImage, h: usize, w: usize) -> Result<RgbImage> {
    if img.height == h && img.width == w {
        Ok(img)
    } else {
        resize_rgb_bilinear(&img, h, w)
    }
}

fn push_vision_span(tokens: &mut Vec<i32>, meta: &VisionModelMetadata, count: usize) -> usize {
    if meta.vision_start_token_id >= 0 {
        tokens.push(meta.vision_start_token_id);
    }
    let offset = tokens.len();
    tokens.resize(offset + count, meta.image_token_id);
    if meta.vision_end_token_id >= 0 {
        tokens.push(meta.vision_end_token_id);
    }
    offset
}

pub(super) fn expand_single_media_item(
    is_video: bool,
    mut frames: Vec<RgbImage>,
    eff: &VisionModelMetadata,
    max_wh_ratio: Option<usize>,
    base_hash: u64,
    prompt_tokens: &mut Vec<i32>,
) -> Result<(VisionImageInput, usize, [i32; 3])> {
    if eff.arch == VisionArch::DeepSeekVl {
        if is_video {
            bail!("native DeepSeek-V4.1 vision only supports still images");
        }
        let img = frames.pop().context("missing DeepSeek-V4.1 image")?;
        let img = RgbImage::new(img.width, img.height, img.data)?;
        let dg = plan_deepseek_v41_grid(
            img.width,
            img.height,
            eff.patch_size,
            eff.merge_size,
            eff.min_pixels,
            eff.max_image_tokens,
            max_wh_ratio,
        )?;
        // A valid source can upscale beyond the CPU resizer's limits (e.g. a very thin strip).
        // Reject here, not inside encode_and_scatter after the PP step has started.
        if dg.num_tokens > eff.max_image_tokens
            || dg.best_width > MAX_IMAGE_DIM as usize
            || dg.best_height > MAX_IMAGE_DIM as usize
            || dg.best_width.saturating_mul(dg.best_height) > MAX_IMAGE_PIXELS as usize
        {
            bail!("DeepSeek-V4.1 image exceeds native resize or token limits");
        }
        let gthw = [1i32, dg.n_llm_h as i32, dg.n_llm_w as i32];
        let chash = salt_content_hash(base_hash, dg.best_width, dg.best_height, gthw);
        let toff = push_vision_span(prompt_tokens, eff, dg.num_tokens);
        let mut v = VisionImageInput::new(img, chash, toff, dg.num_tokens);
        v.grid_thw = Some(gthw);
        return Ok((v, toff, gthw));
    }
    let first = frames
        .first()
        .context("video media item contains zero frames")?;
    let g = smart_resize_grid(
        first.height,
        first.width,
        eff.patch_size,
        eff.merge_size,
        eff.min_pixels,
        eff.max_pixels,
    )?;
    let grid_t = if is_video {
        frames.len().div_ceil(eff.temporal_patch_size.max(1))
    } else {
        1
    };
    let n_tok = grid_t
        .checked_mul(g.num_merged_tokens())
        .context("vision token count overflow")?;
    let gthw = [grid_t as i32, g.merged_h as i32, g.merged_w as i32];
    let chash = salt_content_hash(base_hash, g.width, g.height, gthw);
    let toff = push_vision_span(prompt_tokens, eff, n_tok);
    let entry = if is_video {
        let resized = frames
            .into_iter()
            .map(|f| Ok(Arc::new(resize_if_needed(f, g.height, g.width)?)))
            .collect::<Result<Vec<_>>>()?;
        VisionImageInput::new_video(resized, gthw, chash, toff, n_tok)?
    } else {
        let mut v = VisionImageInput::new(
            resize_if_needed(frames.remove(0), g.height, g.width)?,
            chash,
            toff,
            n_tok,
        );
        v.grid_thw = Some(gthw);
        v
    };
    Ok((entry, toff, gthw))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn valid_deepseek_config_without_strict_startup_does_not_admit_media() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("onecat-vision-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir)?;
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"deepseek_v41","vision_config":{"model_type":"deepseek_v41_vision","patch_size":14,"downsample_ratio":3}}"#,
        )?;
        let mut meta = VisionModelMetadata::from_model_dirs(&dir, &dir);
        let resolve = |meta: &mut VisionModelMetadata| {
            VisionAdmission::resolve("deepseek_v41", &dir, 129_280, 5120, meta)
        };
        let blocked = resolve(&mut meta);
        fs::write(dir.join(".require-dsv41-vision"), b"")?;
        let enabled = resolve(&mut meta);
        fs::remove_dir_all(&dir)?;
        assert_eq!(meta.arch, VisionArch::DeepSeekVl);
        assert!(blocked.is_err());
        assert!(enabled.is_ok());
        Ok(())
    }
}

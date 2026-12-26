// SPDX-License-Identifier: Apache-2.0
//! Native DeepSeek-V4.1 vision admission. Resolve the stage-0 configuration once;
//! neither pack fallback metadata nor a tower alone proves both stages have VL biases.
use std::path::Path;

use anyhow::{Result, bail};
use onecat_vision::deepseek_vit::{DSV41_DEFAULT_IMAGE_TOKEN_ID, DeepseekV41VisionConfig};
use onecat_vision::{VisionArch, VisionModelMetadata};

use super::{
    AUDIO_PLACEHOLDER, MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds,
};

pub(crate) fn resolve_vision_admission(
    family: &str,
    model_dir: &Path,
    vocab_size: usize,
    hidden_size: usize,
    meta: &mut VisionModelMetadata,
) -> Result<(), &'static str> {
    if family != "deepseek_v41" {
        if meta.arch == VisionArch::DeepSeekVl {
            return Err("DeepSeek vision requires a DeepSeek-V4.1 runner");
        }
        return Ok(());
    }
    if model_dir.as_os_str().is_empty() || !model_dir.join(".require-dsv41-vision").exists() {
        return Err("native DeepSeek-V4.1 vision was not required at startup");
    }
    let cfg = std::fs::read(model_dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .filter(|root| root["vision_config"].is_object())
        .and_then(|root| DeepseekV41VisionConfig::from_config_json(&root))
        .ok_or("native DeepSeek-V4.1 vision configuration unavailable in model_dir")?;
    *meta = deepseek_metadata(&cfg, vocab_size, hidden_size)?;
    Ok(())
}

fn deepseek_metadata(
    cfg: &DeepseekV41VisionConfig,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<VisionModelMetadata, &'static str> {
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
        || cfg.head_dim.checked_mul(cfg.num_attention_heads) != Some(cfg.hidden_size)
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
    Ok(VisionModelMetadata {
        arch: VisionArch::DeepSeekVl,
        patch_size: cfg.patch_size,
        temporal_patch_size: 1,
        merge_size: cfg.downsample_ratio,
        min_pixels: cfg.min_pixels,
        max_pixels,
        max_image_tokens: cfg.max_image_tokens,
        max_image_edge: 0,
        max_wh_ratio: cfg.max_wh_ratio,
        // Learned start, row breaks and end are already inside the tower's span.
        vision_start_token_id: -1,
        vision_end_token_id: -1,
        image_token_id: cfg.image_token_id,
        image_break_token_id: -1,
    })
}

pub(super) fn check_image_placeholders(text: &str) -> Result<()> {
    if text.contains(VIDEO_PLACEHOLDER) || text.contains(AUDIO_PLACEHOLDER) {
        bail!("native DeepSeek-V4.1 vision only supports images, not video or audio");
    }
    Ok(())
}

/// Enforce the native server's stricter contract before any fetch or picture-cache hit.
pub(super) fn validate_images(
    meta: &VisionModelMetadata,
    parts: &[MediaPart],
    text: &str,
    request_bounds: VisionPixelBounds,
) -> Result<()> {
    check_image_placeholders(text)?;
    if parts.is_empty() || text.matches(VISION_PLACEHOLDER).count() != parts.len() {
        bail!("DeepSeek-V4.1 image count does not match rendered placeholders");
    }
    for part in parts {
        let MediaPart::Image { bounds, .. } = part else {
            bail!("native DeepSeek-V4.1 vision only supports still images");
        };
        let bounds = bounds.or(request_bounds);
        if bounds.min_pixels.is_some_and(|n| n != meta.min_pixels)
            || bounds.max_pixels.is_some_and(|n| n != meta.max_pixels)
        {
            bail!("native DeepSeek-V4.1 vision does not support pixel bound overrides");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::vision_input::{DecodedMedia, expand_media_prompt_with};
    use onecat_vision::RgbImage;

    #[test]
    fn deepseek_rejects_bad_media_before_submission() {
        let meta = deepseek_metadata(&DeepseekV41VisionConfig::default(), 129_280, 5120).unwrap();
        let bounds = VisionPixelBounds::default();
        let image = RgbImage::solid(8, 8, [0; 3]).unwrap();
        let video = DecodedMedia::Video {
            frames: vec![image.clone()],
            bounds,
        };
        let expand = |text: &str, item| {
            expand_media_prompt_with(text, vec![item], &meta, bounds, |_| Ok(Vec::new()))
        };
        assert!(expand(VISION_PLACEHOLDER, video).is_err());
        let item = DecodedMedia::Image { image, bounds };
        for text in [VIDEO_PLACEHOLDER, AUDIO_PLACEHOLDER, "no placeholder"] {
            assert!(expand(text, item.clone()).is_err());
        }
        let text = format!("{VISION_PLACEHOLDER}reserved");
        let result =
            expand_media_prompt_with(&text, vec![item], &meta, bounds, |_| Ok(vec![129_264]));
        assert!(result.unwrap_err().to_string().contains("reserved"));
        let image = RgbImage::solid(16_384, 1, [0; 3]).unwrap();
        assert!(expand(VISION_PLACEHOLDER, DecodedMedia::Image { image, bounds }).is_err());
    }

    #[test]
    fn native_bounds_checked_before_picture_lookup() {
        let meta = deepseek_metadata(&DeepseekV41VisionConfig::default(), 129_280, 5120).unwrap();
        let bounds = VisionPixelBounds::default();
        let part = MediaPart::Image {
            part: crate::chat_template::ImagePart {
                url: None,
                media_type: None,
                decoded_bytes: None,
                raw_bytes: Some(vec![1]),
                base64_data: None,
            },
            bounds,
        };
        let parts = [part];
        assert!(validate_images(&meta, &parts, VISION_PLACEHOLDER, bounds).is_ok());
        let overrides = VisionPixelBounds {
            min_pixels: Some(42 * 42),
            ..bounds
        };
        assert!(validate_images(&meta, &parts, VISION_PLACEHOLDER, overrides).is_err());
        assert!(validate_images(&meta, &parts, "", bounds).is_err());
    }

    #[test]
    fn deepseek_grid_matches_native_tower_with_custom_cap_and_ratio() -> Result<()> {
        let cfg = DeepseekV41VisionConfig {
            max_image_tokens: 128,
            max_wh_ratio: Some(1),
            ..Default::default()
        };
        let meta = deepseek_metadata(&cfg, 129_280, 5120).map_err(anyhow::Error::msg)?;
        let image = RgbImage::solid(840, 420, [1, 2, 3])?;
        let grid = onecat_vision::deepseek_vit::prepare_deepseek_v41_patches(&image, &cfg)?.grid;
        let bounds = VisionPixelBounds::default();
        let prep = expand_media_prompt_with(
            VISION_PLACEHOLDER,
            vec![DecodedMedia::Image { image, bounds }],
            &meta,
            bounds,
            |_| Ok(Vec::new()),
        )?;
        assert_eq!(prep.prompt_tokens, vec![129_264; grid.num_tokens]);
        assert_eq!(prep.vision_images[0].image.width, 840);
        assert_eq!(prep.vision_images[0].token_offset, 0);
        assert_eq!(
            prep.vision_images[0].grid_thw,
            Some([1, grid.n_llm_h as i32, grid.n_llm_w as i32])
        );
        Ok(())
    }

    #[test]
    fn inkling_tiles_keep_their_own_delimiters_and_1d_positions() -> Result<()> {
        let mut meta = VisionModelMetadata {
            arch: VisionArch::Inkling2,
            patch_size: onecat_vision::INKLING2_PATCH_SIZE,
            temporal_patch_size: 1,
            merge_size: onecat_vision::INKLING2_MERGE_SIZE,
            min_pixels: 40 * 40,
            max_pixels: 8 * 40 * 40,
            vision_start_token_id: onecat_vision::INKLING2_CONTENT_IMAGE_TOKEN_ID,
            vision_end_token_id: onecat_vision::INKLING2_CONTENT_TEXT_TOKEN_ID,
            image_token_id: onecat_vision::INKLING2_IMAGE_TOKEN_ID,
            ..Default::default()
        };
        assert!(resolve_vision_admission("inkling2", Path::new(""), 0, 0, &mut meta).is_ok());
        let bounds = VisionPixelBounds::default();
        let image = RgbImage::solid(81, 41, [1, 2, 3])?;
        let prep = expand_media_prompt_with(
            VISION_PLACEHOLDER,
            vec![DecodedMedia::Image { image, bounds }],
            &meta,
            bounds,
            |_| Ok(Vec::new()),
        )?;
        let mut expected = vec![meta.vision_start_token_id];
        expected.extend([meta.image_token_id; 6]);
        expected.push(meta.vision_end_token_id);
        assert_eq!(prep.prompt_tokens, expected);
        assert_eq!(prep.vision_images[0].grid_thw, Some([1, 2, 3]));
        assert_eq!(prep.vision_images[0].token_offset, 1);
        assert!(prep.mrope_positions.is_empty());
        assert_eq!(prep.mrope_position_delta, 0);
        Ok(())
    }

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
            resolve_vision_admission("deepseek_v41", &dir, 129_280, 5120, meta)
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

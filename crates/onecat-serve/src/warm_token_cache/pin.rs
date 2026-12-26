// SPDX-License-Identifier: Apache-2.0
//! Cold-path qualification only. A filename, model alias or vocabulary size is not a pin.
use std::fs::File;
use std::io::Read;

use serde_json::{Value, json};
use tokenizers::Tokenizer;

use crate::ServeState;

#[path = "sha256.rs"]
mod sha256;

const PIN: &str = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b";
#[cfg(feature = "warm-token-spans")]
pub(crate) fn pinned_template(source: &str) -> bool {
    source.len() == 17_077
        && sha256::hex(source.as_bytes())
            == "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
}

const MAX_JSON: u64 = 64 * 1024 * 1024;
const BOS: &str = "<｜begin▁of▁sentence｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const THINK: [&str; 2] = ["<think>", "</think>"];

#[derive(Clone, Copy)]
pub(super) struct Markers {
    pub(super) bos: i32,
    pub(super) assistant: i32,
    pub(super) think: [i32; 2],
}

impl Markers {
    pub(super) fn end(self, text: &str) -> Option<i32> {
        if !text.starts_with(BOS) {
            return None;
        }
        THINK.into_iter().zip(self.think).find_map(|(word, id)| {
            let before = text.strip_suffix(word)?;
            before.ends_with(ASSISTANT).then_some(id)
        })
    }

    pub(super) fn valid(self, ids: &[i32], end: i32) -> bool {
        ids.first() == Some(&self.bos) && ids.ends_with(&[self.assistant, end])
    }
}

pub(super) fn qualify(state: &ServeState) -> Option<Markers> {
    let engine = &state.engine;
    let live = engine.loaded_hf_tokenizer()?;
    let cfg = engine.config();
    let path = [&cfg.model_path, &cfg.pack_dir]
        .into_iter()
        .map(|dir| dir.join("tokenizer.json"))
        .find(|path| path.is_file())?;
    let mut bytes = Vec::new();
    File::open(path)
        .ok()?
        .take(MAX_JSON + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    let markers = verify(&bytes, live)?;
    if state.open_think_token != Some(markers.think[0])
        || state.close_think_token != Some((markers.think[1], THINK[1]))
    {
        return None;
    }
    Some(markers)
}

// A second tokenizer loaded from the exact pinned bytes is only a witness, never an
// encoder for requests. Require equality of the full HF serialization (including all
// BPE ranks) and check runtime-only special-token handling on the live object too.
pub(super) fn verify(bytes: &[u8], live: &Tokenizer) -> Option<Markers> {
    if bytes.len() as u64 > MAX_JSON
        || sha256::hex(bytes) != PIN
        || live.get_padding().is_some()
        || live.get_truncation().is_some()
        || live.get_encode_special_tokens()
    {
        return None;
    }
    let witness = Tokenizer::from_bytes(bytes).ok()?;
    if live.to_string(false).ok()? != witness.to_string(false).ok()? {
        return None;
    }
    drop(witness);
    let root: Value = serde_json::from_slice(bytes).ok()?;
    let tokens = root.get("added_tokens")?.as_array()?;
    if !safe_pipeline(&root) || tokens.len() != 1283 || !safe_tokens(tokens) {
        return None;
    }
    let single = |word: &str| {
        let id = live.token_to_id(word)?;
        if live.id_to_token(id)?.as_str() != word
            || live.encode(word, false).ok()?.get_ids() != [id]
            || !tokens.iter().any(|t| t["content"] == word && t["id"] == id)
        {
            return None;
        }
        i32::try_from(id).ok()
    };
    let markers = Markers {
        bos: single(BOS)?,
        assistant: single(ASSISTANT)?,
        think: [single(THINK[0])?, single(THINK[1])?],
    };
    for (word, end) in THINK.into_iter().zip(markers.think) {
        let text = format!("{BOS}{ASSISTANT}{word}");
        let ids = live.encode(text.as_str(), false).ok()?;
        if ids.get_ids() != [markers.bos as u32, markers.assistant as u32, end as u32] {
            return None;
        }
    }
    Some(markers)
}

fn safe_pipeline(root: &Value) -> bool {
    root["normalizer"] == json!({"type": "Sequence", "normalizers": []})
        && root["model"]["type"] == "BPE"
        && root["model"]
            .get("dropout")
            .is_some_and(|v| v.is_null() || v.as_f64() == Some(0.0))
        && root.get("padding") == Some(&Value::Null)
        && root.get("truncation") == Some(&Value::Null)
        && root["post_processor"]["type"] == "ByteLevel"
        && root["pre_tokenizer"]["pretokenizers"]
            .as_array()
            .and_then(|steps| steps.last())
            .is_some_and(|step| step["add_prefix_space"].as_bool() == Some(false))
}

fn safe_tokens(tokens: &[Value]) -> bool {
    let mut counts = [0; 2];
    for token in tokens {
        let Some(content) = token["content"].as_str() else {
            return false;
        };
        if content.is_empty()
            || ["single_word", "lstrip", "rstrip"]
                .iter()
                .any(|&flag| token[flag].as_bool() != Some(false))
        {
            return false;
        }
        for (i, word) in THINK.iter().enumerate() {
            if overlaps(word.as_bytes(), content.as_bytes()) {
                return false;
            }
            counts[i] += usize::from(content == *word);
        }
    }
    counts == [1, 1]
}

/// Only after `verify`: no normalization, dropout, padding, truncation, implicit
/// prefix space or word/strip flags. An added token with no shifted intersections
/// separates independent BPE pieces, regardless of the bytes appended next.
#[cfg(feature = "warm-token-spans")]
pub(super) fn cut_ids(live: &Tokenizer) -> std::collections::HashMap<&'static str, u32> {
    let added = live.get_added_tokens_decoder();
    [
        "<｜System｜>",
        "<｜User｜>",
        ASSISTANT,
        THINK[0],
        THINK[1],
        "<｜end▁of▁sentence｜>",
        "<｜latest_reminder｜>",
    ]
    .into_iter()
    .filter_map(|word| {
        let id = live.token_to_id(word)?;
        if added.get(&id)?.content != word
            || added.values().any(|token| {
                token.content.is_empty() || overlaps(word.as_bytes(), token.content.as_bytes())
            })
            || live.encode(word, false).ok()?.get_ids() != [id]
        {
            return None;
        }
        Some((word, id))
    })
    .collect()
}

// Any shifted intersection (including containment) could change the split when new
// bytes follow the marker. The sole allowed overlap is the token itself at offset 0.
fn overlaps(a: &[u8], b: &[u8]) -> bool {
    (0..a.len() + b.len() - 1).any(|shift| {
        let i = shift.saturating_sub(b.len() - 1);
        let j = (b.len() - 1).saturating_sub(shift);
        let n = (a.len() - i).min(b.len() - j);
        (i != 0 || j != 0 || a != b) && a[i..i + n] == b[j..j + n]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_pinned_bytes_and_unsafe_pipeline() {
        let hf = Tokenizer::new(tokenizers::models::bpe::BPE::default());
        assert!(verify(b"{}", &hf).is_none());
        let good = json!({
            "normalizer": {"type": "Sequence", "normalizers": []},
            "model": {"type": "BPE", "dropout": null},
            "padding": null, "truncation": null, "post_processor": {"type":"ByteLevel"},
            "pre_tokenizer": {"pretokenizers":[{"add_prefix_space":false}]}
        });
        assert!(safe_pipeline(&good));
        for path in [
            "/padding",
            "/truncation",
            "/normalizer/normalizers",
            "/model/type",
            "/model/dropout",
            "/post_processor/type",
            "/pre_tokenizer/pretokenizers/0/add_prefix_space",
        ] {
            let mut changed = good.clone();
            *changed.pointer_mut(path).unwrap() = json!(true);
            assert!(!safe_pipeline(&changed));
        }
    }

    #[test]
    fn rejects_shifted_intersections_duplicates_and_stripping() {
        let make = |s: &str| json!({"content":s,"lstrip":false,"rstrip":false,"single_word":false});
        let good = [make(THINK[0]), make(THINK[1]), make(ASSISTANT)];
        assert!(safe_tokens(&good));
        assert!(!safe_tokens(&good[1..]));
        for word in [
            "<think>",
            "<think>x",
            "s</think>",
            "ink>",
            "<thi",
            "x<",
            ">a",
            "",
        ] {
            let mut bad = good.to_vec();
            bad.push(make(word));
            assert!(!safe_tokens(&bad));
        }
        for flag in ["single_word", "lstrip", "rstrip"] {
            let mut bad = good.clone();
            bad[2][flag] = json!(true);
            assert!(!safe_tokens(&bad));
        }
    }
}

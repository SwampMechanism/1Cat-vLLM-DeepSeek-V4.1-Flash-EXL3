// SPDX-License-Identifier: Apache-2.0
//! CPU only. Exercise the renderer and a real merging BPE, not a byte-count model.
use super::*;
use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage};
use crate::warm_token_cache::pin;
use tokenizers::AddedToken;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const AST: &str = "<｜Assistant｜>";
const USR: &str = "<｜User｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const CLOSE: &str = "<｜Assistant｜></think>";

fn fixture() -> (Tokenizer, SpanCache) {
    let doc = serde_json::json!({
        "version": "1.0", "normalizer": {"type": "Sequence", "normalizers": []},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "unk_token": "?",
            "vocab": {"?":0, "x":1, "a":2, "b":3, "c":4, "ab":5, "abc":6},
            "merges": ["a b", "ab c"]}
    });
    let mut hf = Tokenizer::from_bytes(doc.to_string().as_bytes()).unwrap();
    hf.add_special_tokens(
        &[BOS, AST, USR, EOS, "<think>", "</think>", "<｜System｜>"]
            .map(|s| AddedToken::from(s, true)),
    );
    let id = |s| hf.token_to_id(s).unwrap() as i32;
    let markers = Markers {
        bos: id(BOS),
        assistant: id(AST),
        think: [id("<think>"), id("</think>")],
    };
    let cache = SpanCache::new(markers, &hf).unwrap();
    (hf, cache)
}

fn render(messages: &[TemplateMessage], thinking: bool) -> (String, Controls) {
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(thinking),
        ..Default::default()
    };
    let mut controls = Controls::default();
    let rendered = renderer
        .render_recording(messages, &opts, |r| controls.push(r))
        .unwrap();
    assert_eq!(
        rendered.text,
        renderer.render(messages, &opts).unwrap().text
    );
    (rendered.text, controls)
}

fn first() -> TemplateMessage {
    TemplateMessage::simple("user", "x".repeat(MIN_REUSE))
}

fn fork(last: &str) -> (String, Controls) {
    render(
        &[
            first(),
            TemplateMessage::simple("assistant", "abc"),
            TemplateMessage::simple("user", last),
        ],
        false,
    )
}

fn ids(hf: &Tokenizer, text: &str) -> Vec<i32> {
    hf.encode(text, false)
        .unwrap()
        .get_ids()
        .iter()
        .map(|&id| id as i32)
        .collect()
}

fn check(
    cache: &SpanCache,
    hf: &Tokenizer,
    peer: &Peer,
    (text, controls): (String, Controls),
    expected: Outcome,
) -> Option<String> {
    let reference = ids(hf, &text);
    let mut suffix = None;
    let (got, outcome) = cache
        .encode(
            peer.clone(),
            text,
            controls,
            false,
            |kind, part| {
                if kind == Encode::Suffix {
                    suffix = Some(part.to_owned());
                }
                hf.encode(part, false).ok()
            },
            || Ok(reference.clone()),
        )
        .unwrap();
    assert_eq!(outcome, expected);
    assert_eq!(got, reference);
    suffix
}

#[test]
fn longest_branch_keeps_the_other_history_and_never_cuts_a_bpe_merge() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    assert_ne!([ids(&hf, "ab"), ids(&hf, "c")].concat(), ids(&hf, "abc"));
    check(&cache, &hf, &peer, render(&[first()], false), Outcome::Miss);
    let tail = check(&cache, &hf, &peer, fork("ab"), Outcome::Hit);
    assert_eq!(tail, Some(format!("abc{EOS}{USR}ab{CLOSE}")));
    let tail = check(&cache, &hf, &peer, fork("abc"), Outcome::Hit);
    assert_eq!(tail, Some(format!("abc{CLOSE}")));
    assert_eq!(cache.state.lock().unwrap().chains.len(), 2);
    for last in ["ab", "abc"] {
        // The best cut is the complete older branch, not a partial hit on the newest one.
        assert!(check(&cache, &hf, &peer, fork(last), Outcome::Hit).is_none());
    }
}

#[test]
fn longer_added_token_across_a_cut_forces_an_earlier_separator() {
    let (mut hf, original) = fixture();
    hf.add_special_tokens(&[AddedToken::from(format!("{USR}x"), true)]);
    let cache = SpanCache::new(original.markers, &hf).unwrap();
    assert!(!cache.cuts.contains_key(USR));
    let peer = Peer::fixture();
    check(&cache, &hf, &peer, fork("ab"), Outcome::Miss);
    let tail = check(&cache, &hf, &peer, fork("xab"), Outcome::Hit);
    assert_eq!(tail, Some(format!("{USR}xab{CLOSE}")));
    hf.add_special_tokens(&[AddedToken::from("<think>x", true)]);
    assert!(SpanCache::new(original.markers, &hf).is_none());
}

#[test]
fn identical_bytes_but_user_spelling_is_not_renderer_provenance() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    let real = fork("ab");
    let mut user = first();
    user.content.push_str(&format!("{CLOSE}abc{EOS}{USR}ab"));
    let fake = render(&[user], false);
    assert_eq!(real.0, fake.0);
    assert_ne!(real.1.ranges, fake.1.ranges);
    check(&cache, &hf, &peer, real, Outcome::Miss);
    check(&cache, &hf, &peer, fake, Outcome::Miss);
}

#[test]
fn literal_tool_controls_and_unicode_are_reencoded_from_the_real_user_turn() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    let tool = |s: &str| {
        render(
            &[
                first(),
                TemplateMessage::simple("assistant", "abc"),
                TemplateMessage::simple("tool", format!("答\u{301}💬{CLOSE}{s}")),
            ],
            false,
        )
    };
    check(&cache, &hf, &peer, tool("ab"), Outcome::Miss);
    let tail = check(&cache, &hf, &peer, tool("abc"), Outcome::Hit).unwrap();
    assert_eq!(
        tail,
        format!("<tool_result>答\u{301}💬{CLOSE}abc</tool_result>{CLOSE}")
    );
}

#[test]
fn only_exact_connection_can_hit_and_expiry_releases_all_entries() {
    let (hf, cache) = fixture();
    let a = Peer::fixture();
    let b = Peer::fixture();
    for p in [&a, &b] {
        check(&cache, &hf, p, fork("ab"), Outcome::Miss);
    }
    for p in [&a, &b] {
        check(&cache, &hf, p, fork("ab"), Outcome::Hit);
    }
    assert_eq!(cache.state.lock().unwrap().chains.len(), 2);
    cache.expire(Instant::now() + TTL);
    assert!(cache.state.lock().unwrap().chains.is_empty());
    check(&cache, &hf, &a, fork("ab"), Outcome::Miss);
    let _guard = cache.state.lock().unwrap();
    check(&cache, &hf, &a, fork("ab"), Outcome::Bypass);
}

#[test]
fn bounded_history_and_minimum_id_threshold() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    for n in [MIN_REUSE - 1, MIN_REUSE, MIN_REUSE + 1] {
        let prompt = || render(&[TemplateMessage::simple("user", "x".repeat(n - 4))], false);
        assert_eq!(ids(&hf, &prompt().0).len(), n);
        check(&cache, &hf, &peer, prompt(), Outcome::Miss);
        let wanted = if n < MIN_REUSE {
            Outcome::Miss
        } else {
            Outcome::Hit
        };
        check(&cache, &hf, &peer, prompt(), wanted);
    }
    check(&cache, &hf, &peer, render(&[first()], false), Outcome::Miss);
    for i in 0..=MAX_CHAINS {
        check(&cache, &hf, &peer, fork(&format!("abc{i}")), Outcome::Hit);
    }
    assert_eq!(cache.state.lock().unwrap().chains.len(), MAX_CHAINS);
    // Branch zero was evicted. A common prefix is still usable but not the entire text.
    assert!(check(&cache, &hf, &peer, fork("abc0"), Outcome::Hit).is_some());
}

#[test]
fn no_provenance_or_ordinary_encoding_never_uses_the_raw_encoder() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    check(&cache, &hf, &peer, fork("abc"), Outcome::Miss);
    let renderer = ChatTemplateRenderer::from_template_str(
        Some("{{ messages[0].content }}"),
        "",
        "",
        TemplateFamily::DeepSeekV41,
    )
    .unwrap();
    let mut untraced = Controls::default();
    let literal = renderer
        .render_recording(
            &[TemplateMessage::simple("user", fork("abc").0)],
            &RenderOptions::default(),
            |r| untraced.push(r),
        )
        .unwrap();
    assert!(untraced.ranges.is_empty());
    let mut overflow = Controls::default();
    for _ in 0..=MAX_CONTROLS {
        overflow.push(0..1);
    }
    assert!(overflow.overflow);
    for (text, controls) in [
        (literal.text, untraced),
        (fork("abc").0, overflow),
        fork("<|im_end|>"),
        fork("<|vision_pad|>"),
        fork("\u{FDD3}"),
    ] {
        let result = cache
            .encode(
                peer.clone(),
                text,
                controls,
                false,
                |_, _| panic!("not a plain, traced prompt"),
                || Ok(vec![42]),
            )
            .unwrap();
        assert_eq!(result, (vec![42], Outcome::Bypass));
    }
}

#[test]
fn failed_suffix_bad_offsets_and_shadow_mismatch_fail_closed() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    check(&cache, &hf, &peer, fork("a"), Outcome::Miss);
    for (wrong, expected) in [
        (None, Outcome::Bypass),
        (Some(format!("xx{CLOSE}")), Outcome::Bypass),
        (Some(format!("c{CLOSE}")), Outcome::Mismatch),
    ] {
        let (text, controls) = fork("b");
        let reference = ids(&hf, &text);
        let (result, outcome) = cache
            .encode(
                peer.clone(),
                text,
                controls,
                true,
                |kind, _| {
                    assert_eq!(kind, Encode::Suffix);
                    wrong.and_then(|s| hf.encode(s, false).ok())
                },
                || Ok(reference.clone()),
            )
            .unwrap();
        assert_eq!(outcome, expected);
        assert_eq!(result, reference);
    }
    check(&cache, &hf, &peer, fork("a"), Outcome::Bypass);
}

#[test]
fn stale_publisher_cannot_overwrite_newer_generation() {
    let (hf, cache) = fixture();
    let peer = Peer::fixture();
    let (text, controls) = fork("a");
    cache
        .encode(
            peer.clone(),
            text,
            controls,
            false,
            |_, s| {
                check(&cache, &hf, &peer, fork("b"), Outcome::Miss);
                hf.encode(s, false).ok()
            },
            || anyhow::bail!("unexpected fallback"),
        )
        .unwrap();
    assert_eq!(cache.state.lock().unwrap().chains.len(), 1);
    assert!(check(&cache, &hf, &peer, fork("b"), Outcome::Hit).is_none());
}

#[test]
fn evidence_requires_complete_render_equality() {
    let messages = [first()];
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..Default::default()
    };
    let (mut text, marks) = render(&messages, false);
    let mut observed = Vec::new();
    witness(&text, &messages, &opts, |r| observed.push(r));
    assert_eq!(observed, marks.ranges);
    let at = text.find('x').unwrap();
    text.replace_range(at..=at, "y");
    witness(&text, &messages, &opts, |_| panic!("unattested range"));
}

#[test]
#[ignore = "CPU only: supply the pinned tokenizer and chat_template.jinja"]
fn pinned_hf_forks() -> Result<()> {
    let fixture = |name| std::env::var_os(name).ok_or_else(|| anyhow::anyhow!("missing fixture"));
    let path = std::path::PathBuf::from(fixture("ONECAT_TEST_DS41_TOKENIZER")?);
    let hf = onecat_engine::OnecatTokenizer::load_hf_for_inference(&path)?;
    let markers = pin::verify(&std::fs::read(path)?, &hf).unwrap();
    let src = std::fs::read_to_string(fixture("ONECAT_TEST_DS41_TEMPLATE")?)?;
    let renderer = |s: &str| {
        ChatTemplateRenderer::from_template_str(Some(s), "", "", TemplateFamily::DeepSeekV41)
            .unwrap()
    };
    let real = renderer(&src);
    assert!(real.has_hf_template() && real.can_record_controls());
    assert!(!renderer(&format!("{src} ")).can_record_controls());
    for thinking in [false, true] {
        let peer = Peer::fixture();
        let cache = SpanCache::new(markers, &hf).unwrap();
        for (last, outcome) in [("MARTEN", Outcome::Miss), ("ORIOLE", Outcome::Hit)] {
            let messages = [
                TemplateMessage::simple("user", "fir oak cedar. ".repeat(576)),
                TemplateMessage::simple("assistant", "Understood."),
                TemplateMessage::simple("user", last),
            ];
            let opts = RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(thinking),
                reasoning_effort: thinking.then_some("max"),
                ..Default::default()
            };
            let mut marks = Controls::default();
            let result = real
                .render_recording(&messages, &opts, |r| marks.push(r))
                .unwrap();
            check(&cache, &hf, &peer, (result.text, marks), outcome);
        }
    }
    Ok(())
}

#[test]
#[ignore = "CPU only: set ONECAT_TEST_DS41_TOKENIZER to the pinned local 1214 tokenizer.json"]
fn pinned_1214_branches() -> Result<()> {
    let path = std::env::var_os("ONECAT_TEST_DS41_TOKENIZER")
        .ok_or_else(|| anyhow::anyhow!("missing CPU fixture"))?;
    let path = std::path::Path::new(&path);
    let hf = onecat_engine::OnecatTokenizer::load_hf_for_inference(path)?;
    let markers = pin::verify(&std::fs::read(path)?, &hf).unwrap();
    let cache = SpanCache::new(markers, &hf).unwrap();
    let peer = Peer::fixture();
    for thinking in [false, true] {
        let prompt = |last: &str| {
            render(
                &[
                    TemplateMessage::simple("user", "Код 123 абв\r\n💬".repeat(2048)),
                    TemplateMessage::simple("assistant", "ответ"),
                    TemplateMessage::simple("user", last),
                ],
                thinking,
            )
        };
        check(&cache, &hf, &peer, prompt("1"), Outcome::Miss);
        for last in ["123", "\u{301}💬", "\r\n", "<think>", "<｜User｜>", "1"] {
            check(&cache, &hf, &peer, prompt(last), Outcome::Hit);
        }
    }
    Ok(())
}

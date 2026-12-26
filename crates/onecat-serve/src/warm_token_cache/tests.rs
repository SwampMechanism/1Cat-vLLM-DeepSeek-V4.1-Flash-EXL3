// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateMessage};
use onecat_engine::OnecatTokenizer;
use pin::Markers;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const AST: &str = "<｜Assistant｜>";
const OPEN: &str = "<｜Assistant｜><think>";
const CLOSE: &str = "<｜Assistant｜></think>";
const TEST: Markers = Markers {
    bos: 1,
    assistant: 2,
    think: [3, 4],
};

// Synthetic independent IDs: control words are atomic, everything else is UTF-8 bytes.
fn fake(mut text: &str) -> Vec<i32> {
    let mut ids = Vec::new();
    while !text.is_empty() {
        if let Some((rest, id)) = [(BOS, 1), (AST, 2), ("<think>", 3), ("</think>", 4)]
            .into_iter()
            .find_map(|(tag, id)| Some((text.strip_prefix(tag)?, id)))
        {
            ids.push(id);
            text = rest;
        } else if let Some(c) = text.chars().next() {
            let n = c.len_utf8();
            ids.extend(text.as_bytes()[..n].iter().map(|b| 10 + i32::from(*b)));
            text = &text[n..];
        }
    }
    ids
}

fn check(slot: &Slot, text: &str, want: Outcome) {
    let (mut ids, outcome) = slot
        .encode(text, str::to_owned, false, |_, s| Ok(fake(s)))
        .unwrap();
    assert_eq!(outcome, want);
    assert!(ids == fake(text));
    ids.clear(); // The returned Vec must not alias the slot.
}

#[test]
fn requires_private_authenticated_router_and_exact_model() {
    assert!(!private_scope(false, Some("synthetic")));
    assert!(!private_scope(true, None));
    assert!(!private_scope(true, Some("  ")));
    assert!(private_scope(true, Some("synthetic")));
    let arch = "DeepseekV41ForCausalLM";
    assert!(ds41("deepseek_v41", arch, "deepseek_v41_text"));
    assert!(!ds41("qwen35_dense", arch, "deepseek_v41"));
    assert!(!ds41(
        "deepseek_v41",
        "DeepseekV3ForCausalLM",
        "deepseek_v41"
    ));
    assert!(!ds41("deepseek_v41", arch, "deepseek_v32"));
    let prompt = format!("{BOS}a{OPEN}");
    let a = Slot::new(TEST);
    let b = Slot::new(TEST);
    check(&a, &prompt, Outcome::Miss);
    check(&b, &prompt, Outcome::Miss);
    check(&a, &prompt, Outcome::Hit);
}

#[tokio::test]
async fn chat_auth_does_not_trust_body_or_require_session_id() {
    use crate::ServeOpsConfig;
    use crate::metrics::ServeMetrics;
    use crate::ops_middleware::{OpsState, apply_ops_layers};
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::routing::post;
    use tower::ServiceExt;

    let config = ServeOpsConfig {
        api_key: Some("synthetic".to_owned()),
        ..Default::default()
    };
    let ops = Arc::new(OpsState::new(config, Arc::new(ServeMetrics::new())));
    let path = "/v1/chat/completions";
    let router = Router::new().route(path, post(|| async { StatusCode::OK }));
    let app = apply_ops_layers(router, ops);
    for (key, body, want) in [
        (None, r#"{"session_id":"test"}"#, StatusCode::UNAUTHORIZED),
        (Some("Bearer invalid"), "{}", StatusCode::UNAUTHORIZED),
        (Some("Bearer synthetic"), "{}", StatusCode::OK),
    ] {
        let mut request = Request::post(path);
        if let Some(key) = key {
            request = request.header("Authorization", key);
        }
        let res = app
            .clone()
            .oneshot(request.body(Body::from(body)).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), want);
    }
}

#[test]
fn only_exact_complete_prefix_and_raw_suffix() {
    let slot = Slot::new(TEST);
    let first = format!("{BOS}café\r\n{OPEN}");
    check(&slot, &first, Outcome::Miss);
    let suffix = format!("\u{0301} 👨🏽‍🚀\0<｜User｜>123{CLOSE}");
    let next = format!("{first}{suffix}");
    let mut calls = 0;
    let (ids, outcome) = slot
        .encode(&next, str::to_owned, false, |kind, s| {
            assert_eq!(kind, Encode::Suffix);
            assert!(s == suffix);
            calls += 1;
            Ok(fake(s))
        })
        .unwrap();
    assert_eq!((outcome, calls), (Outcome::Hit, 1));
    assert!(ids == fake(&next));
    let (_, hit) = slot
        .encode(&next, str::to_owned, false, |_, _| {
            anyhow::bail!("exact repeat must not call either encoder")
        })
        .unwrap();
    assert_eq!(hit, Outcome::Hit);
    check(&slot, &first, Outcome::Miss); // shortening
    check(&slot, &first.replace('é', "e\u{301}"), Outcome::Miss);
    check(&slot, &first.replace("\r\n", "\n"), Outcome::Miss);
    for wrong in [
        format!("missing{OPEN}"),
        format!("{first} "),
        format!("{BOS}<think>"),
        format!("{BOS}1"),
        format!("{BOS}{AST}<thi"),
    ] {
        check(&slot, &wrong, Outcome::Bypass);
    }
    let (_, outcome) = slot
        .encode(
            &first,
            |s| format!("{BOS}{s}"),
            false,
            |kind, s| {
                assert_eq!(kind, Encode::Full);
                Ok(fake(s))
            },
        )
        .unwrap();
    assert_eq!(outcome, Outcome::Bypass);
}

#[test]
fn rerendered_chat_and_changed_history() {
    let slot = Slot::new(TEST);
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();
    let opts = RenderOptions {
        add_generation_prompt: true,
        enable_thinking: Some(false),
        ..Default::default()
    };
    let mut messages = vec![TemplateMessage::simple("user", "1")];
    let first = renderer.render(&messages, &opts).unwrap().text;
    check(&slot, &first, Outcome::Miss);
    messages.push(TemplateMessage::simple("assistant", "23"));
    messages.push(TemplateMessage::simple("user", "答"));
    let next = renderer.render(&messages, &opts).unwrap().text;
    assert!(next.starts_with(&first));
    check(&slot, &next, Outcome::Hit);
    messages[0].content.push(' ');
    check(
        &slot,
        &renderer.render(&messages, &opts).unwrap().text,
        Outcome::Miss,
    );
}

#[test]
fn corrupt_boundary_or_shadow_difference_disables_reuse() {
    let first = format!("{BOS}x{CLOSE}");
    let next = format!("{first}a{OPEN}");
    for shadow in [false, true] {
        let slot = Slot::new(TEST);
        check(&slot, &first, Outcome::Miss);
        let (ids, outcome) = slot
            .encode(&next, str::to_owned, shadow, |kind, s| {
                let mut ids = fake(s);
                if kind == Encode::Suffix {
                    if shadow {
                        ids[0] += 1; // correct terminal IDs, wrong interior
                    } else {
                        ids.pop();
                    }
                }
                Ok(ids)
            })
            .unwrap();
        assert_eq!(outcome, Outcome::Mismatch);
        assert!(ids == fake(&next));
        check(&slot, &next, Outcome::Bypass);
    }
}

#[test]
fn failed_suffix_retries_full_and_full_errors_propagate() {
    let first = format!("{BOS}x{OPEN}");
    let next = format!("{first}result{CLOSE}");
    let slot = Slot::new(TEST);
    check(&slot, &first, Outcome::Miss);
    let (ids, outcome) = slot
        .encode(&next, str::to_owned, false, |kind, s| match kind {
            Encode::Suffix => anyhow::bail!("synthetic suffix failure"),
            Encode::Full => Ok(fake(s)),
        })
        .unwrap();
    assert!(ids == fake(&next));
    assert_eq!(outcome, Outcome::Bypass);
    assert!(
        slot.encode(&next, str::to_owned, false, |_, _| anyhow::bail!("full"))
            .is_err()
    );
    check(&slot, &next, Outcome::Miss);
}

#[test]
fn nested_encode_can_publish_and_stale_result_is_discarded() {
    let slot = Slot::new(TEST);
    let a = format!("{BOS}a{OPEN}");
    let b = format!("{BOS}b{CLOSE}");
    let _ = slot
        .encode(&a, str::to_owned, false, |_, s| {
            check(&slot, &b, Outcome::Miss);
            Ok(fake(s))
        })
        .unwrap();
    check(&slot, &b, Outcome::Hit);
}

#[cfg(feature = "warm-token-timing")]
#[test]
fn timings_are_unlabelled_numeric_and_separate() {
    let totals = Totals::default();
    totals.encoded(Encode::Full, Duration::from_nanos(111));
    totals.encoded(Encode::Suffix, Duration::from_nanos(22));
    totals.record(
        Duration::from_nanos(33),
        Duration::from_nanos(150),
        Outcome::Hit,
    );
    let mut out = String::new();
    totals.append(&mut out);
    assert!(out.contains("onecat_warm_token_render_ns_total 33\n"));
    assert!(out.contains("onecat_warm_token_full_ns_total 111\n"));
    assert!(out.contains("onecat_warm_token_suffix_ns_total 22\n"));
    assert!(out.contains("onecat_warm_token_hits_total 1\n"));
    assert!(out.lines().all(|line| {
        line.split_once(' ')
            .is_some_and(|(name, n)| !name.contains('{') && n.parse::<u64>().is_ok())
    }));
}

#[test]
#[ignore = "CPU only: explicitly supply ONECAT_TEST_DS41_TOKENIZER pointing to local pinned tokenizer.json"]
fn pinned_1214_cpu() -> Result<()> {
    let path = std::env::var_os("ONECAT_TEST_DS41_TOKENIZER")
        .ok_or_else(|| anyhow::anyhow!("set ONECAT_TEST_DS41_TOKENIZER to an offline fixture"))?;
    let path = std::path::Path::new(&path);
    let bytes = std::fs::read(path)?;
    let mut hf = OnecatTokenizer::load_hf_for_inference(path)?;
    let markers =
        pin::verify(&bytes, &hf).ok_or_else(|| anyhow::anyhow!("qualification failed"))?;
    let different = tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default());
    assert!(pin::verify(&bytes, &different).is_none());
    let slot = Slot::new(markers);
    for start in [OPEN, CLOSE] {
        let mut text = format!("{BOS}<｜User｜>café 👨🏽‍🚀\r\n{start}");
        let encode = |s: &str| -> Result<Vec<i32>> {
            let enc = hf
                .encode(s, false)
                .map_err(|_| anyhow::anyhow!("fixture encode failed"))?;
            Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
        };
        assert!([encode("1")?, encode("23")?].concat() != encode("123")?);
        for (i, delta) in [
            "",
            "",
            " ",
            "012345",
            "\r\n\t",
            "\u{301}",
            "💬\0",
            "</think><think>",
            "<｜DSML｜ calls>\n",
            "<｜end▁of▁sentence｜>",
            "通用Код",
            "<|im_start|>",
        ]
        .into_iter()
        .enumerate()
        {
            if i > 1 {
                let end = if i % 2 == 0 { CLOSE } else { OPEN };
                text.push_str(&format!("{delta}</think><｜end▁of▁sentence｜><｜User｜><tool_result>ok</tool_result>{end}"));
            }
            let (ids, outcome) = slot.encode(&text, str::to_owned, i % 3 == 0, |_, s| encode(s))?;
            assert_eq!(outcome, if i == 0 { Outcome::Miss } else { Outcome::Hit });
            assert!(ids == encode(&text)?);
        }
    }
    // DSML round trips with the real builtin renderer, thinking on/off, and
    // an unforgeable connection scope. Compare every ID, not just the end.
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV41).unwrap();
    let tools = [
        serde_json::json!({"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"file":{"type":"string"}}}}}),
    ];
    let slot = Slot::new(markers);
    let mut hits = 0;
    for enabled in [false, true] {
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(enabled),
            tools: Some(&tools),
            ..Default::default()
        };
        let mut messages = vec![TemplateMessage::simple("user", "прочитай файл")];
        let peer = Peer::fixture();
        for turn in 0..=8 {
            let text = renderer.render(&messages, &opts).unwrap().text;
            let encode = |s: &str| -> Result<Vec<i32>> {
                Ok(hf
                    .encode(s, false)
                    .map_err(|_| anyhow::anyhow!("fixture encode failed"))?
                    .get_ids()
                    .iter()
                    .map(|&n| n as i32)
                    .collect())
            };
            let (ids, result) = slot.encode_in(
                Some(peer.clone()),
                &text,
                str::to_owned,
                turn % 2 == 0,
                |_, part| encode(part),
            )?;
            assert_eq!(
                result,
                if turn == 0 {
                    Outcome::Miss
                } else {
                    Outcome::Hit
                }
            );
            hits += usize::from(result == Outcome::Hit);
            assert!(ids == encode(&text)?);
            let mut reply = TemplateMessage::simple("assistant", "");
            if enabled {
                reply.reasoning_content = Some(format!("шаг {turn} 💬"));
            }
            let id = format!("read_{turn}");
            reply.tool_calls = Some(vec![crate::chat_template::TemplateToolCall {
                id: id.clone(),
                kind: "function".into(),
                function: crate::chat_template::TemplateFunctionCall {
                    name: "read".into(),
                    arguments: serde_json::json!({"file":format!("{turn}.rs")}),
                },
            }]);
            let mut tool = TemplateMessage::simple("tool", format!("result {turn}\n通用Код"));
            tool.tool_call_id = Some(id);
            messages.extend([reply, tool]);
        }
    }
    assert_eq!(hits, 16);
    println!("1214 builtin DSML: 16 exact connection-scoped tool continuations");
    hf.set_encode_special_tokens(true);
    assert!(pin::verify(&bytes, &hf).is_none());
    hf.set_encode_special_tokens(false);
    hf.with_padding(Some(Default::default()));
    assert!(pin::verify(&bytes, &hf).is_none());
    Ok(())
}

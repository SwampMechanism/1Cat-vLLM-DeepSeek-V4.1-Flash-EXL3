// SPDX-License-Identifier: Apache-2.0
//! Opt-in, synthetic CPU replay. No engine launch or HTTP client. Compare complete
//! ID arrays and alternate order in a single process; do not add render or GPU time.
use super::{Encode, Outcome, Slot, pin};
use anyhow::{Result, ensure};
use onecat_engine::OnecatTokenizer;
use std::fmt::Write;
use std::time::Instant;

fn tool(i: usize, lines: usize) -> String {
    let mut text = format!(
        "Проверка {i}.\n</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"file\" string=\"true\">test{i}.rs</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>\n"
    );
    for j in 0..lines {
        let _ = writeln!(
            text,
            "fn part_{}() -> usize {{ let i = {}; i + {j} }} // строка {j}",
            i + j,
            i * j + 1
        );
    }
    text.push_str("</tool_result><｜Assistant｜><think>");
    text
}

#[test]
#[ignore = "synthetic paired CPU replay, explicit release build and pinned offline fixture only"]
fn pinned_1214_pairs() -> Result<()> {
    ensure!(!cfg!(debug_assertions), "run --release");
    let path = std::env::var_os("ONECAT_TEST_DS41_TOKENIZER")
        .ok_or_else(|| anyhow::anyhow!("missing CPU fixture"))?;
    let path = std::path::Path::new(&path);
    let hf = OnecatTokenizer::load_hf_for_inference(path)?;
    let markers =
        pin::verify(&std::fs::read(path)?, &hf).ok_or_else(|| anyhow::anyhow!("pin failed"))?;
    let hf = OnecatTokenizer::from_hf(hf);
    // For inputs already starting with BOS, the engine family formatter is exactly to_owned.
    let encode = |kind: Encode, text: &str| -> Result<Vec<i32>> {
        let formatted;
        let input = match kind {
            Encode::Full => {
                formatted = text.to_owned();
                formatted.as_str()
            }
            Encode::Suffix => text,
        };
        Ok(hf
            .encode_prompt(input)?
            .into_iter()
            .map(|n| n as i32)
            .collect())
    };
    for turns in [192, 350] {
        let mut old =
            String::from("<｜begin▁of▁sentence｜><｜User｜>Проверь проект<｜Assistant｜><think>");
        for i in 0..turns {
            old.push_str(&tool(i, 18));
        }
        let base = encode(Encode::Full, &old)?;
        ensure!((80_000..=230_000).contains(&base.len()));
        for lines in [18, 36, 96, 196] {
            let text = old.clone() + &tool(turns + 1000, lines);
            let expected = encode(Encode::Full, &text)?;
            ensure!(expected.starts_with(&base));
            let fresh = expected.len() - base.len();
            let slot = Slot::new(markers);
            let scope = Some(super::Peer::fixture());
            let mut suffix = 0;
            for (rep, order) in ["ABBA", "BAAB", "ABBA"].into_iter().enumerate() {
                for (i, mode) in order.bytes().enumerate() {
                    if mode == b'B' {
                        // Supply the exact, already encoded previous request outside timing.
                        let (prior, out) =
                            slot.encode_in(scope.clone(), &old, str::to_owned, false, |k, s| {
                                ensure!(k == Encode::Full && s == old);
                                Ok(base.clone())
                            })?;
                        ensure!(out == Outcome::Miss && prior == base);
                    }
                    let start = Instant::now();
                    let ids = if mode == b'B' {
                        let (ids, out) =
                            slot.encode_in(scope.clone(), &text, str::to_owned, false, |k, s| {
                                ensure!(k == Encode::Suffix);
                                suffix += 1;
                                encode(k, s)
                            })?;
                        ensure!(out == Outcome::Hit);
                        ids
                    } else {
                        encode(Encode::Full, &text)?
                    };
                    let ns = start.elapsed().as_nanos();
                    ensure!(ids == expected && ns > 0);
                    println!(
                        "PAIR {} {fresh} {rep} {i} {} {ns} exact",
                        base.len(),
                        char::from(mode)
                    );
                }
            }
            ensure!(suffix == 6);
        }
    }
    Ok(())
}

// SPDX-License-Identifier: Apache-2.0
//! PP2 mixed-width DSpark accounting at KV page and EOS boundaries.

use super::{ContinuousScheduler, PagedKvPool, ScheduledWork, make_mtp_req, mtp_test_tokenizer};
use crate::request::TokenLogprobInfo;

#[test]
fn pp_mixed_verify_widths_commit_only_delivered_pages_and_first_token_logprobs() {
    let tok = mtp_test_tokenizer();
    let mut sched = ContinuousScheduler::new(
        PagedKvPool::new(12, 16, false),
        3,
        3,
        64,
        128,
        false,
        0,
        0,
        vec![127],
    );
    let mut clients = Vec::new();
    for id in 1..=3 {
        let (req, rx) = make_mtp_req(id, vec![1; 15], 16);
        clients.push(rx);
        sched.enqueue(req);
    }
    let ScheduledWork::Standard(prompt) = sched.schedule_next().unwrap() else {
        panic!();
    };
    sched.commit_step(&prompt, &[10; 3], &tok);
    let ScheduledWork::Standard(d) = sched.schedule_next().unwrap() else {
        panic!();
    };
    let lp = TokenLogprobInfo {
        logprob: -0.25,
        top_logprobs: vec![],
    };
    let cs = sched.commit_pp_spec_step_with_widths(
        &d,
        &[vec![11], vec![12, 13], vec![14, 127, 15]],
        &[0, 4, 5],
        Some(&[None, Some(lp), None]),
        &tok as &dyn crate::tokenizer::TokenizerDecode,
    );
    assert_eq!((cs.decode_tokens, cs.finished_seqs), (5, 1));
    assert_eq!((cs.mtp_rounds, cs.mtp_draft_proposed), (2, 9));
    assert_eq!((cs.mtp_verified_tokens, cs.mtp_accepted_tokens), (5, 4));
    assert_eq!((cs.mtp_draft_accepted, cs.mtp_draft_delivered), (3, 3));
    assert_eq!(sched.kv_pool.seq_len(1), 16);
    assert_eq!(sched.kv_pool.seq_len(2), 17);
    assert_eq!(sched.kv_pool.block_table(3), None);
    assert_eq!(sched.scheduler_telemetry().itl_samples, 3);
    assert_eq!(sched.detok_states[&1].spec_steps, 0);
    assert_eq!(sched.detok_states[&2].draft_tokens, 4);
    let eos = std::iter::from_fn(|| clients[2].try_recv().ok())
        .last()
        .unwrap();
    let tel = eos.telemetry.unwrap();
    assert_eq!(
        (
            tel.num_spec_steps,
            tel.num_draft_tokens,
            tel.num_accepted_draft_tokens
        ),
        (1, 5, 2)
    );
    assert_eq!(clients[1].try_recv().unwrap().token_id, 10);
    let first = clients[1].try_recv().unwrap();
    assert_eq!(first.logprob_info.unwrap().logprob, -0.25);
    assert!(clients[1].try_recv().unwrap().logprob_info.is_none());
    let ScheduledWork::Standard(next) = sched.schedule_next().unwrap() else {
        panic!();
    };
    assert_eq!(next.input.positions, [16, 17]);
    assert_eq!(next.input.token_ids, [11, 13]);
}

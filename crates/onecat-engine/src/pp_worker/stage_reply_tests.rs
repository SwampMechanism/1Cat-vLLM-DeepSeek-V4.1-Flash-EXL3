// SPDX-License-Identifier: Apache-2.0
use super::{RankDone::Step, StageReplyCollector, StageStepReply, std_mpsc};
use std::time::Duration;

#[test]
fn peer_error_does_not_wait_for_rank_zero_or_pair_late_replies() {
    let (tx, rx) = std_mpsc::channel();
    let (out, result) = std_mpsc::channel();
    std::thread::spawn(move || {
        let mut collector = StageReplyCollector::new(rx, 2);
        let reply = collector.collect_next();
        let _ = out.send((collector, reply));
    });
    tx.send(Step(1, Err(anyhow::anyhow!("lost peer")))).unwrap();
    let (mut collector, reply) = result.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(reply.unwrap_err().to_string().contains("rank 1: lost peer"));
    for rank in [0, 1] {
        tx.send(Step(rank, Ok(StageStepReply::Empty))).unwrap();
    }
    assert!(collector.collect_next().is_err());
}

#[test]
fn overlapped_steps_keep_rank_zero_fifo_and_require_every_peer() {
    let (tx, rx) = std_mpsc::channel();
    let mut collector = StageReplyCollector::new(rx, 2);
    for token in [7, 8, 9] {
        let reply = StageStepReply::Standard {
            tokens: vec![token],
            logprobs: vec![],
        };
        tx.send(Step(0, Ok(reply))).unwrap();
    }
    for _ in 0..2 {
        tx.send(Step(1, Ok(StageStepReply::Empty))).unwrap();
    }
    drop(tx);
    for token in [7, 8] {
        let StageStepReply::Standard { tokens, .. } = collector.collect_next().unwrap() else {
            panic!("expected rank zero reply");
        };
        assert_eq!(tokens, [token]);
    }
    assert!(collector.collect_next().is_err());
}

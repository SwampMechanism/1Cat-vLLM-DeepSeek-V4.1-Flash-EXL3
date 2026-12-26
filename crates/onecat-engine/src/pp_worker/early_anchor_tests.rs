// SPDX-License-Identifier: Apache-2.0
//! In-memory control frames and real scheduler decisions, without sockets.

use super::*;
use crate::pp_worker::dspark_launch::tests::{decode, wire};
use crate::pp_worker::stage_worker::{RankDone, StageReplyCollector};

fn request(d: &ScheduledStep, k: i32) -> Request {
    let mut step = wire(d);
    let x = &mut step.input;
    x.is_pure_decode = false;
    x.max_q_len = k;
    x.num_tokens = k;
    x.query_start_loc[1] = k;
    x.logit_token_indices.clear();
    x.token_ids = (2..2 + k).collect();
    x.positions = (x.positions[0]..x.positions[0] + k).collect();
    x.seq_lens[0] = x.positions[0] + k;
    x.max_kv_len = x.seq_lens[0];
    Request {
        seq: 31,
        owner: d.seqs[0].seq_id,
        frame: Arc::new(PpWireFrame {
            step,
            mode: STEP_MODE_VERIFY6_DSPARK,
            micro_batch_id: 0,
            proposal_q: vec![],
            commit_slots: vec![],
            commit_accept_idx: vec![],
            kv_copy_src: vec![],
            kv_copy_dst: vec![],
            prefix_deltas: vec![],
        }),
    }
}

#[test]
fn only_confirmed_target_token_and_one_live_generation() {
    let (s, d, _clients) = decode(1);
    for k in [5, 6] {
        let p = request(&d, k);
        let x = &p.frame.step.input;
        for n in 1..=k as usize {
            let mut raw = [i32::MIN; 6];
            raw[..n - 1].copy_from_slice(&x.token_ids[1..n]);
            raw[n - 1] = 19;
            let h = Hint::verified(p.seq, &p.frame, &[n as i32], &raw).unwrap();
            let bytes = h.encode();
            assert_eq!(bytes.len(), 20);
            assert!(Hint::decode(&bytes).unwrap() == h);
            assert_eq!(h.token, 19);
            assert_eq!(p.confirmed(h, &d, &s), Some(&x.token_ids[..n]));
            for bad in [
                Hint { seq: 30, ..h },
                Hint { slot: 5, ..h },
                Hint { token: 8, ..h },
                Hint { token: VOCAB, ..h },
                Hint {
                    position: x.positions[0],
                    ..h
                },
                Hint {
                    position: x.positions[0] + k + 1,
                    ..h
                },
            ] {
                assert!(p.confirmed(bad, &d, &s).is_none());
            }
        }
        for bad in [-1, 0, k + 1] {
            assert!(Hint::verified(p.seq, &p.frame, &[bad], &[3, 4, 5, 6, 7, 9]).is_none());
        }
        for raw in [
            &[4, 3][..],
            &[3],
            &[3, -1],
            &[3, 1],
            &[3, 128805],
            &[3, VOCAB],
        ] {
            assert!(Hint::verified(p.seq, &p.frame, &[2], raw).is_none());
        }
    }
    let mut p = request(&d, 5);
    let h = Hint::verified(p.seq, &p.frame, &[1], &[19]).unwrap();
    p.owner += 1;
    assert!(p.confirmed(h, &d, &s).is_none());
    p.owner -= 1;
    d.seqs[0].cancel.cancel();
    assert!(p.confirmed(h, &d, &s).is_none());
}

#[test]
fn hint_does_not_complete_a_rank_or_consume_the_next_reply() {
    let (_s, d, _clients) = decode(1);
    let p = request(&d, 6);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut collector = StageReplyCollector::new(rx, 2);
    tx.send(RankDone::Step(1, Ok(StageStepReply::Empty)))
        .unwrap();
    notify(Some(&tx), p.seq, &p.frame, &[2], &[3, 19, -1]);
    let reply = StageStepReply::Verify6Dspark {
        accepted_counts: vec![2],
        accepted_tokens: vec![3, 19],
        new_drafts: vec![7; 5],
        groups: vec![],
        paired_horizon: false,
        logprobs: vec![],
    };
    tx.send(RankDone::Step(0, Ok(reply.clone()))).unwrap();
    drop(tx);
    let mut buf = vec![];
    let mut push = |tag: u8, bytes: Vec<u8>| {
        buf.push(tag);
        buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        buf.extend(bytes);
    };
    let got = collector
        .collect_with(|h| {
            push(HINT, h.encode());
            Ok(())
        })
        .unwrap();
    assert_eq!(got, reply);
    push(TAG_TOKENS, got.encode_tagged(0));
    push(TAG_TOKENS, got.encode_tagged(1));
    let mut early = Early::new(None);
    assert!(early.receive(&mut buf.as_slice(), None).is_err());
    early.pending = Some(p);
    let mut input = buf.as_slice();
    assert_eq!(early.receive(&mut input, None).unwrap(), (0, reply.clone()));
    assert_eq!(early.receive(&mut input, None).unwrap(), (1, reply));
    assert!(input.is_empty());
    let mut duplicate = buf[..5 + BYTES].to_vec();
    duplicate.extend_from_slice(&buf);
    early.pending = Some(request(&d, 6));
    assert!(early.receive(&mut duplicate.as_slice(), None).is_err());
    assert!(read_frame(&mut [HINT, 21, 0, 0, 0].as_slice()).is_err());
}

#[cfg(feature = "pp-sparse-q")]
#[test]
fn only_the_synchronous_offer_changes_envelope_never_q_or_width() {
    use crate::pp_worker::pipeline_tests::pipeline_b1_tests::sparse_frame;
    for k in [5, 6] {
        let f = Arc::new(sparse_frame(k, 8192));
        assert!(eligible(&f));
        let mut early = Early::new(None);
        early.pending = Some(Request {
            frame: Arc::clone(&f),
            owner: 1,
            seq: 5,
        });
        let other = Arc::new((*f).clone());
        for (row, expected) in [(&f, REQUEST), (&other, super::super::wire::TAG_STEP)] {
            let (tag, send) = early.mark(row, row.encode_verify_send().unwrap());
            let VerifySend::B1Frame(bytes) = send else {
                panic!("not a B1 frame")
            };
            assert_eq!(tag, expected);
            assert_eq!(bytes[0], expected);
            assert_eq!(&bytes[5..], f.encode());
        }
    }
}

#[test]
fn decline_padding_reset_wrong_width_and_release() {
    let (_s, d, _clients) = decode(1);
    for k in [4, 5, 6, 7] {
        let mut f = Arc::unwrap_or_clone(request(&d, k).frame);
        assert_eq!(eligible(&f), matches!(k, 5 | 6));
        f.step.graph_bucket = Some(2);
        assert!(!eligible(&f));
        f.step.graph_bucket = Some(1);
        f.step.input.reset_state_slots.push(0);
        assert!(!eligible(&f));
    }
    let mut early = Early::new(None);
    early.lease = Some((3, Arc::new(())));
    early.retire(4);
    assert!(early.lease.is_some());
    early.retire(3);
    assert!(early.lease.is_none());
}

// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::pp_worker::{
    pipeline_tests::pipeline_b1_tests::sparse_frame, q_layout::OTHER_WORDS, sparse_q,
    verify_contract::validate_frame,
};

fn row(k: i32, end: i32, slot: i32) -> PpWireFrame {
    let mut f = sparse_frame(k, end);
    // Vary a zero-ticket ID within its stripe (or within the same Q16 CTA).
    let stride = if cfg!(feature = "pp-wide-q") { 8 } else { 1 };
    f.proposal_q[2] += slot as u32 * stride;
    let s = &mut f.step;
    s.input.state_slots[0] = slot;
    s.seeds[0] = 1234 + slot as u64;
    for p in &mut s.input.block_table[(end - k) as usize / 16..] {
        *p += slot * 3000;
    }
    f.commit_slots.push(slot);
    f.commit_accept_idx.push(k - 1);
    f
}

#[test]
fn c4_views_preserve_stride_and_sampling_across_a_page_boundary() {
    for k in [5, 6] {
        for (x, y) in [(4096, 4099), (4099, 4096), (512, 506)] {
            let a = row(k, x, 3);
            let b = row(k, y, 0);
            assert!(compatible(&a, &b));
            assert_ne!(a.proposal_q, b.proposal_q);
            let wire = join(a.clone(), &b).encode();
            let pair = PpWireFrame::decode(&wire).unwrap();
            assert_eq!(pair.micro_batch_id, PAIR_ID);
            assert_eq!(pair.commit_slots, [3, 0]);
            assert_eq!(pair.step.input.query_start_loc, [0, k, 2 * k]);
            validate_frame(&pair, 4, 12000).unwrap();
            assert_eq!(pair.proposal_q.len(), 2 * WORDS);
            for (i, f) in [a, b].into_iter().enumerate() {
                let s = project(&pair, i);
                assert_eq!(&pair.proposal_q[i * WORDS..(i + 1) * WORDS], &f.proposal_q);
                assert_eq!(s.seeds, f.step.seeds);
                let (p, ids) = sparse_q::test_packet(f.step.seeds[0], 42);
                sparse_q::check_generation(&p, sparse_q::branch_tickets(s.seeds[0]), 42, &ids)
                    .unwrap();
                assert_eq!(s.input.positions, f.step.input.positions);
                assert_eq!(s.input.state_slots, f.step.input.state_slots);
                assert_eq!(s.input.seq_lens, f.step.input.seq_lens);
                assert_eq!(s.input.query_start_loc, [0, k]);
                let n = f.step.input.block_table.len();
                assert_eq!(&s.input.block_table[..n], &f.step.input.block_table);
                assert!(s.input.block_table[n..].iter().all(|&v| v == -1));
            }
        }
    }
}

#[test]
fn c4_excludes_mixed_width_horizon_owner_reset_and_page_alias() {
    let a = row(5, 511, 1);
    for b in [
        row(6, 511, 2),
        row(5, 513, 2),
        row(5, 511, 1),
        row(5, 32769, 2),
    ] {
        assert!(!compatible(&a, &b));
    }
    let mut b = row(5, 511, 2);
    b.step.input.reset_state_slots = vec![2];
    assert!(!compatible(&a, &b));
    b.step.input.reset_state_slots.clear();
    b.step.input.block_table[31] = a.step.input.block_table[31];
    assert!(!compatible(&a, &b));
    assert!(validate_frame(&join(a, &b), 4, 12000).is_err());
}

#[test]
fn c4_rejects_mixed_width_and_bad_support_in_either_row() {
    for k in [5, 6] {
        let a = row(k, 510, 1);
        let b = row(k, 511, 2);
        let mut wrong = b.clone();
        wrong.proposal_q.resize(OTHER_WORDS, 0);
        assert!(!compatible(&a, &wrong));
        for mut bad in [join(a.clone(), &wrong), join(wrong.clone(), &wrong)] {
            assert!(PpWireFrame::decode(&bad.encode()).is_err());
            assert!(validate_frame(&bad, 4, 12000).is_err());
            bad.proposal_q.pop();
            assert!(PpWireFrame::decode(&bad.encode()).is_err());
        }
        for i in 0..2 {
            let mut pair = join(a.clone(), &b);
            validate_frame(&pair, 4, 12000).unwrap();
            // Zero-ticket ID in j4 must still belong to the very last group.
            pair.proposal_q[(i + 1) * WORDS - 2] = 0;
            assert!(validate_frame(&pair, 4, 12000).is_err());
        }
    }
}

#[test]
fn c4_unequal_accept_counts_keep_separate_markov_packets_and_replies() {
    let packets = [
        sparse_q::test_packet(1237, 10),
        sparse_q::test_packet(1234, 23),
    ];
    assert_ne!(packets[0].1, packets[1].1);
    let pair = StageStepReply::Verify6Dspark {
        groups: [packets[0].0.as_slice(), packets[1].0.as_slice()].concat(),
        paired_horizon: true,
        accepted_counts: vec![1, 4],
        accepted_tokens: vec![10, 20, 21, 22, 23],
        new_drafts: [packets[0].1, packets[1].1].concat(),
        logprobs: vec![],
    };
    for len in [2 * PACKET - 1, 2 * PACKET + 1, 2 * (2 + OTHER_WORDS)] {
        let mut bad = pair.clone();
        let StageStepReply::Verify6Dspark { groups, .. } = &mut bad else {
            unreachable!()
        };
        groups.resize(len, 0);
        assert!(split(bad).is_err());
    }
    for (i, r) in split(pair).unwrap().into_iter().enumerate() {
        let (id, reply) = StageStepReply::decode_tagged(&r.encode_tagged(B1_TRIAL_ID)).unwrap();
        assert_eq!(id, B1_TRIAL_ID);
        let StageStepReply::Verify6Dspark {
            groups,
            accepted_tokens,
            new_drafts,
            paired_horizon: true,
            ..
        } = reply
        else {
            panic!()
        };
        assert_eq!(groups, packets[i].0);
        assert_eq!(accepted_tokens, [vec![10], vec![20, 21, 22, 23]][i]);
        assert_eq!(new_drafts, packets[i].1);
        let tickets = sparse_q::branch_tickets([1237, 1234][i]);
        sparse_q::check_generation(
            &groups,
            tickets,
            *accepted_tokens.last().unwrap(),
            &new_drafts,
        )
        .unwrap();
    }
}

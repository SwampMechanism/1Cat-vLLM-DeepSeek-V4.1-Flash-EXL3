// SPDX-License-Identifier: Apache-2.0
use super::*;

#[test]
fn only_a_complete_contiguous_aux_window_belongs_to_the_endpoint() {
    let mut slots = [3; WINDOW_TOKENS];
    let mut positions: Vec<i32> = (128..256).collect();
    assert!(complete_context(3, 256, &slots, &positions));
    assert!(!complete_context(3, 256, &slots[..127], &positions));
    assert!(!complete_context(3, 256, &slots, &positions[1..]));
    assert!(!complete_context(3, 255, &slots, &positions));
    assert!(!complete_context(3, 112, &slots, &positions));
    assert!(!complete_context(-1, 256, &[-1; WINDOW_TOKENS], &positions));
    slots[14] = 2;
    assert!(!complete_context(3, 256, &slots, &positions));
    slots[14] = 3;
    positions[122] -= 1;
    assert!(!complete_context(3, 256, &slots, &positions));
}

#[test]
fn reservations_invalidate_before_copy_and_never_replay_a_recycled_generation() {
    let ticket = DeepseekV41Rank::draft_tail_ticket;
    assert_eq!(ticket(-1, 1), None);
    assert_eq!(ticket(256, 1), None);
    assert_eq!(ticket(255, MAX_GENERATION), Some(i32::MAX));
    assert_eq!(ticket(0, 0), None);
    assert_eq!(ticket(0, MAX_GENERATION + 1), None);
    let mut owners = Owners::default();
    let a = Stamp {
        ticket: ticket(0, 1).unwrap(),
        end: 512,
    };
    let b = Stamp {
        ticket: ticket(0, 2).unwrap(),
        ..a
    };
    let c = Stamp {
        ticket: ticket(CELLS as i32, 3).unwrap(),
        ..a
    };
    assert_eq!(a.index(), c.index());
    assert_eq!(a.slot(), 0);
    assert!(tagged(a.ticket));
    assert!(!tagged(255));
    owners.begin(a).unwrap();
    assert!(!owners.matches(a));
    owners.finish(a);
    assert!(owners.matches(a));
    assert!(!owners.matches(Stamp { end: 528, ..a }));
    owners.begin(b).unwrap();
    assert!(!owners.matches(a) && !owners.matches(b));
    owners.finish(b);
    assert!(owners.begin(a).is_err());
    assert!(owners.begin(b).is_err());
    assert!(!owners.matches(a) && owners.matches(b));
    owners.begin(c).unwrap();
    owners.finish(c);
    owners.invalidate(0);
    assert!(!owners.matches(b) && owners.matches(c));
    owners.invalidate(CELLS);
    assert!(!owners.matches(c));
}

#[test]
fn compact_window_round_trip_then_short_prompt_replay_covers_first_draft() {
    assert_eq!(CELL_BYTES, 384 * 1024);
    assert_eq!(CELLS * CELL_BYTES, 12 << 20);
    const { assert!(CELLS * CELL_BYTES <= (1024 - AUX_ROWS) * 3 * 5120 * 2) };
    for end in (128usize..=1024).step_by(16).chain([131_056, 262_128]) {
        let mut src = [usize::MAX; STRIDE];
        for pos in end - WINDOW_TOKENS..end {
            src[pos % STRIDE] = pos;
        }
        let mut snapshot = [usize::MAX; WINDOW_TOKENS];
        let mut ring = [usize::MAX; STRIDE];
        for (offset, delta, n) in window_segments(end, STRIDE) {
            snapshot[delta..delta + n].copy_from_slice(&src[offset..offset + n]);
            ring[offset..offset + n].copy_from_slice(&snapshot[delta..delta + n]);
        }
        assert!(snapshot.iter().copied().eq(end - WINDOW_TOKENS..end));
        for replay in 1..WINDOW_TOKENS {
            let anchor = end + replay;
            ring[(anchor - 1) % STRIDE] = anchor - 1;
            for pos in anchor - WINDOW_TOKENS..anchor {
                assert_eq!(ring[pos % STRIDE], pos);
            }
        }
    }
}

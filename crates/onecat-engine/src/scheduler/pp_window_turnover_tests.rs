// SPDX-License-Identifier: Apache-2.0
use super::*;
use onecat_kv::RadixEvictionPolicy::{Lru, StateCost};

#[test]
fn pp_agent_window_turnover_after_short_prompt_storm() {
    // The T21 agent bank keeps its 1/8 reserve even when concurrency equals
    // slot count. Stock FlashStates does not reserve slots in the LRU control.
    let agent = cfg!(feature = "pp-agent-cache");
    for (active, policy, protected) in [(4, StateCost, true), (WINDOW_CHECKPOINTS, Lru, agent)] {
        let mut s =
            windows(4096, active, 1024, WINDOW_CHECKPOINTS).with_radix_eviction_policy(policy);
        prime(&mut s, 1, 32_896);
        assert!(s.hybrid_cache.as_ref().unwrap().periodic_count() > 0);
        for id in 2..=25 {
            let (mut req, _rx) = request(id, 512);
            req.prompt_tokens[0] = id as i32;
            s.enqueue(req);
            while s.has_work() {
                let step = next(&mut s);
                commit(&mut s, &step);
            }
        }
        let hc = s.hybrid_cache.as_ref().unwrap();
        assert_eq!(hc.len(), WINDOW_CHECKPOINTS);
        assert_eq!(hc.periodic_count(), if protected { 2 } else { 0 });
        let (retry, _rx) = request(26, 32_896);
        s.enqueue(retry);
        let hit = next(&mut s);
        assert_eq!(hit.input.positions[0], if protected { 32_768 } else { 0 });
        assert_eq!(hit.restore_gdn_copies.len(), usize::from(protected));
        s.commit_aborted_step(&hit);
        let hc = s.hybrid_cache.as_ref().unwrap();
        assert_eq!(hc.len() + hc.free_gdn_slots(), WINDOW_CHECKPOINTS);
    }
}

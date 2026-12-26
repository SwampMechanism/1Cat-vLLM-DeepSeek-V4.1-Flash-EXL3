// SPDX-License-Identifier: Apache-2.0
//! One private, CPU-only read per split table. Only the real step can adopt it.

use super::{
    Arc, DSV41_ENGRAM_HEADS as HEADS, DSV41_IMAGE_TOKEN_ID, EngramChannelCache, EngramTicket,
    FetchMode, HOSTS, ModelSources, SharedEngramHost, StepInput, Weak,
};

pub(super) struct Anchor {
    // The coordinator owns the only strong lease for this particular verify.
    lease: Weak<()>,
    seq: u64,
    slot: i32,
    position: i32,
    token: i32,
    count: usize,
    committed: bool,
    history: [i64; 3],
    ids: [u64; HEADS],
    ticket: EngramTicket,
}

/// Private PP hook. `confirmed` is the old anchor and accepted input prefix,
/// NOT the entire verify row. `token` is the target correction/bonus at `position`.
pub fn prefetch_verified_anchor(
    sources: &Arc<ModelSources>,
    lease: &Arc<()>,
    slot: i32,
    position: i32,
    confirmed: &[i32],
    token: i32,
) -> usize {
    let Ok(hosts) = HOSTS.try_lock() else {
        return 0;
    };
    let mut local = hosts
        .iter()
        .filter_map(Weak::upgrade)
        .filter(|h| Arc::ptr_eq(&h.sources, sources));
    let (Some(a), Some(b), None) = (local.next(), local.next(), local.next()) else {
        return 0;
    };
    drop(hosts);
    if a.channel == b.channel || !a.is_split() || !b.is_split() {
        return 0;
    }
    [a, b]
        .iter()
        .filter(|h| {
            h.start_anchor(lease, slot, position, confirmed, token)
                .is_some()
        })
        .count()
}

impl SharedEngramHost {
    pub(super) fn start_anchor(
        &self,
        lease: &Arc<()>,
        slot: i32,
        position: i32,
        confirmed: &[i32],
        token: i32,
    ) -> Option<()> {
        let su = usize::try_from(slot).ok()?;
        let mut g = self.cache.try_lock().ok()?;
        let k = *g.verify_len.get(su)?;
        let count = confirmed.len();
        if !self.is_split()
            || !matches!(k, 5 | 6)
            || !(1..=k).contains(&count)
            || position <= count as i32
            || g.short.origin != Some((slot, position - count as i32))
            || !g.pending.is_empty()
            || g.anchor.is_some()
            || g.short.ids.len() != k * HEADS
            || g.rank_seq[..4] != [g.base_seq; 4]
        {
            return None;
        }
        let compress = |id: i32| {
            let c = *self.token_map.get(usize::try_from(id).ok()?)?;
            (id != DSV41_IMAGE_TOKEN_ID && c >= 0).then_some(i64::from(c))
        };
        for (i, &id) in confirmed.iter().enumerate() {
            if compress(id)? != g.verify_comp[su][i] {
                return None;
            }
        }
        let mut ids = [0; HEADS];
        let history = g.accepted_history(su, count);
        self.hash_token(history, &[compress(token)?], 0, &mut ids);
        let ticket = g.short.read_anchor(&ids)?;
        g.anchor = Some(Anchor {
            lease: Arc::downgrade(lease),
            seq: g.base_seq,
            slot,
            position,
            token,
            count,
            committed: false,
            history,
            ids,
            ticket,
        });
        Some(())
    }
}

impl EngramChannelCache {
    pub(super) fn confirm_anchor(&mut self, slots: &[i32], counts: &[usize]) {
        if let Some(a) = &mut self.anchor {
            if !a.committed && slots == [a.slot] && counts == [a.count] {
                a.committed = true;
            } else {
                self.anchor = None;
            }
        }
    }

    pub(super) fn take_anchor(
        &mut self,
        x: &StepInput,
        mode: FetchMode,
        rows: &[u64],
    ) -> Option<EngramTicket> {
        // One attempt, including reset, prefill, padding or a different owner.
        // Demand hashes were computed independently AFTER the normal rollback.
        self.short.origin = None;
        let a = self.anchor.take()?;
        (mode == FetchMode::Short
            && matches!(x.num_tokens, 5 | 6)
            && a.committed
            && a.seq == self.base_seq
            && a.lease.upgrade().is_some()
            && x.reset_state_slots.is_empty()
            && x.engram_prefix_seeds.is_empty()
            && x.state_slots == [a.slot]
            && self.verify_prev_hist.get(a.slot as usize) == Some(&a.history)
            && x.positions.first() == Some(&a.position)
            && x.token_ids.first() == Some(&a.token)
            && rows.starts_with(&a.ids))
        .then_some(a.ticket)
    }
}

// SPDX-License-Identifier: Apache-2.0
//! Move a single live page table, never share a decode-origin page. A scheduler
//! must separately establish slot continuity, the committed frontier and exact IDs.

use super::PagedKvPool;

impl PagedKvPool {
    pub fn has_private_tail(&self, id: u64) -> bool {
        self.seqs.get(&id).is_some_and(|s| s.private_tail)
    }

    /// All validation precedes the move. On `false`, the caller still owns `from`.
    /// On `true`, its Radix leaf lock and page refs belong exclusively to `to`.
    pub fn move_private_tail(&mut self, from: u64, to: u64, keep: usize) -> bool {
        let Some(src) = self.seqs.get(&from) else {
            return false;
        };
        if self.dcp_size != 1
            || self.hicache.is_some()
            || !self.enable_prefix_cache
            || self.block_size != 16
            || self.seqs.len() != 1
            || from == to
            || src.lora_adapter_hash != 0
            || keep > src.committed_len
            || !keep.is_multiple_of(16)
            || keep / 16 <= src.hashed_blocks
            || src.block_table.len() != src.committed_len.div_ceil(16)
            || src.block_table[src.hashed_blocks..].iter().any(|&id| {
                !self
                    .blocks
                    .get(id as usize)
                    .is_some_and(|b| !b.in_radix && b.ref_count == 1)
            })
        {
            return false;
        }
        let Some(mut owned) = self.seqs.remove(&from) else {
            return false;
        };
        for block in owned.block_table.drain(keep / 16..) {
            self.release_block(block);
        }
        owned.committed_len = keep;
        owned.private_tail = true;
        self.seqs.insert(to, owned);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_transfers_the_radix_lock_but_never_publishes_the_tail() {
        let mut pool = PagedKvPool::new(24, 16, true);
        let ids: Vec<_> = (0..160).collect();
        pool.register_sequence(42, &ids, true).unwrap();
        pool.append_slots(42, 151).unwrap();
        pool.commit_prefix_blocks(42, &ids[..64]);
        let before = pool.block_table(42).unwrap().to_vec();
        let free = pool.free_blocks();
        for end in [0, 16, 64, 95, 152, 160] {
            assert!(!pool.move_private_tail(42, 43, end));
            assert_eq!(pool.block_table(42).unwrap(), before);
            assert_eq!(free, pool.free_blocks());
        }
        assert!(!pool.move_private_tail(42, 42, 96));
        let loose = before[5] as usize;
        pool.blocks[loose].ref_count += 1;
        assert!(!pool.move_private_tail(42, 43, 96));
        pool.blocks[loose].ref_count -= 1;
        assert!(pool.move_private_tail(42, 43, 96));
        assert!(pool.block_table(42).is_none());
        assert_eq!(pool.block_table(43).unwrap(), &before[..6]);
        assert_eq!(pool.seq_len(43), 96);
        assert_eq!(pool.free_blocks(), free + 4);
        assert_eq!(pool.radix_evictable_blocks(), 0);
        pool.append_slots(43, 48).unwrap();
        pool.commit_prefix_blocks(43, &ids[..144]);
        assert_eq!(pool.radix_cached_blocks(), 4);
        assert!(pool.move_private_tail(43, 44, 128));
        pool.register_sequence(99, &ids, true).unwrap();
        assert_eq!(pool.seq_len(99), 64);
        assert!(!pool.move_private_tail(44, 99, 96));
        pool.free_sequence(44);
        assert_eq!(pool.radix_evictable_blocks(), 0);
        pool.free_sequence(99);
        assert_eq!(pool.free_blocks(), 24);
        assert_eq!(pool.radix_evictable_blocks(), 4);
    }
}

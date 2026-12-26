// SPDX-License-Identifier: Apache-2.0
//! Four-way Engram RAM cache. Only the directory moves on a hit, never the FP8 rows.

use std::cell::Cell;

use super::{
    CACHE_MUL, DSV41_ENGRAM_CACHE_BITS, DSV41_ENGRAM_CACHE_SIZE, DSV41_ENGRAM_ROW_BYTES as WIDTH,
};

const WAY_BITS: usize = 2;
const WAYS: usize = 1 << WAY_BITS;
const SET_BITS: usize = DSV41_ENGRAM_CACHE_BITS - WAY_BITS;
const SETS: usize = 1 << SET_BITS;
const VALID: u64 = 1 << WAY_BITS;
const WAY_MASK: u64 = VALID - 1;

// The odd multiplier permutes u64s. The top 18 bits select a set; all remaining
// 46 bits go into the tag. The vacated low bits hold validity and the data way.
// No row ID (including zero or an invalid u64::MAX) aliases an empty entry.
const _: () = assert!(CACHE_MUL & 1 == 1 && SET_BITS > WAY_BITS);

#[inline]
fn address(row_id: u64) -> (usize, u64) {
    let hash = row_id.wrapping_mul(CACHE_MUL);
    let set = (hash >> (64 - SET_BITS)) as usize;
    (set, (hash << SET_BITS) | VALID)
}

// MRU first, unused ways at the tail. The existing host mutex serializes both
// readers. Cell lets get(&self) promote a tag without mutating the borrowed row.
#[derive(Clone)]
struct Set(Cell<[u64; WAYS]>);

const _: () = assert!(SETS * size_of::<Set>() == DSV41_ENGRAM_CACHE_SIZE * size_of::<u64>());

impl Set {
    #[inline]
    fn hit(&self, tag: u64) -> Option<usize> {
        let [a, b, c, d] = self.0.get();
        let matches = |entry: u64| entry & !WAY_MASK == tag;
        let order = if matches(a) {
            return Some((a & WAY_MASK) as usize);
        } else if matches(b) {
            [b, a, c, d]
        } else if matches(c) {
            [c, a, b, d]
        } else if matches(d) {
            [d, a, b, c]
        } else {
            return None;
        };
        self.0.set(order);
        Some((order[0] & WAY_MASK) as usize)
    }

    #[inline]
    fn insert(&mut self, tag: u64) -> usize {
        // Another batch may have filled this ID while pread ran outside the lock.
        if let Some(way) = self.hit(tag) {
            return way;
        }
        let order = self.0.get_mut();
        order.rotate_right(1);
        let way = order[0] & WAY_MASK;
        order[0] = tag | way;
        way as usize
    }
}

pub(in crate::deepseek_v41) struct EngramRowRamCache {
    sets: Vec<Set>,
    data: Vec<u8>,
}

impl EngramRowRamCache {
    pub(in crate::deepseek_v41) fn new() -> Self {
        Self {
            sets: vec![Set(Cell::new([3, 2, 1, 0])); SETS],
            data: vec![0; DSV41_ENGRAM_CACHE_SIZE * WIDTH],
        }
    }

    #[inline]
    pub(in crate::deepseek_v41) fn get(&self, row_id: u64) -> Option<&[u8]> {
        let (set, tag) = address(row_id);
        let way = self.sets[set].hit(tag)?;
        let off = (set * WAYS + way) * WIDTH;
        Some(&self.data[off..off + WIDTH])
    }

    // An abandoned hint must not change the next victim. Promote only in a
    // local copy of the 32-byte directory; the ordinary demand still uses get.
    #[cfg(feature = "engram-early-anchor")]
    pub(in crate::deepseek_v41) fn peek(&self, row_id: u64) -> Option<&[u8]> {
        let (set, tag) = address(row_id);
        let way = self.sets[set].clone().hit(tag)?;
        let off = (set * WAYS + way) * WIDTH;
        Some(&self.data[off..off + WIDTH])
    }

    #[inline]
    pub(in crate::deepseek_v41) fn put(&mut self, row_id: u64, bytes: &[u8]) {
        let (set, tag) = address(row_id);
        let way = self.sets[set].insert(tag);
        let off = (set * WAYS + way) * WIDTH;
        self.data[off..off + WIDTH].copy_from_slice(bytes);
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::ErrorKind;
    use std::os::unix::fs::FileExt;
    use std::sync::Mutex;

    use anyhow::Result;

    use super::super::{EngramPreadPool, EngramRows, fill_engram_rows_cached, split};
    use super::*;

    fn synthetic_file(tag: &str) -> Result<File> {
        let path = std::env::temp_dir().join(format!("onecat-assoc4-{}-{tag}", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        std::fs::remove_file(path)?;
        Ok(file)
    }

    fn row(value: u8) -> [u8; WIDTH] {
        let mut bytes = [value; WIDTH];
        bytes[256..].fill(112 + value);
        bytes
    }

    #[test]
    fn four_direct_collisions_survive_then_only_lru_is_replaced() {
        let mut cache = EngramRowRamCache::new();
        let ids = [0_u64, 514_229, 1_346_269, 2_692_538, 3_524_578];
        for id in ids {
            let direct = id.wrapping_mul(CACHE_MUL) >> (64 - DSV41_ENGRAM_CACHE_BITS);
            assert_eq!(direct, 0);
        }
        let [a, b, c, d, e] = ids;
        for (id, value) in [(a, 1), (b, 2), (c, 3), (d, 4)] {
            cache.put(id, &row(value));
        }
        for (id, value) in [(a, 1), (b, 2), (c, 3), (d, 4), (a, 1)] {
            assert_eq!(cache.get(id), Some(row(value).as_slice()));
        }
        // A duplicate fill updates c in place, leaving b least recently used.
        cache.put(c, &row(9));
        assert!(cache.get(e).is_none());
        cache.put(e, &row(5));
        assert!(cache.get(b).is_none());
        for (id, value) in [(a, 1), (c, 9), (d, 4), (e, 5)] {
            assert_eq!(cache.get(id), Some(row(value).as_slice()));
        }
    }

    #[test]
    fn exact_budget_full_keys_and_first_and_last_sets() {
        let mut cache = EngramRowRamCache::new();
        assert_eq!(cache.sets.len(), 1 << 18);
        assert_eq!(std::mem::size_of_val(cache.sets.as_slice()), 8 << 20);
        assert_eq!(cache.data.len(), 264 << 20);
        assert!(cache.get(u64::MAX).is_none());
        assert!(cache.get(0).is_none());
        assert_eq!(address(0).0, 0);
        cache.put(0, &row(1));
        // Equal tags in different sets are independent, even above 32 bits.
        let other = 1_u64 << (64 - SET_BITS);
        assert_eq!(address(other).1, address(0).1);
        assert_ne!(address(other).0, address(0).0);
        assert!(cache.get(other).is_none());
        cache.put(other, &row(2));
        for i in 1..=4 {
            let id = 832_040 * i;
            assert_eq!(address(id).0, SETS - 1);
            cache.put(id, &row(i as u8));
        }
        for i in 1..=4 {
            assert_eq!(cache.get(832_040 * i), Some(row(i as u8).as_slice()));
        }
        assert_eq!(cache.get(0), Some(row(1).as_slice()));
        assert_eq!(cache.get(other), Some(row(2).as_slice()));
    }

    #[test]
    fn split_parallel_read_rejects_bad_scale_then_scatters_even_the_evicted_row() -> Result<()> {
        // Five rows in one set, spanning all four original direct-map slots.
        let ids = [0, 196_418, 514_229, 710_647, 1_028_458];
        let [a, b, c, d, e] = ids;
        let table = split::Table {
            rows: e + 1,
            codes: 0,
            scales: (e + 1) * 256,
            ..split::TABLES[0]
        };
        let file = synthetic_file("split")?;
        for (id, value) in ids.into_iter().zip(1..=5) {
            assert_eq!(address(id).0, 0);
            let bytes = row(value);
            file.write_all_at(&bytes[..256], id * 256)?;
            file.write_all_at(&bytes[256..], table.scales + id * 8)?;
        }
        let rows = EngramRows::Split(file.try_clone()?, table);
        let pool = EngramPreadPool::new(2)?;
        let cache = Mutex::new(EngramRowRamCache::new());
        let request = [e, b, c, d, a, a, b];
        let mut dst = [0; 7 * WIDTH];
        file.write_all_at(&[134], table.scales + e * 8 + 7)?;
        assert!(fill_engram_rows_cached(&pool, &cache, &rows, &request, &mut dst).is_err());
        {
            let guard = cache.lock().unwrap();
            assert!(ids.iter().all(|&id| guard.get(id).is_none()));
        }
        file.write_all_at(&row(5)[256..], table.scales + e * 8)?;
        fill_engram_rows_cached(&pool, &cache, &rows, &request, &mut dst)?;
        for (got, value) in dst.chunks_exact(WIDTH).zip([5, 2, 3, 4, 1, 1, 2]) {
            assert_eq!(got, row(value));
        }
        // Sorted insertion, not request or worker completion order, decides the victim.
        let guard = cache.lock().unwrap();
        assert!(guard.get(a).is_none());
        for (id, value) in [(b, 2), (c, 3), (d, 4), (e, 5)] {
            assert_eq!(guard.get(id), Some(row(value).as_slice()));
        }
        Ok(())
    }

    #[test]
    fn packed_read_error_preserves_hits_and_retry_preserves_bytes_and_padding() -> Result<()> {
        let file = synthetic_file("packed")?;
        file.write_all_at(&row(1), 0)?;
        file.write_all_at(&row(2), WIDTH as u64)?;
        file.write_all_at(&row(3)[..WIDTH - 1], (2 * WIDTH) as u64)?;
        let rows = EngramRows::Packed(file.try_clone()?);
        let pool = EngramPreadPool::new(2)?;
        let cache = Mutex::new(EngramRowRamCache::new());
        let mut dst = [0; 5 * WIDTH];
        fill_engram_rows_cached(&pool, &cache, &rows, &[0], &mut dst)?;
        for bad in [2, u64::MAX] {
            let ids = [1, 0, bad, 1];
            let err = fill_engram_rows_cached(&pool, &cache, &rows, &ids, &mut dst).unwrap_err();
            if bad == 2 {
                let io = err.downcast_ref::<std::io::Error>().unwrap();
                assert_eq!(io.kind(), ErrorKind::UnexpectedEof);
            } else {
                assert_eq!(err.to_string(), "Engram row offset overflow");
            }
            let guard = cache.lock().unwrap();
            assert_eq!(guard.get(0), Some(row(1).as_slice()));
            assert!(guard.get(1).is_none());
            assert!(guard.get(bad).is_none());
        }
        file.write_all_at(&row(3), (2 * WIDTH) as u64)?;
        for _ in 0..2 {
            dst.fill(0xff);
            fill_engram_rows_cached(&pool, &cache, &rows, &[2, 0, 1, 2], &mut dst)?;
            for (got, value) in dst.chunks_exact(WIDTH).zip([3, 1, 2, 3]) {
                assert_eq!(got, row(value));
            }
            assert_eq!(&dst[4 * WIDTH..], &[0; WIDTH]);
            file.set_len(0)?; // The second pass must be all hits.
        }
        Ok(())
    }
}

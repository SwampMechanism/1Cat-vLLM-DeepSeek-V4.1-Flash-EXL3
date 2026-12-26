// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Read-only prefix queries over the pool's resident radix blocks.

use super::PagedKvPool;
use crate::unified_radix::{PrefixKey, TextBlockHashIter};

impl PagedKvPool {
    /// Fast read-only O(matched_prefix_blocks) prefix length query for LPM scheduler sorting.
    #[inline]
    pub fn match_prefix_len(&self, keys: &[u64]) -> usize {
        if !self.enable_prefix_cache {
            return 0;
        }
        self.radix.match_prefix_len(keys)
    }

    /// Zero-allocation streaming LPM query for text prompts, capped to leave >= 1 uncached token.
    #[inline]
    pub fn match_prompt_prefix_blocks(&self, prompt_tokens: &[i32]) -> usize {
        self.match_prompt_prefix_blocks_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated streaming LPM query for text prompts, capped to leave >= 1 uncached token.
    #[inline]
    pub fn match_prompt_prefix_blocks_for_lora(&self, tokens: &[i32], adapter: u64) -> usize {
        self.match_text_prefix(tokens, adapter, false)
    }

    /// Count resident text keys, optionally including the next raw token for MTP.
    pub fn match_text_prefix(&self, tokens: &[i32], adapter: u64, with_next: bool) -> usize {
        if !self.enable_prefix_cache {
            return 0;
        }
        let keys = TextBlockHashIter::for_prompt(tokens, self.block_size, adapter);
        if with_next {
            self.radix.match_prefix_iter(keys.shifted())
        } else {
            self.radix.match_prefix_iter(keys)
        }
    }

    /// Detects shared-prefix RadixTree split boundaries (in **token offsets**) for a text prompt.
    pub fn detect_split_boundaries(&self, prompt_tokens: &[i32]) -> Vec<usize> {
        self.detect_split_boundaries_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::detect_split_boundaries`].
    pub fn detect_split_boundaries_for_lora(
        &self,
        prompt_tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> Vec<usize> {
        if !self.enable_prefix_cache || prompt_tokens.len() <= self.block_size {
            return Vec::new();
        }
        let max_blocks = (prompt_tokens.len() - 1) / self.block_size;
        let key = PrefixKey::from_tokens_for_lora(
            &prompt_tokens[..max_blocks * self.block_size],
            self.block_size,
            lora_adapter_hash,
        );
        self.detect_split_boundaries_for_keys(key.as_slice())
    }

    /// Detects shared-prefix RadixTree split boundaries (in **token offsets**) for canonical keys.
    pub fn detect_split_boundaries_for_keys(&self, keys: &[u64]) -> Vec<usize> {
        if !self.enable_prefix_cache || keys.is_empty() {
            return Vec::new();
        }
        self.radix
            .detect_split_boundaries(keys)
            .into_iter()
            .map(|b| b * self.block_size)
            .collect()
    }

    /// Returns whether `block_hash` is currently resident in the RadixTree.
    #[inline]
    pub fn contains_prefix_hash(&self, block_hash: u64) -> bool {
        self.radix.contains_hash(block_hash)
    }

    /// Counts how many resident prefix blocks in `hashes` currently live in unpinned (`lock_ref == 0`)
    /// RadixTree nodes (i.e., would decrement `free_blocks()` when pinned by a new sequence).
    #[inline]
    pub fn count_unpinned_prefix_blocks(&self, hashes: &[u64]) -> usize {
        self.radix.count_unpinned_hashes(hashes)
    }

    /// Computes chained full-block hashes for every complete block in `tokens` in O(tokens).
    pub fn compute_block_hashes(&self, tokens: &[i32]) -> Vec<u64> {
        self.compute_block_hashes_for_lora(tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::compute_block_hashes`].
    pub fn compute_block_hashes_for_lora(
        &self,
        tokens: &[i32],
        lora_adapter_hash: u64,
    ) -> Vec<u64> {
        PrefixKey::from_tokens_for_lora(tokens, self.block_size, lora_adapter_hash).block_hashes
    }

    /// Peeks the longest contiguous sequence of resident prefix block hashes for `prompt_tokens`
    /// in O(matched_prefix_blocks), always leaving at least 1 uncached token.
    pub fn peek_prefix_hashes(&self, prompt_tokens: &[i32]) -> Vec<u64> {
        self.peek_prefix_hashes_for_lora(prompt_tokens, 0)
    }

    /// LoRA-isolated variant of [`Self::peek_prefix_hashes`].
    pub fn peek_prefix_hashes_for_lora(&self, tokens: &[i32], adapter: u64) -> Vec<u64> {
        self.peek_text_prefix(tokens, adapter, false)
    }

    /// Collect resident text keys, optionally including the next raw token for MTP.
    pub fn peek_text_prefix(&self, tokens: &[i32], adapter: u64, with_next: bool) -> Vec<u64> {
        if !self.enable_prefix_cache {
            return Vec::new();
        }
        let keys = TextBlockHashIter::for_prompt(tokens, self.block_size, adapter);
        if with_next {
            self.radix.peek_matched_hashes_iter(keys.shifted())
        } else {
            self.radix.peek_matched_hashes_iter(keys)
        }
    }
}

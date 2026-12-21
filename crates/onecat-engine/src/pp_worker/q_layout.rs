// SPDX-License-Identifier: Apache-2.0
//! Fixed per logical B1 row, never inferred from the incoming packet, K or batch.
//! The codec and paired-row guards also compile when sparse Q is disabled.

pub(super) const TP: u32 = 4;
pub(super) const GROUPS: u32 = if cfg!(feature = "pp-wide-q") { 8 } else { 4 };
pub(super) const WINNERS: usize = (TP * GROUPS) as usize;
pub(super) const STEPS: usize = onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
pub(super) const STRIDE: usize = 2 * WINNERS;
pub(super) const WORDS: usize = STEPS * STRIDE;
pub(super) const PACKET: usize = 2 + WORDS;

#[cfg(feature = "pp-sparse-q")]
pub(super) const BRANCH: u32 = if cfg!(feature = "pp-wide-q") {
    0x5747_3139 // Y1 stripes; old CTA-grouped Q32 has the same length.
} else {
    0x5747_3137
};

#[cfg(all(test, feature = "pp-sparse-q"))]
pub(super) const OTHER_WORDS: usize = if cfg!(feature = "pp-wide-q") {
    160
} else {
    320
};

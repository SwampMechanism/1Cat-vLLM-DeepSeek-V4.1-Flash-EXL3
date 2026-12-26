// SPDX-License-Identifier: Apache-2.0
//! PP2 tails and pre-Engram boundaries. One target owns both the
//! collective in MoE and the decision to skip the corresponding host launch.

use super::{Comm, DeepseekV41Layer, DeepseekV41Rank, OnecatHcCollapseExpandDesc};
use super::{OnecatHcTransitionDesc, OnecatStream, Result, ops_mhc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Target<T> {
    Transition(T),
    ExpandOnly,
}

// `next` is the local successor AFTER filtering Engram. In particular, its
// absence alone is not evidence of a stage boundary. The exact schedule was
// already checked across TP by reuse_vote + ll_post_ffn_vote before warmup.
fn select<T>(
    admitted: bool,
    stage: usize,
    id: usize,
    next: Option<T>,
) -> Result<Option<Target<T>>> {
    if !admitted {
        return Ok(None);
    }
    match (stage, id, next) {
        // L1/L14 must see the expanded FP32 hidden *before* computing their
        // gate. Never precompute the next attention input across Engram.
        (0, 0 | 13 | 19, None) | (1, 39, None) => Ok(Some(Target::ExpandOnly)),
        (0, 1..=12 | 14..=18, Some(layer)) | (1, 20..=38, Some(layer)) => {
            Ok(Some(Target::Transition(layer)))
        }
        _ => anyhow::bail!("LL post-FFN schedule changed at PP{stage} L{id}"),
    }
}

impl DeepseekV41Rank {
    pub(in super::super) fn ll_pp_target<'a>(
        &self,
        admitted: bool,
        layer: &DeepseekV41Layer,
        next: Option<&'a DeepseekV41Layer>,
    ) -> Result<Option<Target<&'a DeepseekV41Layer>>> {
        select(admitted, self.pp_stage, layer.global_id, next)
    }
}

fn descriptor(d: &OnecatHcCollapseExpandDesc) -> Result<OnecatHcTransitionDesc> {
    anyhow::ensure!(
        d.block_out_fp32 && d.hidden_size == 5120 && matches!(d.num_tokens, 5 | 6),
        "unexpected LL boundary frame"
    );
    // Both next_fn_weight and collapse_pre must be null. In particular, L39
    // still uses the original separate collapse: FinalOnly reduces RMS over
    // 80 partials instead of accumulating five float4s per thread first.
    Ok(OnecatHcTransitionDesc {
        prev_block_out: d.block_out,
        hidden_inout_fp32: d.hidden_inout_fp32,
        prev_post_fp32: d.post_fp32,
        prev_comb_fp32: d.comb_fp32,
        num_tokens: d.num_tokens,
        hidden_size: d.hidden_size,
        prev_block_out_fp32: d.block_out_fp32,
        ..Default::default()
    })
}

pub(super) fn expand(
    tp: &Comm,
    d: &OnecatHcCollapseExpandDesc,
    stream: OnecatStream,
) -> Result<()> {
    // Same ll_ar_sum4<false>(r0,r1,r2,r3) and outer post FMA as the
    // standalone pair. Never materialize or reduce the partial a second time.
    ops_mhc::comm_ll_ar_mhc_transition_fp32(tp, &descriptor(d)?, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_tails_and_only_pre_engram_edges_expand() -> Result<()> {
        for (stage, expected) in [(0, [0, 17, 3]), (1, [0, 19, 1])] {
            let mut counts = [0; 3];
            for id in stage * 20..(stage + 1) * 20 {
                let next = (!matches!(id, 0 | 13 | 19 | 39)).then_some(id + 1);
                assert_eq!(select(false, stage, id, next)?, None);
                match select(true, stage, id, next)? {
                    None => counts[0] += 1,
                    Some(Target::Transition(n)) => {
                        assert_eq!(n, id + 1);
                        counts[1] += 1;
                    }
                    Some(Target::ExpandOnly) => {
                        assert!(matches!(id, 0 | 13 | 19 | 39));
                        counts[2] += 1;
                    }
                }
                assert!(select(true, stage ^ 1, id, next).is_err());
                assert!(select(true, stage, id, next.is_none().then_some(id + 1)).is_err());
            }
            assert_eq!(counts, expected);
        }
        Ok(())
    }

    #[test]
    fn only_hidden_is_writable() -> Result<()> {
        let mut data = [0_f32; 4];
        let d = OnecatHcCollapseExpandDesc {
            block_out: data.as_ptr().cast(),
            hidden_inout_fp32: data.as_mut_ptr().wrapping_add(1),
            post_fp32: data.as_ptr().wrapping_add(2),
            comb_fp32: data.as_ptr().wrapping_add(3),
            num_tokens: 6,
            hidden_size: 5120,
            block_out_fp32: true,
            ..Default::default()
        };
        let ll = descriptor(&d)?;
        assert_eq!(ll.prev_block_out, d.block_out);
        assert_eq!(ll.hidden_inout_fp32, d.hidden_inout_fp32);
        assert_eq!(ll.prev_post_fp32, d.post_fp32);
        assert_eq!(ll.prev_comb_fp32, d.comb_fp32);
        assert_eq!((ll.num_tokens, ll.hidden_size), (6, 5120));
        assert!(ll.prev_block_out_fp32);
        assert!(ll.next_fn_weight_fp16.is_null() && ll.collapse_pre_fp32.is_null());
        assert!(ll.next_scale_fp32.is_null() && ll.next_base_fp32.is_null());
        assert!(ll.collapse_norm_w_fp16.is_null() && ll.collapse_out_fp16.is_null());
        assert!(ll.collapse_cbuf_fp32.is_null() && ll.collapse_inv_rms_fp32.is_null());
        assert!(ll.out_pre_fp32.is_null() && ll.out_post_fp32.is_null());
        assert!(ll.out_comb_fp32.is_null() && ll.ws_mixes_fp32.is_null());
        Ok(())
    }

    #[test]
    fn reject_non_verify_shapes_and_precision_changes() {
        for num_tokens in [0, 1, 4, 5, 6, 7, 10, 12, 1024] {
            for hidden_size in [4096, 5120] {
                for block_out_fp32 in [false, true] {
                    let d = OnecatHcCollapseExpandDesc {
                        num_tokens,
                        hidden_size,
                        block_out_fp32,
                        ..Default::default()
                    };
                    assert_eq!(
                        descriptor(&d).is_ok(),
                        matches!(num_tokens, 5 | 6) && hidden_size == 5120 && block_out_fp32
                    );
                }
            }
        }
    }

    #[test]
    fn final_only_changes_the_rms_reduction() {
        // One nonzero float4 in the entire collapsed row. Each small square
        // is half an ULP at 1. Every subsequent reduction adds only zeros.
        let v = [1.0_f32, 1.0 / 4096.0, 1.0 / 4096.0, 1.0 / 4096.0];
        let add_square = |sum, x: f32| x.mul_add(x, sum);
        let original = v.into_iter().fold(0.0, add_square);
        let final_only = v.into_iter().rev().fold(0.0, add_square);
        assert_eq!(original.to_bits(), 1.0_f32.to_bits());
        assert_eq!(final_only.to_bits(), original.to_bits() + 2);
    }
}

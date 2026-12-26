// SPDX-License-Identifier: Apache-2.0
//! One startup decision per collective, shared by eager execution and capture.
//! Called after publish_mla/bind_mla on every local stage rank. Nothing in a
//! forward (including a prepack miss or a short workspace) can revoke a vote.

use anyhow::{Result, ensure};
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, OnecatDtype, OnecatQuantLayout, Session};

#[cfg(feature = "tp4-projections")]
use super::tp4;
use super::{DeepseekV41Layer, DeepseekV41Rank, LinearWeight, MlaCollectives, PREFILL_M};
use crate::deepseek_v41::types::{dsv41_compress_ratio, dsv41_is_index_source, dsv41_is_kv_source};

fn aligned(p: DevicePtr, alignment: u64) -> bool {
    !p.is_null() && p.as_u64().is_multiple_of(alignment)
}

fn fits(buf: &DeviceBuffer, bytes: usize) -> bool {
    buf.len() >= bytes && aligned(DevicePtr::from_buf(buf), 16)
}

// Qualify only the native 1214 prepack. Block32 satisfies both sharded
// kernels' N32/K16 scale strides, including the 64- and 80-group cuts.
pub(super) fn qpn8(w: &LinearWeight, n: i32, k: i32) -> Option<(DevicePtr, DevicePtr)> {
    match *w {
        LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n: 32,
            block_k: 32,
            n: wn,
            k: wk,
        } if (wn, wk) == (n, k) && aligned(codes, 16) && aligned(scales, 4) => {
            Some((codes, scales))
        }
        _ => None,
    }
}

impl MlaCollectives {
    // Do not short-circuit on a local miss: even a rank voting no must
    // reach every rendezvous in the same order as every peer.
    fn vote(self, mut all: impl FnMut(bool) -> bool) -> Self {
        let qkv = all(self.qkv);
        let c2 = all(self.c2);
        let qkv_rows = all(self.qkv_rows);
        let index_rows = all(self.index_rows);
        Self {
            qkv,
            c2,
            qkv_rows,
            index_rows,
            // Always take the fifth vote, including on PP1 and after a QKV veto.
            #[cfg(feature = "hc-row-prefill")]
            hc_rows: all(self.hc_rows) && qkv_rows,
            ..self
        }
    }
}

impl DeepseekV41Rank {
    fn mla_group_ready(&self, comm: Option<&Comm>) -> bool {
        self.tp_size == 4
            && self.rank < 4
            && self.pp_external_io
            && self.pp_size == 2
            && matches!(
                (self.pp_stage, self.start_layer, self.end_layer),
                (0, 0, 20) | (1, 20, 40)
            )
            && self.mla_layout.is_some_and(|l| !l.packed)
            && comm.is_some_and(|tp| {
                tp.is_local_p2p()
                    && tp.world_size() == 4
                    && tp.rank() == self.rank as i32
                    && tp.has_nvlink_p2p()
            })
            && !self.mla_views.is_empty()
            && self.mla_views.len() == self.comp_cache_ratios.len()
            && self.mla_views.iter().flatten().all(|v| {
                v.shards == 4 && v.rank == self.rank as i32 && v.packed == 0 && v.blocks > 0
            })
            && self.layers.len() == 20
            && self.layers.iter().enumerate().all(|(i, l)| {
                let id = self.start_layer + i;
                l.global_id == id
                    && l.ratio == dsv41_compress_ratio(id)
                    && l.compressor.is_some() == dsv41_is_kv_source(id)
                    && l.indexer.is_some() == dsv41_is_index_source(id)
            })
    }

    fn mla_fp16_weight(&self, id: usize, name: &str, p: DevicePtr, shape: &[i64]) -> bool {
        let key = format!("layers.{id}.attn.{name}.weight");
        aligned(p, 16)
            && self._arena.get_opt(&key).is_some_and(|(t, ptr)| {
                p.as_ptr() == ptr
                    && t.replicated
                    && t.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                    && t.dtype == OnecatDtype::ONECAT_DTYPE_FP16
                    && t.shape == shape
                    && t.nbytes == shape.iter().product::<i64>() as u64 * 2
            })
    }

    // Prepack mutates codes in place. Check the actual backing extents too:
    // LinearWeight derives its block sizes by integer division of shapes.
    fn mla_fp8_weight(
        &self,
        layer: &DeepseekV41Layer,
        name: &str,
        w: &LinearWeight,
        n: i32,
        k: i32,
    ) -> bool {
        let Some((codes, scales)) = qpn8(w, n, k) else {
            return false;
        };
        let prefix = format!("layers.{}.attn.{name}", layer.global_id);
        let replicated = matches!(name, "wq_a" | "wkv");
        let (n, k) = (i64::from(n), i64::from(k));
        self._arena
            .get_opt(&format!("{prefix}.weight"))
            .is_some_and(|(t, p)| {
                p == codes.as_ptr()
                    && t.replicated == replicated
                    && t.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3
                    && t.shape == [n, k]
                    && t.nbytes == (n * k) as u64
            })
            && self
                ._arena
                .get_opt(&format!("{prefix}.weight_scale_inv"))
                .is_some_and(|(t, p)| {
                    p == scales.as_ptr()
                        && t.replicated == replicated
                        && t.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                        && t.shape == [n / 32, k / 32]
                        && t.nbytes == (n / 32 * (k / 32)) as u64 * 4
                })
    }

    fn qkv_storage(&self, m: usize) -> bool {
        (self.hidden_size, self.q_lora_rank) == (5120, 1280)
            && (self.head_dim, self.local_q_heads) == (512, 16)
            && fits(&self.d_block_in, m * 5120 * 2)
            && fits(&self.d_q_latent, m * 1280 * 2)
            && fits(&self.d_kv_latent, m * 512 * 2)
            && fits(&self.d_q_full, m * 8192 * 2)
            && self.layers.iter().all(|l| {
                self.mla_fp16_weight(l.global_id, "q_norm", l.q_norm, &[1280])
                    && self.mla_fp8_weight(l, "wq_a", &l.wq_a, 1280, 5120)
                    && self.mla_fp8_weight(l, "wkv", &l.wkv, 512, 5120)
                    && self.mla_fp8_weight(l, "wq_b", &l.wq_b, 8192, 1280)
            })
    }

    #[cfg(feature = "tp4-projections")]
    fn qkv_ready(&self) -> bool {
        self.qkv_storage(tp4::QKV_MAX)
            && (self.local_idx_heads, self.idx_dim, self.idx_topk) == (8, 128, 512)
            && fits(&self.d_idx_q, tp4::QKV_MAX * 1024 * 2)
            && fits(&self.d_workspace, tp4::QKV_WS)
            && self.layers.iter().all(|l| {
                l.indexer
                    .as_ref()
                    .is_none_or(|idx| self.mla_fp8_weight(l, "indexer.wq_b", &idx.wq_b, 1024, 1280))
            })
    }

    #[cfg(feature = "tp4-projections")]
    fn c2_ready(&self) -> bool {
        self.pp_stage == 0
            && self.hidden_size == 5120
            && fits(&self.d_block_in, tp4::C2_MAX * 5120 * 2)
            && fits(&self.d_c2_kv_fp32, tp4::C2_MAX * 512 * 4)
            && fits(&self.d_c2_score_fp32, tp4::C2_MAX * 512 * 4)
            && fits(&self.d_workspace, tp4::C2_WS)
            && self.layers.iter().all(|l| {
                let Some(c) = &l.compressor else {
                    return true;
                };
                let weight = |name, p| self.mla_fp16_weight(l.global_id, name, p, &[512, 5120]);
                matches!(l.global_id, 2 | 8 | 14)
                    && l.ratio == 2
                    && weight("compressor.wkv", c.wkv_weight)
                    && c.wgate_weight
                        .is_some_and(|p| weight("compressor.wgate", p))
                    && c.c2_state_slot.is_some_and(|i| {
                        i < self.c2_partial_states.len()
                            && self
                                .c2_verify_hists
                                .get(i)
                                .is_some_and(|hist| fits(hist, tp4::C2_MAX * 2 * 512 * 4))
                    })
            })
    }

    fn qkv_prefill_ready(&self) -> bool {
        self.pp_stage == 0
            && self.qkv_storage(PREFILL_M)
            && fits(&self.d_workspace, 8192 * 1280 * 2)
    }

    fn index_rows_ready(&self) -> bool {
        // Smaller plans reserve exactly 512 FP16 rows at their horizon;
        // larger ones share the 64 MiB cap. Never retile for the gather.
        let cols = onecat_plan::exl3::index_score_columns(0..20, self.graph_max_kv_len as usize);
        self.pp_stage == 0
            && cols >= 8192
            && (self.local_idx_heads, self.idx_dim, self.idx_topk) == (8, 128, 512)
            && self.standalone_idx_scores.is_none()
            && self.idx_score_chunk_rows == 256
            && self.idx_score_bytes == onecat_plan::exl3::index_score_bytes(cols)
            && fits(
                &self.d_workspace,
                self.idx_score_bytes.next_multiple_of(16) + 128 * 512 * 4,
            )
            && fits(&self.d_idx_topk, self.step_io.max_step_tokens * 512 * 4)
    }

    /// Invoke once on the entire stage, before warmup, inside the caller's
    /// TP-wide error check. The M0 preload has no LL side effects; defer even
    /// its errors until all ranks have participated in every host vote.
    pub fn configure_mla_collectives(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        mut all: impl FnMut(bool) -> bool,
    ) -> Result<()> {
        if !cfg!(any(
            feature = "tp4-projections",
            feature = "mla-qkv-row-prefill",
            feature = "gate-row-prefill",
            feature = "c2-row-prefill",
            feature = "mla-row-prefill"
        )) {
            return Ok(());
        }
        let stream = sess.compute_stream();
        let ready = self.mla_collectives.stream.is_null()
            && !stream.is_null()
            && self.mla_group_ready(comm);
        #[cfg(feature = "tp4-projections")]
        let preload = match comm {
            Some(tp) if ready => self.preload_tp4(sess, tp),
            _ => Ok(false),
        };
        #[cfg(feature = "tp4-projections")]
        let (qkv, c2) = {
            let loaded = matches!(&preload, Ok(true));
            (loaded && self.qkv_ready(), loaded && self.c2_ready())
        };
        #[cfg(not(feature = "tp4-projections"))]
        let (qkv, c2) = (false, false);
        // FP32 pre uses the 80-CTA LL channel; the larger gathers select
        // their grid by SM count. Require the same full compute geometry.
        #[cfg(feature = "hc-row-prefill")]
        let hc = if ready && self.hc_rows_ready(stream) {
            onecat_ops::device_query(sess.device_id()).map(|dev| dev.sm_count == 80)
        } else {
            Ok(false)
        };
        let plan = MlaCollectives {
            comm: comm.map_or(0, |tp| tp.raw().addr()),
            stream,
            qkv,
            c2,
            qkv_rows: cfg!(feature = "mla-qkv-row-prefill") && ready && self.qkv_prefill_ready(),
            index_rows: cfg!(feature = "mla-row-prefill") && ready && self.index_rows_ready(),
            #[cfg(feature = "hc-row-prefill")]
            hc_rows: matches!(&hc, Ok(true)),
            #[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
            rows: Default::default(),
        }
        .vote(&mut all);
        #[cfg(any(feature = "gate-row-prefill", feature = "c2-row-prefill"))]
        let plan = {
            #[cfg(feature = "tp4-projections")]
            let ready = ready && preload.is_ok();
            MlaCollectives {
                rows: self.preflight_prefill_rows(sess, ready, all)?,
                ..plan
            }
        };
        #[cfg(feature = "hc-row-prefill")]
        hc?;
        #[cfg(feature = "tp4-projections")]
        preload?;
        ensure!(
            self.mla_collectives.stream.is_null(),
            "MLA already configured"
        );
        if self.rank == 0 {
            #[cfg(feature = "hc-row-prefill")]
            tracing::info!(
                stage = self.pp_stage,
                hc_rows = plan.hc_rows,
                "mHC TP4 preflight"
            );
            tracing::info!(
                stage = self.pp_stage,
                qkv = plan.qkv,
                c2 = plan.c2,
                qkv_rows = plan.qkv_rows,
                index_rows = plan.index_rows,
                "MLA TP4 collective preflight"
            );
        }
        self.mla_collectives = plan;
        Ok(())
    }
}

#[test]
fn a_veto_only_disables_its_own_collective_and_dependents_on_every_rank() {
    let count = 4 + usize::from(cfg!(feature = "hc-row-prefill"));
    for veto in 0..=count {
        let mut votes = [[true; 5]; 4];
        if veto < count {
            votes[2][veto] = false;
        }
        for local in votes {
            let mut ordinal = 0;
            let plan = MlaCollectives {
                qkv: local[0],
                c2: local[1],
                qkv_rows: local[2],
                index_rows: local[3],
                #[cfg(feature = "hc-row-prefill")]
                hc_rows: local[4],
                ..Default::default()
            }
            .vote(|yes| {
                assert_eq!(yes, local[ordinal]);
                let agreed = votes.iter().all(|rank| rank[ordinal]);
                ordinal += 1;
                agreed
            });
            assert_eq!(ordinal, count);
            assert_eq!(
                [plan.qkv, plan.c2, plan.qkv_rows, plan.index_rows],
                votes[2][..4]
            );
            #[cfg(feature = "hc-row-prefill")]
            assert_eq!(plan.hc_rows, votes[2][2] && votes[2][4]);
        }
    }
}

#[test]
fn native_prepack_requires_exact_block_layout_shape_and_alignment() {
    let w = |block_k, n, codes| LinearWeight::Fp8 {
        codes: DevicePtr::from_raw_u64(codes),
        scales: DevicePtr::from_raw_u64(0x2000),
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
        block_n: 32,
        block_k,
        n,
        k: 1280,
    };
    assert!(qpn8(&w(32, 8192, 0x1000), 8192, 1280).is_some());
    for bad in [
        w(32, 4096, 0x1000),
        w(0, 8192, 0x1000),
        w(32, 8192, 0),
        w(32, 8192, 1),
    ] {
        assert!(qpn8(&bad, 8192, 1280).is_none());
    }
}

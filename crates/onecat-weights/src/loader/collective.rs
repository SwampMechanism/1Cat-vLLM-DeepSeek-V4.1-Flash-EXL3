// SPDX-License-Identifier: Apache-2.0
//! Keep the local staging phase separate from the first cross-rank operation.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use onecat_ops::{Comm, DeviceBuffer, Session};

use super::{LoadOptions, WeightArena};
use crate::format::{ONECW_FLAG_REPLICATED_OMITTED, OnecwHeader, OnecwManifest};
use crate::onecw_writer::OnecwFile;

pub(super) struct StagedRank {
    pub arena: DeviceBuffer,
    pub header: OnecwHeader,
    pub manifest: OnecwManifest,
    pub header_s: f64,
    pub pread_h2d_s: f64,
    pub ple_evict: bool,
    pub actual_evict_bytes: u64,
}

impl WeightArena {
    /// Check every local shard before starting any NVLink broadcasts.
    pub fn validate_pack(dir: &Path, tp: usize, pp: usize, stage: usize) -> Result<()> {
        // Catch damaged expert metadata on *any* rank before its peers enter
        // the replicated-prefix broadcast. load_rank rechecks the open file.
        let exl3 = crate::exl3::is_exl3_stage(dir)?;
        for rank in 0..tp {
            let path = Self::rank_file_path(dir, rank);
            let h = if exl3 {
                let (_, header, m) = OnecwFile::read_metadata(&path)?;
                if !m
                    .tensors
                    .iter()
                    .any(|t| t.layout == crate::EXL3_MUL1_LAYOUT)
                {
                    bail!("missing EXL3 tensors on rank {rank}");
                }
                header
            } else {
                OnecwHeader::open(&path)?.1
            };
            if (
                h.rank as usize,
                h.world_size as usize,
                h.tp_size as usize,
                h.pp_size as usize,
                h.reserved as usize,
            ) != (rank, tp, tp, pp, stage)
            {
                bail!(
                    "{} has rank {} of {}, TP={}, PP={}, stage={} (expected rank {rank} of {tp}, TP={tp}, PP={pp}, stage={stage})",
                    path.display(),
                    h.rank,
                    h.world_size,
                    h.tp_size,
                    h.pp_size,
                    h.reserved
                );
            }
        }
        Ok(())
    }

    /// Stream one rank, replicate the shared prefix and optionally repack in place.
    pub fn load_rank(
        sess: &Session,
        comm: Option<&Comm>,
        pack_dir: &Path,
        rank: usize,
        world_size: usize,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::load_rank_coordinated(sess, comm, pack_dir, rank, world_size, opts, |_| true)
    }

    /// `agree` runs exactly once per rank, including on local failure (`None`).
    /// PP workers may proceed only if all ranks staged their payload and agree
    /// on whether this load needs a broadcast. Waiting outside `load_rank` is
    /// too late: a peer might already be blocked inside the collective.
    pub fn load_rank_coordinated(
        sess: &Session,
        comm: Option<&Comm>,
        pack_dir: &Path,
        rank: usize,
        world_size: usize,
        opts: &LoadOptions,
        agree: impl FnOnce(Option<bool>) -> bool,
    ) -> Result<Self> {
        let start = Instant::now();
        let staged = Self::stage_rank(sess, pack_dir, rank, world_size, opts).and_then(|local| {
            let broadcast = world_size > 1
                && local.manifest.replicated_bytes > 0
                && (local.header.flags & ONECW_FLAG_REPLICATED_OMITTED != 0
                    || local.manifest.file_data_offset_in_arena > 0);
            ensure!(
                !broadcast || comm.is_some(),
                "rank {rank} missing broadcast communicator"
            );
            Ok((local, broadcast))
        });
        let accepted = agree(staged.as_ref().ok().map(|(_, broadcast)| *broadcast));
        let (local, broadcast) = staged?;
        ensure!(
            accepted,
            "TP peer failed staging or disagreed on prefix broadcast"
        );
        Self::finish_rank(
            sess,
            comm.filter(|_| broadcast),
            pack_dir,
            rank,
            opts,
            local,
            start,
        )
    }
}

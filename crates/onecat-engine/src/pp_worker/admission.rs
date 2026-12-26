// SPDX-License-Identifier: Apache-2.0
//! Startup only. Reject incompatible PP links before publishing NCCL IDs,
//! not after rank zero has issued a send that nobody can receive.

use anyhow::{Result, ensure};
use onecat_models::deepseek_v41::DeepseekV41Rank;
use onecat_ops::{ONECAT_ABI_VERSION, runtime::device_uuid};
use onecat_plan::{EngineConfig, ModelConfig, MoeAccelPolicy, QuantScheme, SM70ExecutionPlan};

use super::wire::{TAG_EXL3_HELLO, TAG_HELLO, WireReader, WireWriter};

#[derive(Default)]
pub(super) struct Admission {
    geometry: Vec<u8>,
    scheduling: Vec<u8>,
    capacity: u64,
    devices: Vec<[u8; 16]>,
}

impl Admission {
    pub(super) fn local(
        config: &EngineConfig,
        model: &ModelConfig,
        plan: &SM70ExecutionPlan,
    ) -> Result<Self> {
        let Some(partition) = &plan.exl3_partition else {
            ensure!(
                plan.quant_scheme != QuantScheme::Exl3Mul1,
                "missing EXL3 partition"
            );
            return Ok(Self::default());
        };
        ensure!(
            plan.devices.len() == 4 && plan.pp_size == 2,
            "expected PP2 x TP4"
        );
        let mut devices = Vec::with_capacity(4);
        for &ordinal in &plan.devices {
            // Process-local ordinals may have been remapped by CUDA_VISIBLE_DEVICES.
            let uuid = device_uuid(ordinal)?;
            ensure!(
                uuid != [0; 16] && !devices.contains(&uuid),
                "missing or duplicate GPU UUID on rank device {ordinal}"
            );
            devices.push(uuid);
        }
        let mut geometry = WireWriter::with_capacity(32);
        geometry.u32(ONECAT_ABI_VERSION);
        geometry.u32(partition.split as u32);
        geometry.u32(DeepseekV41Rank::exl3_boundary_bytes(partition.split) as u32);
        // Same packed weights, but mixing reader paths would invalidate A/B timing.
        let warp = plan.accel.moe.policy == MoeAccelPolicy::Exl3Mul1Warp;
        let packed = plan.kv_codec == onecat_plan::KvCodecKind::Nvfp4Planar;
        // Reject a Q16/Q32 wire mismatch before any PP receive is posted.
        let wide = cfg!(feature = "pp-wide-q") && plan.mtp_steps > 0;
        geometry.u8(u8::from(partition.ep)
            | (u8::from(warp) << 1)
            | (u8::from(packed) << 2)
            | (u8::from(wide) << 3)
            // Every reader must drain its own TP group on a private ring hand-off.
            | (u8::from(cfg!(feature = "pp-tail-reuse")) << 4)
            | (u8::from(cfg!(feature = "pp-history-prefill")) << 5)
            | (u8::from(cfg!(feature = "pp-dspark-tail")) << 6)
            | (u8::from(cfg!(feature = "engram-early-anchor") && plan.mtp_steps > 0) << 7));
        for hash in partition.widths_fnv64 {
            geometry.u64(hash);
        }
        // Auto context may resolve differently. Both stages must request auto,
        // then the coordinator reconciles the actual minimum usable KV pool.
        let mut scheduling = WireWriter::with_capacity(48);
        scheduling.u64(model.max_position_embeddings as u64);
        scheduling.u64(config.max_context as u64);
        scheduling.u64(plan.max_concurrency as u64);
        scheduling.u64(plan.block_size as u64);
        scheduling.u64(plan.mtp_steps as u64);
        scheduling.u8(u8::from(plan.spec_dynamic));
        scheduling.u8(u8::from(plan.enable_cudagraph));
        scheduling.u8(u8::from(config.strict_plan));
        scheduling.u8(u8::from(plan.enable_prefix_cache));
        Ok(Self {
            geometry: geometry.buf,
            scheduling: scheduling.buf,
            capacity: DeepseekV41Rank::step_capacity(plan) as u64,
            devices,
        })
    }

    pub(super) fn tag(&self) -> u8 {
        if self.devices.is_empty() {
            TAG_HELLO
        } else {
            TAG_EXL3_HELLO
        }
    }

    pub(super) fn append(&self, hello: &mut WireWriter) {
        if self.devices.is_empty() {
            return;
        }
        hello.buf.extend_from_slice(&self.geometry);
        hello.buf.extend_from_slice(&self.scheduling);
        hello.u64(self.capacity);
        for uuid in &self.devices {
            hello.buf.extend_from_slice(uuid);
        }
    }

    pub(super) fn check(&self, peer: &mut WireReader<'_>) -> Result<()> {
        if !self.devices.is_empty() {
            ensure!(
                peer.take(self.geometry.len())? == self.geometry,
                "EXL3 ABI, partition, payload, placement, reader, precision schedule, proposal width, tail mode or early anchor differs"
            );
            ensure!(
                peer.take(self.scheduling.len())? == self.scheduling,
                "PP context, batch, DSpark, graph, strictness or prefix settings differ"
            );
            let receiver = peer.u64()?;
            ensure!(
                receiver >= self.capacity,
                "PP1 can receive {receiver} step tokens but PP0 can send {}; align --prefill-chunk",
                self.capacity
            );
            let mut seen = self.devices.clone();
            for _ in 0..self.devices.len() {
                let uuid: [u8; 16] = peer.take(16)?.try_into()?;
                ensure!(
                    uuid != [0; 16] && !seen.contains(&uuid),
                    "invalid GPU UUID or overlapping PP devices; select two disjoint TP4 groups"
                );
                seen.push(uuid);
            }
        }
        ensure!(peer.remaining() == 0, "unexpected trailing PP HELLO bytes");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_before_nccl() -> Result<()> {
        let make = |first| Admission {
            geometry: vec![20, 20],
            scheduling: vec![1, 0],
            capacity: 1536,
            devices: (first..first + 4).map(|v| [v; 16]).collect(),
        };
        let tx = make(1);
        let check = |rx: &Admission| {
            let mut wire = WireWriter::with_capacity(192);
            rx.append(&mut wire);
            tx.check(&mut WireReader::new(&wire.buf))
        };
        let mut rx = make(5);
        check(&rx)?;
        assert!(check(&make(4)).is_err());
        rx.capacity = 1024;
        assert!(check(&rx).is_err());
        rx.capacity = 2048;
        check(&rx)?;
        rx.geometry[0] -= 1;
        assert!(check(&rx).is_err());
        rx.geometry[0] += 1;
        rx.geometry[1] ^= 2;
        assert!(check(&rx).is_err());
        rx.geometry[1] ^= 2;
        rx.geometry[1] ^= 8;
        assert!(check(&rx).is_err());
        rx.geometry[1] ^= 8;
        rx.scheduling[0] += 1;
        assert!(check(&rx).is_err());
        assert!(tx.check(&mut WireReader::new(&[])).is_err());
        assert_ne!(tx.tag(), Admission::default().tag());
        Ok(())
    }
}

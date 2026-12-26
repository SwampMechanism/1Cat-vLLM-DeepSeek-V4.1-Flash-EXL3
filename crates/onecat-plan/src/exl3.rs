// SPDX-License-Identifier: Apache-2.0
//! DeepSeek V4.1 1214 stage geometry and capacity. Container validation belongs to
//! the weights reader, called by the engine before entering the pure resolver.

use std::fs;
use std::io::ErrorKind;

use anyhow::{Context, Result, ensure};
use onecat_ops::DeviceInfo;
use serde::Deserialize;

use crate::{
    EngineConfig, KvCodecKind, LayerKind, ModelConfig, ModelFamily, QuantScheme, SM70ExecutionPlan,
    SchedulerPolicyConfig, VramBudget,
};

const GIB: u64 = 1 << 30;
const BLOCK: u64 = 16;
#[path = "exl3_kv.rs"]
mod kv;
pub use kv::{
    MLA_MAX_CONTEXT, MlaLayout, WINDOW_CHECKPOINTS, WINDOW_ROW_BYTES, WINDOW_TOKENS,
    index_score_bytes, kv_headroom, rope_rows,
};
pub const DRAFT_STEPS: usize = 5;
pub const STAGING_BLOCKS_PER_SLOT: usize = 4;

/// One logical slot per scheduler state slot. The dummy slot never stages real KV.
pub fn staging_blocks(max_concurrency: usize, steps: usize) -> usize {
    if steps == 0 {
        0
    } else {
        max_concurrency.saturating_mul(STAGING_BLOCKS_PER_SLOT)
    }
}

pub(crate) fn min_blocks(config: &EngineConfig, stage: Option<StageBudget>, steps: usize) -> usize {
    let target = if config.max_context > 0 {
        config
            .max_context
            .div_ceil(config.block_size)
            .saturating_add(1)
    } else {
        512
    };
    target.saturating_add(stage.map_or(0, |_| staging_blocks(config.max_concurrency, steps)))
}

/// Validated locally on PP1. PP0 never needs filesystem access to PP1's drafter.
#[derive(Debug, Clone, serde::Serialize, Deserialize, PartialEq, Eq)]
pub struct DraftArena {
    pub arena_bytes: u64,
    pub manifest_hashes: [u64; 4],
}
const ARCH: &str = "DeepseekV41ForCausalLM";

#[derive(Deserialize)]
struct StageInfo {
    model_arch: String,
    tp_size: usize,
    pp_size: usize,
    pp_stage: usize,
    pp_partition: Vec<usize>,
    start_layer: usize,
    end_layer: usize,
    num_experts: usize,
    onecat_placement: String,
    widths_fnv64: [u64; 2],
    dedup_replicated: bool,
    shard_lm_head: bool,
}

/// Immutable PP rendezvous evidence from CPU admission. FNV detects mixing
/// different precision schedules; it is not a cryptographic weight checksum.
#[derive(Debug, Clone, serde::Serialize, Deserialize, PartialEq, Eq)]
pub struct Exl3Partition {
    pub split: usize,
    pub ep: bool,
    pub widths_fnv64: [u64; 2],
    #[serde(default)]
    pub dspark: Option<DraftArena>,
    #[serde(default)]
    pub staging_blocks: usize,
    /// Optional extra MLA snapshots per rank, charged after the full history pool.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_window_slots: Option<usize>,
}

/// Peak dense score columns for the local 1214 indexers. C2 sources see half
/// the positions; when every visible position qualifies, selection needs no
/// score buffer. Use the same bound at allocation and in the VRAM search.
pub fn index_score_columns(layers: std::ops::Range<usize>, context: usize) -> usize {
    let columns = if [20, 24, 28, 32, 36].iter().any(|l| layers.contains(l)) {
        context
    } else if [2, 8, 14].iter().any(|l| layers.contains(l)) {
        context.div_ceil(2)
    } else {
        0
    };
    if columns <= 512 { 0 } else { columns }
}

/// The packer's stage descriptor is a constraint, never a source of arena sizes.
pub struct Exl3Stage(StageInfo);

#[path = "exl3_backbone.rs"]
mod backbone;

impl Exl3Stage {
    pub fn supports(model: &ModelConfig) -> bool {
        model.family == ModelFamily::DeepseekV41
    }

    pub fn read(config: &EngineConfig, model: &ModelConfig, layout: &str) -> Result<Option<Self>> {
        let path = config.pack_dir.join("stage_info.json");
        let raw = match fs::read(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            result => result.with_context(|| format!("reading {}", path.display()))?,
        };
        let value: serde_json::Value = serde_json::from_slice(&raw)?;
        let Some(tag) = value.get("routed_layout") else {
            return Ok(None);
        };
        if matches!(tag.as_str(), Some("mxfp4" | "mxfp4_v41")) {
            return Ok(None);
        }
        ensure!(tag == layout, "unsupported routed layout {tag}");
        let info: StageInfo =
            serde_json::from_value(value).context("invalid EXL3 stage_info.json")?;
        Self::validate(info, config, model).map(Some)
    }

    fn validate(info: StageInfo, config: &EngineConfig, model: &ModelConfig) -> Result<Self> {
        ensure!(
            Self::supports(model)
                && model.architecture == ARCH
                && info.model_arch == ARCH
                && model.num_hidden_layers == 40
                && model.loop_extra_kv_layers == 0
                && model.layer_types == [LayerKind::MlaAttention; 40]
                && model.hidden_size == 5120
                && model.vocab_size == 129280
                && !model.tie_word_embeddings
                && model.moe_intermediate_size == 2304
                && model.num_experts == 384
                && info.num_experts == 384
                && model.num_experts_per_tok == 6
                && model.num_attention_heads == 64
                && model.num_key_value_heads == 1
                && model.head_dim == 512
                && matches!(
                    model.quant_scheme,
                    QuantScheme::Mxfp4 | QuantScheme::Fp8Block
                ),
            "expected the 40-layer DeepSeek V4.1 1214 FP8 backbone and 384x2304 top-6 MoE"
        );
        ensure!(config.tp_size == 4, "1214 EXL3 requires TP4");
        ensure!(
            matches!(config.mtp_steps, 0 | DRAFT_STEPS),
            "1214 EXL3 requires DSpark --mtp-steps 5 (or explicit 0 for a control); use dynamic K for shorter verifies"
        );
        ensure!(
            config.mtp_steps == 0 || info.shard_lm_head,
            "DSpark TP4 requires a sharded target LM head matching the Markov shards"
        );
        ensure!(
            config.hicache_cpu_gb == 0.0,
            "1214 EXL3 PP2 does not transfer L2 HiCache snapshots; use the local L1 prefix cache"
        );
        let mut devices = config.resolved_devices();
        devices.sort_unstable();
        ensure!(
            devices.len() == 4
                && devices.windows(2).all(|w| w[0] != w[1])
                && info.tp_size == 4
                && info.pp_size == 2
                && config.pp_size == 2
                && info.pp_stage == config.pp_stage
                && info.pp_stage < 2
                && matches!(info.onecat_placement.as_str(), "tp" | "ep"),
            "1214 EXL3 requires a matching PP2 stage and four distinct local TP ranks"
        );
        let [first, last] = info.pp_partition.as_slice() else {
            anyhow::bail!("expected two EXL3 partition counts");
        };
        ensure!(
            (1..=20).contains(first),
            "1214 PP2 must split at or before layer 20; candidate IDs cannot cross the PP wire"
        );
        let expected = if info.pp_stage == 0 {
            (0, *first)
        } else {
            (*first, 40)
        };
        ensure!(
            *last == 40 - *first && (info.start_layer, info.end_layer) == expected,
            "EXL3 layer range disagrees with the 40-layer PP partition"
        );
        ensure!(
            matches!(
                config.kv_codec,
                KvCodecKind::Fp16 | KvCodecKind::Nvfp4Planar
            ) && config.block_size == BLOCK as usize,
            "1214 MLA requires 16-token pages and fp16 or opt-in nvfp4 history"
        );
        ensure!(
            config.max_context <= MLA_MAX_CONTEXT
                && config.max_concurrency <= 256
                && config.prefill_chunk <= 65535,
            "1214 limits: context <= 1048576, batch auto or 1..256, prefill <= 65535"
        );
        Ok(Self(info))
    }

    pub fn layers(&self) -> std::ops::Range<usize> {
        self.0.start_layer..self.0.end_layer
    }

    pub fn is_ep(&self) -> bool {
        self.0.onecat_placement == "ep"
    }

    pub fn local_widths_hash(&self) -> u64 {
        self.0.widths_fnv64[self.index()]
    }

    pub fn dedup_replicated(&self) -> bool {
        self.0.dedup_replicated
    }

    pub fn index(&self) -> usize {
        self.0.pp_stage
    }

    /// These fields are in the streaming writer's extended manifest, not in
    /// the generic OnecwManifest returned by the weights reader.
    pub fn check_range(&self, manifest: &[u8]) -> Result<()> {
        #[derive(Deserialize)]
        struct Range {
            pp_stage: usize,
            start_layer: usize,
            end_layer: usize,
        }
        let r: Range = serde_json::from_slice(manifest)?;
        ensure!(
            r.pp_stage == self.0.pp_stage && (r.start_layer..r.end_layer) == self.layers(),
            "EXL3 rank manifest disagrees with stage_info.json"
        );
        Ok(())
    }

    /// The engine supplies the validated resident arena of each local rank,
    /// including omitted-on-disk replicated prefixes. Never use `data_bytes`.
    pub fn resolve(
        self,
        config: &EngineConfig,
        hw: &[DeviceInfo],
        model: &ModelConfig,
        arenas: [u64; 4],
        dspark: Option<DraftArena>,
    ) -> Result<SM70ExecutionPlan> {
        self.resolve_with_scheduler_config(
            config,
            hw,
            model,
            arenas,
            dspark,
            SchedulerPolicyConfig::default(),
        )
    }

    /// Like `resolve`, preserving the caller's scheduler and prefix-cache policy.
    pub fn resolve_with_scheduler_config(
        self,
        config: &EngineConfig,
        hw: &[DeviceInfo],
        model: &ModelConfig,
        arenas: [u64; 4],
        dspark: Option<DraftArena>,
        scheduler: SchedulerPolicyConfig,
    ) -> Result<SM70ExecutionPlan> {
        let stage = Self::validate(self.0, config, model)?;
        ensure!(
            dspark.is_some() == (stage.index() == 1 && config.mtp_steps > 0),
            "expected a validated DSpark5 sidecar on PP1 only when speculation is enabled"
        );
        if let Some(draft) = &dspark {
            ensure!(
                (256..=32 * GIB).contains(&draft.arena_bytes)
                    && draft.arena_bytes.is_multiple_of(256),
                "invalid DSpark5 arena extent"
            );
        }
        ensure!(
            arenas.iter().all(|&n| n > 0 && n.is_multiple_of(256)),
            "invalid 1214 rank arena sizes: {arenas:?}"
        );
        let budget = StageBudget {
            start: stage.0.start_layer,
            end: stage.0.end_layer,
            arena: arenas.into_iter().max().context("no EXL3 ranks")?,
            draft: dspark.as_ref().map_or(0, |d| d.arena_bytes),
            ep: stage.is_ep(),
            shard_lm_head: stage.0.shard_lm_head,
            native_context: model.max_position_embeddings.min(MLA_MAX_CONTEXT) as u64,
        };
        // The original HF config still describes the source, not the packed routing.
        let mut packed = model.clone();
        packed.quant_scheme = QuantScheme::Exl3Mul1;
        packed.max_position_embeddings = budget.native_context as usize;
        let mut plan =
            SM70ExecutionPlan::resolve_inner(config, hw, &packed, false, scheduler, Some(budget))?;
        ensure!(
            plan.nvlink_full_mesh,
            "striped MLA history requires a full TP4 NVLink mesh"
        );
        ensure!(
            plan.mtp_steps == config.mtp_steps,
            "DSpark5 unexpectedly disabled during EXL3 planning"
        );
        let full_pool = config.max_context.div_ceil(plan.block_size) * plan.max_concurrency;
        let extra_window_slots = (cfg!(feature = "pp-agent-cache")
            && plan.enable_prefix_cache
            && config.max_context > 0
            && plan.vram.kv_capacity_tokens / plan.block_size >= full_pool
            && plan.kv_codec == KvCodecKind::Fp16)
            .then(|| kv::reserve_agent_windows(&mut plan.vram, budget.end - budget.start));
        plan.prefix_state.l1_gpu_slots += extra_window_slots.unwrap_or(0);
        plan.exl3_partition = Some(Exl3Partition {
            split: stage.0.pp_partition[0],
            ep: stage.is_ep(),
            widths_fnv64: stage.0.widths_fnv64,
            dspark,
            staging_blocks: staging_blocks(plan.max_concurrency, plan.mtp_steps),
            extra_window_slots,
        });
        Ok(plan)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StageBudget {
    start: usize,
    end: usize,
    arena: u64,
    draft: u64,
    ep: bool,
    shard_lm_head: bool,
    native_context: u64,
}

// StepDeviceStaging allocates a full padded table and, when it fits, a
// second per-state-slot copy. Use a monotone upper bound at the 32 MiB
// cutoff: automatic context sizing binary-searches this function.
fn device_table_bytes(rows: u64, context: u64) -> u64 {
    let active = rows * (context.div_ceil(BLOCK) + 1) * 4;
    active + active.min(32 << 20)
}

impl StageBudget {
    /// The PP wire transfers no L2 snapshots. Each local layer reserves a
    /// 128-row tail per checkpoint in the window arena, not a stock DCP ring.
    pub(crate) fn prefix_state(self, enabled: bool) -> crate::state_pool_budget::PrefixStateBudget {
        use crate::state_pool_budget::{PrefixStateBudget, PrefixStateKind};
        PrefixStateBudget {
            kind: PrefixStateKind::Recurrent,
            gpu_bytes_per_slot: ((self.end - self.start) * WINDOW_TOKENS * WINDOW_ROW_BYTES) as u64,
            l1_gpu_slots: if enabled { WINDOW_CHECKPOINTS } else { 0 },
            l1_gpu_slots_resolved: true,
            ..Default::default()
        }
    }

    pub(crate) fn description(self) -> String {
        format!(
            "PP{} {} layers [{}..{}), max resident arena {} bytes",
            usize::from(self.start != 0),
            if self.ep { "EP" } else { "TP" },
            self.start,
            self.end,
            self.arena
        )
    }

    fn context_scratch(self, context: u64, rows: u64, tokens: u64) -> u64 {
        let layers = self.start..self.end;
        let (win, comp) = rope_rows(self.start == 0, context as usize, tokens as usize);
        let rope = (win + comp) as u64 * 64 * 4;
        // Scores live only between Q projection and attention on the compute
        // stream. The <=64 MiB tile fits the existing >=160 MiB workspace.
        let block_table = device_table_bytes(rows, context);
        // Layer 20 selects 2048 candidate blocks per step token, not per
        // compressed column, query chunk row, KV page or downstream layer.
        let candidates = if layers.contains(&20) && context > 16384 {
            tokens * 2048 * 4
        } else {
            0
        };
        rope + candidates + block_table
    }

    pub(crate) fn budget(
        self,
        config: &EngineConfig,
        (total, free, limit): (u64, u64, u64),
        workspace: u64,
        tokens: u64,
        mtp_steps: usize,
    ) -> VramBudget {
        let last = self.end == 40;
        // The arena already contains alignment, norms and replicated weights.
        // Keep the runner's physical free-memory floor independently of the
        // utilization cap. The final 5 GiB includes the DSpark sidecar reserve.
        // Deduplicated on disk does not mean absent in a peer's arena. Charge
        // actual weights against utilization and keep >=2 GiB physical slack
        // after the sidecar, without charging its arena twice inside the floor.
        let floor = if last {
            (5 * GIB).saturating_sub(self.draft).max(2 * GIB)
        } else {
            2 * GIB
        };
        let usable = limit.min(free.saturating_sub(floor));
        let weights = self.arena.saturating_add(self.draft);
        let reserved = 1 + staging_blocks(config.max_concurrency, mtp_steps) as u64;
        let layers = self.start..self.end;
        let layout = MlaLayout::new(
            config.max_concurrency,
            tokens as usize,
            config.enable_prefix_cache,
            config.kv_codec,
        );
        let block = layout.history_bytes(layers.clone()) as u64;
        let windows = (layers.len() * layout.window_layer_bytes()) as u64;
        let channels = [1, 14].iter().filter(|l| layers.contains(*l)).count() as u64;
        // Non-arena Engram allocations: Q/K FP32, WKV FP8 and expanded scales,
        // plus staged 24-head rows. Never charge the host row files to VRAM.
        let engram = channels * (8 * 5120 * 4 + 6400 * 6144 + 200 * 192 * 4 + tokens * 24 * 264);
        let boundary = if last { self.start } else { self.end };
        let mut wire = 4 * 5120 * 4 + 4 * 4;
        if boundary >= 2 && !matches!(boundary, 2 | 8 | 14 | 20) {
            wire += (512 + 128) * 2 + 512 * 4;
        }
        // Rank zero additionally owns two asynchronous PP slots. Use the same
        // worst-case scratch on all ranks, even if another rank has the peak arena.
        let rows = config.max_concurrency as u64;
        let verify = (rows * 6).max(80);
        let logits = if last {
            let local_vocab = if self.shard_lm_head { 32320 } else { 129280 };
            verify * local_vocab * 2 + verify * 5120 * 2
        } else {
            0
        };
        let gather = if channels > 0 {
            tokens * (6144 + 6400) * 2 + rows.max(256) * 4 * 6400 * 2
        } else {
            0
        };
        // Preserve the generic scratch/runtime allowance even when the bounded
        // routed workspace plus the shared workspace exceeds its 256 MiB floor.
        let moe = (tokens * 6 * 5120 * 2 + (8 << 20)).clamp(160 << 20, 320 << 20);
        // dspark_load.rs: aux features, three 256-entry rings (including
        // dummy slot), plus draft metadata, query KV, QPN and Markov scratch.
        let draft_scratch = if self.draft == 0 {
            0
        } else {
            kv::draft_scratch_bytes(rows as usize, tokens as usize)
        };
        let fixed = workspace
            + windows
            + draft_scratch
            + (moe + (16 << 20)).saturating_sub(256 << 20)
            + engram
            + gather
            + logits
            + wire * (tokens + 2 * tokens.min(256))
            + tokens * 4 * 5120 * 4;
        let available = usable.saturating_sub(weights).saturating_sub(fixed);
        // Auto-context allocates scratch from the resulting usable token count.
        // Find the largest safe physical block count, including the dummy block.
        // Monotonic search also handles the discrete jump immediately above 16K.
        let scratch = |blocks: u64| {
            let context = if config.max_context == 0 {
                let cap = blocks.saturating_sub(reserved) * BLOCK;
                let native = match self.native_context {
                    0 => 32768,
                    n => n,
                };
                native.min(cap).max(BLOCK)
            } else {
                config.max_context as u64
            };
            self.context_scratch(context, rows, tokens)
        };
        let mut blocks = 0;
        // No cache group at a cut before L2: independent of physical page
        // count, but still subject to the same window + workspace checks.
        let horizon = match config.max_context {
            0 => {
                if self.native_context == 0 {
                    32768
                } else {
                    self.native_context
                }
            }
            n => n as u64,
        };
        let pool = (rows * horizon.div_ceil(BLOCK)).max(512) + reserved;
        let mut high = available.checked_div(block).unwrap_or(pool).min(pool);
        while blocks < high {
            let mid = (blocks + high).div_ceil(2);
            if mid * block + scratch(mid) <= available {
                blocks = mid;
            } else {
                high = mid - 1;
            }
        }
        VramBudget {
            total_vram_bytes: total,
            usable_vram_bytes: usable,
            estimated_weights_bytes: weights,
            activation_workspace_bytes: fixed + scratch(blocks),
            gdn_state_bytes: 0,
            kv_cache_bytes: blocks * block,
            kv_block_bytes: block,
            num_kv_blocks: blocks as usize,
            kv_capacity_tokens: (blocks.saturating_sub(reserved) * BLOCK) as usize,
        }
    }
}

#[cfg(test)]
#[path = "exl3_tests.rs"]
mod tests;

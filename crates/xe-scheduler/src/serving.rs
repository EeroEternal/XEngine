// Copyright (c) 2026 xengine Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Continuous-batching serving scheduler and multi-tier benchmark harness.
//!
//! Owns request slots and physical 16-token KV pages via RAII handles (`SlotLease`,
//! `xe_kv::BlockLease`) and overlaps next-step decode preparation (`in_flight_depth = 1`)
//! while the 8 GPU workers execute the current step.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use xe_kv::{
    BlockLease, BlockPool, CacheGroupKind, DramPrefixCache, PrefixLease, PrefixTree,
    QuarantineReason, SharedL2Config, SharedL2Stats, SlotToken, XeLedger,
};
use xe_wire::{
    MAX_DECODE_GRAPH_SEQS, MM_MANIFEST_PATH_BYTES, STEP_FLAG_DECODE_ONLY, STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_NEXT_PREPUBLISHED, StepHeader, StepOpcode,
};

use crate::coordinator::{
    EngineConfig, EngineError, Result, SpeculativeConfig, SpeculativeMethod, WorkerCoordinator,
};
use crate::multimodal::MultimodalRequestPayload;

mod admission;
mod decode;
mod kv_lifecycle;
mod prefill;
mod report;
mod slot_pool;
mod speculative;

mod driver;
mod kv_tiers;
pub use kv_tiers::{RestoreCounters, RestoreMetrics};
mod types;
use self::admission::*;
pub use self::admission::{
    AdmissionHeadroom, DEFAULT_BACKLOG_HIGH_TOKENS, DEFAULT_BACKLOG_LOW_TOKENS,
    DEFAULT_PREFILL_CHUNK_SHARE, DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE,
    DEFAULT_PREFILL_STARVATION_CAP_MS, KvTransferReceipt, PrefillSchedulingPolicy,
    SnapshotTransferOp, all_kv_transfer_receipts_ok, decode_kv_transfer_receipts,
    request_kv_page_demand,
};
use self::decode::*;
use self::kv_lifecycle::*;
pub use self::report::*;
use self::slot_pool::*;
pub use self::slot_pool::{SlotLease, SlotPool};
use self::speculative::*;

pub use self::driver::{
    build_deterministic_random_prompts, build_deterministic_random_prompts_seeded, splitmix64,
};
use self::types::*;
pub use self::types::{
    GenerationScheduleStats, GreedyTop2Batch, SamplingParams, StepTop2Logits, TokenConstraint,
};

/// Live continuous-batching engine keeping the GPU workers warm across runs.
pub struct ServingEngine {
    coordinator: WorkerCoordinator,
    slot_pool: SlotPool,
    slot_mm_dirty: Vec<bool>,
    kv_pool: BlockPool,
    pub(crate) ledger: XeLedger,
    inflight_step_fences: [Option<(u64, SlotToken)>; 2],
    inflight_shared_readers: [Vec<i32>; 2],
    seen_prefix_leaves_scratch: Vec<usize>,
    prefix_tree: Option<PrefixTree>,
    dram_cache: Option<DramPrefixCache>,
    shared_l2: Option<SharedL2Config>,
    multi_tenant_isolation: bool,
    restore_metrics: std::sync::Arc<RestoreMetrics>,
    shared_l2_stats: SharedL2Stats,
    shared_l2_hash_seed: String,
    shared_l2_published: HashSet<[u8; 32]>,
    shared_l2_published_order: VecDeque<[u8; 32]>,
    shared_l2_probed_reqs: HashSet<usize>,
    shared_l2_pull_hints: HashMap<usize, usize>,
    shared_l2_manifest_id: u64,
    prefix_event_sink: Option<xe_kv::KvCacheEventSink>,
    retention_table: Option<xe_kv::SharedKvRetentionTable>,
    recurrent_pool: Option<BlockPool>,
    pages_per_prefix_node: usize,
    prefix_cache_queries_tokens: u64,
    prefix_cache_hits_tokens: u64,
    prefix_cache_evictions_pages: u64,
    shadow_page_table: Vec<i32>,
    dirty_pt_slots: DirtyPtSlots,
    decode_scratch: DecodeScratch,
    decode_mask_scratch: Vec<u32>,
    step_cursor: u64,
    init_wall_us: u64,
    worker_numa_nodes: Vec<i32>,
    max_mixed_step_tokens: Option<usize>,
    spec_mixed_prefill: bool,
    pub(crate) max_prefill_coalesce_wait_ms: u64,
    pub(crate) idle_burst_gap: Duration,
    pub(crate) idle_first_gap: Duration,
    adaptive_idle_bursts: bool,
    prefill_chunk_align: usize,
    sampling_prefill_limit: Option<std::num::NonZeroUsize>,
    attention_dp_width: usize,
    prefill_policy: PrefillSchedulingPolicy,
    optimistic_kv_admission: bool,
    admission_headroom: AdmissionHeadroom,
    retracted_snapshots: VecDeque<RetractedSequenceSnapshot>,
    snapshot_dram_slots: Vec<i32>,
    snapshot_slot_state_slots: Vec<i32>,
    snapshot_requires_slot_state: bool,
    device_token_overlap: bool,
    pub(crate) pp_decode_pipeline: bool,
    speculative: SpeculativeConfig,
    poisoned: bool,
    last_generation_schedule: GenerationScheduleStats,
}

enum MixedStepOutcome {
    MixedOrPrefill { had_decodes: bool, had_chunk: bool },
    PureDecodeFallback,
}

fn validate_serving_max_seqs(max_seqs: u32) -> Result<()> {
    if max_seqs == 0 || max_seqs > MAX_DECODE_GRAPH_SEQS {
        return Err(EngineError::Protocol(format!(
            "max_seqs={max_seqs} is outside supported decode CUDA Graph range 1..={MAX_DECODE_GRAPH_SEQS}"
        )));
    }
    Ok(())
}

/// Bind all private KV leases and deduplicated shared prefix leases for one GPU step fence.
///
/// Sequences sharing an identical `PrefixLease::leaf_node_id()` (with no sequence-exclusive
/// retained private blocks) pin the exact same ancestor chain of immutable `Shared` pages;
/// acquiring one step-scoped reader reference per unique leaf keeps `inflight_readers >= 1`
/// across the entire GPU step while avoiding O(batch * prefix_pages) redundant ledger transitions.
fn bind_step_pages_fenced(
    ledger: &mut XeLedger,
    active: &[ActiveSequence],
    token: SlotToken,
    shared_readers: &mut Vec<i32>,
    seen_prefix_leaves: &mut Vec<usize>,
) -> Result<()> {
    shared_readers.clear();
    seen_prefix_leaves.clear();
    for seq in active {
        let req_id = seq.request_id as u64;
        for lease in &seq.kv_leases {
            ledger
                .bind_private_to_fence_batch(lease.ids(), req_id, token)
                .map_err(ledger_err)?;
        }
        if let Some(ref prefix) = seq.prefix_lease {
            let block_ids = prefix.block_ids();
            if block_ids.is_empty() {
                continue;
            }
            if !prefix.has_retained_blocks() {
                let leaf_id = prefix.leaf_node_id();
                if leaf_id != 0 && seen_prefix_leaves.contains(&leaf_id) {
                    continue;
                }
                if leaf_id != 0 {
                    seen_prefix_leaves.push(leaf_id);
                }
                ledger
                    .acquire_shared_readers_batch(block_ids)
                    .map_err(ledger_err)?;
                shared_readers.extend_from_slice(block_ids);
            } else {
                for &pid in block_ids {
                    if prefix.has_retained_block(pid) {
                        ledger
                            .bind_private_to_fence(pid, req_id, token)
                            .map_err(ledger_err)?;
                    } else {
                        ledger.acquire_shared_reader(pid).map_err(ledger_err)?;
                        shared_readers.push(pid);
                    }
                }
            }
        }
    }
    Ok(())
}

impl ServingEngine {
    pub fn launch(config: EngineConfig) -> Result<Self> {
        let geometry = config.geometry;
        validate_serving_max_seqs(geometry.max_seqs)?;
        let speculative = config.speculative.clone();
        let attention_dp_width = config.launch.attention_dp_width.clamp(1, 4);
        let mut coordinator = WorkerCoordinator::launch(config)?;
        let (init_wall_us, worker_numa_nodes) = coordinator.wait_workers_ready()?;
        let num_kv_pages = coordinator.config().launch.num_kv_pages as usize;
        let dummy_page = num_kv_pages as i32;

        let pt_len = geometry.max_seqs as usize * geometry.max_pages_per_seq as usize;
        let shadow_page_table = vec![dummy_page; pt_len];
        for slot_step in [0u64, 1u64] {
            coordinator
                .plan_slot_mut(slot_step)?
                .global_kv_page_table_mut()?
                .fill(dummy_page);
        }
        let ledger = XeLedger::new(num_kv_pages, 2, false).map_err(ledger_err)?;
        let optimistic_kv_admission = !matches!(
            std::env::var("XENGINE_OPTIMISTIC_KV_ADMISSION")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no" | "off"
        );
        Ok(Self {
            coordinator,
            slot_pool: SlotPool::new(geometry.max_seqs),
            slot_mm_dirty: vec![false; geometry.max_seqs as usize],
            kv_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, num_kv_pages),
            ledger,
            inflight_step_fences: [None, None],
            inflight_shared_readers: [Vec::new(), Vec::new()],
            seen_prefix_leaves_scratch: Vec::with_capacity(geometry.max_seqs as usize),
            prefix_tree: None,
            dram_cache: None,
            shared_l2: None,
            multi_tenant_isolation: false,
            restore_metrics: Default::default(),
            shared_l2_stats: SharedL2Stats::default(),
            shared_l2_hash_seed: xe_kv::kv_hash::env_kv_hash_seed(),
            shared_l2_published: HashSet::new(),
            shared_l2_published_order: VecDeque::new(),
            shared_l2_probed_reqs: HashSet::new(),
            shared_l2_pull_hints: HashMap::new(),
            shared_l2_manifest_id: kv_tiers::next_shared_l2_manifest_id(),
            prefix_event_sink: None,
            retention_table: None,
            recurrent_pool: None,
            pages_per_prefix_node: 1,
            prefix_cache_queries_tokens: 0,
            prefix_cache_hits_tokens: 0,
            prefix_cache_evictions_pages: 0,
            shadow_page_table,
            dirty_pt_slots: EMPTY_DIRTY_PT_SLOTS,
            decode_scratch: DecodeScratch::new(geometry.max_seqs as usize),
            decode_mask_scratch: Vec::new(),
            step_cursor: 0,
            init_wall_us,
            worker_numa_nodes,
            max_mixed_step_tokens: None,
            spec_mixed_prefill: false,
            max_prefill_coalesce_wait_ms: DEFAULT_PREFILL_COALESCE_WAIT_MS,
            idle_burst_gap: Duration::ZERO,
            idle_first_gap: Duration::ZERO,
            adaptive_idle_bursts: false,
            prefill_chunk_align: 4,
            sampling_prefill_limit: None,
            attention_dp_width,
            prefill_policy: PrefillSchedulingPolicy::default(),
            optimistic_kv_admission,
            admission_headroom: AdmissionHeadroom::new(
                1,
                (geometry.max_pages_per_seq as usize).min(16),
                8,
            ),
            retracted_snapshots: VecDeque::new(),
            snapshot_dram_slots: Vec::new(),
            snapshot_slot_state_slots: Vec::new(),
            snapshot_requires_slot_state: false,
            device_token_overlap: false,
            pp_decode_pipeline: std::env::var("XENGINE_PIPELINE_PARALLEL_SIZE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
                >= 2
                && matches!(
                    std::env::var("XENGINE_PP_DECODE_PIPELINE")
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase()
                        .as_str(),
                    "1" | "true" | "yes" | "on"
                ),
            speculative,
            poisoned: false,
            last_generation_schedule: GenerationScheduleStats::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_in_memory_test(config: EngineConfig) -> Result<Self> {
        let geometry = config.geometry;
        validate_serving_max_seqs(geometry.max_seqs)?;
        let speculative = config.speculative.clone();
        let attention_dp_width = config.launch.attention_dp_width.clamp(1, 4);
        let num_kv_pages = config.launch.num_kv_pages as usize;
        let dummy_page = num_kv_pages as i32;
        let mut coordinator = WorkerCoordinator::for_in_memory_test(config)?;
        let pt_len = geometry.max_seqs as usize * geometry.max_pages_per_seq as usize;
        let shadow_page_table = vec![dummy_page; pt_len];
        for slot_step in [0u64, 1u64] {
            coordinator
                .plan_slot_mut(slot_step)?
                .global_kv_page_table_mut()?
                .fill(dummy_page);
        }
        let ledger = XeLedger::new(num_kv_pages, 2, false).map_err(ledger_err)?;
        Ok(Self {
            coordinator,
            slot_pool: SlotPool::new(geometry.max_seqs),
            slot_mm_dirty: vec![false; geometry.max_seqs as usize],
            kv_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, num_kv_pages),
            ledger,
            inflight_step_fences: [None, None],
            inflight_shared_readers: [Vec::new(), Vec::new()],
            seen_prefix_leaves_scratch: Vec::with_capacity(geometry.max_seqs as usize),
            prefix_tree: None,
            dram_cache: None,
            shared_l2: None,
            multi_tenant_isolation: false,
            restore_metrics: Default::default(),
            shared_l2_stats: SharedL2Stats::default(),
            shared_l2_hash_seed: String::new(),
            shared_l2_published: HashSet::new(),
            shared_l2_published_order: VecDeque::new(),
            shared_l2_probed_reqs: HashSet::new(),
            shared_l2_pull_hints: HashMap::new(),
            shared_l2_manifest_id: kv_tiers::next_shared_l2_manifest_id(),
            prefix_event_sink: None,
            retention_table: None,
            recurrent_pool: None,
            pages_per_prefix_node: 1,
            prefix_cache_queries_tokens: 0,
            prefix_cache_hits_tokens: 0,
            prefix_cache_evictions_pages: 0,
            shadow_page_table,
            dirty_pt_slots: EMPTY_DIRTY_PT_SLOTS,
            decode_scratch: DecodeScratch::new(geometry.max_seqs as usize),
            decode_mask_scratch: Vec::new(),
            step_cursor: 0,
            init_wall_us: 0,
            worker_numa_nodes: vec![-1; geometry.world_size as usize],
            max_mixed_step_tokens: None,
            spec_mixed_prefill: false,
            max_prefill_coalesce_wait_ms: DEFAULT_PREFILL_COALESCE_WAIT_MS,
            idle_burst_gap: Duration::ZERO,
            idle_first_gap: Duration::ZERO,
            adaptive_idle_bursts: false,
            prefill_chunk_align: 4,
            sampling_prefill_limit: None,
            attention_dp_width,
            prefill_policy: PrefillSchedulingPolicy::default(),
            optimistic_kv_admission: true,
            admission_headroom: AdmissionHeadroom::new(
                1,
                (geometry.max_pages_per_seq as usize).min(16),
                8,
            ),
            retracted_snapshots: VecDeque::new(),
            snapshot_dram_slots: Vec::new(),
            snapshot_slot_state_slots: Vec::new(),
            snapshot_requires_slot_state: false,
            device_token_overlap: false,
            pp_decode_pipeline: false,
            speculative,
            poisoned: false,
            last_generation_schedule: GenerationScheduleStats::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_in_memory_worker_test(
        config: EngineConfig,
    ) -> Result<(Self, crate::coordinator::InMemoryTestWorker)> {
        let geometry = config.geometry;
        validate_serving_max_seqs(geometry.max_seqs)?;
        let speculative = config.speculative.clone();
        let attention_dp_width = config.launch.attention_dp_width.clamp(1, 4);
        let num_kv_pages = config.launch.num_kv_pages as usize;
        let dummy_page = num_kv_pages as i32;
        let (mut coordinator, worker) = WorkerCoordinator::for_in_memory_worker_test(config)?;
        let pt_len = geometry.max_seqs as usize * geometry.max_pages_per_seq as usize;
        let shadow_page_table = vec![dummy_page; pt_len];
        for slot_step in [0u64, 1u64] {
            coordinator
                .plan_slot_mut(slot_step)?
                .global_kv_page_table_mut()?
                .fill(dummy_page);
        }
        let ledger = XeLedger::new(num_kv_pages, 2, false).map_err(ledger_err)?;
        let engine = Self {
            coordinator,
            slot_pool: SlotPool::new(geometry.max_seqs),
            slot_mm_dirty: vec![false; geometry.max_seqs as usize],
            kv_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, num_kv_pages),
            ledger,
            inflight_step_fences: [None, None],
            inflight_shared_readers: [Vec::new(), Vec::new()],
            seen_prefix_leaves_scratch: Vec::with_capacity(geometry.max_seqs as usize),
            prefix_tree: None,
            dram_cache: None,
            shared_l2: None,
            multi_tenant_isolation: false,
            restore_metrics: Default::default(),
            shared_l2_stats: SharedL2Stats::default(),
            shared_l2_hash_seed: String::new(),
            shared_l2_published: HashSet::new(),
            shared_l2_published_order: VecDeque::new(),
            shared_l2_probed_reqs: HashSet::new(),
            shared_l2_pull_hints: HashMap::new(),
            shared_l2_manifest_id: kv_tiers::next_shared_l2_manifest_id(),
            prefix_event_sink: None,
            retention_table: None,
            recurrent_pool: None,
            pages_per_prefix_node: 1,
            prefix_cache_queries_tokens: 0,
            prefix_cache_hits_tokens: 0,
            prefix_cache_evictions_pages: 0,
            shadow_page_table,
            dirty_pt_slots: EMPTY_DIRTY_PT_SLOTS,
            decode_scratch: DecodeScratch::new(geometry.max_seqs as usize),
            decode_mask_scratch: Vec::new(),
            step_cursor: 0,
            worker_numa_nodes: vec![-1; geometry.world_size as usize],
            max_mixed_step_tokens: None,
            spec_mixed_prefill: false,
            max_prefill_coalesce_wait_ms: 0,
            idle_burst_gap: Duration::ZERO,
            idle_first_gap: Duration::ZERO,
            adaptive_idle_bursts: false,
            prefill_chunk_align: 1,
            sampling_prefill_limit: None,
            attention_dp_width,
            prefill_policy: PrefillSchedulingPolicy::default(),
            optimistic_kv_admission: true,
            admission_headroom: AdmissionHeadroom::new(
                1,
                (geometry.max_pages_per_seq as usize).min(16),
                8,
            ),
            retracted_snapshots: VecDeque::new(),
            snapshot_dram_slots: Vec::new(),
            snapshot_slot_state_slots: Vec::new(),
            snapshot_requires_slot_state: false,
            device_token_overlap: false,
            pp_decode_pipeline: false,
            speculative,
            poisoned: false,
            last_generation_schedule: GenerationScheduleStats::default(),
            init_wall_us: 0,
        };
        Ok((engine, worker))
    }

    pub fn optimistic_kv_admission(&self) -> bool {
        self.optimistic_kv_admission
    }

    pub fn set_optimistic_kv_admission(&mut self, enabled: bool) {
        self.optimistic_kv_admission = enabled;
    }

    pub fn admission_headroom(&self) -> AdmissionHeadroom {
        self.admission_headroom
    }

    pub fn record_clean_completion_headroom(&mut self) {
        self.admission_headroom.record_completion();
    }

    /// Enable opt-in host-DRAM snapshot preemption with explicit free DRAM page slot IDs
    /// exclusively reserved out of `DramPrefixCache`'s allocator, plus optional slot-state
    /// snapshot slot IDs. Rejects reconfiguration while active retracted snapshots exist,
    /// rejects negative/out-of-range/duplicate/APC-occupied DRAM slots, and requires
    /// non-empty `slot_state_slots` when recurrent slot state is enabled.
    pub fn enable_snapshot_preemption(
        &mut self,
        dram_kv_slots: Vec<i32>,
        slot_state_slots: Vec<i32>,
    ) -> Result<()> {
        if !self.retracted_snapshots.is_empty() {
            return Err(EngineError::Protocol(
                "cannot reconfigure snapshot preemption while retracted snapshots are active"
                    .to_owned(),
            ));
        }
        if !dram_kv_slots.is_empty() && self.dram_cache.is_none() {
            return Err(EngineError::Protocol(
                "enable_snapshot_preemption requires Host DRAM KV cache to be enabled first"
                    .to_owned(),
            ));
        }
        if self.recurrent_pool.is_some() && !dram_kv_slots.is_empty() && slot_state_slots.is_empty()
        {
            return Err(EngineError::Protocol(
                "recurrent-state model requires non-empty slot_state_slots for snapshot preemption"
                    .to_owned(),
            ));
        }
        let mut seen_state = HashSet::with_capacity(slot_state_slots.len());
        for &slot in &slot_state_slots {
            if slot < 0 || !seen_state.insert(slot) {
                return Err(EngineError::Protocol(format!(
                    "invalid or duplicate snapshot slot_state_slot {slot}"
                )));
            }
        }
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.replace_exclusive_slots(&self.snapshot_dram_slots, &dram_kv_slots)
                .map_err(|err| EngineError::Protocol(err.to_string()))?;
        } else {
            let mut seen_dram = HashSet::with_capacity(dram_kv_slots.len());
            for &slot in &dram_kv_slots {
                if slot < 0 || !seen_dram.insert(slot) {
                    return Err(EngineError::Protocol(format!(
                        "invalid or duplicate snapshot dram_kv_slot {slot}"
                    )));
                }
            }
        }
        self.snapshot_requires_slot_state =
            !slot_state_slots.is_empty() || self.recurrent_pool.is_some();
        self.snapshot_dram_slots = dram_kv_slots;
        self.snapshot_slot_state_slots = slot_state_slots;
        Ok(())
    }

    pub fn retracted_snapshot_count(&self) -> usize {
        self.retracted_snapshots.len()
    }

    pub(crate) fn retracted_snapshot_request_ids(&self) -> Vec<u64> {
        self.retracted_snapshots
            .iter()
            .map(|snap| snap.request_id as u64)
            .collect()
    }

    pub(crate) fn cancel_retracted_snapshots(
        &mut self,
        cancelled: &HashSet<u64>,
        completed_stops: &HashSet<u64>,
    ) -> Vec<(u64, bool, usize)> {
        if self.retracted_snapshots.is_empty()
            || (cancelled.is_empty() && completed_stops.is_empty())
        {
            return Vec::new();
        }
        let mut removed = Vec::new();
        let mut idx = 0;
        while idx < self.retracted_snapshots.len() {
            let id = self.retracted_snapshots[idx].request_id as u64;
            let is_stop = completed_stops.contains(&id);
            let is_cancel = cancelled.contains(&id);
            if is_stop || is_cancel {
                if let Some(snap) = self.retracted_snapshots.remove(idx) {
                    self.snapshot_dram_slots.extend(snap.dram_kv_slots);
                    if let Some(state_slot) = snap.slot_state_dram_slot {
                        self.snapshot_slot_state_slots.push(state_slot);
                    }
                    removed.push((id, is_stop, snap.cached_prefix_tokens));
                }
            } else {
                idx += 1;
            }
        }
        removed
    }

    pub(crate) fn clear_retracted_snapshots(&mut self) {
        while let Some(snap) = self.retracted_snapshots.pop_front() {
            self.snapshot_dram_slots.extend(snap.dram_kv_slots);
            if let Some(state_slot) = snap.slot_state_dram_slot {
                self.snapshot_slot_state_slots.push(state_slot);
            }
        }
    }

    #[cfg(test)]
    pub(in crate::serving) fn push_retracted_snapshot_for_test(
        &mut self,
        snap: RetractedSequenceSnapshot,
    ) {
        self.retracted_snapshots.push_back(snap);
    }

    #[cfg(test)]
    pub(in crate::serving) fn pop_snapshot_slots_for_test(
        &mut self,
        num_dram: usize,
        with_state: bool,
    ) -> (Vec<i32>, Option<i32>) {
        let start = self.snapshot_dram_slots.len().saturating_sub(num_dram);
        let dram = self.snapshot_dram_slots.drain(start..).collect();
        let state = if with_state {
            self.snapshot_slot_state_slots.pop()
        } else {
            None
        };
        (dram, state)
    }

    #[cfg(test)]
    pub(crate) fn snapshot_pool_counts(&self) -> (usize, usize) {
        (
            self.snapshot_dram_slots.len(),
            self.snapshot_slot_state_slots.len(),
        )
    }

    /// Acquire a double-buffer `(slot, generation)` fence in [`XeLedger`], bind all active
    /// sequences' private/shared KV pages to it, and publish `step_id` to workers.
    fn publish_step_fenced(&mut self, step_id: u64, active: &[ActiveSequence]) -> Result<()> {
        {
            // Mixed steps can reorder sample rows independently of physical request slots.
            let mut plan = self.coordinator.plan_slot_mut(step_id)?;
            stage_slot_admissions(plan.admission_ids_mut()?, active);
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        let slot_idx = (step_id & 1) as usize;
        bind_step_pages_fenced(
            &mut self.ledger,
            active,
            token,
            &mut self.inflight_shared_readers[slot_idx],
            &mut self.seen_prefix_leaves_scratch,
        )?;
        self.inflight_step_fences[slot_idx] = Some((step_id, token));
        self.coordinator.publish_step(step_id)
    }

    /// Wait for `step_id` completion and retire its [`XeLedger`] fence (`mark_gpu_done` ->
    /// `finish_slot`), releasing shared readers and draining any `Draining` pages back to `Free`.
    /// On worker fault or timeout, permanently quarantines all in-flight pages.
    pub(crate) fn wait_step_completed_fenced(&mut self, step_id: u64) -> Result<()> {
        if let Err(err) = self.coordinator.wait_step_completed(step_id) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        let slot_idx = (step_id & 1) as usize;
        if let Some((stored_sid, token)) = self.inflight_step_fences[slot_idx]
            && stored_sid == step_id
        {
            self.inflight_step_fences[slot_idx] = None;
            self.ledger
                .release_shared_readers_batch(&self.inflight_shared_readers[slot_idx])
                .map_err(ledger_err)?;
            self.inflight_shared_readers[slot_idx].clear();
            self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
            let _drained = self.ledger.finish_slot(token).map_err(ledger_err)?;
        }
        Ok(())
    }

    /// Enable fail-closed multi-tenant KV cache isolation (rejecting default scope `0`).
    pub fn set_multi_tenant_isolation(&mut self, enabled: bool) {
        self.multi_tenant_isolation = enabled;
    }

    /// Whether fail-closed multi-tenant KV cache isolation is enabled.
    #[inline]
    pub fn multi_tenant_isolation(&self) -> bool {
        self.multi_tenant_isolation
    }

    /// Evict all unreferenced APC prefix-cache pages and release their ledger shared refs.
    /// Reports `success = true` only when `prefix_tree.cached_blocks() == 0` after eviction
    /// (i.e. no pinned leases remain).
    pub fn flush_prefix_cache(&mut self) -> Result<PrefixCacheResetOutcome> {
        let Some(tree) = self.prefix_tree.as_mut() else {
            return Ok(PrefixCacheResetOutcome {
                success: true,
                evicted_pages: 0,
            });
        };
        let pages_per_node = tree.pages_per_node();
        let victims = tree.evict_lru_victims(usize::MAX);
        let evicted_pages = victims.len() * pages_per_node;
        for victim in &victims {
            for &pid in victim.lease.ids() {
                self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
            }
        }
        self.prefix_cache_evictions_pages += evicted_pages as u64;
        drop(victims);
        let remaining_blocks = tree.cached_blocks();
        Ok(PrefixCacheResetOutcome {
            success: remaining_blocks == 0,
            evicted_pages,
        })
    }

    /// Publish and await one [`StepOpcode::ReloadForward`] micro-step across all workers
    /// to execute a weight-resident Python hot-reload / counter / rollback manifest.
    ///
    /// Callers must ensure all in-flight sequences have drained before invoking this method.
    pub fn execute_reload_forward(
        &mut self,
        manifest_path: &str,
        flush_prefix_cache: bool,
    ) -> Result<()> {
        let path_bytes = manifest_path.as_bytes();
        if path_bytes.is_empty() || path_bytes.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "hot-reload manifest path length {} out of valid range 1..={}",
                path_bytes.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        if flush_prefix_cache {
            let _ = self.flush_prefix_cache()?;
        }
        self.step_cursor += 1;
        let reload_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(reload_sid)?;
            let dst = plan.mm_manifest_path_mut()?;
            dst[..path_bytes.len()].copy_from_slice(path_bytes);
            if path_bytes.len() < dst.len() {
                dst[path_bytes.len()..].fill(0);
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::ReloadForward as u32,
                num_seqs: 0,
                num_encoder_tokens: path_bytes.len() as u32,
                encoder_graph_bucket: 0,
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(reload_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(reload_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    /// Publish and await one [`StepOpcode::UpdateEpReplicas`] control micro-step across all
    /// workers to update Node-Scoped EP dispatch LUTs in-place with zero weight migration.
    pub fn execute_update_ep_replicas(
        &mut self,
        active_extra_replicas: u32,
        participating_nodes: u32,
    ) -> Result<()> {
        self.step_cursor += 1;
        let update_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(update_sid)?;
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::UpdateEpReplicas as u32,
                num_seqs: 0,
                num_encoder_tokens: active_extra_replicas,
                encoder_graph_bucket: participating_nodes.max(1),
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(update_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(update_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    /// Publish and await one [`StepOpcode::Sleep`] control micro-step across all workers,
    /// flushing APC prefix-cache entries first so no live KV pages reference suspended HBM.
    ///
    /// Callers must ensure all in-flight sequences have drained before invoking this method.
    pub fn execute_sleep(&mut self, level: u32) -> Result<()> {
        if level != 1 {
            return Err(EngineError::Protocol(format!(
                "unsupported sleep level {level}: only level 1 (CPU-backed suspend/resume) is supported"
            )));
        }
        let _ = self.flush_prefix_cache()?;
        self.step_cursor += 1;
        let sleep_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(sleep_sid)?;
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::Sleep as u32,
                num_seqs: 0,
                num_encoder_tokens: level.max(1),
                encoder_graph_bucket: 0,
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(sleep_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(sleep_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    /// Publish and await one [`StepOpcode::Wake`] control micro-step across all workers
    /// to rebind physical VMM pages at their reserved VAs and restore backed-up state.
    pub fn execute_wake(&mut self, level: u32) -> Result<()> {
        if level != 1 {
            return Err(EngineError::Protocol(format!(
                "unsupported wake level {level}: only level 1 (CPU-backed suspend/resume) is supported"
            )));
        }
        self.step_cursor += 1;
        let wake_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(wake_sid)?;
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::Wake as u32,
                num_seqs: 0,
                num_encoder_tokens: level.max(1),
                encoder_graph_bucket: 0,
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(wake_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(wake_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    pub fn worker_numa_nodes(&self) -> &[i32] {
        &self.worker_numa_nodes
    }

    pub fn init_wall_ms(&self) -> f64 {
        self.init_wall_us as f64 / 1000.0
    }

    pub fn last_generation_schedule(&self) -> &GenerationScheduleStats {
        &self.last_generation_schedule
    }

    pub fn set_max_prefill_chunk(&mut self, max_prefill_chunk: usize) -> Result<()> {
        if max_prefill_chunk == 0 {
            return Err(EngineError::Protocol(
                "max_prefill_chunk must be positive".to_owned(),
            ));
        }
        self.coordinator.config_mut().max_prefill_chunk = max_prefill_chunk;
        Ok(())
    }

    pub fn set_max_mixed_step_tokens(&mut self, max_mixed_step_tokens: Option<usize>) {
        self.max_mixed_step_tokens = max_mixed_step_tokens.filter(|&cap| cap > 0);
    }

    pub fn set_spec_mixed_prefill(&mut self, enabled: bool) {
        self.spec_mixed_prefill = enabled;
    }

    pub fn set_max_prefill_coalesce_wait_ms(&mut self, wait_ms: u64) {
        self.max_prefill_coalesce_wait_ms = wait_ms;
    }

    /// Configure default single-DP idle burst coalescing gaps `(first_gap, inter_arrival_gap)`
    /// used when `XENGINE_IDLE_BURST_GAP_US` / `XENGINE_IDLE_FIRST_GAP_US` are unset.
    pub fn set_idle_burst_gaps(&mut self, first_gap: Duration, inter_arrival_gap: Duration) {
        self.adaptive_idle_bursts = false;
        self.idle_burst_gap = inter_arrival_gap;
        self.idle_first_gap = first_gap.min(inter_arrival_gap);
    }

    /// Coalesce short prefills when overlapping requests indicate a burst.
    pub fn set_adaptive_idle_burst_gap(&mut self, gap: Duration) {
        self.set_idle_burst_gaps(gap, gap);
        self.adaptive_idle_bursts = true;
    }

    pub fn prefill_scheduling_policy(&self) -> PrefillSchedulingPolicy {
        self.prefill_policy
    }

    pub fn set_prefill_scheduling_policy(&mut self, policy: PrefillSchedulingPolicy) {
        self.prefill_policy = policy;
    }

    /// Align non-final chunked-prefill boundaries to `align` tokens (default `4` for
    /// DeepSeek-V4.1 `kpool` `compress_ratio == 4`).
    pub fn set_prefill_chunk_align(&mut self, align: usize) {
        self.prefill_chunk_align = align.max(1);
    }

    /// Bound total rows of prefill steps that may need the eager sampler.
    pub fn set_sampling_prefill_limit(&mut self, limit: std::num::NonZeroUsize) {
        self.sampling_prefill_limit = Some(limit);
    }

    /// Configure Attention Data-Parallel group count (`1`, `2`, or `4`) so prefill/mixed
    /// steps enforce `max_step_tokens.div_ceil(dp_width)` per `slot % dp_width` group while
    /// scheduling up to `max_step_tokens` global tokens concurrently across DP groups.
    pub fn set_attention_dp_width(&mut self, dp_width: usize) {
        self.attention_dp_width = dp_width.clamp(1, 4);
    }

    pub fn attention_dp_width(&self) -> usize {
        self.attention_dp_width
    }

    /// Attach a non-blocking [`xe_kv::KvCacheEventSink`] to the active `PrefixTree` and
    /// `DramPrefixCache` (if enabled).
    pub fn set_prefix_event_sink(&mut self, sink: Option<xe_kv::KvCacheEventSink>) {
        self.prefix_event_sink = sink.clone();
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_event_sink(sink.clone());
        }
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.set_event_sink(sink);
        }
    }

    /// Configure shared trie root soft-pinning depth on the active `PrefixTree`.
    pub fn set_prefix_soft_pin_max_depth_tokens(&mut self, max_depth_tokens: usize) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_soft_pin_max_depth_tokens(max_depth_tokens);
        }
    }

    /// Configure leaf eviction ordering policy on the active `PrefixTree`.
    pub fn set_prefix_eviction_policy(&mut self, policy: xe_kv::PrefixEvictionPolicy) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_eviction_policy(policy);
        }
    }

    /// Publish decode steps before the previous step's result is read.
    ///
    /// Workers must implement `launch`/`finish`, `STEP_FLAG_DEVICE_TOKENS`, and
    /// `STEP_FLAG_NEXT_PREPUBLISHED`, maintaining device-resident sampled tokens (and any
    /// per-slot Engram lookback window) across overlapped decode bursts.
    pub fn set_device_token_overlap(&mut self, enabled: bool) {
        let pp_size = std::env::var("XENGINE_PIPELINE_PARALLEL_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1);
        self.device_token_overlap = enabled && pp_size <= 1;
    }

    fn harvested_outputs_into(
        &mut self,
        step_id: u64,
        out: &mut Vec<HarvestedOutput>,
    ) -> Result<()> {
        out.clear();
        let result = self.coordinator.result_slot(step_id)?;
        if result.completed_step_id()? != step_id {
            return Err(EngineError::Protocol(format!(
                "completed_step_id mismatch on step {step_id}"
            )));
        }
        let header = result.header()?;
        if header.status_code != 0 {
            return Err(EngineError::Protocol(format!(
                "worker failed step {step_id} with status {}",
                header.status_code
            )));
        }
        for output in &result.outputs()?[..header.num_seq_results as usize] {
            let count = output.num_accepted as usize;
            if count == 0 || count > output.accepted_tokens.len() {
                return Err(EngineError::Protocol(format!(
                    "invalid num_accepted={count} on step {step_id}"
                )));
            }
            let mut next_draft_tokens = [-1i32; 8];
            let mut next_draft_len = 0usize;
            for &token in &output.next_draft_tokens {
                if token >= 0 || token == -2 {
                    next_draft_tokens[next_draft_len] = token;
                    next_draft_len += 1;
                }
            }
            out.push(HarvestedOutput {
                req_slot: output.req_slot,
                accepted_tokens: output.accepted_tokens,
                accepted_len: count,
                accepted_logprobs_bits: output.accepted_logprobs_bits,
                next_draft_tokens,
                next_draft_len,
                runner_up_token: if count == 1 {
                    output.accepted_tokens[1]
                } else {
                    -1
                },
                runner_up_logprob_bits: if count == 1 {
                    output.accepted_logprobs_bits[1]
                } else {
                    0
                },
            });
        }
        Ok(())
    }

    fn harvested_outputs(&mut self, step_id: u64) -> Result<Vec<HarvestedOutput>> {
        let mut out = Vec::new();
        self.harvested_outputs_into(step_id, &mut out)?;
        Ok(out)
    }

    fn plan_flags(&mut self, step_id: u64) -> Result<u32> {
        Ok(self.coordinator.plan_slot_mut(step_id)?.header_mut()?.flags)
    }

    fn plan_row_counts(&mut self, step_id: u64) -> Result<(u32, u32)> {
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        let header = plan.header_mut()?;
        Ok((
            header.num_encoder_tokens,
            header.encoder_graph_bucket.max(header.decoder_graph_bucket),
        ))
    }

    fn or_plan_flags(&mut self, step_id: u64, bits: u32) -> Result<()> {
        self.coordinator.plan_slot_mut(step_id)?.header_mut()?.flags |= bits;
        Ok(())
    }

    /// Whether any waiting request can be admitted now under [`Self::prefill_scheduling_policy`].
    fn front_request_admissible(
        &self,
        active: &[ActiveSequence],
        waiting_permitted: &VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        now: Instant,
    ) -> bool {
        select_next_waiting_candidate(
            active,
            waiting_permitted,
            &self.slot_pool,
            &self.kv_pool,
            self.prefix_tree.as_ref(),
            max_seqs,
            page_block_tokens,
            self.loading_area_pages(),
            self.prefill_chunk_align,
            self.prefill_policy,
            self.optimistic_kv_admission,
            now,
            None,
        )
        .is_some()
    }

    /// Reject requests that could never be admitted before any step is published, so the
    /// engine stays usable instead of failing mid-run.
    fn validate_request_kv_demand(
        &self,
        requests: impl Iterator<Item = (usize, usize)>,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
    ) -> Result<()> {
        validate_request_kv_demand_with_limits(
            requests,
            page_block_tokens,
            max_pages_per_seq,
            self.kv_pool
                .capacity()
                .saturating_sub(self.loading_area_pages()),
        )
    }
}

#[cfg(test)]
mod tests;

#[path = "serve_loop.rs"]
pub mod serve_loop;
pub use serve_loop::{
    EngineActivitySnapshot, EngineActivityState, EngineState, EventSink, LoopEvent,
    LoopFinishReason, MAX_SPEC_POSITION_DEPTH, MockScript, OnlineConfig, OnlineMetrics,
    PrefixCacheResetOutcome, QueuedWorkload, QueuedWorkloadTally, RequestShape, ServeLoopHandle,
    StepLogprob, StepRooflineSample, StepTopLogprob, StepWorkload, SubmitError, SubmitRequest,
    TPOT_BUCKET_BOUNDS_SECS, TTFT_BUCKET_BOUNDS_SECS, compute_step_logprob,
    population_variance_u128, spawn as spawn_serve_loop, spawn_mock,
    spawn_with_state as spawn_serve_loop_with_state,
};

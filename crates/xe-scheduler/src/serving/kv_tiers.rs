use std::sync::atomic::AtomicU64;
use std::time::Instant;

use xe_kv::{
    CacheScope, DramPrefixCache, DramTierConfig, DramTierStats, KvCacheEvent, KvMedium,
    KvTransferOp, QuarantineReason, SharedL2Config, SharedL2Stats, XeLedger,
    chained_block_hashes_scoped, shared_l2_key_hex,
};
use xe_wire::{
    KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_L2_PULL, KV_TRANSFER_DIR_L2_PUT,
    MM_MANIFEST_PATH_BYTES, StepHeader, StepOpcode,
};

use super::kv_lifecycle::*;
use super::*;

static NEXT_SHARED_L2_MANIFEST_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_shared_l2_manifest_id() -> u64 {
    NEXT_SHARED_L2_MANIFEST_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[derive(Debug, Default)]
pub struct RestoreMetrics {
    pub dram: RestoreCounters,
    pub shared_l2: RestoreCounters,
}

#[derive(Debug, Default)]
pub struct RestoreCounters {
    pub calls: AtomicU64,
    pub errors: AtomicU64,
    pub requested_blocks: AtomicU64,
    pub confirmed_blocks: AtomicU64,
    pub elapsed_ns: AtomicU64,
}

impl RestoreCounters {
    fn record(&self, elapsed: Duration, requested: usize, confirmed: Option<usize>) {
        use std::sync::atomic::Ordering::Relaxed;
        self.calls.fetch_add(1, Relaxed);
        self.elapsed_ns
            .fetch_add(elapsed.as_nanos() as u64, Relaxed);
        self.requested_blocks.fetch_add(requested as u64, Relaxed);
        match confirmed {
            Some(count) => self.confirmed_blocks.fetch_add(count as u64, Relaxed),
            None => self.errors.fetch_add(1, Relaxed),
        };
    }
}

fn account_l2_put<'a>(
    stats: &mut SharedL2Stats,
    queued: &'a [(i32, [u8; 32], u64)],
    local_only: bool,
    sink: Option<&xe_kv::KvCacheEventSink>,
) -> &'a [(i32, [u8; 32], u64)] {
    stats.put_blocks += queued.len() as u64;
    // A local enqueue neither confirms residency nor advertises a remote source.
    if queued.is_empty() || local_only {
        return &[];
    }
    if let Some(sink) = sink {
        sink(KvCacheEvent::Stored {
            block_hashes: queued
                .iter()
                .map(|(_, hash, _)| xe_kv::kv_hash::external_hash(hash))
                .collect(),
            medium: KvMedium::L2,
        });
    }
    queued
}

impl ServingEngine {
    /// Enable the Exclusive Host DRAM KV tier with Victim Chain demotion and a reserved
    /// HBM Loading Area (Issue #40 Proposals 1 & 2).
    pub fn enable_dram_kv_cache(&mut self, config: DramTierConfig) -> Result<()> {
        if !self.retracted_snapshots.is_empty() {
            return Err(EngineError::Protocol(
                "cannot reconfigure Host DRAM KV cache while retracted snapshots are active"
                    .to_owned(),
            ));
        }
        if !config.is_enabled() {
            self.snapshot_dram_slots.clear();
            self.snapshot_slot_state_slots.clear();
            self.snapshot_requires_slot_state = self.recurrent_pool.is_some();
            self.dram_cache = None;
            return Ok(());
        }
        let Some(ref tree) = self.prefix_tree else {
            return Err(EngineError::Protocol(
                "enable_dram_kv_cache requires enable_prefix_caching to be called first".to_owned(),
            ));
        };
        if self.pages_per_prefix_node != 1 {
            return Err(EngineError::Protocol(format!(
                "Host DRAM KV tier currently requires pages_per_prefix_node == 1 (got {})",
                self.pages_per_prefix_node
            )));
        }
        let mut cache = DramPrefixCache::new(tree.block_tokens(), self.kv_pool.capacity(), config)
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        cache.set_event_sink(self.prefix_event_sink.clone());
        cache.set_retention_table(self.retention_table.clone());
        tree.set_soft_pin_max_depth_tokens(config.soft_pin_max_depth_tokens);
        tree.set_swa_branch_replay_blocks(config.swa_skip_replay_blocks);
        self.snapshot_dram_slots.clear();
        self.snapshot_slot_state_slots.clear();
        self.snapshot_requires_slot_state = self.recurrent_pool.is_some();
        self.dram_cache = Some(cache);
        Ok(())
    }

    pub fn dram_tier_stats(&self) -> Option<DramTierStats> {
        self.dram_cache.as_ref().map(DramPrefixCache::stats)
    }

    /// Enable the cross-node Shared Host DRAM L2 KV cache backend (e.g. Mooncake RDMA).
    pub fn enable_shared_l2(&mut self, config: SharedL2Config) -> Result<()> {
        if !config.is_enabled() {
            self.shared_l2 = None;
            return Ok(());
        }
        config
            .validate()
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        let Some(ref tree) = self.prefix_tree else {
            return Err(EngineError::Protocol(
                "enable_shared_l2 requires enable_prefix_caching to be called first".to_owned(),
            ));
        };
        if self.pages_per_prefix_node != 1 {
            return Err(EngineError::Protocol(format!(
                "Shared L2 KV tier currently requires pages_per_prefix_node == 1 (got {})",
                self.pages_per_prefix_node
            )));
        }
        if config.swa_skip_replay_blocks > 0 {
            tree.set_swa_branch_replay_blocks(config.swa_skip_replay_blocks);
        }
        self.shared_l2 = Some(config);
        Ok(())
    }

    pub fn shared_l2_stats(&self) -> Option<SharedL2Stats> {
        self.shared_l2.as_ref().map(|_| self.shared_l2_stats)
    }

    pub fn register_kv_pull_hint(&mut self, request_id: usize, hint_tokens: usize) {
        if hint_tokens > 0 && self.shared_l2.is_some() {
            self.shared_l2_pull_hints.insert(request_id, hint_tokens);
        }
    }

    pub(super) fn record_shared_l2_published(&mut self, hash: [u8; 32]) {
        const MAX_PUBLISHED_TRACKED: usize = 65_536;
        if self.shared_l2_published.insert(hash) {
            self.shared_l2_published_order.push_back(hash);
            while self.shared_l2_published_order.len() > MAX_PUBLISHED_TRACKED {
                if let Some(old) = self.shared_l2_published_order.pop_front() {
                    self.shared_l2_published.remove(&old);
                }
            }
        }
    }

    pub(super) fn shared_l2_manifest_path(&self, tag: &str, step_id: u64) -> std::path::PathBuf {
        let base_dir = if std::path::Path::new("/dev/shm").is_dir() {
            std::path::PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        base_dir.join(format!(
            "xengine_l2_{}_{}_{}_{}.json",
            std::process::id(),
            self.shared_l2_manifest_id,
            tag,
            step_id & 1
        ))
    }

    pub(super) fn write_shared_l2_manifest(
        &self,
        tag: &str,
        step_id: u64,
        payload: &str,
    ) -> Result<String> {
        let path = self.shared_l2_manifest_path(tag, step_id);
        std::fs::write(&path, payload.as_bytes()).map_err(EngineError::Io)?;
        let path_str = path.to_string_lossy().into_owned();
        if path_str.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "shared_l2 manifest path length {} exceeds maximum {}",
                path_str.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        Ok(path_str)
    }

    pub(super) fn execute_shared_l2_transfer(
        &mut self,
        dir: i32,
        hbm_page_ids: &[i32],
        manifest_path: &str,
    ) -> Result<usize> {
        if hbm_page_ids.is_empty() {
            return Ok(0);
        }
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        if hbm_page_ids.len() > max_ops {
            return Err(EngineError::Protocol(format!(
                "shared_l2 transfer ops {} exceeds max_step_tokens {}",
                hbm_page_ids.len(),
                max_ops
            )));
        }
        let path_bytes = manifest_path.as_bytes();
        self.step_cursor += 1;
        let transfer_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(transfer_sid)?;
            {
                let token_ids = plan.token_ids_mut()?;
                for (i, &pid) in hbm_page_ids.iter().enumerate() {
                    token_ids[i] = pid;
                }
            }
            {
                let positions = plan.positions_mut()?;
                for (i, pos) in positions.iter_mut().take(hbm_page_ids.len()).enumerate() {
                    *pos = i as i32;
                }
            }
            {
                let directions = plan.req_slot_ids_mut()?;
                for d in directions.iter_mut().take(hbm_page_ids.len()) {
                    *d = dir;
                }
            }
            {
                let dst = plan.mm_manifest_path_mut()?;
                dst[..path_bytes.len()].copy_from_slice(path_bytes);
                if path_bytes.len() < dst.len() {
                    dst[path_bytes.len()..].fill(0);
                }
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::KvTransfer as u32,
                num_seqs: hbm_page_ids.len() as u32,
                num_encoder_tokens: hbm_page_ids.len() as u32,
                encoder_graph_bucket: path_bytes.len() as u32,
                num_decoder_rows: hbm_page_ids.len() as u32,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(transfer_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(transfer_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        let result = self.coordinator.result_slot(transfer_sid)?;
        let header = result.header()?;
        if header.status_code != 0 || header.num_seq_results != 1 {
            return Err(EngineError::Protocol(format!(
                "invalid shared_l2 receipt for step {transfer_sid}: status {}, results {}",
                header.status_code, header.num_seq_results
            )));
        }
        let receipt = &result.outputs()?[0];
        let count = receipt.accepted_tokens[0] as usize;
        if receipt.req_slot != 0 || receipt.num_accepted != 1 || count > hbm_page_ids.len() {
            return Err(EngineError::Protocol(format!(
                "malformed shared_l2 block count for step {transfer_sid}"
            )));
        }
        Ok(count)
    }

    pub(super) fn publish_shared_l2_blocks(
        &mut self,
        newly_promoted: &[(i32, [u8; 32], u64)],
    ) -> Result<()> {
        let Some(local_only) = self.shared_l2.as_ref().map(SharedL2Config::is_xcache) else {
            return Ok(());
        };
        if self.multi_tenant_isolation && newly_promoted.iter().any(|(_, _, ns)| *ns == 0) {
            return Err(EngineError::Protocol(
                "multi-tenant Shared L2 put forbids default namespace 0".to_owned(),
            ));
        }
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        let mut pending: Vec<(i32, [u8; 32], u64)> = Vec::new();
        for &(pid, hash, ns_id) in newly_promoted {
            if local_only || !self.shared_l2_published.contains(&hash) {
                pending.push((pid, hash, ns_id));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        for chunk in pending.chunks(max_ops) {
            let hbm_ids: Vec<i32> = chunk.iter().map(|(pid, _, _)| *pid).collect();
            let mut keys_json = String::from("{\"op\":\"put\",\"keys\":[");
            for (idx, (_, hash, _)) in chunk.iter().enumerate() {
                if idx > 0 {
                    keys_json.push(',');
                }
                keys_json.push('"');
                keys_json.push_str(&shared_l2_key_hex(hash));
                keys_json.push('"');
            }
            keys_json.push_str("],\"namespaces\":[");
            for (idx, (_, _, ns_id)) in chunk.iter().enumerate() {
                if idx > 0 {
                    keys_json.push(',');
                }
                keys_json.push_str(&ns_id.to_string());
            }
            keys_json.push_str("]}");
            let manifest_path =
                self.write_shared_l2_manifest("put", self.step_cursor + 1, &keys_json)?;
            let queued =
                self.execute_shared_l2_transfer(KV_TRANSFER_DIR_L2_PUT, &hbm_ids, &manifest_path)?;
            let published = account_l2_put(
                &mut self.shared_l2_stats,
                &chunk[..queued],
                local_only,
                self.prefix_event_sink.as_ref(),
            );
            for &(_, hash, _) in published {
                self.record_shared_l2_published(hash);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn pull_shared_l2_prefix_into_hbm(
        &mut self,
        request_id: usize,
        prompt_tokens: &[i32],
    ) -> Result<usize> {
        self.pull_shared_l2_prefix_into_hbm_scoped(request_id, CacheScope::default(), prompt_tokens)
    }

    pub(super) fn pull_shared_l2_prefix_into_hbm_scoped(
        &mut self,
        request_id: usize,
        cache_scope: CacheScope,
        prompt_tokens: &[i32],
    ) -> Result<usize> {
        if self.multi_tenant_isolation && cache_scope.is_default() {
            return Err(EngineError::Protocol(
                "multi-tenant Shared L2 pull forbids default namespace 0".to_owned(),
            ));
        }
        let Some(cfg) = self.shared_l2.clone() else {
            return Ok(0);
        };
        if self.prefix_tree.is_none()
            || prompt_tokens.len() <= 1
            || self.shared_l2_probed_reqs.contains(&request_id)
        {
            return Ok(0);
        }
        let hint_tokens = self.shared_l2_pull_hints.remove(&request_id).unwrap_or(0);
        let (block_tokens, hbm_matched_nodes, hbm_matched_tokens) = {
            let tree = self.prefix_tree.as_ref().expect("checked");
            let bt = tree.block_tokens() as usize;
            let max_nodes = (prompt_tokens.len() - 1) / bt;
            let matched_nodes =
                tree.peek_full_prefix_bounded_scoped(cache_scope, prompt_tokens, max_nodes);
            (bt, matched_nodes, matched_nodes * bt)
        };
        let total_full_blocks = (prompt_tokens.len() - 1) / block_tokens;
        let uncached_full_blocks = total_full_blocks.saturating_sub(hbm_matched_nodes);
        let uncached_tokens = uncached_full_blocks * block_tokens;
        if uncached_tokens < cfg.min_pull_tokens {
            return Ok(0);
        }
        if !cfg.probe_on_miss && hint_tokens < cfg.min_pull_tokens {
            return Ok(0);
        }
        if self.shared_l2_probed_reqs.len() > 4096 {
            self.shared_l2_probed_reqs.clear();
        }
        self.shared_l2_probed_reqs.insert(request_id);
        self.shared_l2_stats.pull_probes += 1;

        let swa_skip_replay_blocks = cfg.swa_skip_replay_blocks;
        if swa_skip_replay_blocks > 0
            && hbm_matched_nodes.saturating_add(uncached_full_blocks) <= swa_skip_replay_blocks
        {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let base_lease = self
            .prefix_tree
            .as_ref()
            .expect("checked")
            .match_full_prefix_bounded_scoped(cache_scope, prompt_tokens, hbm_matched_nodes);
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        let max_reclaimable = self.reclaimable_kv_pages().saturating_sub(1);
        let target_pull = uncached_full_blocks.min(max_reclaimable).min(max_ops);
        if target_pull == 0 {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        if self.kv_pool.available() < target_pull {
            self.prepare_hbm_for_pages(target_pull)?;
        }
        let max_pull = target_pull.min(self.kv_pool.available());
        if max_pull == 0 {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let mut hbm_leases = Vec::with_capacity(max_pull);
        for _ in 0..max_pull {
            if let Some(lease) = self.kv_pool.allocate(1) {
                hbm_leases.push(lease);
            } else {
                break;
            }
        }
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let probe_len = (hbm_matched_nodes + hbm_leases.len()) * block_tokens;
        let all_hashes = chained_block_hashes_scoped(
            &self.shared_l2_hash_seed,
            cache_scope,
            &prompt_tokens[..probe_len],
            block_tokens,
        );
        let suffix_hashes = &all_hashes[hbm_matched_nodes..];
        hbm_leases.truncate(suffix_hashes.len());
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let hbm_ids: Vec<i32> = hbm_leases.iter().map(|l| l.ids()[0]).collect();
        let ns_id = cache_scope.namespace_id();
        let mut payload = format!(
            "{{\"op\":\"pull\",\"hbm_matched_blocks\":{},\"swa_skip_replay_blocks\":{},\"namespace_id\":{},\"keys\":[",
            hbm_matched_nodes, swa_skip_replay_blocks, ns_id
        );
        for (idx, hash) in suffix_hashes.iter().enumerate() {
            if idx > 0 {
                payload.push(',');
            }
            payload.push('"');
            payload.push_str(&shared_l2_key_hex(hash));
            payload.push('"');
        }
        payload.push_str("],\"namespaces\":[");
        for idx in 0..suffix_hashes.len() {
            if idx > 0 {
                payload.push(',');
            }
            payload.push_str(&ns_id.to_string());
        }
        payload.push_str("]}");
        let manifest_path =
            self.write_shared_l2_manifest("pull", self.step_cursor + 1, &payload)?;
        let start = Instant::now();
        let transfer =
            self.execute_shared_l2_transfer(KV_TRANSFER_DIR_L2_PULL, &hbm_ids, &manifest_path);
        self.restore_metrics.shared_l2.record(
            start.elapsed(),
            hbm_ids.len(),
            transfer.as_ref().ok().copied(),
        );
        let pulled_blocks = transfer?;
        hbm_leases.truncate(pulled_blocks);
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let pulled_ids: Vec<i32> = hbm_leases
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        self.ledger
            .sync_allocate_private(0, &pulled_ids)
            .map_err(ledger_err)?;
        if let Some(tree) = self.prefix_tree.as_ref() {
            let full_len = hbm_matched_tokens + pulled_blocks * block_tokens;
            let promoted = tree
                .extend_prefix_from_dram(
                    base_lease,
                    &prompt_tokens[hbm_matched_tokens..full_len],
                    hbm_leases,
                    swa_skip_replay_blocks == 0,
                )
                .map_err(|err| EngineError::Protocol(err.to_string()))?;
            let canonical_pages = promoted.block_ids();
            for &old_pid in promoted.replaced_block_ids() {
                self.ledger
                    .release_shared_ref(old_pid)
                    .map_err(ledger_err)?;
            }
            for pid in pulled_ids {
                if canonical_pages.contains(&pid) && !promoted.has_retained_block(pid) {
                    self.ledger.promote_to_shared(pid, 0).map_err(ledger_err)?;
                } else {
                    self.ledger
                        .cancel_private_page(pid, 0)
                        .map_err(ledger_err)?;
                }
            }
        } else {
            for pid in pulled_ids {
                self.ledger
                    .cancel_private_page(pid, 0)
                    .map_err(ledger_err)?;
            }
        }
        if !cfg.is_xcache() {
            for &hash in &suffix_hashes[..pulled_blocks] {
                self.record_shared_l2_published(hash);
            }
        }
        self.shared_l2_stats.pull_hits_blocks += pulled_blocks as u64;
        self.shared_l2_stats.pull_hits_tokens += (pulled_blocks * block_tokens) as u64;
        Ok(pulled_blocks)
    }

    /// Number of HBM KV pages reserved exclusively for DRAM -> HBM reloads (`0` when disabled).
    pub fn loading_area_pages(&self) -> usize {
        self.dram_cache
            .as_ref()
            .map_or(0, DramPrefixCache::loading_area_pages)
    }

    /// Publish and await one or more [`StepOpcode::KvTransfer`] micro-steps across all workers.
    pub(super) fn execute_kv_transfer(&mut self, ops: &[KvTransferOp]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let max_ops_per_step = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        for chunk in ops.chunks(max_ops_per_step) {
            self.step_cursor += 1;
            let transfer_sid = self.step_cursor;
            {
                let mut plan = self.coordinator.plan_slot_mut(transfer_sid)?;
                {
                    let token_ids = plan.token_ids_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        token_ids[i] = op.hbm_page_id;
                    }
                }
                {
                    let positions = plan.positions_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        positions[i] = op.dram_slot_id;
                    }
                }
                {
                    let directions = plan.req_slot_ids_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        directions[i] = if op.is_h2d {
                            KV_TRANSFER_DIR_H2D
                        } else {
                            KV_TRANSFER_DIR_D2H
                        };
                    }
                }
                *plan.header_mut()? = StepHeader {
                    step_id: AtomicU64::new(0),
                    opcode: StepOpcode::KvTransfer as u32,
                    num_seqs: chunk.len() as u32,
                    num_encoder_tokens: chunk.len() as u32,
                    encoder_graph_bucket: 0,
                    num_decoder_rows: chunk.len() as u32,
                    decoder_graph_bucket: 0,
                    num_sample_rows: 0,
                    is_dspark_verify: 0,
                    flags: 0,
                    _reserved: [0; 3],
                };
            }
            let token = self.ledger.acquire_slot().map_err(ledger_err)?;
            self.coordinator.publish_step(transfer_sid)?;
            if let Err(err) = self.coordinator.wait_step_completed(transfer_sid) {
                self.ledger
                    .quarantine_inflight_pages(QuarantineReason::HardwareFault);
                return Err(err);
            }
            self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
            let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        }
        Ok(())
    }

    /// Publish and await [`StepOpcode::KvTransfer`] snapshot/page operations and return the
    /// per-op status receipts written by rank 0 into `StepResultSlot::outputs()`.
    pub fn execute_snapshot_kv_transfers_with_receipts(
        &mut self,
        ops: &[super::admission::SnapshotTransferOp],
    ) -> Result<Vec<super::admission::KvTransferReceipt>> {
        execute_snapshot_kv_transfers_raw(
            &mut self.coordinator,
            &mut self.ledger,
            &mut self.step_cursor,
            ops,
        )
    }

    /// When HBM free pages are below `needed_pages` and Host DRAM tier is active, demote
    /// unpinned LRU HBM prefix leaves into Exclusive Host DRAM via D2H `KvTransfer` while
    /// keeping their HBM `BlockLease`s pinned until the transfer completes.
    pub(super) fn prepare_hbm_for_pages(&mut self, needed_pages: usize) -> Result<()> {
        if needed_pages == 0 || self.kv_pool.available() >= needed_pages {
            return Ok(());
        }
        if (self.dram_cache.is_none() && self.shared_l2.is_none()) || self.prefix_tree.is_none() {
            return Ok(());
        }
        let deficit = needed_pages.saturating_sub(self.kv_pool.available());
        let victims = self
            .prefix_tree
            .as_ref()
            .map(|tree| tree.evict_lru_victims(deficit))
            .unwrap_or_default();
        if victims.is_empty() {
            return Ok(());
        }
        let mut ops = Vec::with_capacity(victims.len());
        let mut admitted_hashes = Vec::with_capacity(victims.len());
        if let Some(dram) = self.dram_cache.as_mut() {
            for victim in &victims {
                if let Some(&hbm_page_id) = victim.lease.ids().first()
                    && let Some(op) = dram.admit_victim_meta(
                        victim.block_hash,
                        victim.depth_tokens,
                        victim.soft_pinned,
                        hbm_page_id,
                    )
                {
                    ops.push(op);
                    admitted_hashes.push(victim.block_hash);
                }
            }
        }
        if !ops.is_empty()
            && let Err(err) = self.execute_kv_transfer(&ops)
        {
            if let Some(dram) = self.dram_cache.as_mut() {
                for hash in &admitted_hashes {
                    dram.rollback_failed_offload_hash(*hash);
                }
            }
            for victim in &victims {
                for &pid in victim.lease.ids() {
                    let _ = self.ledger.release_shared_ref(pid);
                }
            }
            drop(victims);
            return Err(err);
        }
        for victim in &victims {
            for &pid in victim.lease.ids() {
                self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
            }
        }
        self.prefix_cache_evictions_pages += victims.len() as u64;
        // Dropping `victims` returns the offloaded HBM `BlockLease`s back to `self.kv_pool`
        // strictly after the worker's D2H transfer has completed.
        drop(victims);
        Ok(())
    }

    /// Reload contiguous DRAM-resident prefix blocks immediately following the current HBM
    /// prefix match into HBM (drawing from the 10% Loading Area / free HBM pool) and promote
    /// them into `PrefixTree` before staging prefill.
    #[cfg(test)]
    pub(super) fn reload_dram_prefix_into_hbm(&mut self, prompt_tokens: &[i32]) -> Result<usize> {
        self.reload_dram_prefix_into_hbm_scoped(CacheScope::default(), prompt_tokens)
    }

    pub(super) fn reload_dram_prefix_into_hbm_scoped(
        &mut self,
        cache_scope: CacheScope,
        prompt_tokens: &[i32],
    ) -> Result<usize> {
        if self.multi_tenant_isolation && cache_scope.is_default() {
            return Err(EngineError::Protocol(
                "multi-tenant DRAM reload forbids default namespace 0".to_owned(),
            ));
        }
        if self.dram_cache.is_none() || self.prefix_tree.is_none() || prompt_tokens.len() <= 1 {
            return Ok(0);
        }
        let (block_tokens, hbm_matched_nodes, hbm_matched_tokens) = {
            let tree = self.prefix_tree.as_ref().expect("checked");
            let bt = tree.block_tokens() as usize;
            let max_nodes = (prompt_tokens.len() - 1) / bt;
            let matched_nodes =
                tree.peek_full_prefix_bounded_scoped(cache_scope, prompt_tokens, max_nodes);
            (bt, matched_nodes, matched_nodes * bt)
        };
        let (avail_dram_blocks, swa_skip_replay_blocks) =
            self.dram_cache.as_ref().map_or((0, 0), |d| {
                (
                    d.peek_continuation_blocks_scoped(
                        cache_scope,
                        prompt_tokens,
                        hbm_matched_tokens,
                    ),
                    d.swa_skip_replay_blocks(),
                )
            });
        if avail_dram_blocks == 0 {
            return Ok(0);
        }
        // When DRAM skips SWA, reloading only pays off when the resulting FULL-KV prefix exceeds
        // the trailing SWA replay backoff (otherwise backing off would discard all reloaded pages).
        if swa_skip_replay_blocks > 0
            && hbm_matched_nodes.saturating_add(avail_dram_blocks) <= swa_skip_replay_blocks
        {
            return Ok(0);
        }
        // Pin the existing HBM prefix first so evicting stale HBM leaves to make room for the
        // DRAM continuation can never evict any ancestor of this prompt.
        let base_lease = self
            .prefix_tree
            .as_ref()
            .expect("checked")
            .match_full_prefix_bounded_scoped(cache_scope, prompt_tokens, hbm_matched_nodes);
        let max_reclaimable = self.reclaimable_kv_pages().saturating_sub(1);
        let target_reload = avail_dram_blocks.min(max_reclaimable);
        if target_reload == 0 {
            return Ok(0);
        }
        if self.kv_pool.available() < target_reload {
            self.prepare_hbm_for_pages(target_reload)?;
        }
        let max_reload = target_reload.min(self.kv_pool.available());
        if max_reload == 0 {
            return Ok(0);
        }
        let mut hbm_leases = Vec::with_capacity(max_reload);
        for _ in 0..max_reload {
            if let Some(lease) = self.kv_pool.allocate(1) {
                hbm_leases.push(lease);
            } else {
                break;
            }
        }
        if hbm_leases.is_empty() {
            return Ok(0);
        }
        let taken = self
            .dram_cache
            .as_mut()
            .expect("checked")
            .take_continuation_for_reload_scoped(
                cache_scope,
                prompt_tokens,
                hbm_matched_tokens,
                hbm_leases.len(),
            );
        hbm_leases.truncate(taken.len());
        if taken.is_empty() {
            return Ok(0);
        }
        let dram_slots: Vec<i32> = taken.iter().map(|(_, slot)| *slot).collect();
        let h2d_ops: Vec<KvTransferOp> = hbm_leases
            .iter()
            .zip(taken.iter())
            .map(|(lease, (_, dram_slot_id))| KvTransferOp {
                hbm_page_id: lease.ids()[0],
                dram_slot_id: *dram_slot_id,
                is_h2d: true,
            })
            .collect();
        let start = Instant::now();
        let transfer_res = self.execute_kv_transfer(&h2d_ops);
        self.restore_metrics.dram.record(
            start.elapsed(),
            h2d_ops.len(),
            transfer_res.is_ok().then_some(h2d_ops.len()),
        );
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.release_dram_slots(&dram_slots);
        }
        transfer_res?;

        let reloaded_blocks = hbm_leases.len();
        let reloaded_ids: Vec<i32> = hbm_leases
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        self.ledger
            .sync_allocate_private(0, &reloaded_ids)
            .map_err(ledger_err)?;
        if let Some(tree) = self.prefix_tree.as_ref() {
            let full_len = hbm_matched_tokens + reloaded_blocks * block_tokens;
            let promoted = tree
                .extend_prefix_from_dram(
                    base_lease,
                    &prompt_tokens[hbm_matched_tokens..full_len],
                    hbm_leases,
                    swa_skip_replay_blocks == 0,
                )
                .map_err(|err| EngineError::Protocol(err.to_string()))?;
            let canonical_pages = promoted.block_ids();
            for &old_pid in promoted.replaced_block_ids() {
                self.ledger
                    .release_shared_ref(old_pid)
                    .map_err(ledger_err)?;
            }
            for pid in reloaded_ids {
                if canonical_pages.contains(&pid) && !promoted.has_retained_block(pid) {
                    self.ledger.promote_to_shared(pid, 0).map_err(ledger_err)?;
                } else {
                    self.ledger
                        .cancel_private_page(pid, 0)
                        .map_err(ledger_err)?;
                }
            }
        } else {
            for pid in reloaded_ids {
                self.ledger
                    .cancel_private_page(pid, 0)
                    .map_err(ledger_err)?;
            }
        }
        Ok(reloaded_blocks)
    }

    /// Pre-step DRAM tier maintenance (executed strictly *before* allocating the next
    /// `NormalStep` `step_id` so `KvTransfer` steps stay strictly monotonic in SHM ring slots).
    pub(super) fn prepare_dram_tier_for_step(
        &mut self,
        active: &[ActiveSequence],
        waiting_permitted: &VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        now: Instant,
    ) -> Result<()> {
        if (self.dram_cache.is_none() && self.shared_l2.is_none()) || self.prefix_tree.is_none() {
            return Ok(());
        }
        if waiting_permitted.is_empty() && !self.shared_l2_probed_reqs.is_empty() {
            self.shared_l2_probed_reqs.clear();
        }
        // 1. Demote HBM LRU victims to DRAM if active decode/partial-prefill sequences need new pages.
        let mut needed_hbm_pages = 0usize;
        for seq in active {
            if seq.prefilled_tokens == seq.prompt_tokens.len() {
                let next_pages = (seq.current_seq_len + 1).div_ceil(page_block_tokens);
                needed_hbm_pages += next_pages.saturating_sub(seq.page_ids.len());
            }
        }
        if needed_hbm_pages > 0 {
            self.prepare_hbm_for_pages(needed_hbm_pages)?;
        }
        // 2. If a waiting request is admissible, reload any contiguous DRAM prefix continuation
        //    into HBM (drawing from the 10% Loading Area) and demote victims if needed for its
        //    remaining uncached pages.
        if let Some(sel) = select_next_waiting_candidate(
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
        ) {
            let req_id = waiting_permitted[sel.index].request_id;
            let cache_scope = waiting_permitted[sel.index].cache_scope;
            let prompt = waiting_permitted[sel.index].apc_key_tokens();
            let target_output_len = waiting_permitted[sel.index].target_output_len;
            let _ = self.reload_dram_prefix_into_hbm_scoped(cache_scope, prompt)?;
            let _ = self.pull_shared_l2_prefix_into_hbm_scoped(req_id, cache_scope, prompt)?;
            let (_, _, extra_demand, _) = peek_request_admission_with_mode_scoped(
                cache_scope,
                prompt,
                target_output_len,
                page_block_tokens,
                &self.kv_pool,
                self.prefix_tree.as_ref(),
                self.optimistic_kv_admission,
            );
            let total_needed = needed_hbm_pages.saturating_add(extra_demand);
            if total_needed > 0 {
                self.prepare_hbm_for_pages(total_needed)?;
            }
        }
        Ok(())
    }
}

pub(super) fn execute_snapshot_kv_transfers_raw(
    coordinator: &mut crate::coordinator::WorkerCoordinator,
    ledger: &mut XeLedger,
    step_cursor: &mut u64,
    ops: &[super::admission::SnapshotTransferOp],
) -> Result<Vec<super::admission::KvTransferReceipt>> {
    if ops.is_empty() {
        return Ok(Vec::new());
    }
    let max_ops_per_step = (coordinator.config().geometry.max_step_tokens as usize)
        .min(coordinator.config().geometry.max_seqs as usize)
        .max(1);
    let mut all_receipts = Vec::with_capacity(ops.len());
    for (chunk_idx, chunk) in ops.chunks(max_ops_per_step).enumerate() {
        let base_offset = chunk_idx * max_ops_per_step;
        *step_cursor += 1;
        let transfer_sid = *step_cursor;
        {
            let mut plan = coordinator.plan_slot_mut(transfer_sid)?;
            {
                let token_ids = plan.token_ids_mut()?;
                for (i, op) in chunk.iter().enumerate() {
                    token_ids[i] = op.device_id;
                }
            }
            {
                let positions = plan.positions_mut()?;
                for (i, op) in chunk.iter().enumerate() {
                    positions[i] = op.dram_slot_id;
                }
            }
            {
                let directions = plan.req_slot_ids_mut()?;
                for (i, op) in chunk.iter().enumerate() {
                    directions[i] = op.direction;
                }
            }
            {
                let admissions = plan.admission_ids_mut()?;
                for (i, op) in chunk.iter().enumerate() {
                    admissions[i] = op.admission_id;
                }
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::KvTransfer as u32,
                num_seqs: chunk.len() as u32,
                num_encoder_tokens: chunk.len() as u32,
                encoder_graph_bucket: 0,
                num_decoder_rows: chunk.len() as u32,
                decoder_graph_bucket: 0,
                // Non-zero `num_sample_rows` requests per-op receipt reporting in `StepResultSlot`.
                num_sample_rows: 1,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = ledger.acquire_slot().map_err(ledger_err)?;
        coordinator.publish_step(transfer_sid)?;
        if let Err(err) = coordinator.wait_step_completed(transfer_sid) {
            ledger.quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        let result_slot = coordinator.result_slot(transfer_sid)?;
        let count = result_slot.header()?.num_seq_results as usize;
        let outputs = &result_slot.outputs()?[..count];
        let chunk_receipts = super::admission::decode_kv_transfer_receipts(outputs);
        ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = ledger.finish_slot(token).map_err(ledger_err)?;
        if !super::admission::all_kv_transfer_receipts_ok(chunk, &chunk_receipts) {
            // Stop issuing further chunks on first failed/mismatched chunk and return
            // receipts as-is so callers fail closed into recompute.
            for r in chunk_receipts {
                all_receipts.push(super::admission::KvTransferReceipt {
                    op_index: r.op_index.saturating_add(base_offset as u32),
                    ..r
                });
            }
            return Ok(all_receipts);
        }
        for r in chunk_receipts {
            all_receipts.push(super::admission::KvTransferReceipt {
                op_index: r.op_index + base_offset as u32,
                ..r
            });
        }
    }
    Ok(all_receipts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn restore_time_counts_partial_misses_and_errors() {
        use std::sync::atomic::Ordering::Relaxed;
        let stats = super::RestoreCounters::default();
        stats.record(std::time::Duration::from_nanos(100), 4, Some(2));
        stats.record(std::time::Duration::from_nanos(20), 2, Some(0));
        stats.record(std::time::Duration::from_nanos(3), 2, None);
        assert_eq!(stats.elapsed_ns.load(Relaxed), 123);
        assert_eq!(stats.confirmed_blocks.load(Relaxed), 2);
        assert_eq!(stats.errors.load(Relaxed), 1);
    }

    #[test]
    fn partial_and_full_ring_receipts_only_account_for_enqueued_pages() {
        let pages = [(1, [1; 32], 0u64), (2, [2; 32], 0u64)];
        for backend in ["xcache", "mooncake"] {
            let config = SharedL2Config {
                backend: backend.to_owned(),
                ..Default::default()
            };
            let events = Arc::new(Mutex::new(Vec::new()));
            let output = Arc::clone(&events);
            let sink: xe_kv::KvCacheEventSink = Arc::new(move |event| {
                output.lock().expect("event lock").push(event);
            });
            let mut stats = SharedL2Stats::default();
            for accepted in [0, 1] {
                let queued = &pages[..accepted];
                let published = account_l2_put(&mut stats, queued, config.is_xcache(), Some(&sink));
                assert_eq!(stats.put_blocks, accepted as u64);
                if backend == "xcache" || accepted == 0 {
                    assert!(published.is_empty());
                    assert!(events.lock().expect("event lock").is_empty());
                } else {
                    assert_eq!(published, queued);
                    let events = events.lock().expect("event lock");
                    assert!(
                        matches!(&events[..], [KvCacheEvent::Stored { block_hashes, medium: KvMedium::L2 }]
                        if *block_hashes == vec![xe_kv::kv_hash::external_hash(&pages[0].1)])
                    );
                }
            }
        }
    }
}

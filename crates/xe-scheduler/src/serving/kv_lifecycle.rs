// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! KV page allocation/eviction, APC promotion, and snapshot preemption lifecycle.

use std::collections::VecDeque;

use xe_kv::{
    BlockLease, BlockPool, CacheGroupKind, LedgerCounts, PrefixLease, PrefixTree, XeLedger,
    chained_block_hashes_scoped,
};
use xe_wire::KV_TRANSFER_DIR_D2H;

use super::kv_tiers::execute_snapshot_kv_transfers_raw;
use super::{
    ActiveSequence, DirtyPtSlots, PendingRequest, ServingEngine, ShadowPageTableHandle,
    mark_dirty_pt_range, preempt_active_sequence_for_recompute, select_preemption_victim,
    step_extra_kv_pages_needed,
};
use crate::coordinator::{EngineError, Result, SpeculativeMethod};

pub(super) fn ledger_err(err: xe_kv::LedgerViolation) -> EngineError {
    EngineError::Protocol(format!("XeLedger safety violation: {err}"))
}

pub(super) fn allocate_kv_pages_with_eviction(
    delta: usize,
    req_id: u64,
    kv_pool: &BlockPool,
    prefix_tree: Option<&mut PrefixTree>,
    evictions_pages: &mut u64,
    mut ledger: Option<&mut XeLedger>,
) -> Result<Option<BlockLease>> {
    if kv_pool.available() < delta
        && let Some(tree) = prefix_tree
    {
        let shortfall = delta - kv_pool.available();
        let nodes_needed = shortfall.div_ceil(tree.pages_per_node());
        let victims = tree.evict_lru_victims(nodes_needed);
        let pages_per_node = tree.pages_per_node();
        if let Some(l) = ledger.as_deref_mut() {
            for victim in &victims {
                for &pid in victim.lease.ids() {
                    l.release_shared_ref(pid).map_err(ledger_err)?;
                }
            }
        }
        *evictions_pages += (victims.len() * pages_per_node) as u64;
        drop(victims);
    }
    let Some(lease) = kv_pool.allocate(delta) else {
        return Ok(None);
    };
    if let Some(l) = ledger {
        l.sync_allocate_private(req_id, lease.ids())
            .map_err(ledger_err)?;
    }
    Ok(Some(lease))
}

pub(super) fn rewind_rejected_suffix_pages(
    seq: &mut ActiveSequence,
    verified_len: usize,
    ledger: Option<&mut XeLedger>,
    page_table: &mut ShadowPageTableHandle<'_>,
) -> Result<()> {
    let needed_pages = verified_len.div_ceil(page_table.page_block_tokens());
    if needed_pages >= seq.page_ids.len() {
        return Ok(());
    }
    let slot = seq.slot_lease.id() as usize;
    page_table.clear_suffix(slot, needed_pages, seq.page_ids.len());
    seq.page_ids.truncate(needed_pages);
    let prefix_pages = seq
        .prefix_lease
        .as_ref()
        .map_or(0, |lease| lease.block_ids().len());
    let keep_private = needed_pages.saturating_sub(prefix_pages);
    if let Some(l) = ledger {
        for lease in seq.kv_leases.iter().skip(keep_private) {
            for &pid in lease.ids() {
                l.cancel_private_page(pid, seq.request_id as u64)
                    .map_err(ledger_err)?;
            }
        }
    }
    seq.kv_leases.truncate(keep_private);
    Ok(())
}

/// Promote newly completed full prompt prefix nodes of `active` into `prefix_tree`.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
pub(super) fn promote_completed_prefixes_in_batch(
    active: &mut [ActiveSequence],
    prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut DirtyPtSlots,
) -> Result<()> {
    let _ = promote_completed_prefixes_in_batch_with_l2(
        active,
        prefix_tree,
        has_recurrent_pool,
        hold_incomplete_tail_token,
        pages_per_node,
        max_pages_per_seq,
        ledger,
        shadow_page_table,
        dirty_pt_slots,
        None,
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
pub(super) fn promote_completed_prefixes_in_batch_with_l2(
    active: &mut [ActiveSequence],
    mut prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    mut ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut DirtyPtSlots,
    shared_l2_seed: Option<&str>,
) -> Result<Vec<(i32, [u8; 32], u64)>> {
    let mut newly_promoted_blocks: Vec<(i32, [u8; 32], u64)> = Vec::new();
    for seq in active.iter_mut() {
        if seq.computed_prompt_tokens >= seq.prefilled_tokens {
            continue;
        }
        seq.computed_prompt_tokens = seq.prefilled_tokens;
        let Some(tree) = prefix_tree.as_deref_mut() else {
            continue;
        };
        let node_tokens = tree.block_tokens() as usize;
        let already_promoted_nodes = seq
            .prefix_lease
            .as_ref()
            .map_or(0, PrefixLease::matched_nodes);
        let promotable_prompt_tokens =
            if hold_incomplete_tail_token && seq.computed_prompt_tokens < seq.prompt_tokens.len() {
                seq.computed_prompt_tokens.saturating_sub(1)
            } else {
                seq.computed_prompt_tokens
            };
        let total_completed_nodes = promotable_prompt_tokens / node_tokens;
        if total_completed_nodes <= already_promoted_nodes {
            continue;
        }

        let mut aux_leases = Vec::new();
        let promotable_nodes = if has_recurrent_pool {
            let mut count = 0usize;
            for node_idx in already_promoted_nodes..total_completed_nodes {
                let expected_end = (node_idx + 1) * node_tokens;
                if seq
                    .pending_checkpoints
                    .first()
                    .is_some_and(|(end, _)| *end == expected_end)
                {
                    let (_, ckpt_lease) = seq.pending_checkpoints.remove(0);
                    aux_leases.push(ckpt_lease);
                    count += 1;
                } else {
                    break;
                }
            }
            count
        } else {
            total_completed_nodes - already_promoted_nodes
        };
        if promotable_nodes == 0 {
            continue;
        }

        let promote_pages = promotable_nodes * pages_per_node;
        if seq.kv_leases.len() < promote_pages {
            return Err(EngineError::Protocol(format!(
                "sequence {} holds {} exclusive KV leases, fewer than {} promotable prefix pages",
                seq.request_id,
                seq.kv_leases.len(),
                promote_pages
            )));
        }
        let drained: Vec<BlockLease> = seq.kv_leases.drain(..promote_pages).collect();
        let promoted_private_ids: Vec<i32> = drained
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        let mut node_kv_leases = Vec::with_capacity(promotable_nodes);
        let mut iter = drained.into_iter();
        for _ in 0..promotable_nodes {
            let chunk: Vec<BlockLease> = iter.by_ref().take(pages_per_node).collect();
            let merged = BlockLease::merge(chunk).ok_or_else(|| {
                EngineError::Protocol("failed to merge per-node KV BlockLeases".to_owned())
            })?;
            node_kv_leases.push(merged);
        }

        let start_tokens = already_promoted_nodes * node_tokens;
        let target_tokens = (already_promoted_nodes + promotable_nodes) * node_tokens;
        let existing_lease = seq
            .prefix_lease
            .take()
            .unwrap_or_else(|| tree.match_prefix_bounded_scoped(seq.cache_scope, &[], 0));
        let new_aux = if has_recurrent_pool {
            Some(aux_leases)
        } else {
            None
        };
        let new_prefix_lease = tree
            .extend_prefix_with_aux(
                existing_lease,
                &seq.apc_key_tokens()[start_tokens..target_tokens],
                node_kv_leases,
                new_aux,
            )
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        let canonical_pages = new_prefix_lease.block_ids();
        let already_promoted_pages = already_promoted_nodes * pages_per_node;
        if let Some(l) = ledger.as_deref_mut() {
            for &old_pid in new_prefix_lease.replaced_block_ids() {
                l.release_shared_ref(old_pid).map_err(ledger_err)?;
            }
            for (offset, pid) in promoted_private_ids.into_iter().enumerate() {
                if new_prefix_lease.has_retained_block(pid) {
                    // Sequence-exclusive retained page (concurrently pinned node): stays private
                    // in XeLedger until this sequence retires and drops `prefix_lease`.
                } else if canonical_pages.get(already_promoted_pages + offset) == Some(&pid) {
                    l.promote_to_shared(pid, seq.request_id as u64)
                        .map_err(ledger_err)?;
                } else {
                    // Concurrent duplicate prefix node was deduplicated and dropped back to BlockPool.
                    l.cancel_private_page(pid, seq.request_id as u64)
                        .map_err(ledger_err)?;
                }
            }
        }
        let slot_id = seq.slot_lease.id() as usize;
        let row_base = slot_id * max_pages_per_seq;
        if seq.page_ids[..canonical_pages.len()] != *canonical_pages {
            seq.page_ids[..canonical_pages.len()].copy_from_slice(canonical_pages);
            shadow_page_table[row_base..row_base + canonical_pages.len()]
                .copy_from_slice(canonical_pages);
            mark_dirty_pt_range(dirty_pt_slots, slot_id, 0, canonical_pages.len());
        }
        if let Some(seed) = shared_l2_seed
            && pages_per_node == 1
        {
            let hashes = chained_block_hashes_scoped(
                seed,
                seq.cache_scope,
                &seq.apc_key_tokens()[..target_tokens],
                node_tokens,
            );
            let ns_id = seq.cache_scope.namespace_id();
            for node_idx in already_promoted_nodes..already_promoted_nodes + promotable_nodes {
                if let (Some(&pid), Some(&h)) =
                    (canonical_pages.get(node_idx), hashes.get(node_idx))
                {
                    newly_promoted_blocks.push((pid, h, ns_id));
                }
            }
        }
        seq.prefix_lease = Some(new_prefix_lease);
    }
    Ok(newly_promoted_blocks)
}

impl ServingEngine {
    /// Enable Automatic Prefix Caching (APC) across requests.
    ///
    /// - Pure paged attention (`DeepSeek-V4.1-Flash`): `pages_per_node = 1` (128 tok/node),
    ///   `num_recurrent_checkpoints = 0`.
    /// - Hybrid `GatedDeltaNet` (`Qwen3.5-35B-A3B`): `pages_per_node = 4` (64 tok/node),
    ///   `num_recurrent_checkpoints = 255` (slot IDs `0..=254` in SHM `replay_mask`).
    pub fn enable_prefix_caching(
        &mut self,
        pages_per_node: usize,
        num_recurrent_checkpoints: usize,
    ) -> Result<()> {
        if pages_per_node == 0 {
            return Err(EngineError::Protocol(
                "pages_per_node must be positive".to_owned(),
            ));
        }
        if num_recurrent_checkpoints > 255 {
            return Err(EngineError::Protocol(format!(
                "num_recurrent_checkpoints={num_recurrent_checkpoints} exceeds uint8 SHM limit 255"
            )));
        }
        let page_block_tokens = self.coordinator.config().geometry.page_block_tokens;
        let node_tokens = page_block_tokens
            .checked_mul(pages_per_node as u32)
            .ok_or_else(|| EngineError::Protocol("prefix node_tokens overflow".to_owned()))?;
        let tree = PrefixTree::with_pages_per_node(node_tokens, pages_per_node)
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        tree.set_event_sink(self.prefix_event_sink.clone());
        tree.set_retention_table(self.retention_table.clone());
        tree.set_requires_leaf_aux(num_recurrent_checkpoints > 0);
        self.prefix_tree = Some(tree);
        self.ledger.set_apc_enabled(true);
        self.pages_per_prefix_node = pages_per_node;
        self.recurrent_pool = (num_recurrent_checkpoints > 0)
            .then(|| BlockPool::new(CacheGroupKind::RecurrentState, num_recurrent_checkpoints));
        if num_recurrent_checkpoints > 0 {
            self.snapshot_requires_slot_state = true;
        }
        Ok(())
    }

    /// Snapshot of the live VS-1 [`XeLedger`] physical KV page state counts.
    pub fn ledger_counts(&self) -> LedgerCounts {
        self.ledger.counts()
    }

    /// Ensure enough KV pages (free + evictable APC) exist for the next step across `active`
    /// (both active decodes and in-progress partial prefills). When optimistic KV admission causes
    /// running sequences to outgrow physical KV capacity, preempts LIFO victim sequence(s) back to
    /// the front of `waiting` for seamless recomputation and returns the number of preempted
    /// sequences.
    pub(super) fn reclaim_kv_for_decode_step(
        &mut self,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting: &mut VecDeque<PendingRequest>,
        step_tokens_per_seq: usize,
        max_prefill_tokens_this_step: usize,
    ) -> Result<u64> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
        let mut preempted = 0u64;
        while active.len() > 1 {
            let needed = step_extra_kv_pages_needed(
                active,
                page_block_tokens,
                step_tokens_per_seq,
                max_prefill_tokens_this_step,
            );
            if needed <= self.reclaimable_kv_pages() {
                break;
            }
            let Some(victim_idx) = select_preemption_victim(active) else {
                break;
            };
            let victim_pages = active[victim_idx].page_ids.len();
            let mut retracted = false;
            let slot_state_ready =
                !self.snapshot_requires_slot_state || !self.snapshot_slot_state_slots.is_empty();
            if victim_pages > 0
                && self.snapshot_dram_slots.len() >= victim_pages
                && slot_state_ready
            {
                let start = self.snapshot_dram_slots.len() - victim_pages;
                let reserved_dram: Vec<i32> = self.snapshot_dram_slots.drain(start..).collect();
                let reserved_state = if self.snapshot_requires_slot_state {
                    self.snapshot_slot_state_slots.pop()
                } else {
                    None
                };
                match self.try_retract_active_to_snapshot(
                    victim_idx,
                    active,
                    slot_to_active,
                    reserved_dram.clone(),
                    reserved_state,
                )? {
                    Some(snap) => {
                        self.retracted_snapshots.push_back(snap);
                        retracted = true;
                    }
                    None => {
                        self.snapshot_dram_slots.extend(reserved_dram);
                        if let Some(state_slot) = reserved_state {
                            self.snapshot_slot_state_slots.push(state_slot);
                        }
                    }
                }
            }
            if !retracted {
                let mut page_table = ShadowPageTableHandle::new(
                    &mut self.shadow_page_table,
                    &mut self.dirty_pt_slots,
                    page_block_tokens,
                    max_pages_per_seq,
                    dummy_page,
                );
                preempt_active_sequence_for_recompute(
                    victim_idx,
                    active,
                    slot_to_active,
                    waiting,
                    &mut page_table,
                    Some(&mut self.ledger),
                )?;
                self.admission_headroom.record_preemption();
            }
            preempted += 1;
        }
        Ok(preempted)
    }

    /// Attempt to restore any retracted host snapshots whose HBM pages and request slot now fit,
    /// reclaiming evictable APC pages when needed and falling back deterministically to recompute
    /// (`waiting.push_front`) if no active sequence can free additional pages or if any receipt fails.
    pub(super) fn restore_ready_retracted_snapshots(
        &mut self,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting: &mut VecDeque<PendingRequest>,
    ) -> Result<usize> {
        let mut restored = 0usize;
        while let Some(front) = self.retracted_snapshots.front() {
            if self.slot_pool.available() == 0 {
                break;
            }
            let needed_pages = front.required_hbm_pages();
            if self.kv_pool.available() < needed_pages
                && self.reclaimable_kv_pages() >= needed_pages
            {
                self.prepare_hbm_for_pages(needed_pages)?;
                if self.kv_pool.available() < needed_pages
                    && let Some(tree) = self.prefix_tree.as_mut()
                {
                    let shortfall = needed_pages - self.kv_pool.available();
                    let nodes_needed = shortfall.div_ceil(tree.pages_per_node());
                    let victims = tree.evict_lru_victims(nodes_needed);
                    let pages_per_node = tree.pages_per_node();
                    for victim in &victims {
                        for &pid in victim.lease.ids() {
                            self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
                        }
                    }
                    self.prefix_cache_evictions_pages += (victims.len() * pages_per_node) as u64;
                    drop(victims);
                }
            }
            if self.kv_pool.available() < needed_pages {
                if active.is_empty() {
                    let snap = self.retracted_snapshots.pop_front().expect("checked front");
                    let dram_slots = snap.dram_kv_slots.clone();
                    let state_slot = snap.slot_state_dram_slot;
                    self.snapshot_dram_slots.extend(dram_slots);
                    if let Some(s) = state_slot {
                        self.snapshot_slot_state_slots.push(s);
                    }
                    waiting.push_front(super::admission::fallback_retracted_snapshot_to_recompute(
                        snap,
                    ));
                    continue;
                }
                break;
            }
            let snap = self.retracted_snapshots.pop_front().expect("checked front");
            let dram_slots = snap.dram_kv_slots.clone();
            let state_slot = snap.slot_state_dram_slot;
            let outcome = self.try_restore_retracted_snapshot(snap, active, slot_to_active)?;
            self.snapshot_dram_slots.extend(dram_slots);
            if let Some(s) = state_slot {
                self.snapshot_slot_state_slots.push(s);
            }
            match outcome {
                Ok(_) => restored += 1,
                Err(pending) => waiting.push_front(pending),
            }
        }
        Ok(restored)
    }

    /// Retract `active[victim_idx]` into a zero-recompute host snapshot via worker
    /// `StepOpcode::KvTransfer` receipts; falls back cleanly (returning `Ok(None)`) if any
    /// per-op receipt is non-OK.
    pub(super) fn try_retract_active_to_snapshot(
        &mut self,
        victim_idx: usize,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        dram_kv_slots: Vec<i32>,
        slot_state_dram_slot: Option<i32>,
    ) -> Result<Option<super::admission::RetractedSequenceSnapshot>> {
        let victim = &active[victim_idx];
        if (self.snapshot_requires_slot_state && slot_state_dram_slot.is_none())
            || victim.prefilled_tokens < victim.prompt_tokens.len()
            || victim.computed_prompt_tokens < victim.prompt_tokens.len()
            || dram_kv_slots.len() != victim.page_ids.len()
        {
            return Ok(None);
        }
        let phys_slot = victim.slot_lease.id() as i32;
        let admission_id = victim.slot_lease.admission_id();
        let mut ops =
            Vec::with_capacity(victim.page_ids.len() + usize::from(slot_state_dram_slot.is_some()));
        for (&hbm_page, &dram_slot) in victim.page_ids.iter().zip(dram_kv_slots.iter()) {
            ops.push(super::admission::SnapshotTransferOp {
                device_id: hbm_page,
                dram_slot_id: dram_slot,
                direction: KV_TRANSFER_DIR_D2H,
                admission_id: 0,
            });
        }
        if let Some(state_dram_slot) = slot_state_dram_slot {
            ops.push(super::admission::SnapshotTransferOp {
                device_id: phys_slot,
                dram_slot_id: state_dram_slot,
                direction: xe_wire::KV_TRANSFER_DIR_SLOT_D2H,
                admission_id,
            });
        }
        let receipts = self.execute_snapshot_kv_transfers_with_receipts(&ops)?;
        let geometry = self.coordinator.config().geometry;
        let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
        let mut page_table = ShadowPageTableHandle::new(
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
            geometry.page_block_tokens as usize,
            geometry.max_pages_per_seq as usize,
            dummy_page,
        );
        let mut ctx = super::admission::SnapshotStateContext {
            active,
            slot_to_active,
            page_table: &mut page_table,
            ledger: Some(&mut self.ledger),
        };
        let snap = super::admission::retract_active_sequence_to_snapshot(
            victim_idx,
            &mut ctx,
            dram_kv_slots,
            slot_state_dram_slot,
            |_| Ok(receipts.clone()),
        )?;
        if snap.is_some() {
            self.admission_headroom.record_preemption();
        }
        Ok(snap)
    }

    /// Restore a previously retracted snapshot back into `active` via worker
    /// `StepOpcode::KvTransfer` receipts, failing closed into a recompute `PendingRequest`
    /// if any receipt reports an error or checksum/slot mismatch.
    pub(super) fn try_restore_retracted_snapshot(
        &mut self,
        snapshot: super::admission::RetractedSequenceSnapshot,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
    ) -> Result<std::result::Result<usize, PendingRequest>> {
        if self.snapshot_requires_slot_state && snapshot.slot_state_dram_slot.is_none() {
            return Ok(Err(
                super::admission::fallback_retracted_snapshot_to_recompute(snapshot),
            ));
        }
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
        let dp_width = self.attention_dp_width;

        let mut page_table = ShadowPageTableHandle::new(
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        let coordinator = &mut self.coordinator;
        let step_cursor = &mut self.step_cursor;
        let ledger = &mut self.ledger;
        let mut ctx = super::admission::SnapshotStateContext {
            active,
            slot_to_active,
            page_table: &mut page_table,
            ledger: None,
        };
        let outcome = super::admission::restore_retracted_snapshot(
            snapshot,
            dp_width,
            page_block_tokens,
            &self.kv_pool,
            &self.slot_pool,
            &mut ctx,
            |ops| execute_snapshot_kv_transfers_raw(coordinator, ledger, step_cursor, ops),
        )?;
        if let Ok(active_idx) = outcome {
            let seq = &ctx.active[active_idx];
            let req_id_u64 = seq.request_id as u64;
            for lease in &seq.kv_leases {
                for &pid in lease.ids() {
                    ledger
                        .allocate_private_page(pid, req_id_u64)
                        .map_err(ledger_err)?;
                }
            }
        }
        Ok(outcome)
    }

    /// Attach a shared [`xe_kv::KvRetentionTable`] to both HBM L1 `PrefixTree` and Host DRAM L2
    /// `DramPrefixCache` for Agent branch refcounting and Belady $R$-weighted eviction.
    pub fn set_retention_table(&mut self, retention: Option<xe_kv::SharedKvRetentionTable>) {
        self.retention_table = retention.clone();
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_retention_table(retention.clone());
        }
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.set_retention_table(retention);
        }
    }

    /// Configure conservative SWA-resident LRU capacity on the prefix tree so matches
    /// never stop on a page evicted from the worker's decoupled SWA page pool.
    pub fn set_swa_safe_capacity(&mut self, capacity: Option<usize>) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_swa_safe_capacity(capacity);
        }
    }

    pub fn kv_page_counts(&self) -> (usize, usize) {
        (
            self.kv_pool.capacity(),
            self.coordinator.config().launch.swa_kv_pages,
        )
    }

    pub fn has_prefix_cache(&self) -> bool {
        self.prefix_tree.is_some()
    }

    /// Free physical KV pages plus unpinned `PrefixTree` pages reclaimable via LRU eviction.
    pub fn reclaimable_kv_pages(&self) -> usize {
        let (free, evictable) = self.kv_page_availability();
        free + evictable
    }

    pub(super) fn kv_page_availability(&self) -> (usize, usize) {
        (
            self.kv_pool.available(),
            self.prefix_tree
                .as_ref()
                .map_or(0, PrefixTree::evictable_kv_pages),
        )
    }

    /// Cumulative `(queries_tokens, hits_tokens, evicted_kv_pages)` counters.
    pub fn prefix_cache_counters(&self) -> (u64, u64, u64) {
        (
            self.prefix_cache_queries_tokens,
            self.prefix_cache_hits_tokens,
            self.prefix_cache_evictions_pages,
        )
    }

    /// Snapshot cumulative leaf eviction victim breakdown counters for APC observability.
    pub fn apc_eviction_stats(&self) -> xe_kv::PrefixEvictionStats {
        self.prefix_tree.as_ref().map_or(
            xe_kv::PrefixEvictionStats::default(),
            PrefixTree::eviction_stats,
        )
    }

    /// Snapshot `(used_checkpoints, capacity_checkpoints, internal_reclaims)` for hybrid APC.
    pub fn apc_recurrent_checkpoint_stats(&self) -> (u64, u64, u64) {
        let Some(pool) = self.recurrent_pool.as_ref() else {
            return (0, 0, 0);
        };
        let capacity = pool.capacity() as u64;
        let used = capacity.saturating_sub(pool.available() as u64);
        let reclaims = self
            .prefix_tree
            .as_ref()
            .map_or(0, PrefixTree::internal_aux_reclaims);
        (used, capacity, reclaims)
    }

    pub(super) fn promote_completed_prefixes(
        &mut self,
        active: &mut [ActiveSequence],
        max_pages_per_seq: usize,
    ) -> Result<()> {
        let l2_seed = self
            .shared_l2
            .as_ref()
            .map(|_| self.shared_l2_hash_seed.as_str());
        let newly_promoted = promote_completed_prefixes_in_batch_with_l2(
            active,
            self.prefix_tree.as_mut(),
            self.recurrent_pool.is_some(),
            self.speculative.method == SpeculativeMethod::Mtp,
            self.pages_per_prefix_node,
            max_pages_per_seq,
            Some(&mut self.ledger),
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
            l2_seed,
        )?;
        if !newly_promoted.is_empty() {
            self.publish_shared_l2_blocks(&newly_promoted)?;
        }
        Ok(())
    }
}

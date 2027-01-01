use super::*;

/// RAII handle pinning a matched chain of prefix nodes inside [`PrefixTree`].
///
/// Dropping `PrefixLease` decrements `pin_count` along the ancestor chain without panicking
/// even if a thread unwinds.
pub struct PrefixLease {
    pub(super) tree: Arc<Mutex<PrefixTreeInner>>,
    pub(super) leaf_node: usize,
    pub(super) block_ids: Vec<i32>,
    pub(super) matched_nodes: usize,
    pub(super) matched_tokens: u32,
    pub(super) leaf_aux_id: Option<i32>,
    pub(super) leaf_anchor_block_id: Option<i32>,
    pub(super) retained_blocks: Vec<BlockLease>,
    pub(super) replaced_block_ids: Vec<i32>,
}

impl PrefixLease {
    pub fn block_ids(&self) -> &[i32] {
        &self.block_ids
    }

    /// Node index of the matched prefix leaf in [`PrefixTree`] (`0` if empty).
    ///
    /// Live leases sharing the same non-zero `leaf_node_id` with `!has_retained_blocks()`
    /// pin the same ancestor chain (`pin_count >= 2`), so their `block_ids()` are identical.
    pub fn leaf_node_id(&self) -> usize {
        if self.matched_nodes == 0 {
            0
        } else {
            self.leaf_node
        }
    }

    pub fn matched_nodes(&self) -> usize {
        self.matched_nodes
    }

    pub fn matched_tokens(&self) -> u32 {
        self.matched_tokens
    }

    pub fn leaf_aux_id(&self) -> Option<i32> {
        self.leaf_aux_id
    }

    /// Canonical unified Block-ID of the matched leaf node (`kv_page_ids[0]` of the leaf),
    /// directly resolving to `leaf_aux_id()` in [`PrefixTree::resolve_aux_for_kv_block`].
    pub fn leaf_anchor_block_id(&self) -> Option<i32> {
        self.leaf_anchor_block_id
    }

    /// Shared KV page IDs displaced and dropped back to `BlockPool` during this `extend_prefix*`
    /// call when an unpinned SWA-evicted / full-only node was refreshed with new SWA-resident pages.
    pub fn replaced_block_ids(&self) -> &[i32] {
        &self.replaced_block_ids
    }

    /// Sequence-exclusive KV page IDs held privately on this lease (not promoted into shared tree
    /// state because the matching node was concurrently pinned by another reader).
    pub fn retained_block_ids(&self) -> Vec<i32> {
        self.retained_blocks
            .iter()
            .flat_map(|lease| lease.ids().iter().copied())
            .collect()
    }

    /// Returns `true` if this lease holds any sequence-exclusive private blocks in `retained_blocks`.
    pub fn has_retained_blocks(&self) -> bool {
        !self.retained_blocks.is_empty()
    }

    /// Returns `true` if `page_id` is held exclusively inside `retained_blocks` on this lease.
    pub fn has_retained_block(&self, page_id: i32) -> bool {
        self.retained_blocks
            .iter()
            .any(|lease| lease.ids().contains(&page_id))
    }
}

impl Drop for PrefixLease {
    fn drop(&mut self) {
        if self.leaf_node == 0 {
            return;
        }
        let mut guard = self
            .tree
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.nodes[self.leaf_node].leaf_pin_count =
            guard.nodes[self.leaf_node].leaf_pin_count.saturating_sub(1);
        let mut cursor = self.leaf_node;
        while !guard.nodes[cursor].is_root {
            let tick = guard.next_tick();
            let parent = guard.nodes[cursor].parent;
            guard.unpin_node(cursor);
            guard.nodes[cursor].last_access_tick = tick;
            cursor = parent;
        }
        guard.maybe_prune_empty_scope_root(cursor);
        self.leaf_node = 0;
    }
}

/// Prefill replay schedule computed when admitting a prompt against [`KvCacheManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillSchedule {
    /// Prefix tokens completely skipped (`0..skipped_tokens` are not executed).
    pub skipped_tokens: u32,
    /// Matched prefix tail tokens (`skipped_tokens..matched_tokens`) re-executed with
    /// `replay_mask = 1` to rebuild private `SwaWindow` and `CompressorTail` state.
    pub replay_tokens: u32,
    /// Uncached prompt suffix tokens (`matched_tokens..prompt_len`) executed with `replay_mask = 0`.
    pub fresh_tokens: u32,
    /// Token IDs scheduled for GPU execution (`prompt[skipped_tokens..]`).
    pub scheduled_tokens: Vec<i32>,
    /// Absolute sequence positions for each entry in `scheduled_tokens`.
    pub scheduled_positions: Vec<i32>,
    /// Per-token replay mask (`1` = SWA/Compressor replay only; `0` = write GlobalAndIndex + SWA).
    pub replay_mask: Vec<u8>,
}

/// Composite RAII handle owning every cache resource for one active request:
/// pinned APC prefix blocks, uncached `GlobalAndIndex` tail blocks, private `SwaWindow`
/// ring pages, and private `CompressorTail` state slot.
pub struct RequestKvHandle {
    prefix_tree: PrefixTree,
    global_pool: BlockPool,
    prefix_lease: Option<PrefixLease>,
    tail_global_blocks: Vec<BlockLease>,
    swa_lease: BlockLease,
    compressor_lease: BlockLease,
    block_tokens: u32,
    schedule: PrefillSchedule,
}

impl RequestKvHandle {
    pub fn schedule(&self) -> &PrefillSchedule {
        &self.schedule
    }

    pub fn matched_prefix_tokens(&self) -> u32 {
        self.prefix_lease
            .as_ref()
            .map_or(0, PrefixLease::matched_tokens)
    }

    /// Assemble the complete ordered `GlobalAndIndex` page table (pinned prefix + tail blocks).
    pub fn global_page_table(&self) -> Vec<i32> {
        let prefix_ids = self
            .prefix_lease
            .as_ref()
            .map_or(&[][..], PrefixLease::block_ids);
        let mut table = Vec::with_capacity(prefix_ids.len() + self.tail_global_blocks.len());
        table.extend_from_slice(prefix_ids);
        for block in &self.tail_global_blocks {
            table.extend_from_slice(block.ids());
        }
        table
    }

    /// Physical `SwaWindow` ring page IDs owned exclusively by this request.
    pub fn swa_page_table(&self) -> &[i32] {
        self.swa_lease.ids()
    }

    /// Exclusive `CompressorTail` slot ID for this request.
    pub fn compressor_slot_id(&self) -> i32 {
        self.compressor_lease.ids()[0]
    }

    /// Allocate additional `GlobalAndIndex` tail blocks as decode grows past the current page
    /// boundary, evicting unpinned prefix cache leaves on demand if needed.
    pub fn ensure_capacity_for_seq_len(&mut self, seq_len_tokens: usize) -> Result<(), KvError> {
        let needed_total = seq_len_tokens.div_ceil(self.block_tokens as usize);
        let current_total = self
            .prefix_lease
            .as_ref()
            .map_or(0, |lease| lease.block_ids().len())
            + self.tail_global_blocks.len();
        if needed_total <= current_total {
            return Ok(());
        }
        let missing = needed_total - current_total;
        let allocated = allocate_with_eviction(&self.global_pool, &self.prefix_tree, missing)?;
        self.tail_global_blocks.extend(allocated.split_individual());
        Ok(())
    }

    /// Promote all newly completed full `block_tokens` chunks from `tail_global_blocks` into the
    /// shared [`PrefixTree`] so subsequent requests can match them.
    pub fn commit_completed_blocks(
        &mut self,
        full_sequence_tokens: &[i32],
    ) -> Result<usize, KvError> {
        let block_tokens = self.block_tokens as usize;
        let prefix_blocks = self
            .prefix_lease
            .as_ref()
            .map_or(0, |lease| lease.block_ids().len());
        let total_full_blocks = full_sequence_tokens.len() / block_tokens;
        if total_full_blocks <= prefix_blocks {
            return Ok(0);
        }
        let promotable = (total_full_blocks - prefix_blocks).min(self.tail_global_blocks.len());
        if promotable == 0 {
            return Ok(0);
        }
        let token_start = prefix_blocks * block_tokens;
        let token_end = (prefix_blocks + promotable) * block_tokens;
        let promoted_blocks: Vec<BlockLease> =
            self.tail_global_blocks.drain(..promotable).collect();
        let previous_lease = self
            .prefix_lease
            .take()
            .expect("RequestKvHandle always holds a PrefixLease");
        match self.prefix_tree.extend_prefix(
            previous_lease,
            &full_sequence_tokens[token_start..token_end],
            promoted_blocks,
        ) {
            Ok(updated_lease) => {
                self.prefix_lease = Some(updated_lease);
                Ok(promotable)
            }
            Err(err) => {
                self.prefix_lease = Some(
                    self.prefix_tree
                        .match_prefix(&full_sequence_tokens[..token_start]),
                );
                Err(err)
            }
        }
    }
}

fn allocate_with_eviction(
    global_pool: &BlockPool,
    prefix_tree: &PrefixTree,
    count: usize,
) -> Result<BlockLease, KvError> {
    if let Some(lease) = global_pool.allocate(count) {
        return Ok(lease);
    }
    let available_before = global_pool.available();
    let deficit_pages = count.saturating_sub(available_before);
    let pages_per_node = prefix_tree.pages_per_node();
    let target_nodes = deficit_pages.div_ceil(pages_per_node);
    prefix_tree.evict_lru(target_nodes);
    global_pool
        .allocate(count)
        .ok_or_else(|| KvError::OutOfBlocks {
            kind: CacheGroupKind::GlobalAndIndex,
            requested: count,
            available: global_pool.available(),
        })
}

/// Unified four-group FlatKV allocator + Automatic Prefix Cache manager.
#[derive(Clone)]
pub struct KvCacheManager {
    global_pool: BlockPool,
    swa_pool: BlockPool,
    compressor_pool: BlockPool,
    prefix_tree: PrefixTree,
    block_tokens: u32,
    swa_window: u32,
    swa_pages_per_seq: usize,
}

impl KvCacheManager {
    pub fn new(
        global_blocks: usize,
        swa_blocks: usize,
        compressor_slots: usize,
        block_tokens: u32,
        swa_window: u32,
        swa_pages_per_seq: usize,
    ) -> Result<Self, KvError> {
        if block_tokens == 0 || swa_window == 0 || swa_pages_per_seq == 0 {
            return Err(KvError::InvalidGeometry(
                "block_tokens, swa_window, and swa_pages_per_seq must all be positive".to_owned(),
            ));
        }
        let min_swa_pages = (swa_window as usize).div_ceil(block_tokens as usize);
        if swa_pages_per_seq < min_swa_pages {
            return Err(KvError::InvalidGeometry(format!(
                "swa_pages_per_seq ({swa_pages_per_seq}) < ceil(swa_window / block_tokens) ({min_swa_pages})"
            )));
        }
        Ok(Self {
            global_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, global_blocks),
            swa_pool: BlockPool::new(CacheGroupKind::SwaWindow, swa_blocks),
            compressor_pool: BlockPool::new(CacheGroupKind::CompressorTail, compressor_slots),
            prefix_tree: PrefixTree::new(block_tokens)?,
            block_tokens,
            swa_window,
            swa_pages_per_seq,
        })
    }

    pub fn global_pool(&self) -> &BlockPool {
        &self.global_pool
    }

    pub fn swa_pool(&self) -> &BlockPool {
        &self.swa_pool
    }

    pub fn compressor_pool(&self) -> &BlockPool {
        &self.compressor_pool
    }

    pub fn prefix_tree(&self) -> &PrefixTree {
        &self.prefix_tree
    }

    /// Admit a prompt, matching any cached `GlobalAndIndex` prefix, planning the 128-token
    /// SWA/Compressor bounded replay, and acquiring RAII leases across all four cache groups.
    pub fn admit_request(&self, prompt_tokens: &[i32]) -> Result<RequestKvHandle, KvError> {
        if prompt_tokens.is_empty() {
            return Err(KvError::InvalidGeometry(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        let prefix_lease = self.prefix_tree.match_prefix(prompt_tokens);
        let matched_blocks = prefix_lease.block_ids().len();
        let total_blocks = prompt_tokens.len().div_ceil(self.block_tokens as usize);
        let uncached_blocks = total_blocks.saturating_sub(matched_blocks);

        // When the entire prompt is an exact multiple of `block_tokens` and matched 100% in the
        // prefix tree (`matched_tokens_raw == prompt_tokens.len()`), `swa_window >= 1` guarantees
        // `replay_tokens = matched_tokens_raw.min(swa_window) >= 1` ending at `prompt_len - 1`,
        // so next-token logits and private SWA/Compressor state are produced with `replay_mask = 1`
        // without ever overwriting any shared `GlobalAndIndex` cached page (`fresh_tokens = 0`).
        let matched_tokens_raw = prefix_lease.matched_tokens();
        let (skipped_tokens, replay_tokens) =
            plan_bounded_replay(matched_tokens_raw, self.swa_window);
        let fresh_tokens = prompt_tokens.len() as u32 - matched_tokens_raw;

        let tail_lease = if uncached_blocks > 0 {
            Some(allocate_with_eviction(
                &self.global_pool,
                &self.prefix_tree,
                uncached_blocks,
            )?)
        } else {
            None
        };

        let swa_lease = self
            .swa_pool
            .allocate(self.swa_pages_per_seq)
            .ok_or_else(|| KvError::OutOfBlocks {
                kind: CacheGroupKind::SwaWindow,
                requested: self.swa_pages_per_seq,
                available: self.swa_pool.available(),
            })?;

        let compressor_lease =
            self.compressor_pool
                .allocate(1)
                .ok_or_else(|| KvError::OutOfBlocks {
                    kind: CacheGroupKind::CompressorTail,
                    requested: 1,
                    available: self.compressor_pool.available(),
                })?;

        let scheduled_start = skipped_tokens as usize;
        let scheduled_tokens = prompt_tokens[scheduled_start..].to_vec();
        let scheduled_positions: Vec<i32> =
            (skipped_tokens as i32..prompt_tokens.len() as i32).collect();
        let mut replay_mask = Vec::with_capacity(scheduled_tokens.len());
        replay_mask.resize(replay_tokens as usize, 1u8);
        replay_mask.resize(scheduled_tokens.len(), 0u8);

        let schedule = PrefillSchedule {
            skipped_tokens,
            replay_tokens,
            fresh_tokens,
            scheduled_tokens,
            scheduled_positions,
            replay_mask,
        };

        let tail_global_blocks = tail_lease
            .map(BlockLease::split_individual)
            .unwrap_or_default();

        Ok(RequestKvHandle {
            prefix_tree: self.prefix_tree.clone(),
            global_pool: self.global_pool.clone(),
            prefix_lease: Some(prefix_lease),
            tail_global_blocks,
            swa_lease,
            compressor_lease,
            block_tokens: self.block_tokens,
            schedule,
        })
    }
}

use super::*;

#[test]
fn shared_prefix_reuse_after_eight_divergent_decode_tails() {
    let prompt: Vec<i32> = (0..384).collect();
    for (swa_pages, expected) in [(48, 0), (96, 3)] {
        let tree = PrefixTree::new(128).expect("tree");
        tree.set_swa_safe_capacity(Some(swa_pages - 3 * 8));
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
        let blocks = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
        let shared = tree
            .extend_prefix(tree.match_prefix(&prompt), &prompt, blocks)
            .expect("shared prefix");
        tree.touch_swa_pages(shared.block_ids());
        drop(shared);
        assert_eq!(tree.match_prefix(&prompt).matched_nodes(), 3);

        // Four 128-token decode pages per branch after leaving the shared window.
        let tails: Vec<_> = (0..8 * 4)
            .map(|_| pool.allocate(1).expect("tail"))
            .collect();
        for page in &tails {
            tree.touch_swa_pages(page.ids());
        }
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (expected, expected));
        assert_eq!(tree.match_prefix(&prompt).matched_nodes(), expected);
        assert_eq!(tree.evictable_blocks(), 3);
    }
}

#[test]
fn swa_safe_lru_trims_evicted_terminal_pages_and_restores_pins() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    tree.set_swa_safe_capacity(Some(2));

    let prompt: Vec<i32> = (1..=12).collect(); // 3 blocks of 4 tokens
    let empty = tree.match_prefix(&prompt);
    let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
    let pids: Vec<i32> = blocks.iter().map(|b| b.ids()[0]).collect();
    let lease = tree.extend_prefix(empty, &prompt, blocks).expect("extend");
    assert_eq!(lease.matched_nodes(), 3);
    drop(lease);

    // Touch all 3 pages in order: LRU cap=2 retains [pids[1], pids[2]], evicting pids[0].
    tree.touch_swa_pages(&pids);
    assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (3, 3));
    let full = tree.match_prefix(&prompt);
    assert_eq!(full.matched_nodes(), 3);
    drop(full);

    // Touch 2 unrelated pages: evicts pids[1] and pids[2] from SWA safe LRU.
    tree.touch_swa_pages(&[100, 101]);
    assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (0, 0));
    let trimmed = tree.match_prefix(&prompt);
    assert_eq!(trimmed.matched_nodes(), 0);
    drop(trimmed);
    // Trimmed nodes must not leak pin_count (all 3 remain evictable).
    assert_eq!(tree.evictable_blocks(), 3);

    // Re-touch only pids[1] (middle block): match trims node 2 and stops at node 1.
    tree.touch_swa_pages(&[pids[1]]);
    assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (2, 2));
    let partial = tree.match_prefix(&prompt);
    assert_eq!(partial.matched_nodes(), 2);
    assert_eq!(partial.block_ids(), &pids[..2]);
    assert_eq!(tree.evictable_blocks(), 1); // only node 2 is unpinned
    drop(partial);
    assert_eq!(tree.evictable_blocks(), 3);
}

#[test]
fn swa_safe_lru_refreshes_stale_unpinned_node_on_extend() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    tree.set_swa_safe_capacity(Some(2));

    let prompt: Vec<i32> = (1..=12).collect(); // 3 blocks of 4 tokens
    let empty = tree.match_prefix(&prompt);
    let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
    let old_pids: Vec<i32> = blocks.iter().map(|b| b.ids()[0]).collect();
    let lease = tree.extend_prefix(empty, &prompt, blocks).expect("extend");
    drop(lease);

    // Evict all 3 pages from SWA safe LRU while leaving them in the prefix tree.
    tree.touch_swa_pages(&[100, 101]);
    let trimmed = tree.match_prefix(&prompt);
    assert_eq!(trimmed.matched_nodes(), 0);

    // Re-prefill chunk 1 (first 2 blocks) into fresh physical pages.
    let new_blocks: Vec<BlockLease> = (0..2)
        .map(|_| pool.allocate(1).expect("new block"))
        .collect();
    let new_pids: Vec<i32> = new_blocks.iter().map(|b| b.ids()[0]).collect();
    assert_ne!(new_pids, old_pids[..2]);
    tree.touch_swa_pages(&new_pids);

    let refreshed = tree
        .extend_prefix(trimmed, &prompt[..8], new_blocks)
        .expect("refresh extend");
    assert_eq!(refreshed.matched_nodes(), 2);
    // Must keep the newly written SWA-resident pages, not swap back to old SWA-evicted pages.
    assert_eq!(refreshed.block_ids(), &new_pids);
    assert_eq!(refreshed.replaced_block_ids(), &old_pids[..2]);
    assert!(refreshed.retained_block_ids().is_empty());
    // Old 2 pages were dropped back to the pool; tree still holds 3 nodes total (new0, new1, old2).
    assert_eq!(pool.available(), 16 - 3);
    drop(refreshed);

    // Subsequent match sees the refreshed SWA-resident prefix up to node 2 (node 3 still stale).
    let after = tree.match_prefix(&prompt);
    assert_eq!(after.matched_nodes(), 2);
    assert_eq!(after.block_ids(), &new_pids);
    drop(after);
    assert_eq!(tree.evictable_blocks(), 3);
}

#[test]
fn swa_safe_lru_keeps_exclusive_lease_when_evicted_node_is_pinned() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    tree.set_swa_safe_capacity(Some(2));

    let prompt: Vec<i32> = (1..=8).collect(); // 2 blocks of 4 tokens
    let empty = tree.match_prefix(&prompt);
    let blocks_a: Vec<BlockLease> = (0..2).map(|_| pool.allocate(1).expect("a")).collect();
    let pids_a: Vec<i32> = blocks_a.iter().map(|b| b.ids()[0]).collect();
    let lease_a = tree
        .extend_prefix(empty, &prompt, blocks_a)
        .expect("extend a");

    // Request A remains active (pin_count == 1) while its SWA pages are evicted.
    tree.touch_swa_pages(&[100, 101]);
    let trimmed_b = tree.match_prefix(&prompt[..4]);
    assert_eq!(trimmed_b.matched_nodes(), 0);

    let blocks_b: Vec<BlockLease> = (0..1).map(|_| pool.allocate(1).expect("b")).collect();
    let pids_b: Vec<i32> = blocks_b.iter().map(|b| b.ids()[0]).collect();
    assert_ne!(pids_b[0], pids_a[0]);
    tree.touch_swa_pages(&pids_b);

    let lease_b = tree
        .extend_prefix(trimmed_b, &prompt[..4], blocks_b)
        .expect("extend b");
    assert_eq!(lease_b.matched_nodes(), 1);
    // Must retain Request B's SWA-resident page, NOT swap onto Request A's SWA-evicted page.
    assert_eq!(lease_b.block_ids(), &pids_b);
    assert!(lease_b.replaced_block_ids().is_empty());
    assert_eq!(lease_b.retained_block_ids(), pids_b);
    assert_eq!(pool.available(), 16 - 3);

    // Dropping lease_b returns its exclusive retained block immediately while lease_a stays valid.
    drop(lease_b);
    assert_eq!(pool.available(), 16 - 2);
    assert_eq!(lease_a.block_ids(), &pids_a);
    drop(lease_a);
    assert_eq!(tree.evictable_blocks(), 2);
}

#[test]
fn soft_pin_evicts_ephemeral_leaves_before_shared_roots() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    tree.set_soft_pin_max_depth_tokens(4);

    // Insert a shallow shared root A (depth 4 <= 4) FIRST (older tick).
    let root_a = [1, 2, 3, 4];
    let lease_a = tree
        .extend_prefix(
            tree.match_prefix(&root_a),
            &root_a,
            vec![pool.allocate(1).expect("a")],
        )
        .expect("extend a");
    drop(lease_a);

    // Insert a deeper ephemeral chain B1 -> B2 (depth 8 > 4) SECOND (newer tick).
    let deep_b = [10, 11, 12, 13, 14, 15, 16, 17];
    let lease_b = tree
        .extend_prefix(
            tree.match_prefix(&deep_b),
            &deep_b,
            vec![pool.allocate(1).expect("b1"), pool.allocate(1).expect("b2")],
        )
        .expect("extend b");
    drop(lease_b);

    // Evict 1 leaf -> MUST evict newer deep ephemeral leaf B2, preserving older root A!
    let victims = tree.evict_lru_victims(1);
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].token_path, deep_b);
    assert!(!victims[0].soft_pinned);
    assert_eq!(victims[0].depth_tokens, 8);
    assert_eq!(tree.match_prefix(&root_a).matched_nodes(), 1);
}

#[test]
fn dram_full_only_nodes_back_off_one_swa_replay_block() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    tree.set_swa_branch_replay_blocks(1);

    // Attach 3 DRAM-reloaded FULL-only blocks (swa_valid = false).
    let prompt: Vec<i32> = (1..=12).collect();
    let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("b")).collect();
    let base = tree.match_full_prefix_bounded(&prompt, 0);
    let lease = tree
        .extend_prefix_from_dram(base, &prompt, blocks, false)
        .expect("dram extend");
    assert_eq!(lease.matched_nodes(), 3);
    drop(lease);

    // Full peek sees all 3 MLA blocks, while SWA-gated peek/match backs off 1 replay block -> 2.
    assert_eq!(tree.peek_full_prefix_bounded(&prompt, 3), 3);
    assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (2, 2));
    let matched = tree.match_prefix_bounded(&prompt, 3);
    assert_eq!(matched.matched_nodes(), 2);
    drop(matched);

    // Once the trailing block is computed freshly with swa_valid = true, exact L1 SWA hit returns 3!
    let base2 = tree.match_full_prefix_bounded(&prompt, 2);
    let refreshed = tree
        .extend_prefix(
            base2,
            &prompt[8..12],
            vec![pool.allocate(1).expect("fresh")],
        )
        .expect("refresh trailing");
    assert_eq!(refreshed.matched_nodes(), 3);
    drop(refreshed);
    assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (3, 3));
}

#[test]
fn belady_retention_evicts_compacted_branch_before_live_branch() {
    use crate::retention::{KvRetentionOp, KvRetentionTable};

    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::with_pages_per_node_and_seed(4, 1, "42").expect("tree");
    let ret = KvRetentionTable::new_shared();
    tree.set_retention_table(Some(Arc::clone(&ret)));

    // Insert older live branch A (tokens 1..=4), then newer branch B (tokens 10..=13).
    let live_a = vec![1, 2, 3, 4];
    let compacted_b = vec![10, 11, 12, 13];
    let l_a = tree
        .extend_prefix(
            tree.match_prefix(&live_a),
            &live_a,
            vec![pool.allocate(1).expect("a")],
        )
        .expect("ext a");
    drop(l_a);
    let l_b = tree
        .extend_prefix(
            tree.match_prefix(&compacted_b),
            &compacted_b,
            vec![pool.allocate(1).expect("b")],
        )
        .expect("ext b");
    drop(l_b);

    // Compute external hash for live_a and acquire branch refcount R=1; compacted_b has R=0.
    let seed = kv_hash::none_hash_for_seed("42");
    let h_a = hash_key_u64(&kv_hash::block_hash(&seed, &live_a));
    let h_b = hash_key_u64(&kv_hash::block_hash(&seed, &compacted_b));
    {
        let mut rt = ret.lock().expect("lock");
        rt.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "sess:live".to_owned(),
                block_hashes: vec![h_a],
                ttl_ms: 60_000,
            },
            now_unix_ms(),
        );
        rt.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "sess:compacted".to_owned(),
                block_hashes: vec![h_b],
                ttl_ms: 60_000,
            },
            now_unix_ms(),
        );
        // Simulate compaction releasing branch B back to R=0.
        rt.apply(
            KvRetentionOp::BranchRelease {
                branch_id: "sess:compacted".to_owned(),
                block_hashes: vec![h_b],
            },
            now_unix_ms(),
        );
    }

    // Evict 1 leaf -> MUST evict newer compacted_b (R=0) before older live_a (R=1)!
    let victims = tree.evict_lru_victims(1);
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].token_path, compacted_b);
    assert_eq!(tree.match_prefix(&live_a).matched_nodes(), 1);
}

#[test]
fn reclaim_internal_aux_leases_protects_leaves_branches_and_leaf_pins() {
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
    let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 32);
    let tree = PrefixTree::new(4).expect("valid tree");
    tree.set_requires_leaf_aux(true);

    // Build a 10-node linear chain N1..N10, then fork at N3 with branch B4.
    let mut chain_a = Vec::new();
    for i in 0..10i32 {
        chain_a.extend_from_slice(&[100 + i, 200 + i, 300 + i, 400 + i]);
    }
    let kv_a: Vec<BlockLease> = (0..10).map(|_| kv_pool.allocate(1).expect("kv")).collect();
    let aux_a: Vec<BlockLease> = (0..10)
        .map(|_| aux_pool.allocate(1).expect("aux"))
        .collect();
    let lease_a = tree
        .extend_prefix_with_aux(tree.match_prefix(&[]), &chain_a, kv_a, Some(aux_a))
        .expect("extend chain_a");
    assert_eq!(lease_a.matched_nodes(), 10);
    assert_eq!(tree.active_aux_count(), 10);

    // Fork at N3 (12 tokens) -> marks N3 `was_branch = true`.
    let mut fork_b = chain_a[..12].to_vec();
    fork_b.extend_from_slice(&[901, 902, 903, 904]);
    let base_b = tree.match_prefix(&fork_b);
    assert_eq!(base_b.matched_nodes(), 3);
    let lease_b = tree
        .extend_prefix_with_aux(
            base_b,
            &fork_b[12..],
            vec![kv_pool.allocate(1).expect("kv b")],
            Some(vec![aux_pool.allocate(1).expect("aux b")]),
        )
        .expect("extend fork_b");
    assert_eq!(tree.active_aux_count(), 11);

    // Hold a leaf pin on N5 while dropping lease_a and lease_b.
    let pin_n5 = tree.match_prefix_bounded(&chain_a, 5);
    assert_eq!(pin_n5.matched_nodes(), 5);
    drop(lease_a);
    drop(lease_b);

    // Protected nodes out of 11:
    //   - N3 (branch fork point: children.len() == 2, was_branch == true)
    //   - N5 (leaf_pin_count == 1)
    //   - N10 (leaf of chain_a)
    //   - B4 (leaf of fork_b)
    // Reclaimable linear internal nodes: N1, N2, N4, N6, N7, N8, N9 (7 total).
    let reclaimed = tree.reclaim_internal_aux_leases(100);
    assert_eq!(reclaimed, 7);
    assert_eq!(tree.internal_aux_reclaims(), 7);
    assert_eq!(tree.active_aux_count(), 4);
    assert_eq!(tree.cached_blocks(), 11); // Zero KV pages evicted!
    assert_eq!(aux_pool.available(), 32 - 4);

    // Full chain_a (N10), fork_b (B4), N3 branch, and N5 leaf-pin ALL still hit with live aux!
    let m_a = tree.match_prefix(&chain_a);
    assert_eq!(m_a.matched_nodes(), 10);
    assert!(m_a.leaf_aux_id().is_some());
    let m_b = tree.match_prefix(&fork_b);
    assert_eq!(m_b.matched_nodes(), 4);
    assert!(m_b.leaf_aux_id().is_some());
    let m_n3 = tree.match_prefix_bounded(&chain_a, 3);
    assert_eq!(m_n3.matched_nodes(), 3);
    assert!(m_n3.leaf_aux_id().is_some());
    drop(m_a);
    drop(m_b);
    drop(m_n3);
    drop(pin_n5);

    // Once pin_n5 is dropped, N5 becomes reclaimable (leaving N3 branch + N10 leaf + B4 leaf).
    assert_eq!(tree.reclaim_internal_aux_leases(10), 1);
    assert_eq!(tree.active_aux_count(), 3);
}

#[test]
fn match_prefix_rolls_back_to_deepest_live_aux_and_heals_on_fork_extend() {
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
    let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 32);
    let tree = PrefixTree::new(4).expect("valid tree");
    tree.set_requires_leaf_aux(true);

    // Insert 10-node linear chain N1..N10.
    let mut chain = Vec::new();
    for i in 0..10i32 {
        chain.extend_from_slice(&[10 + i, 20 + i, 30 + i, 40 + i]);
    }
    let kv: Vec<BlockLease> = (0..10).map(|_| kv_pool.allocate(1).expect("kv")).collect();
    let aux: Vec<BlockLease> = (0..10)
        .map(|_| aux_pool.allocate(1).expect("aux"))
        .collect();
    let lease = tree
        .extend_prefix_with_aux(tree.match_prefix(&[]), &chain, kv, Some(aux))
        .expect("extend");
    let n10_aux = lease.leaf_aux_id().expect("n10 aux");
    drop(lease);

    // Reclaim 8 non-anchor linear internal nodes (N1..N7 and N9).
    // Sparse anchor N8 (depth_blocks % 8 == 0) and leaf N10 must survive!
    let reclaimed = tree.reclaim_internal_aux_leases(8);
    assert_eq!(reclaimed, 8);
    assert_eq!(tree.active_aux_count(), 2);

    // 1. Full continuation N1..N10 still hits all 10 nodes!
    assert_eq!(tree.peek_prefix_bounded(&chain, 10), (10, 10));
    let full = tree.match_prefix(&chain);
    assert_eq!(full.matched_nodes(), 10);
    assert_eq!(full.leaf_aux_id(), Some(n10_aux));
    drop(full);

    // 2. Prefix ending at N9 (whose aux was reclaimed) rolls back cleanly to sparse anchor N8!
    assert_eq!(tree.peek_prefix_bounded(&chain, 9), (8, 8));
    let at_n9 = tree.match_prefix_bounded(&chain, 9);
    assert_eq!(at_n9.matched_nodes(), 8);
    let n8_anchor = at_n9.leaf_anchor_block_id().expect("n8 anchor");
    let n8_aux = at_n9.leaf_aux_id().expect("n8 aux");
    assert_eq!(tree.resolve_aux_for_kv_block(n8_anchor), Some(n8_aux));

    // 3. Prefix ending at N5 (before sparse anchor N8) rolls back cleanly to 0 (cold fallback)!
    assert_eq!(tree.peek_prefix_bounded(&chain, 5), (0, 0));
    let at_n5 = tree.match_prefix_bounded(&chain, 5);
    assert_eq!(at_n5.matched_nodes(), 0);
    assert!(at_n5.leaf_aux_id().is_none());
    drop(at_n5);

    // 4. Fork from N8 across existing N9 (recomputed) + new child N10_B:
    //    must heal N9's aux_lease onto N9's existing canonical KV page and protect N9 as branch!
    let mut fork_ext = chain[32..36].to_vec(); // N9 tokens
    fork_ext.extend_from_slice(&[777, 778, 779, 780]); // N10_B tokens
    let healed_aux = aux_pool.allocate(1).expect("heal aux");
    let healed_slot = healed_aux.ids()[0];
    let fork_leaf_aux = aux_pool.allocate(1).expect("fork leaf aux");
    let extended = tree
        .extend_prefix_with_aux(
            at_n9,
            &fork_ext,
            vec![
                kv_pool.allocate(1).expect("dup n9 kv"),
                kv_pool.allocate(1).expect("new n10b kv"),
            ],
            Some(vec![healed_aux, fork_leaf_aux]),
        )
        .expect("heal and extend fork");
    assert_eq!(extended.matched_nodes(), 10);
    drop(extended);

    // Verify N9 is now directly matchable with `healed_slot` AND protected from reclamation!
    let check_n9 = tree.match_prefix_bounded(&chain, 9);
    assert_eq!(check_n9.matched_nodes(), 9);
    assert_eq!(check_n9.leaf_aux_id(), Some(healed_slot));
    let n9_anchor = check_n9.leaf_anchor_block_id().expect("n9 anchor");
    assert_eq!(tree.resolve_aux_for_kv_block(n9_anchor), Some(healed_slot));
    drop(check_n9);

    // Reclaiming again can reclaim N8 (linear internal) but MUST NOT reclaim N9 (branch) or leaves!
    assert_eq!(tree.reclaim_internal_aux_leases(10), 1);
    assert_eq!(tree.active_aux_count(), 3); // N9 (branch), N10 (leaf), N10_B (leaf)
}

#[test]
fn reclaim_internal_aux_leases_supports_multi_agent_exceeding_checkpoint_pool() {
    // 4 independent 16-node agents (64 total nodes) sharing only 16 recurrent checkpoints:
    // without internal aux reclamation, 64 nodes would thrash and destroy agent tails;
    // with reclamation, all 4 agents complete and re-hit 100% of their 16-node prefixes
    // with ZERO destructive leaf KV evictions!
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 128);
    let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 16);
    let tree = PrefixTree::new(4).expect("valid tree");
    tree.set_requires_leaf_aux(true);

    let agents: Vec<Vec<i32>> = (0..4i32)
        .map(|a| {
            (0..16i32)
                .flat_map(|n| {
                    [
                        a * 1000 + n * 4,
                        a * 1000 + n * 4 + 1,
                        a * 1000 + n * 4 + 2,
                        a * 1000 + n * 4 + 3,
                    ]
                })
                .collect()
        })
        .collect();

    // Simulate chunked prefill (4 nodes/chunk) sequentially across 4 independent agents.
    for agent_tokens in &agents {
        let mut lease = tree.match_prefix(&[]);
        for chunk_idx in 0..4usize {
            let mut kv_leases = Vec::new();
            let mut aux_leases = Vec::new();
            for _ in 0..4 {
                if aux_pool.available() == 0 {
                    let got = tree.reclaim_internal_aux_leases(1);
                    assert!(
                        got > 0,
                        "expected linear internal aux reclaim without KV eviction"
                    );
                }
                kv_leases.push(kv_pool.allocate(1).expect("kv"));
                aux_leases.push(aux_pool.allocate(1).expect("aux"));
            }
            let start = chunk_idx * 16;
            let end = start + 16;
            lease = tree
                .extend_prefix_with_aux(
                    lease,
                    &agent_tokens[start..end],
                    kv_leases,
                    Some(aux_leases),
                )
                .expect("extend chunk");
        }
        drop(lease);
    }

    // All 64 KV nodes survived intact, while active checkpoints <= 16!
    assert_eq!(tree.cached_blocks(), 64);
    assert!(tree.active_aux_count() <= 16);
    assert!(tree.internal_aux_reclaims() >= 48);

    // Round 2: EVERY SINGLE AGENT hits 100% (16/16 nodes) with a valid tail checkpoint!
    for agent_tokens in &agents {
        let m = tree.match_prefix(agent_tokens);
        assert_eq!(m.matched_nodes(), 16);
        let anchor = m.leaf_anchor_block_id().expect("leaf anchor");
        let slot = m.leaf_aux_id().expect("leaf aux");
        assert_eq!(tree.resolve_aux_for_kv_block(anchor), Some(slot));
    }
}

#[test]
fn reclaim_internal_aux_leases_concurrent_interleaved_agents_and_fork_recovery() {
    use std::collections::{HashMap, HashSet};

    // 4 concurrent agents hold live PrefixLeases simultaneously while extending
    // round-robin chunk-by-chunk across 64 total nodes using only 16 aux slots.
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 128);
    let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 16);
    let tree = PrefixTree::new(4).expect("valid tree");
    tree.set_requires_leaf_aux(true);

    let agents: Vec<Vec<i32>> = (0..4i32)
        .map(|a| {
            (0..16i32)
                .flat_map(|n| {
                    [
                        a * 1000 + n * 4,
                        a * 1000 + n * 4 + 1,
                        a * 1000 + n * 4 + 2,
                        a * 1000 + n * 4 + 3,
                    ]
                })
                .collect()
        })
        .collect();

    let mut leases: Vec<PrefixLease> = (0..4).map(|_| tree.match_prefix(&[])).collect();
    let mut last_owner_by_slot: HashMap<i32, usize> = HashMap::new();
    let mut cross_agent_recycles = 0usize;

    for chunk_idx in 0..4usize {
        for agent_idx in 0..4usize {
            let mut kv_leases = Vec::new();
            let mut aux_leases = Vec::new();
            for _ in 0..4 {
                if aux_pool.available() == 0 {
                    let got = tree.reclaim_internal_aux_leases(1);
                    assert!(
                        got > 0,
                        "expected linear internal aux reclaim under concurrent pressure"
                    );
                }
                let kv = kv_pool.allocate(1).expect("kv");
                let aux = aux_pool.allocate(1).expect("aux");
                let slot = aux.ids()[0];
                if let Some(&prev_owner) = last_owner_by_slot.get(&slot) {
                    if prev_owner != agent_idx {
                        cross_agent_recycles += 1;
                    }
                }
                last_owner_by_slot.insert(slot, agent_idx);
                kv_leases.push(kv);
                aux_leases.push(aux);
            }
            let start = chunk_idx * 16;
            let end = start + 16;
            let prev = std::mem::replace(&mut leases[agent_idx], tree.match_prefix(&[]));
            leases[agent_idx] = tree
                .extend_prefix_with_aux(
                    prev,
                    &agents[agent_idx][start..end],
                    kv_leases,
                    Some(aux_leases),
                )
                .expect("extend interleaved chunk");

            // Continuous invariant check: active aux pool bounded, and all active leases
            // retain distinct, valid leaf_aux_id <-> KV anchor mappings.
            assert!(tree.active_aux_count() <= 16);
            let mut live_leaf_slots = HashSet::new();
            for live_lease in &leases {
                if live_lease.matched_nodes() > 0 {
                    let anchor = live_lease.leaf_anchor_block_id().expect("live anchor");
                    let slot = live_lease.leaf_aux_id().expect("live leaf aux");
                    assert_eq!(tree.resolve_aux_for_kv_block(anchor), Some(slot));
                    assert!(
                        live_leaf_slots.insert(slot),
                        "concurrent agents must never alias live leaf aux slots"
                    );
                }
            }
        }
    }

    assert!(
        cross_agent_recycles > 0,
        "expected reclaimed internal aux slots to recycle across distinct concurrent agents"
    );
    assert_eq!(tree.cached_blocks(), 64);

    // While all 4 agents STILL hold active leases, a 5th concurrent agent forks from
    // Agent 0 at node 10 (an internal node whose aux_lease was reclaimed under pressure).
    // It must roll back to Agent 0's deepest surviving ancestor, recompute through node 10,
    // heal node 10's aux_lease onto its existing canonical KV page, and branch cleanly.
    let mut fork_tokens = agents[0][..40].to_vec(); // 10 nodes of Agent 0
    fork_tokens.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);
    let base_fork = tree.match_prefix(&fork_tokens);
    let rolled_back_nodes = base_fork.matched_nodes();
    assert!(
        rolled_back_nodes < 10,
        "expected node 10 aux to be reclaimed under 16-slot pressure, got matched={rolled_back_nodes}"
    );
    if rolled_back_nodes > 0 {
        let anc = base_fork.leaf_anchor_block_id().expect("ancestor anchor");
        let slot = base_fork.leaf_aux_id().expect("ancestor aux");
        assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
    }

    let remaining_nodes = 12 - rolled_back_nodes;
    let mut fork_kv = Vec::new();
    let mut fork_aux = Vec::new();
    for _ in 0..remaining_nodes {
        if aux_pool.available() == 0 {
            let got = tree.reclaim_internal_aux_leases(1);
            assert!(got > 0, "expected reclaim to make room for concurrent fork");
        }
        fork_kv.push(kv_pool.allocate(1).expect("fork kv"));
        fork_aux.push(aux_pool.allocate(1).expect("fork aux"));
    }
    let healed_branch_slot = fork_aux[10 - rolled_back_nodes - 1].ids()[0];
    let fork_lease = tree
        .extend_prefix_with_aux(
            base_fork,
            &fork_tokens[rolled_back_nodes * 4..],
            fork_kv,
            Some(fork_aux),
        )
        .expect("extend concurrent fork");
    assert_eq!(fork_lease.matched_nodes(), 12);

    // All 5 active leases (4 original agents + 1 concurrent fork) hold 5 distinct live leaf slots!
    let mut all_five = HashSet::new();
    for l in leases.iter().chain(std::iter::once(&fork_lease)) {
        let anc = l.leaf_anchor_block_id().expect("anchor");
        let slot = l.leaf_aux_id().expect("aux");
        assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
        assert!(all_five.insert(slot));
    }
    assert_eq!(all_five.len(), 5);
    assert_eq!(tree.cached_blocks(), 66); // 64 original + 2 new fork KV blocks, 0 evicted!

    drop(leases);
    drop(fork_lease);

    // Aggressive reclamation after all leases drop must preserve all 5 leaves + healed branch N10!
    let _ = tree.reclaim_internal_aux_leases(100);
    assert_eq!(tree.cached_blocks(), 66);

    let check_branch = tree.match_prefix_bounded(&agents[0], 10);
    assert_eq!(check_branch.matched_nodes(), 10);
    assert_eq!(check_branch.leaf_aux_id(), Some(healed_branch_slot));
    assert_eq!(
        tree.resolve_aux_for_kv_block(check_branch.leaf_anchor_block_id().expect("n10 anchor")),
        Some(healed_branch_slot)
    );
    drop(check_branch);

    let mut post_reclaim_leaf_slots = HashSet::new();
    for (idx, tok) in agents
        .iter()
        .chain(std::iter::once(&fork_tokens))
        .enumerate()
    {
        let expected_nodes = if idx < 4 { 16 } else { 12 };
        let m = tree.match_prefix(tok);
        assert_eq!(m.matched_nodes(), expected_nodes);
        let anc = m.leaf_anchor_block_id().expect("post-reclaim anchor");
        let slot = m.leaf_aux_id().expect("post-reclaim aux");
        assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
        assert!(post_reclaim_leaf_slots.insert(slot));
    }
    assert_eq!(post_reclaim_leaf_slots.len(), 5);
}

#[test]
fn eviction_policies_differentiate_stale_hit_leaves_vs_fresh_active_tails() {
    // Construct identical hot-cache state under LegacySoftPin, RecencySoftPin, and StrictLru:
    //   1. Shallow root R (depth 4 <= soft_pin=4, oldest tick)
    //   2. Stale finished deep chain S (depth 8 > 4, hit_count=1 from an old session)
    //   3. Fresh active agent deep chain A (depth 8 > 4, hit_count=0, brand-new tick)
    let shallow_root = [1, 2, 3, 4];
    let stale_chain = [10, 11, 12, 13, 14, 15, 16, 17];
    let active_chain = [20, 21, 22, 23, 24, 25, 26, 27];

    let run_case = |policy: PrefixEvictionPolicy| -> (Vec<i32>, PrefixEvictionStats) {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_soft_pin_max_depth_tokens(4);
        tree.set_eviction_policy(policy);

        let l_r = tree
            .extend_prefix(
                tree.match_prefix(&shallow_root),
                &shallow_root,
                vec![pool.allocate(1).expect("r")],
            )
            .expect("root");
        drop(l_r);

        let l_s = tree
            .extend_prefix(
                tree.match_prefix(&stale_chain),
                &stale_chain,
                vec![pool.allocate(1).expect("s1"), pool.allocate(1).expect("s2")],
            )
            .expect("stale");
        drop(l_s);
        // Simulate old session receiving 1 reuse hit (`hit_count = 1`) before finishing.
        let hit_s = tree.match_prefix(&stale_chain);
        assert_eq!(hit_s.matched_nodes(), 2);
        drop(hit_s);

        // Brand-new active agent leaf (`hit_count = 0`, newest `last_access_tick`).
        let l_a = tree
            .extend_prefix(
                tree.match_prefix(&active_chain),
                &active_chain,
                vec![pool.allocate(1).expect("a1"), pool.allocate(1).expect("a2")],
            )
            .expect("active");
        drop(l_a);

        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        (victims[0].token_path.clone(), tree.eviction_stats())
    };

    // LegacySoftPin: stale hit>0 leaf stays soft-pinned, so the brand-new active leaf is mis-evicted!
    let (v_legacy, st_legacy) = run_case(PrefixEvictionPolicy::LegacySoftPin);
    assert_eq!(v_legacy, active_chain);
    assert_eq!(st_legacy.unhit_leaves, 1);
    assert_eq!(st_legacy.reused_leaves, 0);
    assert_eq!(st_legacy.soft_pinned_leaves, 0);

    // RecencySoftPin: protects shallow root R, evicts stale deep hit>0 leaf S, spares active leaf A!
    let (v_recency, st_recency) = run_case(PrefixEvictionPolicy::RecencySoftPin);
    assert_eq!(v_recency, stale_chain);
    assert_eq!(st_recency.unhit_leaves, 0);
    assert_eq!(st_recency.reused_leaves, 1);
    assert_eq!(st_recency.soft_pinned_leaves, 0);

    // StrictLru: evicts oldest leaf regardless of depth -> shallow root R is evicted first.
    let (v_lru, st_lru) = run_case(PrefixEvictionPolicy::StrictLru);
    assert_eq!(v_lru, shallow_root);
    assert_eq!(st_lru.unhit_leaves, 1);
    assert_eq!(st_lru.soft_pinned_leaves, 0);
}

#[test]
fn retention_table_attached_never_inverts_eviction_to_mru() {
    let retention = crate::KvRetentionTable::new_shared();
    {
        let mut rt = retention.lock().unwrap_or_else(|p| p.into_inner());
        for _ in 0..32 {
            rt.observe_return_gap_ms(4_000);
        }
    }
    for policy in [
        PrefixEvictionPolicy::LegacySoftPin,
        PrefixEvictionPolicy::RecencySoftPin,
        PrefixEvictionPolicy::StrictLru,
    ] {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_retention_table(Some(Arc::clone(&retention)));
        tree.set_soft_pin_max_depth_tokens(4);
        tree.set_eviction_policy(policy);

        // Older deep chain (simulating finished session from 120s ago).
        let old_chain = [100, 101, 102, 103, 104, 105, 106, 107];
        let l_old = tree
            .extend_prefix(
                tree.match_prefix(&old_chain),
                &old_chain,
                vec![pool.allocate(1).expect("o1"), pool.allocate(1).expect("o2")],
            )
            .expect("old");
        drop(l_old);
        {
            let mut inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
            for node in inner.nodes.iter_mut().skip(1) {
                node.last_hit_ms = node.last_hit_ms.saturating_sub(120_000);
            }
        }

        // Fresh active deep chain (just created 0ms ago).
        let fresh_chain = [200, 201, 202, 203, 204, 205, 206, 207];
        let l_fresh = tree
            .extend_prefix(
                tree.match_prefix(&fresh_chain),
                &fresh_chain,
                vec![pool.allocate(1).expect("f1"), pool.allocate(1).expect("f2")],
            )
            .expect("fresh");
        drop(l_fresh);

        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        assert_eq!(
            victims[0].token_path, old_chain,
            "policy {policy:?} with KvRetentionTable must evict 120s-old leaf, never fresh active leaf"
        );
    }

    // Verify StrictLru still honors explicit control-plane PinRoot even while ignoring
    // heuristic soft-pin depth/hit tiers.
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
    let tree = PrefixTree::new(4).expect("tree");
    let pin_tbl = crate::KvRetentionTable::new_shared();
    tree.set_retention_table(Some(Arc::clone(&pin_tbl)));
    tree.set_soft_pin_max_depth_tokens(65_536);
    tree.set_eviction_policy(PrefixEvictionPolicy::StrictLru);

    let pinned_root = [301, 302, 303, 304];
    let l_pin = tree
        .extend_prefix(
            tree.match_prefix(&pinned_root),
            &pinned_root,
            vec![pool.allocate(1).expect("p1")],
        )
        .expect("pin");
    drop(l_pin);
    let root_hash = {
        let inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
        hash_key_u64(&inner.nodes[1].block_hash)
    };
    {
        let mut rt = pin_tbl.lock().unwrap_or_else(|p| p.into_inner());
        rt.apply(
            crate::KvRetentionOp::PinRoot {
                block_hashes: vec![root_hash],
            },
            1_000,
        );
    }

    let unpinned_leaf = [401, 402, 403, 404];
    let l_unp = tree
        .extend_prefix(
            tree.match_prefix(&unpinned_leaf),
            &unpinned_leaf,
            vec![pool.allocate(1).expect("u1")],
        )
        .expect("unp");
    drop(l_unp);

    let victims = tree.evict_lru_victims(1);
    assert_eq!(victims.len(), 1);
    assert_eq!(
        victims[0].token_path, unpinned_leaf,
        "StrictLru must still protect explicit control-plane PinRoot"
    );
}

#[test]
fn branch_acquire_outranks_heuristic_soft_pin_and_demotes_on_ttl_expiry() {
    for policy in [
        PrefixEvictionPolicy::LegacySoftPin,
        PrefixEvictionPolicy::RecencySoftPin,
        PrefixEvictionPolicy::StrictLru,
    ] {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
        let tree = PrefixTree::new(4).expect("tree");
        let tbl = crate::KvRetentionTable::new_shared();
        tree.set_retention_table(Some(Arc::clone(&tbl)));
        tree.set_soft_pin_max_depth_tokens(4);
        tree.set_eviction_policy(policy);

        // 1. Shallow heuristic soft-pinned leaf A (depth 4 <= 4, hit_count=2, R=0).
        let soft_a = [11, 12, 13, 14];
        let la = tree
            .extend_prefix(
                tree.match_prefix(&soft_a),
                &soft_a,
                vec![pool.allocate(1).expect("a")],
            )
            .expect("extend a");
        drop(la);
        for _ in 0..2 {
            let h = tree.match_prefix(&soft_a);
            assert_eq!(h.matched_nodes(), 1);
            drop(h);
        }

        // 2. Deeper explicit BranchAcquire active branch B (depth 8 > 4, R=1, TTL=10s).
        let branch_b = [21, 22, 23, 24, 25, 26, 27, 28];
        let lb = tree
            .extend_prefix(
                tree.match_prefix(&branch_b),
                &branch_b,
                vec![pool.allocate(1).expect("b1"), pool.allocate(1).expect("b2")],
            )
            .expect("extend b");
        drop(lb);
        let b_leaf_hash = {
            let inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
            let leaf_idx = inner
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, n)| !n.evicted && n.token_key.as_ref() == [25, 26, 27, 28])
                .map(|(i, _)| i)
                .expect("b leaf");
            hash_key_u64(&inner.nodes[leaf_idx].block_hash)
        };
        let now_ms = crate::now_unix_ms();
        {
            let mut rt = tbl.lock().unwrap_or_else(|p| p.into_inner());
            for _ in 0..16 {
                rt.observe_return_gap_ms(4_000);
            }
            rt.apply(
                crate::KvRetentionOp::BranchAcquire {
                    branch_id: "active-agent-branch".to_owned(),
                    block_hashes: vec![b_leaf_hash],
                    ttl_ms: 60_000,
                },
                now_ms,
            );
        }

        // Active BranchAcquire (tier 2) MUST outrank heuristic soft-pinned leaf A (tier 1 or 0)
        // under ALL policies, including RecencySoftPin and LegacySoftPin!
        let v1 = tree.evict_lru_victims(1);
        assert_eq!(v1.len(), 1);
        assert_eq!(
            v1[0].token_path, soft_a,
            "policy {policy:?}: heuristic soft-pin A must be evicted before active BranchAcquire B"
        );

        // 3. Expire BranchAcquire TTL and add a fresh unhit deep leaf C (newer tick, R=0):
        //    once B's TTL expires, B drops to R=0 and MUST be evicted before newer fresh leaf C!
        {
            let mut rt = tbl.lock().unwrap_or_else(|p| p.into_inner());
            let reaped = rt.reap_expired(now_ms.saturating_add(120_000));
            assert_eq!(reaped, 1);
            assert_eq!(rt.refcount(b_leaf_hash), 0);
        }
        {
            let mut inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
            for node in inner.nodes.iter_mut().skip(1) {
                if !node.evicted {
                    node.last_hit_ms = node.last_hit_ms.saturating_sub(120_000);
                }
            }
        }
        let fresh_c = [31, 32, 33, 34, 35, 36, 37, 38];
        let lc = tree
            .extend_prefix(
                tree.match_prefix(&fresh_c),
                &fresh_c,
                vec![pool.allocate(1).expect("c1"), pool.allocate(1).expect("c2")],
            )
            .expect("extend c");
        drop(lc);

        let v2 = tree.evict_lru_victims(1);
        assert_eq!(v2.len(), 1);
        assert_eq!(
            v2[0].token_path, branch_b,
            "policy {policy:?}: TTL-expired branch B must demote and evict before newer fresh leaf C"
        );
    }
}

#[test]
fn evictable_blocks_o1_counter_matches_scan_across_lifecycle() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
    let tree = PrefixTree::new(4).expect("tree");

    let assert_parity = |t: &PrefixTree, label: &str| {
        let scanned = {
            let g = t.inner.lock().unwrap_or_else(|p| p.into_inner());
            g.nodes
                .iter()
                .skip(1)
                .filter(|n| !n.evicted && n.pin_count == 0)
                .count()
        };
        assert_eq!(
            t.evictable_blocks(),
            scanned,
            "O(1) evictable_blocks mismatch at {label}"
        );
    };

    assert_parity(&tree, "empty");
    let toks_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let lease_a = tree
        .extend_prefix(
            tree.match_prefix(&toks_a),
            &toks_a,
            vec![
                pool.allocate(1).expect("a1"),
                pool.allocate(1).expect("a2"),
                pool.allocate(1).expect("a3"),
            ],
        )
        .expect("extend a");
    assert_eq!(tree.evictable_blocks(), 0);
    assert_parity(&tree, "pinned a");

    // Grab physical page IDs before dropping so we can exercise SWA-safe LRU trimming.
    let pids = lease_a.block_ids().to_vec();
    // Second reader pins the same chain.
    let lease_a2 = tree.match_prefix(&toks_a);
    assert_eq!(tree.evictable_blocks(), 0);
    assert_parity(&tree, "double pinned a");

    // Drop one lease: still pinned by lease_a2.
    drop(lease_a);
    assert_eq!(tree.evictable_blocks(), 0);
    assert_parity(&tree, "single pinned a");

    // Drop second lease: all 3 blocks become evictable.
    drop(lease_a2);
    assert_eq!(tree.evictable_blocks(), 3);
    assert_parity(&tree, "unpinned a");

    // Enable SWA safe LRU to test trim-unpin accounting (only pids[0] is SWA-resident,
    // so matching `toks_a` pins all 3 nodes then trims blocks 1 and 2 back to unpinned).
    tree.set_swa_safe_capacity(Some(1));
    tree.touch_swa_pages(&[pids[0]]);
    let trimmed = tree.match_prefix(&toks_a);
    assert_eq!(trimmed.matched_nodes(), 1);
    assert_eq!(tree.evictable_blocks(), 2);
    assert_parity(&tree, "swa trimmed match");
    drop(trimmed);
    assert_eq!(tree.evictable_blocks(), 3);
    assert_parity(&tree, "after trimmed drop");

    // Evict 2 blocks via fast `evict_lru`.
    assert_eq!(tree.evict_lru(2), 2);
    assert_eq!(tree.evictable_blocks(), 1);
    assert_parity(&tree, "after evict_lru(2)");
}

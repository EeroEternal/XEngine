// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

impl PrefixTreeInner {
    pub(super) fn lookup_scope_root(&self, scope: CacheScope) -> Option<usize> {
        if scope.is_default() {
            Some(0)
        } else {
            self.scope_roots.get(&scope.scope_hash()).copied()
        }
    }

    pub(super) fn get_or_create_scope_root(&mut self, scope: CacheScope) -> usize {
        if scope.is_default() {
            return 0;
        }
        let key = scope.scope_hash();
        if let Some(&idx) = self.scope_roots.get(&key) {
            return idx;
        }
        let root_hash = scope.root_hash(&self.hash_seed);
        let placeholder = PrefixNode {
            parent: 0,
            is_root: true,
            scope_hash: key,
            token_key: Box::new([]),
            block_hash: root_hash,
            depth_blocks: 0,
            hit_count: 0,
            was_branch: false,
            swa_valid: true,
            children: HashMap::new(),
            lease: None,
            aux_lease: None,
            pin_count: 1,
            leaf_pin_count: 0,
            last_access_tick: 0,
            last_hit_ms: 0,
            evicted: false,
        };
        let idx = self.alloc_node(placeholder);
        self.nodes[idx].parent = idx;
        self.scope_roots.insert(key, idx);
        idx
    }

    pub(super) fn maybe_prune_empty_scope_root(&mut self, idx: usize) {
        if idx == 0 {
            return;
        }
        let should_prune = {
            let node = &self.nodes[idx];
            node.is_root && !node.evicted && node.children.is_empty() && node.leaf_pin_count == 0
        };
        if should_prune {
            let scope_hash = self.nodes[idx].scope_hash;
            self.scope_roots.remove(&scope_hash);
            self.nodes[idx].evicted = true;
            self.free_node_slots.push(idx);
        }
    }
}

impl PrefixTree {
    /// Scoped variant of [`Self::peek_full_prefix_bounded`].
    pub fn peek_full_prefix_bounded_scoped(
        &self,
        scope: CacheScope,
        tokens: &[i32],
        max_nodes: usize,
    ) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(mut current) = guard.lookup_scope_root(scope) else {
            return 0;
        };
        let block_tokens = guard.block_tokens;
        let mut matched_nodes = 0usize;
        for chunk in tokens.chunks_exact(block_tokens).take(max_nodes) {
            let Some(&child_idx) = guard.nodes[current].children.get(chunk) else {
                break;
            };
            matched_nodes += 1;
            current = child_idx;
        }
        matched_nodes
    }

    /// Scoped variant of [`Self::peek_prefix_bounded`].
    pub fn peek_prefix_bounded_scoped(
        &self,
        scope: CacheScope,
        tokens: &[i32],
        max_nodes: usize,
    ) -> (usize, usize) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(mut current) = guard.lookup_scope_root(scope) else {
            return (0, 0);
        };
        let block_tokens = guard.block_tokens;
        let mut matched_nodes = 0usize;
        let mut unpinned_matched_nodes = 0usize;
        let mut chain: Vec<(usize, bool)> = Vec::new();
        let mut saw_swa_invalid = false;
        for chunk in tokens.chunks_exact(block_tokens).take(max_nodes) {
            let Some(&child_idx) = guard.nodes[current].children.get(chunk) else {
                break;
            };
            let child = &guard.nodes[child_idx];
            let was_unpinned = child.pin_count == 0;
            if !child.swa_valid {
                saw_swa_invalid = true;
            }
            matched_nodes += 1;
            if was_unpinned {
                unpinned_matched_nodes += 1;
            }
            if guard.swa_safe_lru.is_some() || saw_swa_invalid || guard.requires_leaf_aux {
                chain.push((child_idx, was_unpinned));
            }
            current = child_idx;
        }
        if let Some(&(leaf_idx, _)) = chain.last() {
            if !guard.node_has_valid_swa(&guard.nodes[leaf_idx]) {
                if guard.swa_branch_replay_blocks > 0 {
                    let drop_n = guard.swa_branch_replay_blocks.min(chain.len());
                    for _ in 0..drop_n {
                        if let Some((_, was_unpinned)) = chain.pop() {
                            matched_nodes -= 1;
                            if was_unpinned {
                                unpinned_matched_nodes -= 1;
                            }
                        }
                    }
                } else {
                    while let Some(&(idx, was_unpinned)) = chain.last() {
                        if guard.node_has_valid_swa(&guard.nodes[idx]) {
                            break;
                        }
                        chain.pop();
                        matched_nodes -= 1;
                        if was_unpinned {
                            unpinned_matched_nodes -= 1;
                        }
                    }
                }
            }
        }
        if guard.requires_leaf_aux {
            while let Some(&(idx, was_unpinned)) = chain.last() {
                if guard.nodes[idx].aux_lease.is_some() {
                    break;
                }
                chain.pop();
                matched_nodes -= 1;
                if was_unpinned {
                    unpinned_matched_nodes -= 1;
                }
            }
        }
        (matched_nodes, unpinned_matched_nodes)
    }

    /// Scoped variant of [`Self::match_prefix`].
    pub fn match_prefix_scoped(&self, scope: CacheScope, tokens: &[i32]) -> PrefixLease {
        self.match_prefix_bounded_scoped(scope, tokens, usize::MAX)
    }

    /// Scoped variant of [`Self::match_prefix_bounded`].
    pub fn match_prefix_bounded_scoped(
        &self,
        scope: CacheScope,
        tokens: &[i32],
        max_nodes: usize,
    ) -> PrefixLease {
        self.match_prefix_bounded_inner(scope, tokens, max_nodes, true)
    }

    /// Scoped variant of [`Self::match_full_prefix_bounded`].
    pub fn match_full_prefix_bounded_scoped(
        &self,
        scope: CacheScope,
        tokens: &[i32],
        max_nodes: usize,
    ) -> PrefixLease {
        self.match_prefix_bounded_inner(scope, tokens, max_nodes, false)
    }
}

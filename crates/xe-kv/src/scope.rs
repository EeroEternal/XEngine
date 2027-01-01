// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Domain-separated KV cache isolation scope binding tenant, model, adapter,
//! layout, and TP shard identities across HBM APC, Host DRAM, and Shared L2.

use sha2::{Digest, Sha256};

use crate::{KvError, kv_hash};

/// Canonical cache isolation domain for a request across HBM APC, Host DRAM, and Shared L2.
///
/// [`CacheScope::default()`] represents the single-tenant default domain (`namespace_id == 0`),
/// preserving legacy `sha256_cbor` hashes verbatim.
///
/// Any multi-tenant or scoped request MUST use [`CacheScope::for_tenant`], which cryptographically
/// binds `(tenant_id, model_id, adapter_id, layout_id, tp_shard)` into a 256-bit `scope_hash` and
/// a non-zero `u64` `namespace_id` so different tenants, models, adapters, layouts, or TP shards
/// never share cached KV prefixes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CacheScope {
    scope_hash: [u8; 32],
    namespace_id: u64,
    is_default: bool,
}

impl Default for CacheScope {
    fn default() -> Self {
        Self::single_tenant_default()
    }
}

fn update_len_prefixed(hasher: &mut Sha256, field: &str) {
    let bytes = field.as_bytes();
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

impl CacheScope {
    /// Single-tenant default scope (`namespace_id == 0`).
    #[inline]
    pub const fn single_tenant_default() -> Self {
        Self {
            scope_hash: [0u8; 32],
            namespace_id: 0,
            is_default: true,
        }
    }

    /// Derive a non-default isolation scope bound to an authenticated tenant and
    /// model/adapter/layout/TP-shard identity.
    ///
    /// Fails closed when `tenant_id` is empty or whitespace-only so callers can never
    /// silently fall back to the shared default domain (`namespace_id == 0`).
    pub fn for_tenant(
        tenant_id: &str,
        model_id: &str,
        adapter_id: &str,
        layout_id: &str,
        tp_shard: &str,
    ) -> Result<Self, KvError> {
        let tenant = tenant_id.trim();
        if tenant.is_empty() {
            return Err(KvError::InvalidGeometry(
                "multi-tenant cache scope requires non-empty tenant_id".to_owned(),
            ));
        }
        let mut hasher = Sha256::new();
        update_len_prefixed(&mut hasher, "xcache-scope-v1");
        update_len_prefixed(&mut hasher, tenant);
        update_len_prefixed(&mut hasher, model_id.trim());
        update_len_prefixed(&mut hasher, adapter_id.trim());
        update_len_prefixed(&mut hasher, layout_id.trim());
        update_len_prefixed(&mut hasher, tp_shard.trim());

        let mut scope_hash = [0u8; 32];
        scope_hash.copy_from_slice(&hasher.finalize());
        let raw_ns = u64::from_be_bytes([
            scope_hash[0],
            scope_hash[1],
            scope_hash[2],
            scope_hash[3],
            scope_hash[4],
            scope_hash[5],
            scope_hash[6],
            scope_hash[7],
        ]);
        // Never collide with single-tenant default namespace 0.
        let namespace_id = if raw_ns == 0 { 1 } else { raw_ns };
        Ok(Self {
            scope_hash,
            namespace_id,
            is_default: false,
        })
    }

    /// Returns `true` iff this is the single-tenant default domain (`namespace_id == 0`).
    #[inline]
    pub const fn is_default(self) -> bool {
        self.is_default
    }

    /// Stable 64-bit XCache namespace ID (`0` only for [`Self::single_tenant_default()`]).
    #[inline]
    pub const fn namespace_id(self) -> u64 {
        self.namespace_id
    }

    /// Full 256-bit scope fingerprint (`[0; 32]` for single-tenant default).
    #[inline]
    pub const fn scope_hash(self) -> [u8; 32] {
        self.scope_hash
    }

    /// Root prefix hash for chaining KV block hashes under `seed`.
    ///
    /// Single-tenant default returns `kv_hash::none_hash_for_seed(seed)` unchanged;
    /// non-default scopes domain-separate the root with `self.scope_hash`.
    pub fn root_hash(self, seed: &str) -> [u8; 32] {
        if self.is_default {
            kv_hash::none_hash_for_seed(seed)
        } else {
            kv_hash::scoped_none_hash(seed, &self.scope_hash)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_scope_preserves_legacy_root_and_zero_namespace() {
        let def = CacheScope::default();
        assert!(def.is_default());
        assert_eq!(def.namespace_id(), 0);
        assert_eq!(def.root_hash("42"), kv_hash::none_hash_for_seed("42"));
    }

    #[test]
    fn for_tenant_rejects_empty_and_isolates_all_binding_dimensions() {
        assert!(CacheScope::for_tenant("", "m", "", "l", "tp1").is_err());
        assert!(CacheScope::for_tenant("   ", "m", "", "l", "tp1").is_err());

        let base = CacheScope::for_tenant("tenant-a", "model-1", "", "bf16:p16", "tp4:r0")
            .expect("base scope");
        assert!(!base.is_default());
        assert_ne!(base.namespace_id(), 0);
        assert_ne!(base.root_hash("42"), CacheScope::default().root_hash("42"));

        // Identical inputs are deterministic.
        let same = CacheScope::for_tenant("tenant-a", "model-1", "", "bf16:p16", "tp4:r0")
            .expect("same scope");
        assert_eq!(base, same);

        // Changing any single binding dimension yields a distinct scope hash and root.
        let other_tenant =
            CacheScope::for_tenant("tenant-b", "model-1", "", "bf16:p16", "tp4:r0").expect("t");
        let other_model =
            CacheScope::for_tenant("tenant-a", "model-2", "", "bf16:p16", "tp4:r0").expect("m");
        let other_adapter =
            CacheScope::for_tenant("tenant-a", "model-1", "lora-x", "bf16:p16", "tp4:r0")
                .expect("a");
        let other_layout =
            CacheScope::for_tenant("tenant-a", "model-1", "", "fp8:p16", "tp4:r0").expect("l");
        let other_tp =
            CacheScope::for_tenant("tenant-a", "model-1", "", "bf16:p16", "tp4:r1").expect("tp");

        for other in [
            other_tenant,
            other_model,
            other_adapter,
            other_layout,
            other_tp,
        ] {
            assert_ne!(base.scope_hash(), other.scope_hash());
            assert_ne!(base.root_hash("42"), other.root_hash("42"));
            assert_ne!(other.namespace_id(), 0);
        }

        // Length-prefix framing prevents field boundary spoofing.
        let f1 = CacheScope::for_tenant("a:b", "c", "", "", "").expect("f1");
        let f2 = CacheScope::for_tenant("a", "b:c", "", "", "").expect("f2");
        assert_ne!(f1.scope_hash(), f2.scope_hash());
    }
}

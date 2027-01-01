// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use std::collections::{BTreeMap, HashSet};

use hmac::{Hmac, Mac};
use sha2::Sha256;
use xe_kv::CacheScope;

type HmacSha256 = Hmac<Sha256>;

use super::*;
use crate::serve::cli::SecretToken;

pub(super) const HEADER_TENANT_ID: &str = "x-nebula-tenant-id";
pub(super) const HEADER_TENANT_SIG: &str = "x-nebula-tenant-sig";
const TENANT_SIG_DOMAIN: &[u8] = b"xengine-tenant-v1\n";
const TENANT_SIG_PREFIX: &str = "v1=";

/// Direct bearer-token to tenant binding configured via `--tenant-api-keys` / `XENGINE_TENANT_API_KEYS`.
#[derive(Clone)]
pub struct TenantApiKey {
    pub token: SecretToken,
    pub tenant_id: String,
}

impl std::fmt::Debug for TenantApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantApiKey")
            .field("token", &self.token)
            .field("tenant_id", &self.tenant_id)
            .finish()
    }
}

/// Server-level trusted tenant authentication configuration.
#[derive(Debug, Clone, Default)]
pub struct TenantAuthConfig {
    pub multi_tenant: bool,
    pub trusted_proxy_secret: Option<SecretToken>,
    pub tenant_api_keys: Vec<TenantApiKey>,
}

/// Model/layout/TP binding attributes folded into every derived [`CacheScope`].
#[derive(Debug, Clone, Default)]
pub(super) struct CacheScopeBinding {
    pub(super) model_id: String,
    pub(super) adapter_id: String,
    pub(super) layout_id: String,
    pub(super) tp_shard: String,
}

impl CacheScopeBinding {
    pub(super) fn from_serve_args(args: &ServeArgs) -> Self {
        let model_dir_id = args
            .model_dir
            .canonicalize()
            .unwrap_or_else(|_| args.model_dir.clone());
        Self {
            model_id: format!("{}@{}", args.served_model_name, model_dir_id.display()),
            adapter_id: String::new(),
            layout_id: format!(
                "{}:b{}:{}",
                args.kv_cache_dtype, args.page_block_tokens, args.tokenizer_mode
            ),
            tp_shard: format!("tp{}:dp{}", args.world_size, args.attention_dp_width),
        }
    }

    pub(super) fn derive_for_tenant(&self, tenant_id: &str) -> Result<CacheScope, xe_kv::KvError> {
        CacheScope::for_tenant(
            tenant_id,
            &self.model_id,
            &self.adapter_id,
            &self.layout_id,
            &self.tp_shard,
        )
    }
}

fn is_valid_tenant_id(tenant: &str) -> bool {
    !tenant.is_empty() && tenant.len() <= 128 && !tenant.bytes().any(|b| b < 0x20 || b == 0x7f)
}

pub(super) fn parse_tenant_api_keys(raw: &str) -> Result<Vec<TenantApiKey>, String> {
    let mut keys = Vec::new();
    let mut seen_tokens = HashSet::new();
    for part in raw.split(',') {
        let entry = part.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((tok, tenant)) = entry.split_once('=') else {
            return Err("--tenant-api-keys entries must use `token=tenant_id` format".to_owned());
        };
        let tok = tok.trim();
        let tenant = tenant.trim();
        if tok.is_empty() {
            return Err("--tenant-api-keys token must not be empty".to_owned());
        }
        if !is_valid_tenant_id(tenant) {
            return Err(format!("invalid tenant_id `{tenant}` in --tenant-api-keys"));
        }
        if !seen_tokens.insert(tok.to_owned()) {
            return Err("duplicate token in --tenant-api-keys".to_owned());
        }
        keys.push(TenantApiKey {
            token: SecretToken::new(tok.to_owned()),
            tenant_id: tenant.to_owned(),
        });
    }
    Ok(keys)
}

pub(super) fn parse_tenant_auth_config(
    values: &BTreeMap<String, String>,
) -> Result<TenantAuthConfig, String> {
    let multi_tenant = match values.get("--multi-tenant").map(String::as_str) {
        Some("true") => true,
        Some("false") => false,
        _ => std::env::var("XENGINE_MULTI_TENANT")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_some_and(|v| {
                !matches!(
                    v.trim(),
                    "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
                )
            }),
    };
    let trusted_proxy_secret = if let Some(cli_val) = values.get("--trusted-proxy-secret") {
        let trimmed = cli_val.trim();
        if trimmed.is_empty() {
            return Err("--trusted-proxy-secret must not be empty".to_owned());
        }
        Some(SecretToken::new(trimmed.to_owned()))
    } else {
        std::env::var("XENGINE_TRUSTED_PROXY_SECRET")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
            .map(SecretToken::new)
    };
    let tenant_keys_raw = if let Some(cli_val) = values.get("--tenant-api-keys") {
        if cli_val.trim().is_empty() {
            return Err("--tenant-api-keys must not be empty".to_owned());
        }
        Some(cli_val.clone())
    } else {
        std::env::var("XENGINE_TENANT_API_KEYS")
            .ok()
            .filter(|v| !v.trim().is_empty())
    };
    let tenant_api_keys = match tenant_keys_raw {
        Some(raw) => parse_tenant_api_keys(&raw)?,
        None => Vec::new(),
    };
    if multi_tenant && trusted_proxy_secret.is_none() && tenant_api_keys.is_empty() {
        return Err(
            "--multi-tenant requires --trusted-proxy-secret or --tenant-api-keys (fail-closed)"
                .to_owned(),
        );
    }
    Ok(TenantAuthConfig {
        multi_tenant,
        trusted_proxy_secret,
        tenant_api_keys,
    })
}

fn hmac_sha256(secret: &[u8], message: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(secret).expect("HMAC accepts keys of any length");
    mac.update(message);
    let bytes = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    out
}

fn encode_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Sign `tenant_id` with RFC 2104 HMAC-SHA256 (`v1=<64-hex>`), matching Nebula's contract.
pub(super) fn sign_trusted_tenant_header(secret: &[u8], tenant_id: &str) -> Option<String> {
    let tenant = tenant_id.trim();
    if secret.is_empty() || !is_valid_tenant_id(tenant) {
        return None;
    }
    let mut msg = Vec::with_capacity(TENANT_SIG_DOMAIN.len() + tenant.len());
    msg.extend_from_slice(TENANT_SIG_DOMAIN);
    msg.extend_from_slice(tenant.as_bytes());
    let mac = hmac_sha256(secret, &msg);
    Some(format!("{TENANT_SIG_PREFIX}{}", encode_hex_32(&mac)))
}

/// Constant-time verification of Nebula's `x-nebula-tenant-sig` (`v1=<64-hex>`).
pub(super) fn verify_trusted_tenant_header(
    secret: &[u8],
    tenant_id: &str,
    signature: &str,
) -> bool {
    let Some(expected) = sign_trusted_tenant_header(secret, tenant_id) else {
        return false;
    };
    constant_time_eq(signature.trim().as_bytes(), expected.as_bytes())
}

pub(super) fn constant_time_eq(provided: &[u8], expected: &[u8]) -> bool {
    let provided = std::hint::black_box(provided);
    let expected = std::hint::black_box(expected);
    let mut diff = std::hint::black_box(provided.len() ^ expected.len());
    for (idx, &exp_byte) in expected.iter().enumerate() {
        let prov_byte = provided.get(idx).copied().unwrap_or(0);
        diff = std::hint::black_box(diff | ((prov_byte ^ exp_byte) as usize));
    }
    std::hint::black_box(diff) == 0
}

pub(super) fn extract_bearer_token(headers: &HeaderMap) -> Option<&[u8]> {
    let raw = headers.get(header::AUTHORIZATION)?.as_bytes();
    if raw.len() <= 7 || !raw[..7].eq_ignore_ascii_case(b"bearer ") {
        return None;
    }
    let token = &raw[7..];
    let start = token.iter().position(|b| !b.is_ascii_whitespace())?;
    let end = token.iter().rposition(|b| !b.is_ascii_whitespace())?;
    Some(&token[start..=end])
}

pub(super) fn unauthorized_response() -> Response {
    let mut resp = error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "invalid_api_key",
        "missing or invalid Authorization Bearer token",
    );
    resp.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    resp
}

pub(super) fn authorize_bearer(headers: &HeaderMap, state: &AppState) -> Option<Response> {
    let expected = state.api_key.as_ref()?;
    match extract_bearer_token(headers) {
        Some(provided) if constant_time_eq(provided, expected.as_bytes()) => None,
        _ => Some(unauthorized_response()),
    }
}

/// Authenticate an inference request (`/v1/chat/completions`, `/v1/completions`) and derive its
/// trusted [`CacheScope`].
///
/// Security invariants:
/// - Arbitrary unsigned `x-nebula-tenant-id` headers are NEVER trusted.
/// - When `--trusted-proxy-secret` is configured and `x-nebula-tenant-id` is present, a valid
///   HMAC-SHA256 `x-nebula-tenant-sig` is mandatory (tampered/missing signature -> 403), even if
///   a per-tenant Bearer key is also presented; when both are present they MUST match (403 on
///   mismatch).
/// - When `--multi-tenant` is enabled and no authenticated tenant identity is resolved, fails
///   closed with 401 (`missing_tenant_identity`) and never falls back to default scope `0`.
pub(super) fn authorize_inference_request(
    headers: &HeaderMap,
    state: &AppState,
) -> Result<CacheScope, Box<Response>> {
    let provided_bearer = extract_bearer_token(headers);
    let mut matched_tenant_key: Option<&str> = None;
    if let Some(provided) = provided_bearer {
        for entry in &state.tenant_auth.tenant_api_keys {
            if constant_time_eq(provided, entry.token.as_bytes()) {
                matched_tenant_key = Some(entry.tenant_id.as_str());
            }
        }
    }
    let matched_global_key = state.api_key.as_ref().is_some_and(|expected| {
        provided_bearer.is_some_and(|provided| constant_time_eq(provided, expected.as_bytes()))
    });

    if state.api_key.is_some() && !matched_global_key && matched_tenant_key.is_none() {
        return Err(Box::new(unauthorized_response()));
    }

    let mut verified_proxy_tenant: Option<String> = None;
    if let Some(ref secret) = state.tenant_auth.trusted_proxy_secret
        && let Some(raw_tenant) = headers.get(HEADER_TENANT_ID)
    {
        let Ok(tenant) = std::str::from_utf8(raw_tenant.as_bytes()).map(str::trim) else {
            return Err(Box::new(error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                "invalid_tenant_signature",
                "trusted proxy tenant header is not valid UTF-8",
            )));
        };
        let sig = headers
            .get(HEADER_TENANT_SIG)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !verify_trusted_tenant_header(secret.as_bytes(), tenant, sig) {
            return Err(Box::new(error_response(
                StatusCode::FORBIDDEN,
                "permission_error",
                "invalid_tenant_signature",
                "missing or invalid trusted proxy tenant signature",
            )));
        }
        verified_proxy_tenant = Some(tenant.to_owned());
    }

    let authenticated_tenant = match (matched_tenant_key, verified_proxy_tenant) {
        (Some(key_tenant), Some(proxy_tenant)) => {
            if key_tenant != proxy_tenant {
                return Err(Box::new(error_response(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "tenant_identity_mismatch",
                    "bearer token tenant does not match trusted proxy tenant",
                )));
            }
            Some(proxy_tenant)
        }
        (Some(key_tenant), None) => Some(key_tenant.to_owned()),
        (None, Some(proxy_tenant)) => Some(proxy_tenant),
        (None, None) => None,
    };

    if let Some(tenant_id) = authenticated_tenant {
        return state
            .scope_binding
            .derive_for_tenant(&tenant_id)
            .map_err(|_| {
                Box::new(error_response(
                    StatusCode::FORBIDDEN,
                    "permission_error",
                    "invalid_tenant_identity",
                    "invalid authenticated tenant identity",
                ))
            });
    }

    if state.tenant_auth.multi_tenant {
        return Err(Box::new(error_response(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "missing_tenant_identity",
            "multi-tenant mode requires an authenticated tenant identity",
        )));
    }

    if !state.tenant_auth.tenant_api_keys.is_empty() && !matched_global_key {
        return Err(Box::new(unauthorized_response()));
    }

    Ok(CacheScope::default())
}

pub(super) fn is_loopback_peer(peer: Option<SocketAddr>) -> bool {
    peer.is_some_and(|addr| match addr.ip() {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    })
}

pub(super) fn authorize_ops_request(
    req: &Request<Body>,
    state: &AppState,
    allow_remote_unauth: bool,
) -> Option<Response> {
    if state.api_key.is_some() {
        return authorize_bearer(req.headers(), state);
    }
    if allow_remote_unauth {
        return None;
    }
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);
    if is_loopback_peer(peer) {
        None
    } else {
        Some(error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "loopback_only",
            "admin and metrics endpoints require --api-key, --admin-port, or loopback access",
        ))
    }
}

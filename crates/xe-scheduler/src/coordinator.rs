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

//! Shared-memory worker subprocess orchestration and `in_flight_depth = 1` overlap loop.

use std::ffi::CString;
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use xe_shm::{EventFd, SharedMemoryArena, ShmError, ShmLayout};
use xe_wire::{
    MAX_WORKERS, StepHeader, StepOpcode, WORKER_STATUS_ERROR, WORKER_STATUS_READY,
    WORKER_STATUS_RUNNING,
};

const INHERITED_PLAN_FD_BASE: i32 = 100;
const INHERITED_DONE_FD_BASE: i32 = 200;
const INHERITED_SHM_FD_BASE: i32 = 300;
/// Default maximum duration a live worker rank's `heartbeat_ns` may remain frozen mid-step.
pub const DEFAULT_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpeculativeMethod {
    #[default]
    None,
    Ngram,
    Mtp,
    Dspark,
    Dfly2,
}

impl SpeculativeMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ngram => "ngram",
            Self::Mtp => "mtp",
            Self::Dspark => "dspark",
            Self::Dfly2 => "dfly2",
        }
    }

    pub fn is_neural(self) -> bool {
        matches!(self, Self::Mtp | Self::Dspark | Self::Dfly2)
    }
}

/// Schema identifier for Evolith-calibrated adaptive speculative draft width policy artifacts.
pub const ADAPTIVE_DRAFT_POLICY_SCHEMA: &str = "evolith.adaptive_draft_policy.v1";

/// Schema identifier for trusted external adaptive draft policy approval registries.
pub const POLICY_APPROVAL_REGISTRY_SCHEMA: &str = "evolith.policy_approval_registry.v1";

/// Compute the canonical RFC 8785 SHA-256 hex digest of an adaptive draft policy JSON document.
///
/// Strips only the non-content envelope keys (`"approval_id"` and `"policy_sha256"`) so the
/// digest cryptographically binds every semantic policy field (`schema`, `model`, `backend`,
/// `hardware`, `tp_size`, `engine_revision`, `wheel_sha256`, `enabled`, `advisory_only`,
/// `max_draft_tokens`, `cudagraph_limit`, `graph_buckets`, `kv_bucket_unit`, curves, `table`, ...).
pub fn compute_adaptive_draft_policy_sha256(raw_json: &str) -> std::result::Result<String, String> {
    let parsed: serde_json::Value = serde_json::from_str(raw_json)
        .map_err(|err| format!("malformed adaptive draft policy JSON for digest: {err}"))?;
    let mut obj = match parsed {
        serde_json::Value::Object(map) => map,
        _ => {
            return Err(
                "adaptive draft policy JSON root must be an object for canonical digest".to_owned(),
            );
        }
    };
    obj.remove("approval_id");
    obj.remove("policy_sha256");
    let canonical_bytes =
        xe_tokenizer::fingerprint::canonical_json(&serde_json::Value::Object(obj))
            .map_err(|err| format!("failed to canonicalize adaptive draft policy JSON: {err}"))?;
    let digest = Sha256::digest(&canonical_bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

fn is_hex_sha256(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Mandatory unit contract for `(batch_size, kv_bucket)` entries in an adaptive draft policy.
///
/// Prevents silent per-request vs batch-total KV unit drift between Evolith policy synthesis
/// and XEngine runtime table lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvBucketUnit {
    /// `kv_bucket` specifies per-request KV length (queried via `ceil(decode_kv_tokens / num_seqs)`),
    /// matching Evolith's `AdaptiveDraftPolicyTable`.
    #[default]
    #[serde(rename = "per_request_mean_tokens")]
    PerRequestMeanTokens,
    /// `kv_bucket` specifies aggregate batch KV tokens summed across all active decode sequences.
    #[serde(rename = "batch_total_tokens")]
    BatchTotalTokens,
}

/// Runtime identity and governance expectations validated when loading an adaptive draft policy.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdaptiveDraftPolicyExpectations {
    pub model: Option<String>,
    pub backend: Option<String>,
    pub hardware: Option<String>,
    pub tp_size: Option<usize>,
    pub engine_revision: Option<String>,
    pub wheel_sha256: Option<String>,
    pub actual_wheel_sha256: Option<String>,
    pub approval_registry_path: Option<PathBuf>,
    pub allow_advisory_shadow: bool,
}

#[derive(Debug, Deserialize)]
struct PolicyApprovalRegistryFile {
    schema: String,
    records: Vec<PolicyApprovalRecord>,
}

#[derive(Debug, Deserialize)]
struct PolicyApprovalRecord {
    approval_id: String,
    status: String,
    policy_sha256: String,
    model: String,
    backend: String,
    hardware: String,
    tp_size: usize,
    engine_revision: String,
    #[serde(default)]
    wheel_sha256: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "deserialized for schema validation and audit provenance"
    )]
    approved_by: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "deserialized for schema validation and audit provenance"
    )]
    issued_at: Option<String>,
}

/// Optional precomputed `(batch_size, kv_bucket) -> optimal_draft_width` lookup entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveDraftTableEntry {
    pub batch_size: usize,
    pub kv_bucket: u64,
    pub optimal_draft_width: usize,
}

fn default_advisory_only() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct AdaptiveDraftPolicyFile {
    schema: String,
    enabled: bool,
    #[serde(default = "default_advisory_only")]
    advisory_only: bool,
    #[serde(default)]
    approval_id: Option<String>,
    #[serde(default)]
    policy_sha256: Option<String>,
    model: String,
    backend: String,
    #[serde(default)]
    hardware: String,
    #[serde(default)]
    tp_size: Option<usize>,
    #[serde(default)]
    engine_revision: Option<String>,
    #[serde(default)]
    wheel_sha256: Option<String>,
    kv_bucket_unit: KvBucketUnit,
    #[serde(default)]
    allow_mixed_step_adaptive: bool,
    max_draft_tokens: usize,
    #[serde(default)]
    cudagraph_limit: usize,
    graph_buckets: Vec<usize>,
    kv_ms_per_token: f64,
    #[serde(default)]
    draft_kv_ms_per_token: f64,
    #[serde(default)]
    max_decode_kv_tokens: u64,
    dense_ms_curve: Vec<[f64; 2]>,
    #[serde(default)]
    draft_ms_curve: Vec<[f64; 2]>,
    #[serde(default, alias = "acceptance_by_position")]
    acceptance_by_pos: Option<Vec<f64>>,
    #[serde(default)]
    ema_alpha: Option<f64>,
    #[serde(default)]
    table: Vec<AdaptiveDraftTableEntry>,
}

/// Graph-bucket step-function adaptive speculative draft width policy (mirroring
/// vLLM's `adaptive_verification.py`).
///
/// Chooses `K in 0..=max_k` maximizing expected effective batch throughput:
/// `N * (1 + sum_{i=1..K} prod_{j=1..i} p_j) / (T_draft(N, K, kv) + T_verify(bucket(N * (1 + K)), kv))`
/// where `T_verify` is a step function over captured graph buckets at or below
/// `cudagraph_limit` (recognizing zero marginal dense compute inside a bucket) and
/// piecewise-linear above `cudagraph_limit`, plus a linear KV-read cost term.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveDraftPolicy {
    /// Opt-in flag (`false` preserves exact legacy static threshold behavior).
    pub enabled: bool,
    /// True when an `advisory_only` policy was explicitly loaded in read-only shadow mode.
    pub shadow_only: bool,
    /// Governance marker from policy artifact (`true` policies can never activate live execution).
    pub advisory_only: bool,
    /// Independent approval identifier required for live (`advisory_only = false`) policies.
    pub approval_id: Option<String>,
    /// Canonical RFC 8785 SHA-256 hex digest of the loaded policy artifact.
    pub policy_sha256: Option<String>,
    /// Target hardware identifier validated against runtime expectations.
    pub hardware: Option<String>,
    /// Target tensor-parallel width validated against runtime expectations.
    pub tp_size: Option<usize>,
    /// Target engine revision (commit SHA or version) validated when expected.
    pub engine_revision: Option<String>,
    /// Target EvoKernels wheel SHA-256 validated when expected.
    pub wheel_sha256: Option<String>,
    /// Explicit unit contract for `table.kv_bucket` (`per_request_mean_tokens` vs `batch_total_tokens`).
    pub kv_bucket_unit: KvBucketUnit,
    /// Whether this policy is calibrated for mixed prefill+decode steps (`false` falls back to static width).
    pub allow_mixed_step_adaptive: bool,
    /// Optional policy-declared maximum draft width (`0` = inherit `SpeculativeConfig::num_speculative_tokens`).
    pub max_draft_tokens: usize,
    /// Sorted captured CUDA/NPU graph token bucket sizes.
    pub graph_buckets: Vec<usize>,
    /// Largest token count covered by captured graphs (`0` derives from `graph_buckets.last()`).
    pub cudagraph_limit: usize,
    /// Profiled `(num_tokens, dense_ms)` curve for target verification (sorted by token count).
    pub verify_dense_curve: Vec<(usize, f64)>,
    /// Profiled `(num_seqs, draft_ms)` curve for drafting `max_k` tokens per sequence.
    pub draft_curve: Vec<(usize, f64)>,
    /// Fitted linear KV-read verify cost in milliseconds per KV token read.
    pub kv_ms_per_token: f64,
    /// Optional linear KV-read draft cost in milliseconds per draft step per KV token read.
    pub draft_kv_ms_per_token: f64,
    /// Optional hard high-KV bypass threshold (`0` = disabled; when `decode_kv_tokens` exceeds
    /// this limit, speculation bypasses to `K = 0`).
    pub max_decode_kv_tokens: u64,
    /// Live per-position conditional acceptance probability EMA (`p_1..p_7`).
    pub acceptance_by_pos: [f64; 7],
    /// Exponential moving average smoothing factor `alpha in (0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Optional precomputed `(batch_size, kv_bucket) -> optimal_draft_width` policy table.
    pub table: Vec<AdaptiveDraftTableEntry>,
}

impl Default for AdaptiveDraftPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            shadow_only: false,
            advisory_only: false,
            approval_id: None,
            policy_sha256: None,
            hardware: None,
            tp_size: None,
            engine_revision: None,
            wheel_sha256: None,
            kv_bucket_unit: KvBucketUnit::PerRequestMeanTokens,
            allow_mixed_step_adaptive: false,
            max_draft_tokens: 0,
            graph_buckets: xe_wire::DECODE_GRAPH_BUCKETS
                .iter()
                .map(|&b| b as usize)
                .collect(),
            cudagraph_limit: 0,
            verify_dense_curve: Vec::new(),
            draft_curve: Vec::new(),
            kv_ms_per_token: 0.0,
            draft_kv_ms_per_token: 0.0,
            max_decode_kv_tokens: 0,
            acceptance_by_pos: [0.5; 7],
            ema_alpha: 0.1,
            table: Vec::new(),
        }
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn monotone_curve(points: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut sorted = points.to_vec();
    sorted.sort_by_key(|&(x, _)| x);
    let mut acc = 0.0f64;
    for (_, y) in &mut sorted {
        let clamped = if y.is_finite() { y.max(0.0) } else { 0.0 };
        if clamped > acc {
            acc = clamped;
        }
        *y = acc;
    }
    sorted
}

fn interpolate_piecewise(curve: &[(usize, f64)], x: usize) -> f64 {
    if curve.is_empty() {
        return 0.0;
    }
    if x <= curve[0].0 {
        return curve[0].1;
    }
    for window in curve.windows(2) {
        let (x0, y0) = window[0];
        let (x1, y1) = window[1];
        if x <= x1 {
            if x1 == x0 {
                return y1;
            }
            let frac = (x - x0) as f64 / (x1 - x0) as f64;
            return y0 + frac * (y1 - y0);
        }
    }
    let last = curve[curve.len() - 1];
    if curve.len() >= 2 {
        let prev = curve[curve.len() - 2];
        if last.0 > prev.0 {
            let slope = (last.1 - prev.1) / (last.0 - prev.0) as f64;
            return (last.1 + slope * (x - last.0) as f64).max(last.1);
        }
    }
    last.1
}

impl AdaptiveDraftPolicy {
    /// Fit `forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens` from profiled
    /// `(num_target_tokens, num_kv_tokens, forward_ms)` samples (matching vLLM's
    /// `fit_verify_cost_model`).
    pub fn fit_verify_cost_model(samples: &[(usize, u64, f64)]) -> (Vec<(usize, f64)>, f64) {
        let mut by_size: std::collections::BTreeMap<
            usize,
            std::collections::BTreeMap<u64, Vec<f64>>,
        > = std::collections::BTreeMap::new();
        for &(tokens, kv, ms) in samples {
            if ms.is_finite() {
                by_size
                    .entry(tokens)
                    .or_default()
                    .entry(kv)
                    .or_default()
                    .push(ms);
            }
        }
        let mut slopes = Vec::new();
        for by_kv in by_size.values() {
            if by_kv.len() < 2 {
                continue;
            }
            let Some((&lo_kv, lo_vals)) = by_kv.first_key_value() else {
                continue;
            };
            let Some((&hi_kv, hi_vals)) = by_kv.last_key_value() else {
                continue;
            };
            if hi_kv <= lo_kv {
                continue;
            }
            let mut lo_buf = lo_vals.clone();
            let mut hi_buf = hi_vals.clone();
            let slope =
                (median_f64(&mut hi_buf) - median_f64(&mut lo_buf)) / (hi_kv - lo_kv) as f64;
            slopes.push(slope);
        }
        let kv_ms = if slopes.is_empty() {
            0.0
        } else {
            median_f64(&mut slopes).max(0.0)
        };
        let mut dense_curve = Vec::with_capacity(by_size.len());
        for (size, by_kv) in by_size {
            let mut dense_samples = Vec::new();
            for (kv, mss) in by_kv {
                for ms in mss {
                    dense_samples.push((ms - kv_ms * kv as f64).max(0.0));
                }
            }
            dense_curve.push((size, median_f64(&mut dense_samples)));
        }
        (dense_curve, kv_ms)
    }

    pub fn effective_cudagraph_limit(&self) -> usize {
        if self.cudagraph_limit > 0 {
            self.cudagraph_limit
        } else {
            self.graph_buckets.iter().copied().max().unwrap_or(0)
        }
    }

    /// Map `tokens` to its graph-padded bucket size when `<= cudagraph_limit`, or `tokens`
    /// unchanged in the eager/piecewise regime above `cudagraph_limit`.
    pub fn bucket_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            return 0;
        }
        let limit = self.effective_cudagraph_limit();
        if limit == 0 || tokens > limit {
            return tokens;
        }
        self.graph_buckets
            .iter()
            .copied()
            .filter(|&b| b >= tokens)
            .min()
            .unwrap_or(tokens)
    }

    /// Dense verify forward latency in milliseconds: step function inside captured graph
    /// buckets (`<= cudagraph_limit`) and continuous piecewise-linear above `cudagraph_limit`.
    pub fn verify_dense_ms(&self, tokens: usize) -> f64 {
        let curve = monotone_curve(&self.verify_dense_curve);
        if curve.is_empty() {
            return 1.0;
        }
        let limit = self.effective_cudagraph_limit();
        if limit > 0 && tokens <= limit {
            let padded = self.bucket_tokens(tokens);
            let idx = curve.partition_point(|&(x, _)| x < padded);
            let y = curve[idx.min(curve.len() - 1)].1;
            return y.max(1e-6);
        }
        // Above `cudagraph_limit`, never blend across the cudagraph-to-eager discontinuity.
        if limit > 0 {
            let above: Vec<(usize, f64)> =
                curve.iter().copied().filter(|&(x, _)| x > limit).collect();
            if !above.is_empty() {
                return interpolate_piecewise(&above, tokens).max(1e-6);
            }
        }
        interpolate_piecewise(&curve, tokens).max(1e-6)
    }

    /// Total verify latency (dense compute + KV-read bandwidth cost) in milliseconds.
    pub fn verify_ms(&self, tokens: usize, decode_kv_tokens: u64) -> f64 {
        (self.verify_dense_ms(tokens) + self.kv_ms_per_token.max(0.0) * decode_kv_tokens as f64)
            .max(1e-6)
    }

    /// Draft latency in milliseconds for `num_seqs` sequences drafting `k` of `max_k` tokens.
    pub fn draft_ms(&self, num_seqs: usize, k: usize, max_k: usize, decode_kv_tokens: u64) -> f64 {
        if k == 0 || num_seqs == 0 {
            return 0.0;
        }
        let curve = monotone_curve(&self.draft_curve);
        let base_dense = if curve.is_empty() {
            0.0
        } else {
            let limit = self.effective_cudagraph_limit();
            if limit > 0 && num_seqs <= limit {
                let padded = self.bucket_tokens(num_seqs);
                let idx = curve.partition_point(|&(x, _)| x < padded);
                curve[idx.min(curve.len() - 1)].1
            } else {
                interpolate_piecewise(&curve, num_seqs)
            }
        };
        let scale = k as f64 / max_k.max(1) as f64;
        let kv_cost = k as f64 * self.draft_kv_ms_per_token.max(0.0) * decode_kv_tokens as f64;
        (base_dense * scale + kv_cost).max(0.0)
    }

    /// Expected emitted tokens across `num_seqs` decode sequences with draft width `k`:
    /// `N * (1 + sum_{i=1..k} prod_{j=1..i} p_j)`.
    pub fn expected_emitted_tokens(&self, num_seqs: usize, k: usize) -> f64 {
        if num_seqs == 0 {
            return 0.0;
        }
        let mut survival = 1.0f64;
        let mut extra = 0.0f64;
        for &p in self.acceptance_by_pos.iter().take(k) {
            survival *= p.clamp(0.0, 1.0);
            extra += survival;
        }
        num_seqs as f64 * (1.0 + extra)
    }

    /// Load and validate an Evolith-format `evolith.adaptive_draft_policy.v1` JSON artifact.
    ///
    /// Enforces strict governance and identity contracts:
    /// - `enabled == false` stays disabled (`enabled = false`) and never activates live execution.
    /// - `advisory_only == true` (default when omitted) is rejected for live execution unless
    ///   `expectations.allow_advisory_shadow` is true (in which case `enabled = false, shadow_only = true`).
    /// - Active policies (`enabled == true && advisory_only == false`) MUST provide non-empty
    ///   `approval_id`, non-empty `hardware`, `tp_size >= 1`, valid 64-hex `wheel_sha256`, and
    ///   match all runtime expectations (`model`, `backend`, `hardware`, `tp_size`,
    ///   `engine_revision`, verified `actual_wheel_sha256`, and required declared pin `wheel_sha256`).
    /// - `kv_bucket_unit` is mandatory (`"per_request_mean_tokens"` or `"batch_total_tokens"`).
    pub fn load_from_json_file(
        path: &Path,
        expectations: &AdaptiveDraftPolicyExpectations,
    ) -> std::result::Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|err| {
            format!(
                "failed to read adaptive draft policy `{}`: {err}",
                path.display()
            )
        })?;
        let computed_policy_sha256 = compute_adaptive_draft_policy_sha256(&raw)?;
        let parsed: AdaptiveDraftPolicyFile = serde_json::from_str(&raw).map_err(|err| {
            format!(
                "malformed adaptive draft policy JSON `{}`: {err}",
                path.display()
            )
        })?;
        if parsed.schema != ADAPTIVE_DRAFT_POLICY_SCHEMA {
            return Err(format!(
                "unsupported adaptive draft policy schema `{}` (expected `{ADAPTIVE_DRAFT_POLICY_SCHEMA}`)",
                parsed.schema
            ));
        }
        if let Some(declared_sha) = parsed
            .policy_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !declared_sha.eq_ignore_ascii_case(&computed_policy_sha256)
        {
            return Err(format!(
                "adaptive draft policy embedded `policy_sha256` `{declared_sha}` does not match canonical digest `{computed_policy_sha256}`"
            ));
        }
        let policy_model = parsed.model.trim();
        if policy_model.is_empty() {
            return Err("adaptive draft policy `model` must be non-empty".to_owned());
        }
        if let Some(exp_model) = expectations
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !policy_model.eq_ignore_ascii_case(exp_model)
        {
            return Err(format!(
                "adaptive draft policy model `{policy_model}` does not match expected model `{exp_model}`"
            ));
        }
        let policy_backend = normalize_policy_backend(&parsed.backend);
        if policy_backend.is_empty() {
            return Err("adaptive draft policy `backend` must be non-empty".to_owned());
        }
        if let Some(exp_backend) = expectations
            .backend
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let norm_exp = normalize_policy_backend(exp_backend);
            if norm_exp != "auto" && policy_backend != norm_exp {
                return Err(format!(
                    "adaptive draft policy backend `{}` does not match expected backend `{exp_backend}`",
                    parsed.backend
                ));
            }
        }
        if !(1..=7).contains(&parsed.max_draft_tokens) {
            return Err(format!(
                "adaptive draft policy `max_draft_tokens` must be in 1..=7 (got {})",
                parsed.max_draft_tokens
            ));
        }
        if parsed.graph_buckets.is_empty() || parsed.graph_buckets.contains(&0) {
            return Err(
                "adaptive draft policy `graph_buckets` must be non-empty positive integers"
                    .to_owned(),
            );
        }
        let mut graph_buckets = parsed.graph_buckets;
        graph_buckets.sort_unstable();
        graph_buckets.dedup();

        if !parsed.kv_ms_per_token.is_finite() || parsed.kv_ms_per_token < 0.0 {
            return Err(
                "adaptive draft policy `kv_ms_per_token` must be finite and >= 0.0".to_owned(),
            );
        }
        if !parsed.draft_kv_ms_per_token.is_finite() || parsed.draft_kv_ms_per_token < 0.0 {
            return Err(
                "adaptive draft policy `draft_kv_ms_per_token` must be finite and >= 0.0"
                    .to_owned(),
            );
        }
        if parsed.dense_ms_curve.is_empty() {
            return Err("adaptive draft policy `dense_ms_curve` must be non-empty".to_owned());
        }
        let verify_dense_curve = parse_cost_curve(&parsed.dense_ms_curve, "dense_ms_curve", true)?;
        let draft_curve = parse_cost_curve(&parsed.draft_ms_curve, "draft_ms_curve", false)?;

        for entry in &parsed.table {
            if entry.batch_size == 0 {
                return Err("adaptive draft policy `table.batch_size` must be > 0".to_owned());
            }
            if entry.optimal_draft_width > parsed.max_draft_tokens {
                return Err(format!(
                    "adaptive draft policy `table.optimal_draft_width` ({}) exceeds max_draft_tokens ({})",
                    entry.optimal_draft_width, parsed.max_draft_tokens
                ));
            }
        }
        let mut table = parsed.table;
        table.sort_by_key(|e| (e.batch_size, e.kv_bucket));

        let mut acceptance_by_pos = [0.5; 7];
        if let Some(probs) = parsed.acceptance_by_pos {
            if probs.is_empty() || probs.len() > 7 {
                return Err(format!(
                    "adaptive draft policy `acceptance_by_position` must have 1..=7 entries (got {})",
                    probs.len()
                ));
            }
            for (dst, &val) in acceptance_by_pos.iter_mut().zip(&probs) {
                *dst = val;
            }
        }

        let approval_id = parsed
            .approval_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let hardware = {
            let trimmed = parsed.hardware.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        };
        let engine_revision = parsed
            .engine_revision
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let wheel_sha256 = parsed
            .wheel_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        let (effective_enabled, shadow_only) = if !parsed.enabled {
            (false, parsed.advisory_only)
        } else if parsed.advisory_only {
            if !expectations.allow_advisory_shadow {
                return Err(
                    "advisory_only adaptive draft policy is read-only and cannot be activated for live execution; \
                     use shadow/offline evaluation or provide an independently approved runtime policy with \
                     advisory_only=false and approval_id"
                        .to_owned(),
                );
            }
            (false, true)
        } else {
            verify_active_policy_governance(
                &computed_policy_sha256,
                approval_id.as_deref(),
                policy_model,
                &parsed.backend,
                &policy_backend,
                hardware.as_deref(),
                parsed.tp_size,
                engine_revision.as_deref(),
                wheel_sha256.as_deref(),
                expectations,
            )?;
            (true, false)
        };

        let policy = Self {
            enabled: effective_enabled,
            shadow_only,
            advisory_only: parsed.advisory_only,
            approval_id,
            policy_sha256: Some(computed_policy_sha256),
            hardware,
            tp_size: parsed.tp_size,
            engine_revision,
            wheel_sha256,
            kv_bucket_unit: parsed.kv_bucket_unit,
            allow_mixed_step_adaptive: parsed.allow_mixed_step_adaptive,
            max_draft_tokens: parsed.max_draft_tokens,
            graph_buckets,
            cudagraph_limit: parsed.cudagraph_limit,
            verify_dense_curve,
            draft_curve,
            kv_ms_per_token: parsed.kv_ms_per_token,
            draft_kv_ms_per_token: parsed.draft_kv_ms_per_token,
            max_decode_kv_tokens: parsed.max_decode_kv_tokens,
            acceptance_by_pos,
            ema_alpha: parsed.ema_alpha.unwrap_or(0.1),
            table,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Safe fallback loader for optional environment-driven policy paths (`XENGINE_SPEC_ADAPTIVE_POLICY`).
    ///
    /// Returns `(policy, None)` on success, or `(AdaptiveDraftPolicy::default(), Some(reason))`
    /// (with `enabled = false`, preserving static draft width) if the file is missing, malformed,
    /// advisory-only, unapproved, or incompatible with runtime identity expectations.
    pub fn load_from_json_file_or_fallback(
        path: &Path,
        expectations: &AdaptiveDraftPolicyExpectations,
    ) -> (Self, Option<String>) {
        match Self::load_from_json_file(path, expectations) {
            Ok(policy) => (policy, None),
            Err(reason) => (Self::default(), Some(reason)),
        }
    }

    /// Convert aggregate decode KV tokens into the policy's declared `kv_bucket_unit`.
    ///
    /// For `PerRequestMeanTokens`, computes `ceil(decode_kv_tokens / max(1, num_seqs))` so
    /// heterogeneous request lengths map to their ceiling mean per-request KV length (note:
    /// a single very long outlier sequence raises the mean rather than forcing every short
    /// sequence onto max-KV; policies needing worst-case total KV gating can use
    /// `BatchTotalTokens` or `max_decode_kv_tokens`).
    pub fn table_query_kv(&self, num_seqs: usize, decode_kv_tokens: u64) -> u64 {
        match self.kv_bucket_unit {
            KvBucketUnit::PerRequestMeanTokens => decode_kv_tokens.div_ceil(num_seqs.max(1) as u64),
            KvBucketUnit::BatchTotalTokens => decode_kv_tokens,
        }
    }

    /// Look up the precomputed table draft width for `(num_seqs, decode_kv_tokens)`.
    ///
    /// Uses exact ceiling lookup within declared bounds:
    /// - Picks the smallest declared `batch_size >= num_seqs`.
    /// - Picks the smallest declared `kv_bucket >= table_query_kv(num_seqs, decode_kv_tokens)`.
    /// - Returns `None` when `table` is empty, `num_seqs == 0`, `num_seqs > max_declared_batch`,
    ///   or `query_kv > max_declared_kv` for the matched batch (explicitly uncovered / out-of-range,
    ///   delegating to cost-curve evaluation in [`Self::select_draft_width_for_step`]).
    pub fn lookup_table_draft_width(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
    ) -> Option<usize> {
        if self.table.is_empty() || num_seqs == 0 {
            return None;
        }
        let target_batch = self
            .table
            .iter()
            .map(|e| e.batch_size)
            .filter(|&b| b >= num_seqs)
            .min()?;
        let query_kv = self.table_query_kv(num_seqs, decode_kv_tokens);
        self.table
            .iter()
            .filter(|e| e.batch_size == target_batch && e.kv_bucket >= query_kv)
            .min_by_key(|e| e.kv_bucket)
            .map(|e| e.optimal_draft_width)
    }

    fn select_draft_width_from_curves(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
        capped_max_k: usize,
    ) -> usize {
        let mut best_k = 0usize;
        let mut best_tps = f64::NEG_INFINITY;
        for k in 0..=capped_max_k {
            let expected = self.expected_emitted_tokens(num_seqs, k);
            let verify_tokens = num_seqs.saturating_mul(1 + k);
            let cost_ms = self.draft_ms(num_seqs, k, capped_max_k, decode_kv_tokens)
                + self.verify_ms(verify_tokens, decode_kv_tokens);
            let tps = expected / cost_ms.max(1e-6);
            if tps > best_tps + 1e-12 {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Select optimal draft width `K in 0..=max_k` maximizing expected effective throughput
    /// for a pure-decode step (`is_mixed_step = false`).
    pub fn select_draft_width(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
        max_k: usize,
    ) -> usize {
        self.select_draft_width_for_step(num_seqs, decode_kv_tokens, max_k, false)
    }

    /// Select optimal draft width `K in 0..=max_k` for a step, explicitly handling mixed
    /// prefill+decode steps (which fall back to static `max_k` unless `allow_mixed_step_adaptive`
    /// is explicitly enabled).
    pub fn select_draft_width_for_step(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
        max_k: usize,
        is_mixed_step: bool,
    ) -> usize {
        if num_seqs == 0 || max_k == 0 {
            return 0;
        }
        if is_mixed_step && !self.allow_mixed_step_adaptive {
            return max_k;
        }
        if self.max_decode_kv_tokens > 0 && decode_kv_tokens > self.max_decode_kv_tokens {
            return 0;
        }
        let policy_cap = if self.max_draft_tokens > 0 {
            max_k.min(self.max_draft_tokens)
        } else {
            max_k
        };
        let capped_max_k = policy_cap.min(self.acceptance_by_pos.len());
        if let Some(table_k) = self.lookup_table_draft_width(num_seqs, decode_kv_tokens) {
            return table_k.min(capped_max_k);
        }
        if !self.table.is_empty() && self.verify_dense_curve.is_empty() {
            0
        } else {
            self.select_draft_width_from_curves(num_seqs, decode_kv_tokens, capped_max_k)
        }
    }

    /// Update live per-position conditional acceptance probability EMA after verifying
    /// `num_drafts` proposed draft tokens with `accepted_drafts` accepted (excluding bonus).
    pub fn observe_acceptance(&mut self, num_drafts: usize, accepted_drafts: usize) {
        if num_drafts == 0 {
            return;
        }
        let alpha = self.ema_alpha.clamp(1e-4, 1.0);
        let max_pos = num_drafts.min(self.acceptance_by_pos.len());
        let accepted = accepted_drafts.min(max_pos);
        for value in &mut self.acceptance_by_pos[..accepted] {
            *value = ((1.0 - alpha) * *value + alpha).clamp(0.0, 1.0);
        }
        if accepted < max_pos {
            let cur = self.acceptance_by_pos[accepted];
            self.acceptance_by_pos[accepted] = ((1.0 - alpha) * cur).clamp(0.0, 1.0);
        }
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.advisory_only {
            return Err(
                "advisory_only adaptive draft policy cannot be enabled for live execution"
                    .to_owned(),
            );
        }
        if self.graph_buckets.is_empty() || self.graph_buckets.contains(&0) {
            return Err("adaptive.graph_buckets must be non-empty positive integers".to_owned());
        }
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err("adaptive.ema_alpha must be finite and in (0.0, 1.0]".to_owned());
        }
        if !self.kv_ms_per_token.is_finite() || self.kv_ms_per_token < 0.0 {
            return Err("adaptive.kv_ms_per_token must be finite and >= 0.0".to_owned());
        }
        if !self.draft_kv_ms_per_token.is_finite() || self.draft_kv_ms_per_token < 0.0 {
            return Err("adaptive.draft_kv_ms_per_token must be finite and >= 0.0".to_owned());
        }
        if self
            .acceptance_by_pos
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err(
                "adaptive.acceptance_by_pos values must be finite in [0.0, 1.0]".to_owned(),
            );
        }
        Ok(())
    }

    /// Evaluate expected effective throughput (`tokens / ms`) for a specific draft width `k`.
    pub fn expected_tps_for_width(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
        k: usize,
        max_k: usize,
    ) -> f64 {
        if num_seqs == 0 {
            return 0.0;
        }
        let expected = self.expected_emitted_tokens(num_seqs, k);
        let verify_tokens = num_seqs.saturating_mul(1 + k);
        let cost_ms = self.draft_ms(num_seqs, k, max_k.max(1), decode_kv_tokens)
            + self.verify_ms(verify_tokens, decode_kv_tokens);
        expected / cost_ms.max(1e-6)
    }
}

/// Configuration for online N-2 asynchronous adaptive speculative verification feedback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineAdaptiveVerifyConfig {
    /// Minimum step lag before harvested verify feedback updates the live acceptance EMA.
    /// Defaults to `2` so step `N` never blocks on step `N-1` (still in flight under overlap).
    pub feedback_lag_steps: u64,
    /// Minimum step interval between draft-width transitions to prevent bucket oscillation.
    pub min_steps_between_changes: u64,
    /// Relative expected-TPS improvement required to change away from the current draft width.
    pub hysteresis_ratio: f64,
    /// When bypassed at `K = 0`, probe `K = 1` every `bypass_probe_interval_steps` steps
    /// (`0` disables periodic recovery probing).
    pub bypass_probe_interval_steps: u64,
    /// Hard cap on queued pending feedback records to keep memory strictly bounded.
    pub max_pending_records: usize,
}

impl Default for OnlineAdaptiveVerifyConfig {
    fn default() -> Self {
        Self {
            feedback_lag_steps: 2,
            min_steps_between_changes: 4,
            hysteresis_ratio: 0.03,
            bypass_probe_interval_steps: 32,
            max_pending_records: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DelayedVerifyObservation {
    step_id: u64,
    proposed_drafts: usize,
    accepted_drafts: usize,
}

/// Zero-sync N-2 asynchronous feedback controller driving [`AdaptiveDraftPolicy`] online.
///
/// Harvested verify outcomes from step `S` enter a bounded FIFO queue and are applied to
/// `policy.observe_acceptance(...)` only once `current_step_id >= S + feedback_lag_steps`
/// (default `N - 2`). Draft-width updates apply cooldown + relative-TPS hysteresis and
/// periodic bypass recovery probing so speculation adapts smoothly without pipeline stalls.
#[derive(Debug, Clone)]
pub struct OnlineAdaptiveVerifyController {
    config: OnlineAdaptiveVerifyConfig,
    pending: std::collections::VecDeque<DelayedVerifyObservation>,
    current_k: Option<usize>,
    last_change_step: u64,
    last_probe_step: u64,
    applied_observations: u64,
}

impl OnlineAdaptiveVerifyController {
    pub fn new(config: OnlineAdaptiveVerifyConfig) -> Self {
        Self {
            config,
            pending: std::collections::VecDeque::with_capacity(config.max_pending_records.max(4)),
            current_k: None,
            last_change_step: 0,
            last_probe_step: 0,
            applied_observations: 0,
        }
    }

    pub fn config(&self) -> OnlineAdaptiveVerifyConfig {
        self.config
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn applied_observations(&self) -> u64 {
        self.applied_observations
    }

    pub fn current_width(&self) -> Option<usize> {
        self.current_k
    }

    /// Record a harvested speculative verify outcome for `step_id` without syncing or
    /// mutating `policy` immediately; it becomes eligible at `step_id + feedback_lag_steps`.
    pub fn enqueue_harvest(
        &mut self,
        step_id: u64,
        proposed_drafts: usize,
        accepted_drafts: usize,
    ) {
        if proposed_drafts == 0 {
            return;
        }
        let cap = self.config.max_pending_records.max(1);
        while self.pending.len() >= cap {
            self.pending.pop_front();
        }
        self.pending.push_back(DelayedVerifyObservation {
            step_id,
            proposed_drafts,
            accepted_drafts: accepted_drafts.min(proposed_drafts),
        });
    }

    /// Drain and apply all harvested observations eligible at `current_step_id` (`<= N - lag`).
    pub fn apply_due_feedback(
        &mut self,
        current_step_id: u64,
        policy: &mut AdaptiveDraftPolicy,
    ) -> usize {
        let lag = self.config.feedback_lag_steps;
        let mut applied = 0usize;
        while let Some(front) = self.pending.front() {
            if front.step_id.saturating_add(lag) > current_step_id {
                break;
            }
            let obs = self.pending.pop_front().expect("checked front");
            policy.observe_acceptance(obs.proposed_drafts, obs.accepted_drafts);
            applied += 1;
            self.applied_observations = self.applied_observations.saturating_add(1);
        }
        applied
    }

    /// Select live draft width `K in 0..=max_k` for `current_step_id` after applying due N-2
    /// feedback, reusing [`AdaptiveDraftPolicy::select_draft_width_for_step`] (table hits,
    /// table-only miss -> 0, disabled/advisory/shadow guards, and `max_decode_kv_tokens`)
    /// while applying cooldown, hysteresis, and bypass recovery probing only when allowed.
    pub fn select_width_for_step(
        &mut self,
        current_step_id: u64,
        num_seqs: usize,
        decode_kv_tokens: u64,
        max_k: usize,
        is_mixed_step: bool,
        policy: &mut AdaptiveDraftPolicy,
    ) -> usize {
        if !policy.enabled || policy.advisory_only || policy.shadow_only {
            return if num_seqs == 0 { 0 } else { max_k };
        }
        self.apply_due_feedback(current_step_id, policy);
        if num_seqs == 0 || max_k == 0 {
            return 0;
        }
        if is_mixed_step && !policy.allow_mixed_step_adaptive {
            return max_k;
        }
        let policy_cap = if policy.max_draft_tokens > 0 {
            max_k.min(policy.max_draft_tokens)
        } else {
            max_k
        };
        let capped_max_k = policy_cap.min(policy.acceptance_by_pos.len());
        if capped_max_k == 0 {
            return 0;
        }

        let kv_hard_bypass =
            policy.max_decode_kv_tokens > 0 && decode_kv_tokens > policy.max_decode_kv_tokens;
        let table_hit = policy.lookup_table_draft_width(num_seqs, decode_kv_tokens);
        let table_only_miss =
            table_hit.is_none() && !policy.table.is_empty() && policy.verify_dense_curve.is_empty();
        let hard_constrained = kv_hard_bypass || table_hit.is_some() || table_only_miss;

        let candidate_k =
            policy.select_draft_width_for_step(num_seqs, decode_kv_tokens, max_k, is_mixed_step);

        // Hard constraints (max KV cap, explicit policy table entry, or table-only miss -> 0)
        // always take effect immediately and are never overridden by cooldown or bypass probing.
        if hard_constrained {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            return candidate_k;
        }

        let Some(prev_k) = self.current_k.map(|k| k.min(capped_max_k)) else {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            return candidate_k;
        };

        if prev_k == 0
            && candidate_k == 0
            && self.config.bypass_probe_interval_steps > 0
            && current_step_id.saturating_sub(self.last_probe_step.max(self.last_change_step))
                >= self.config.bypass_probe_interval_steps
        {
            self.last_probe_step = current_step_id;
            return 1.min(capped_max_k);
        }

        if candidate_k == prev_k {
            return prev_k;
        }

        if current_step_id.saturating_sub(self.last_change_step)
            < self.config.min_steps_between_changes
        {
            return prev_k;
        }

        let prev_tps =
            policy.expected_tps_for_width(num_seqs, decode_kv_tokens, prev_k, capped_max_k);
        let cand_tps =
            policy.expected_tps_for_width(num_seqs, decode_kv_tokens, candidate_k, capped_max_k);
        let margin = self.config.hysteresis_ratio.max(0.0);
        if cand_tps > prev_tps * (1.0 + margin) {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            candidate_k
        } else {
            prev_k
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "verifies all parsed policy governance & identity fields against runtime expectations and external approval registry"
)]
fn verify_active_policy_governance(
    computed_policy_sha256: &str,
    approval_id: Option<&str>,
    policy_model: &str,
    policy_backend_raw: &str,
    policy_backend: &str,
    policy_hardware: Option<&str>,
    policy_tp_size: Option<usize>,
    policy_engine_revision: Option<&str>,
    policy_wheel_sha256: Option<&str>,
    expectations: &AdaptiveDraftPolicyExpectations,
) -> std::result::Result<(), String> {
    let Some(policy_approval_id) = approval_id else {
        return Err(
            "active adaptive draft policy (`advisory_only=false`, `enabled=true`) requires non-empty `approval_id`"
                .to_owned(),
        );
    };
    let Some(exp_model) = expectations
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "active adaptive draft policy requires known runtime identity `model` (fail-closed)"
                .to_owned(),
        );
    };
    let Some(exp_backend_raw) = expectations
        .backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "active adaptive draft policy requires known runtime identity `backend` (fail-closed)"
                .to_owned(),
        );
    };
    let exp_backend = normalize_policy_backend(exp_backend_raw);
    if exp_backend.is_empty() || exp_backend == "auto" {
        return Err(format!(
            "active adaptive draft policy requires resolved runtime identity `backend` (got `{exp_backend_raw}`, fail-closed)"
        ));
    }
    if policy_backend != exp_backend {
        return Err(format!(
            "adaptive draft policy backend `{policy_backend_raw}` does not match expected backend `{exp_backend_raw}`"
        ));
    }
    let Some(policy_hw) = policy_hardware else {
        return Err(
            "active adaptive draft policy (`advisory_only=false`, `enabled=true`) requires non-empty `hardware`"
                .to_owned(),
        );
    };
    let Some(exp_hw) = expectations
        .hardware
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "active adaptive draft policy requires known runtime identity `hardware` (fail-closed)"
                .to_owned(),
        );
    };
    if !policy_hw.eq_ignore_ascii_case(exp_hw) {
        return Err(format!(
            "adaptive draft policy hardware `{policy_hw}` does not match expected hardware `{exp_hw}`"
        ));
    }
    let Some(policy_tp) = policy_tp_size.filter(|&tp| tp >= 1) else {
        return Err(
            "active adaptive draft policy (`advisory_only=false`, `enabled=true`) requires `tp_size >= 1`"
                .to_owned(),
        );
    };
    let Some(exp_tp) = expectations.tp_size.filter(|&tp| tp >= 1) else {
        return Err(
            "active adaptive draft policy requires known runtime identity `tp_size >= 1` (fail-closed)"
                .to_owned(),
        );
    };
    if policy_tp != exp_tp {
        return Err(format!(
            "adaptive draft policy tp_size `{policy_tp}` does not match expected tp_size `{exp_tp}`"
        ));
    }
    let Some(exp_rev) = expectations
        .engine_revision
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "active adaptive draft policy requires known runtime identity `engine_revision` (fail-closed)"
                .to_owned(),
        );
    };
    let Some(policy_rev) = policy_engine_revision else {
        return Err(format!(
            "adaptive draft policy missing required `engine_revision` (expected `{exp_rev}`)"
        ));
    };
    if !policy_rev.eq_ignore_ascii_case(exp_rev) {
        return Err(format!(
            "adaptive draft policy engine_revision `{policy_rev}` does not match expected engine_revision `{exp_rev}`"
        ));
    }
    let exp_wheel = expectations
        .wheel_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let Some(actual_wheel) = expectations
        .actual_wheel_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(
            "active adaptive draft policy requires verified actual loaded wheel SHA-256 (`actual_wheel_sha256`); declared pin alone is insufficient"
                .to_owned(),
        );
    };
    if !is_hex_sha256(actual_wheel) {
        return Err(format!(
            "active adaptive draft policy requires valid 64-hex `actual_wheel_sha256` (got `{actual_wheel}`)"
        ));
    }
    let pinned = exp_wheel.ok_or("active adaptive draft policy requires a declared wheel pin")?;
    if !is_hex_sha256(pinned) {
        return Err(format!(
            "runtime declared wheel pin `wheel_sha256` `{pinned}` is invalid (expected 64 hex chars)"
        ));
    }
    if !pinned.eq_ignore_ascii_case(actual_wheel) {
        return Err(format!(
            "declared wheel pin `{pinned}` does not match actual loaded wheel `{actual_wheel}`"
        ));
    }
    let Some(policy_wheel) = policy_wheel_sha256 else {
        return Err(format!(
            "adaptive draft policy missing required `wheel_sha256` for actual loaded wheel `{actual_wheel}`"
        ));
    };
    if !is_hex_sha256(policy_wheel) {
        return Err(format!(
            "adaptive draft policy `wheel_sha256` `{policy_wheel}` is invalid (expected 64 hex chars)"
        ));
    }
    if !policy_wheel.eq_ignore_ascii_case(pinned) {
        return Err(format!(
            "adaptive draft policy wheel_sha256 `{policy_wheel}` does not match expected wheel_sha256 `{pinned}`"
        ));
    }

    let Some(registry_path) = expectations
        .approval_registry_path
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    else {
        return Err(
            "active adaptive draft policy requires trusted external `approval_registry_path` \
             (`evolith.policy_approval_registry.v1`, via --spec-adaptive-approval-registry \
             or XENGINE_SPEC_ADAPTIVE_APPROVAL_REGISTRY)"
                .to_owned(),
        );
    };
    let registry_raw = fs::read_to_string(registry_path).map_err(|err| {
        format!(
            "failed to read adaptive draft policy approval registry `{}`: {err}",
            registry_path.display()
        )
    })?;
    let registry: PolicyApprovalRegistryFile =
        serde_json::from_str(&registry_raw).map_err(|err| {
            format!(
                "malformed adaptive draft policy approval registry JSON `{}`: {err}",
                registry_path.display()
            )
        })?;
    if registry.schema != POLICY_APPROVAL_REGISTRY_SCHEMA {
        return Err(format!(
            "unsupported adaptive draft policy approval registry schema `{}` (expected `{POLICY_APPROVAL_REGISTRY_SCHEMA}`)",
            registry.schema
        ));
    }
    let matching_records: Vec<&PolicyApprovalRecord> = registry
        .records
        .iter()
        .filter(|rec| rec.approval_id.trim() == policy_approval_id)
        .collect();
    let record = match matching_records.as_slice() {
        [] => {
            return Err(format!(
                "adaptive draft policy approval_id `{policy_approval_id}` not found in approval registry `{}`",
                registry_path.display()
            ));
        }
        [single] => *single,
        _ => {
            return Err(format!(
                "duplicate approval_id `{policy_approval_id}` entries in approval registry `{}`",
                registry_path.display()
            ));
        }
    };
    let status = record.status.trim();
    if status.eq_ignore_ascii_case("revoked") {
        return Err(format!(
            "adaptive draft policy approval_id `{policy_approval_id}` has been revoked in approval registry"
        ));
    }
    if status != "approved" {
        return Err(format!(
            "adaptive draft policy approval_id `{policy_approval_id}` has non-approved status `{status}` (expected `approved`)"
        ));
    }
    let rec_sha = record.policy_sha256.trim();
    if !is_hex_sha256(rec_sha) {
        return Err(format!(
            "approval record `{policy_approval_id}` has invalid `policy_sha256` `{rec_sha}` (expected 64 hex chars)"
        ));
    }
    if !rec_sha.eq_ignore_ascii_case(computed_policy_sha256) {
        return Err(format!(
            "adaptive draft policy canonical `policy_sha256` mismatch for approval_id `{policy_approval_id}` \
             (registry={rec_sha}, actual={computed_policy_sha256}); policy artifact was modified after approval"
        ));
    }
    let rec_model = record.model.trim();
    if rec_model.is_empty()
        || !rec_model.eq_ignore_ascii_case(policy_model)
        || !rec_model.eq_ignore_ascii_case(exp_model)
    {
        return Err(format!(
            "approval record `{policy_approval_id}` model `{rec_model}` does not match policy `{policy_model}` and runtime `{exp_model}`"
        ));
    }
    let rec_backend = normalize_policy_backend(&record.backend);
    if rec_backend.is_empty() || rec_backend != policy_backend || rec_backend != exp_backend {
        return Err(format!(
            "approval record `{policy_approval_id}` backend `{}` does not match policy `{policy_backend_raw}` and runtime `{exp_backend_raw}`",
            record.backend
        ));
    }
    let rec_hw = record.hardware.trim();
    if rec_hw.is_empty()
        || !rec_hw.eq_ignore_ascii_case(policy_hw)
        || !rec_hw.eq_ignore_ascii_case(exp_hw)
    {
        return Err(format!(
            "approval record `{policy_approval_id}` hardware `{rec_hw}` does not match policy `{policy_hw}` and runtime `{exp_hw}`"
        ));
    }
    if record.tp_size == 0 || record.tp_size != policy_tp || record.tp_size != exp_tp {
        return Err(format!(
            "approval record `{policy_approval_id}` tp_size `{}` does not match policy `{policy_tp}` and runtime `{exp_tp}`",
            record.tp_size
        ));
    }
    let rec_rev = record.engine_revision.trim();
    if rec_rev.is_empty()
        || !rec_rev.eq_ignore_ascii_case(policy_rev)
        || !rec_rev.eq_ignore_ascii_case(exp_rev)
    {
        return Err(format!(
            "approval record `{policy_approval_id}` engine_revision `{rec_rev}` does not match policy `{policy_rev}` and runtime `{exp_rev}`"
        ));
    }
    let Some(rec_wheel) = record
        .wheel_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Err(format!(
            "approval record `{policy_approval_id}` missing required `wheel_sha256`"
        ));
    };
    if !is_hex_sha256(rec_wheel) {
        return Err(format!(
            "approval record `{policy_approval_id}` has invalid `wheel_sha256` `{rec_wheel}` (expected 64 hex chars)"
        ));
    }
    if !rec_wheel.eq_ignore_ascii_case(policy_wheel) {
        return Err(format!(
            "approval record `{policy_approval_id}` wheel_sha256 `{rec_wheel}` does not match policy wheel_sha256 `{policy_wheel}`"
        ));
    }

    if !rec_wheel.eq_ignore_ascii_case(pinned) {
        return Err(format!(
            "approval record `{policy_approval_id}` wheel_sha256 `{rec_wheel}` does not match runtime wheel_sha256 `{pinned}`"
        ));
    }
    Ok(())
}

fn normalize_policy_backend(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cuda" | "sm120" => "sm120".to_owned(),
        "ppu" | "sail" => "sail".to_owned(),
        "npu" | "ascend" => "ascend".to_owned(),
        "hip" | "rocm" | "dcu" => "dcu".to_owned(),
        other => other.to_owned(),
    }
}

fn parse_cost_curve(
    raw: &[[f64; 2]],
    field_name: &str,
    require_strictly_positive: bool,
) -> std::result::Result<Vec<(usize, f64)>, String> {
    let mut curve = Vec::with_capacity(raw.len());
    for pair in raw {
        let tok_f = pair[0];
        let ms = pair[1];
        if !tok_f.is_finite() || tok_f < 1.0 || tok_f.fract() != 0.0 {
            return Err(format!(
                "adaptive draft policy `{field_name}` token count must be a positive integer (got {tok_f})"
            ));
        }
        let valid_ms = if require_strictly_positive {
            ms.is_finite() && ms > 0.0
        } else {
            ms.is_finite() && ms >= 0.0
        };
        if !valid_ms {
            return Err(format!(
                "adaptive draft policy `{field_name}` cost must be finite and {} (got {ms})",
                if require_strictly_positive {
                    "> 0.0"
                } else {
                    ">= 0.0"
                }
            ));
        }
        curve.push((tok_f as usize, ms));
    }
    Ok(curve)
}

#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    pub method: SpeculativeMethod,
    pub num_speculative_tokens: usize,
    pub prompt_lookup_max: usize,
    pub prompt_lookup_min: usize,
    /// Maximum active/in-flight batch size for speculative decoding (`0` = unlimited).
    /// When concurrency exceeds this threshold, prefill and decode bypass speculation
    /// and run pure decode CUDA Graphs with device-token overlap.
    pub max_spec_batch_size: usize,
    /// Optional high-concurrency batch threshold (`>= 1`; `0` = disabled) at or above which
    /// speculative verification/drafting truncates to `high_batch_num_tokens` tokens/seq.
    pub high_batch_threshold: usize,
    /// Draft tokens per sequence (`1..=num_speculative_tokens`; `0` = disabled) used when
    /// active decode concurrency is `>= high_batch_threshold`.
    pub high_batch_num_tokens: usize,
    /// Allow exact lossless stochastic speculative verification (`temperature > 0`) when no
    /// presence/frequency penalties or grammar constraints are active.
    pub allow_stochastic_verify: bool,
    /// Optional active decode batch-size cap (`0` = unlimited) for stochastic speculative
    /// verification (`any_sampling == true`). Greedy-only batches are never affected.
    pub stochastic_max_spec_batch_size: usize,
    /// Opt-in graph-bucket step-function adaptive draft width policy.
    pub adaptive: AdaptiveDraftPolicy,
}

/// Default active decode batch cap for Ascend Qwen4 MTP stochastic verification.
///
/// Stochastic verification cannot execute inside the greedy fused verify+rollback+MTP NPU
/// graph, so at concurrency >= 16 the non-fused verify+draft step costs ~2.2x a pure decode
/// step while acceptance drops at `temperature=1.0`. Capping stochastic drafts at batch <= 8
/// keeps single-stream/low-concurrency latency gains without regressing high-concurrency TPS.
pub const ASCEND_QWEN4_STOCHASTIC_VERIFY_MAX_BATCH_SIZE: usize = 8;

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            method: SpeculativeMethod::None,
            num_speculative_tokens: 0,
            prompt_lookup_max: 5,
            prompt_lookup_min: 2,
            max_spec_batch_size: 0,
            high_batch_threshold: 0,
            high_batch_num_tokens: 0,
            allow_stochastic_verify: false,
            stochastic_max_spec_batch_size: 0,
            adaptive: AdaptiveDraftPolicy::default(),
        }
    }
}

impl SpeculativeConfig {
    pub fn enabled(&self) -> bool {
        self.method != SpeculativeMethod::None
    }

    pub fn is_batch_bypassed(&self, batch_size: usize) -> bool {
        self.enabled() && self.max_spec_batch_size > 0 && batch_size > self.max_spec_batch_size
    }

    /// Whether a decode batch containing sampling requests (`any_sampling == true`) must
    /// bypass speculative verification to avoid non-fused high-concurrency overhead.
    /// Greedy-only batches (`any_sampling == false`) are never affected.
    #[inline]
    pub fn is_stochastic_verify_batch_bypassed(
        &self,
        decode_batch_size: usize,
        any_sampling: bool,
    ) -> bool {
        self.enabled()
            && self.allow_stochastic_verify
            && any_sampling
            && self.stochastic_max_spec_batch_size > 0
            && decode_batch_size > self.stochastic_max_spec_batch_size
    }

    pub fn effective_num_tokens(&self, active_batch_size: usize) -> usize {
        if !self.enabled() || self.is_batch_bypassed(active_batch_size) {
            return 0;
        }
        if self.high_batch_threshold > 0
            && self.high_batch_num_tokens > 0
            && active_batch_size >= self.high_batch_threshold
        {
            self.high_batch_num_tokens.min(self.num_speculative_tokens)
        } else {
            self.num_speculative_tokens
        }
    }

    /// Select effective draft width for a step with `active_batch_size` decode sequences,
    /// `decode_kv_tokens` aggregate KV context tokens, and `is_mixed_step` indicator.
    ///
    /// When `self.adaptive.enabled` is `false`, behaves identically to
    /// [`Self::effective_num_tokens`]. On mixed prefill+decode steps (`is_mixed_step == true`),
    /// falls back to the static width unless `adaptive.allow_mixed_step_adaptive` is true.
    pub fn effective_num_tokens_for_step(
        &self,
        active_batch_size: usize,
        decode_kv_tokens: u64,
        is_mixed_step: bool,
    ) -> usize {
        self.draft_width_with_context(active_batch_size, || (decode_kv_tokens, is_mixed_step))
    }

    pub(crate) fn draft_width_with_context(
        &self,
        active_batch_size: usize,
        context: impl FnOnce() -> (u64, bool),
    ) -> usize {
        let static_k = self.effective_num_tokens(active_batch_size);
        if static_k == 0 || !self.adaptive.enabled {
            return static_k;
        }
        let (decode_kv_tokens, is_mixed_step) = context();
        if is_mixed_step && !self.adaptive.allow_mixed_step_adaptive {
            return static_k;
        }
        self.adaptive.select_draft_width_for_step(
            active_batch_size,
            decode_kv_tokens,
            static_k,
            is_mixed_step,
        )
    }

    /// Record one verified sequence's speculative outcome into the live adaptive acceptance EMA.
    pub fn observe_acceptance(&mut self, num_drafts: usize, accepted_drafts: usize) {
        if self.adaptive.enabled {
            self.adaptive
                .observe_acceptance(num_drafts, accepted_drafts);
        }
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.enabled() {
            if self.high_batch_threshold != 0 || self.high_batch_num_tokens != 0 {
                return Err(
                    "--spec-high-batch-threshold and --spec-high-batch-tokens require --speculative-method"
                        .to_owned(),
                );
            }
            if self.adaptive.enabled {
                return Err("adaptive draft policy requires --speculative-method".to_owned());
            }
            return Ok(());
        }
        if !(1..=7).contains(&self.num_speculative_tokens) {
            return Err("num_speculative_tokens must be in 1..=7".to_owned());
        }
        if (self.high_batch_threshold > 0) != (self.high_batch_num_tokens > 0) {
            return Err(
                "high_batch_threshold and high_batch_num_tokens must both be > 0 when enabled"
                    .to_owned(),
            );
        }
        if self.high_batch_num_tokens > self.num_speculative_tokens {
            return Err("high_batch_num_tokens must be <= num_speculative_tokens".to_owned());
        }
        if self.prompt_lookup_min == 0 || self.prompt_lookup_max < self.prompt_lookup_min {
            return Err("prompt lookup bounds must satisfy 1 <= min <= max".to_owned());
        }
        self.adaptive.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvCalibration {
    pub utilization: f64,
    pub auto_swa: bool,
}

impl KvCalibration {
    fn validate(
        self,
        reports: &[(u32, usize)],
        min_pages: u32,
        max_pages: u32,
        min_active: usize,
        swa_cap: usize,
    ) -> Result<(u32, usize)> {
        let Some(&(pages, swa)) = reports.first() else {
            return Err(EngineError::Protocol("no KV capacity reports".into()));
        };
        if reports.iter().any(|&pair| pair != (pages, swa))
            || !(min_pages..=max_pages).contains(&pages)
            || swa > swa_cap
            || (!self.auto_swa && swa != swa_cap)
            || (swa_cap != 0 && (swa <= min_active || swa >= pages as usize))
        {
            return Err(EngineError::Protocol(format!(
                "invalid or inconsistent KV/SWA capacity reports {reports:?} (KV {min_pages}..={max_pages}, SWA cap {swa_cap})"
            )));
        }
        Ok((pages, swa))
    }
}

/// Explicit Python worker and micro-step / real-model launch parameters.
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    pub python_executable: PathBuf,
    pub worker_root: PathBuf,
    pub adaptive_wheel: Option<PathBuf>,
    pub hidden_size: u32,
    pub output_features: u32,
    pub router_experts: u32,
    pub router_top_k: u32,
    pub allreduce_blocks: u32,
    pub allreduce_threads: u32,
    pub allreduce_blocks_explicit: bool,
    pub allreduce_threads_explicit: bool,
    pub model_dir: Option<PathBuf>,
    pub num_kv_pages: u32,
    pub kv_calibration: Option<KvCalibration>,
    pub num_recurrent_checkpoints: u32,
    /// Host DRAM KV cache blocks per GPU (`0` disables DRAM offload and `sm_h2d` channel isolation).
    pub dram_kv_blocks: usize,
    /// Decoupled SWA 128-token KV pages per GPU for DeepSeek-V4.1 (`0` disables decoupling).
    pub swa_kv_pages: usize,
    pub max_model_len: Option<usize>,
    pub disable_vision: bool,
    pub enable_sleep_mode: bool,
    /// Expert-parallel placement scope (`group` or `node` for zero-migration P/D switching).
    pub ep_placement_scope: String,
    /// Active redundant expert replicas per node-scoped EP rank (`0` = base shard only).
    pub ep_active_extra_replicas: u32,
    /// Cross-node Shared L2 KV backend configuration (e.g. Mooncake RDMA).
    pub shared_l2: xe_kv::SharedL2Config,
    /// Scheduler Attention Data-Parallel width (`1`, `2`, or `4`) synchronized with worker `dp_size`.
    pub attention_dp_width: usize,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

/// Complete engine run configuration; every behavioral parameter is explicit.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub shm_name: String,
    pub geometry: xe_wire::ShmGeometry,
    pub max_prefill_chunk: usize,
    pub steps: u64,
    pub token_counts: Vec<u32>,
    pub launch: WorkerLaunchConfig,
    pub speculative: SpeculativeConfig,
    pub ready_timeout: Duration,
    pub step_timeout: Duration,
    pub heartbeat_timeout: Duration,
}

#[derive(Debug)]
pub enum EngineError {
    Transport(ShmError),
    Io(io::Error),
    Protocol(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport(error) => write!(formatter, "shared-memory transport: {error}"),
            Self::Io(error) => write!(formatter, "worker I/O: {error}"),
            Self::Protocol(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<ShmError> for EngineError {
    fn from(error: ShmError) -> Self {
        Self::Transport(error)
    }
}

impl From<io::Error> for EngineError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Default)]
struct WorkerProcesses(Vec<Child>);

impl WorkerProcesses {
    fn check_alive(&mut self) -> Result<()> {
        for (rank, child) in self.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                return Err(EngineError::Protocol(format!(
                    "GPU worker rank {rank} exited prematurely with status {status}"
                )));
            }
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        for child in &mut self.0 {
            let status = child.wait()?;
            if !status.success() {
                return Err(EngineError::Protocol(format!(
                    "GPU worker exited with status {status}"
                )));
            }
        }
        Ok(())
    }

    fn terminate_all(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
        }
        for child in &mut self.0 {
            let _ = child.wait();
        }
        self.0.clear();
    }
}

impl Drop for WorkerProcesses {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// Aggregate timing measurements. All latency fields are integer microseconds.
#[derive(Debug, Clone)]
pub struct CoordinatorMetrics {
    pub world_size: u32,
    pub steps: u64,
    pub init_wall_us: u64,
    pub total_wall_us: u64,
    pub gpu_exec_us: u64,
    pub prepare_next_us: u64,
    pub hidden_prepare_us: u64,
    pub control_plane_ipc_us: u64,
    pub publish_signal_us: u64,
    pub accepted_tokens: u64,
    pub worker_numa_nodes: Vec<i32>,
    pub round_trip_samples_us: Vec<u64>,
    pub control_plane_samples_us: Vec<u64>,
}

impl CoordinatorMetrics {
    pub fn overlap_hiding_efficiency(&self) -> f64 {
        ratio(self.hidden_prepare_us, self.prepare_next_us)
    }

    pub fn serial_equivalent_us(&self) -> u64 {
        self.total_wall_us + self.hidden_prepare_us
    }

    pub fn overlap_speedup(&self) -> f64 {
        ratio(self.serial_equivalent_us(), self.total_wall_us)
    }

    pub fn to_json_pretty(&self) -> String {
        let numa_json = self
            .worker_numa_nodes
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            concat!(
                "{{\n",
                "  \"engine\": \"xengine\",\n",
                "  \"world_size\": {},\n",
                "  \"worker_numa_nodes\": [{}],\n",
                "  \"steps\": {},\n",
                "  \"init_wall_us\": {},\n",
                "  \"total_wall_us\": {},\n",
                "  \"mean_step_us\": {:.3},\n",
                "  \"mean_gpu_exec_us\": {:.3},\n",
                "  \"mean_control_plane_ipc_us\": {:.3},\n",
                "  \"control_plane_p50_us\": {},\n",
                "  \"control_plane_p95_us\": {},\n",
                "  \"control_plane_p99_us\": {},\n",
                "  \"round_trip_p50_us\": {},\n",
                "  \"round_trip_p95_us\": {},\n",
                "  \"round_trip_p99_us\": {},\n",
                "  \"mean_publish_signal_us\": {:.3},\n",
                "  \"prepare_next_us\": {},\n",
                "  \"mean_prepare_next_us_per_step\": {:.3},\n",
                "  \"hidden_prepare_us\": {},\n",
                "  \"overlap_hiding_efficiency\": {:.6},\n",
                "  \"overlap_speedup\": {:.6},\n",
                "  \"accepted_tokens\": {}\n",
                "}}\n"
            ),
            self.world_size,
            numa_json,
            self.steps,
            self.init_wall_us,
            self.total_wall_us,
            ratio(self.total_wall_us, self.steps),
            ratio(self.gpu_exec_us, self.steps),
            ratio(self.control_plane_ipc_us, self.steps),
            percentile(&self.control_plane_samples_us, 50),
            percentile(&self.control_plane_samples_us, 95),
            percentile(&self.control_plane_samples_us, 99),
            percentile(&self.round_trip_samples_us, 50),
            percentile(&self.round_trip_samples_us, 95),
            percentile(&self.round_trip_samples_us, 99),
            ratio(self.publish_signal_us, self.steps),
            self.prepare_next_us,
            ratio(self.prepare_next_us, self.steps),
            self.hidden_prepare_us,
            self.overlap_hiding_efficiency(),
            self.overlap_speedup(),
            self.accepted_tokens,
        )
    }
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn percentile(samples: &[u64], percentile: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = (sorted.len() - 1) * percentile / 100;
    sorted[index]
}

/// Owns every worker, descriptor, mapping, and rendezvous file for one run.
#[derive(Debug)]
pub struct WorkerCoordinator {
    workers: WorkerProcesses,
    plan_events: Vec<EventFd>,
    done_events: Vec<EventFd>,
    pending_done_signals: Vec<u64>,
    last_published_step: u64,
    arena: SharedMemoryArena,
    layout: ShmLayout,
    config: EngineConfig,
    rendezvous_file: PathBuf,
}

#[cfg(test)]
pub(crate) struct InMemoryTestWorker {
    pub(crate) arena: SharedMemoryArena,
    pub(crate) layout: ShmLayout,
    pub(crate) plan_event: EventFd,
    pub(crate) done_event: EventFd,
}

impl WorkerCoordinator {
    /// Create the ABI region, spawn ranks `0..world_size`, and inherit explicit eventfds.
    pub fn launch(config: EngineConfig) -> Result<Self> {
        validate_config(&config)?;
        let layout = ShmLayout::compute(config.geometry)?;
        let mut arena = SharedMemoryArena::create(&config.shm_name, layout.total_bytes)?;
        arena.initialize(&layout)?;
        // Unlink `/dev/shm/<name>` BEFORE spawning children and pass the live open FD via
        // `dup2` in `pre_exec`, eliminating even a millisecond-scale SIGKILL leak window.
        arena.unlink_now()?;
        let world_size = config.geometry.world_size as usize;
        let plan_events = (0..config.geometry.world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let done_events = (0..config.geometry.world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let rendezvous_file = std::env::temp_dir().join(format!("{}_gloo", config.shm_name));
        let workers = spawn_workers(
            &config,
            arena.as_raw_fd(),
            &plan_events,
            &done_events,
            &rendezvous_file,
        )?;
        Ok(Self {
            workers,
            plan_events,
            done_events,
            pending_done_signals: vec![0; world_size],
            last_published_step: 0,
            arena,
            layout,
            config,
            rendezvous_file,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_in_memory_test(config: EngineConfig) -> Result<Self> {
        let layout = ShmLayout::compute(config.geometry)?;
        let mut arena = SharedMemoryArena::create(&config.shm_name, layout.total_bytes)?;
        arena.initialize(&layout)?;
        arena.unlink_now()?;
        let world_size = config.geometry.world_size as usize;
        let plan_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let done_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        for rank in 0..world_size {
            let st = arena.worker_state(rank)?;
            st.status_code.store(WORKER_STATUS_READY, Ordering::Release);
            st.error_code.store(0, Ordering::Release);
            st.ready_step_id.store(0, Ordering::Release);
            st.heartbeat_ns.store(1, Ordering::Release);
        }
        Ok(Self {
            workers: WorkerProcesses::default(),
            plan_events,
            done_events,
            pending_done_signals: vec![0; world_size],
            last_published_step: 0,
            arena,
            layout,
            rendezvous_file: PathBuf::new(),
            config,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_in_memory_worker_test(
        config: EngineConfig,
    ) -> Result<(Self, InMemoryTestWorker)> {
        let layout = ShmLayout::compute(config.geometry)?;
        let mut arena = SharedMemoryArena::create(&config.shm_name, layout.total_bytes)?;
        arena.initialize(&layout)?;
        let worker_arena = SharedMemoryArena::open(&config.shm_name, layout.total_bytes, true)?;
        arena.unlink_now()?;
        let world_size = config.geometry.world_size as usize;
        let plan_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let done_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        for rank in 0..world_size {
            let st = arena.worker_state(rank)?;
            st.status_code.store(WORKER_STATUS_READY, Ordering::Release);
            st.error_code.store(0, Ordering::Release);
            st.ready_step_id.store(0, Ordering::Release);
            st.heartbeat_ns.store(1, Ordering::Release);
        }
        let worker = InMemoryTestWorker {
            arena: worker_arena,
            layout,
            plan_event: plan_events[0].try_clone()?,
            done_event: done_events[0].try_clone()?,
        };
        let coord = Self {
            workers: WorkerProcesses::default(),
            plan_events,
            done_events,
            pending_done_signals: vec![0; world_size],
            last_published_step: 0,
            arena,
            layout,
            rendezvous_file: PathBuf::new(),
            config,
        };
        Ok((coord, worker))
    }

    #[cfg(test)]
    pub(crate) fn arena(&self) -> &SharedMemoryArena {
        &self.arena
    }

    #[cfg(test)]
    pub(crate) fn signal_rank_done(&self, rank: usize) -> Result<()> {
        self.done_events[rank].write(1)?;
        Ok(())
    }

    /// Wait for GPU initialization, execute all steps, and gracefully stop every worker.
    pub fn run(mut self) -> Result<CoordinatorMetrics> {
        let init_start = Instant::now();
        self.wait_all(0, self.config.ready_timeout, true)?;
        // Unlink `/dev/shm/<name>` immediately once every worker has attached so even SIGKILL
        // leaves zero orphaned POSIX shared-memory objects.
        self.arena.unlink_now()?;
        let init_wall_us = duration_us(init_start.elapsed());
        let mut worker_numa_nodes = Vec::with_capacity(self.config.geometry.world_size as usize);
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            worker_numa_nodes.push(state.numa_node.load(Ordering::Acquire));
        }
        let wall_start = Instant::now();
        self.prepare_step(1, StepOpcode::NormalStep)?;
        let mut metrics = CoordinatorMetrics {
            world_size: self.config.geometry.world_size,
            steps: self.config.steps,
            init_wall_us,
            total_wall_us: 0,
            gpu_exec_us: 0,
            prepare_next_us: 0,
            hidden_prepare_us: 0,
            control_plane_ipc_us: 0,
            publish_signal_us: 0,
            accepted_tokens: 0,
            worker_numa_nodes,
            round_trip_samples_us: Vec::with_capacity(self.config.steps as usize),
            control_plane_samples_us: Vec::with_capacity(self.config.steps as usize),
        };

        for step_id in 1..=self.config.steps {
            let round_trip_start = Instant::now();
            let signal_start = Instant::now();
            self.publish_prepared(step_id)?;
            let signal_us = duration_us(signal_start.elapsed());
            metrics.publish_signal_us += signal_us;

            let mut prepare_us = 0;
            if step_id < self.config.steps {
                let prepare_start = Instant::now();
                self.prepare_step(step_id + 1, StepOpcode::NormalStep)?;
                prepare_us = duration_us(prepare_start.elapsed());
                metrics.prepare_next_us += prepare_us;
            }

            self.wait_all(step_id, self.config.step_timeout, false)?;
            let result = self.arena.result_slot(&self.layout, slot(step_id))?;
            if result.completed_step_id()? != step_id {
                return Err(EngineError::Protocol(format!(
                    "rank 0 returned the wrong completed step for {step_id}"
                )));
            }
            let header = result.header()?;
            if header.status_code != 0 {
                return Err(EngineError::Protocol(format!(
                    "rank 0 failed step {step_id} with status {}",
                    header.status_code
                )));
            }
            let round_trip_us = duration_us(round_trip_start.elapsed());
            let gpu_us = u64::from(header.gpu_exec_us);
            let control_us = round_trip_us.saturating_sub(gpu_us.max(prepare_us));
            metrics.gpu_exec_us += gpu_us;
            metrics.control_plane_ipc_us += control_us;
            metrics.hidden_prepare_us += prepare_us.min(gpu_us);
            metrics.round_trip_samples_us.push(round_trip_us);
            metrics.control_plane_samples_us.push(control_us);
            for output in &result.outputs()?[..header.num_seq_results as usize] {
                metrics.accepted_tokens += u64::from(output.num_accepted);
            }
        }

        self.shutdown(self.config.steps + 1)?;
        let (recompilations, _) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        if recompilations > 0 {
            return Err(EngineError::Protocol(format!(
                "worker recorded {recompilations} unexpected runtime Triton JIT recompilations"
            )));
        }
        metrics.total_wall_us = duration_us(wall_start.elapsed());
        Ok(metrics)
    }

    pub(crate) fn wait_workers_ready(&mut self) -> Result<(u64, Vec<i32>)> {
        let init_start = Instant::now();
        self.wait_all(0, self.config.ready_timeout, true)?;
        self.arena.unlink_now()?;
        let init_wall_us = duration_us(init_start.elapsed());
        let mut worker_numa_nodes = Vec::with_capacity(self.config.geometry.world_size as usize);
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            worker_numa_nodes.push(state.numa_node.load(Ordering::Acquire));
        }
        if let Some(calibration) = self.config.launch.kv_calibration {
            let reports = (0..self.config.geometry.world_size as usize)
                .map(|rank| {
                    let state = self.arena.worker_state(rank)?;
                    Ok((
                        state.kv_pages.load(Ordering::Acquire),
                        state.swa_pages.load(Ordering::Acquire) as usize,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let launch = &mut self.config.launch;
            (launch.num_kv_pages, launch.swa_kv_pages) = calibration.validate(
                &reports,
                self.config.geometry.max_pages_per_seq,
                launch.num_kv_pages,
                3 * self.config.geometry.max_seqs as usize,
                launch.swa_kv_pages,
            )?;
        }
        Ok((init_wall_us, worker_numa_nodes))
    }

    pub(crate) fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub(crate) fn config_mut(&mut self) -> &mut EngineConfig {
        &mut self.config
    }

    pub(crate) fn plan_slot_mut(&mut self, step_id: u64) -> Result<xe_shm::StepPlanSlotMut<'_>> {
        Ok(self.arena.plan_slot_mut(&self.layout, slot(step_id))?)
    }

    pub(crate) fn result_slot(&self, step_id: u64) -> Result<xe_shm::ResultSlot<'_>> {
        Ok(self.arena.result_slot(&self.layout, slot(step_id))?)
    }

    #[cfg(test)]
    pub(crate) fn result_slot_mut(&mut self, step_id: u64) -> Result<xe_shm::ResultSlotMut<'_>> {
        Ok(self.arena.result_slot_mut(&self.layout, slot(step_id))?)
    }

    pub(crate) fn publish_step(&mut self, step_id: u64) -> Result<()> {
        self.publish_prepared(step_id)
    }

    pub(crate) fn wait_step_completed(&mut self, step_id: u64) -> Result<()> {
        self.wait_all(step_id, self.config.step_timeout, false)
    }

    pub(crate) fn shutdown_and_wait(mut self, step_id: u64) -> Result<()> {
        self.shutdown(step_id)?;
        let (recompilations, _) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        if recompilations > 0 {
            return Err(EngineError::Protocol(format!(
                "worker recorded {recompilations} unexpected runtime Triton JIT recompilations"
            )));
        }
        Ok(())
    }

    pub(crate) fn shutdown_and_wait_with_stats(mut self, step_id: u64) -> Result<(u32, u32)> {
        self.shutdown(step_id)?;
        let (recompilations, watched) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        Ok((recompilations, watched))
    }

    pub(crate) fn check_workers_healthy(&mut self) -> Result<()> {
        if let Err(err) = self.workers.check_alive() {
            let _ = self.arena.signal_abort();
            return Err(err);
        }
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            let status = state.status_code.load(Ordering::Acquire);
            let error_code = state.error_code.load(Ordering::Acquire);
            if status == WORKER_STATUS_ERROR || error_code != 0 {
                let _ = self.arena.signal_abort();
                return Err(EngineError::Protocol(format!(
                    "rank {rank} reported worker error {error_code}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn current_triton_recompilations(&self) -> u32 {
        self.read_shutdown_triton_stats()
            .map_or(0, |(recompilations, _)| recompilations)
    }

    fn read_shutdown_triton_stats(&self) -> Result<(u32, u32)> {
        let mut max_recompilations = 0u32;
        let mut watched_kernels = 0u32;
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            let recomp = state.triton_recompilations.load(Ordering::Acquire);
            max_recompilations = max_recompilations.max(recomp);
            if rank == 0 {
                watched_kernels = state.watched_kernels.load(Ordering::Acquire);
            }
        }
        Ok((max_recompilations, watched_kernels))
    }

    fn prepare_step(&mut self, step_id: u64, opcode: StepOpcode) -> Result<()> {
        let token_count = if opcode == StepOpcode::Shutdown {
            0
        } else {
            self.config.token_counts[(step_id - 1) as usize % self.config.token_counts.len()]
        };
        if token_count > self.config.geometry.max_step_tokens
            || token_count > self.config.geometry.max_decoder_rows
        {
            return Err(EngineError::Protocol(format!(
                "token count {token_count} exceeds configured geometry"
            )));
        }
        let num_seqs = token_count.min(self.config.geometry.max_seqs);
        let mut plan = self.arena.plan_slot_mut(&self.layout, slot(step_id))?;
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: opcode as u32,
            num_seqs,
            num_encoder_tokens: token_count,
            encoder_graph_bucket: 0,
            num_decoder_rows: token_count,
            decoder_graph_bucket: 0,
            num_sample_rows: num_seqs,
            is_dspark_verify: 0,
            flags: 0,
            _reserved: [0; 3],
        };
        let rows = token_count as usize;
        {
            let token_ids = plan.token_ids_mut()?;
            for (row, dst) in token_ids[..rows].iter_mut().enumerate() {
                *dst = ((step_id as i32 * 131 + row as i32 * 17) % 32_000).abs();
            }
        }
        plan.positions_mut()?[..rows].fill(step_id as i32 - 1);
        {
            let req_slot_ids = plan.req_slot_ids_mut()?;
            let denom = num_seqs.max(1);
            for (row, dst) in req_slot_ids[..rows].iter_mut().enumerate() {
                *dst = (row as u32 % denom) as i32;
            }
        }
        let seqs = num_seqs as usize;
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (index, dst) in sample_rows[..seqs].iter_mut().enumerate() {
                *dst = index as i32;
            }
        }
        plan.seq_lens_mut()?[..seqs].fill(step_id as i32);
        {
            let query_start_loc = plan.query_start_loc_mut()?;
            for (index, dst) in query_start_loc[..seqs].iter_mut().enumerate() {
                *dst = index as i32;
            }
            query_start_loc[seqs] = num_seqs as i32;
        }
        Ok(())
    }

    fn publish_prepared(&mut self, step_id: u64) -> Result<()> {
        self.last_published_step = step_id;
        self.arena
            .plan_slot_mut(&self.layout, slot(step_id))?
            .publish(step_id)?;
        for event in &self.plan_events {
            event.write(1)?;
        }
        Ok(())
    }

    fn wait_all(&mut self, step_id: u64, timeout: Duration, initializing: bool) -> Result<()> {
        let start_now = Instant::now();
        let deadline = start_now + timeout;
        let stall_limit = self.config.heartbeat_timeout.min(timeout);
        let world_size = self.config.geometry.world_size as usize;
        let mut hb_tracker = [(0u64, start_now); MAX_WORKERS];
        for (peer, slot_entry) in hb_tracker.iter_mut().enumerate().take(world_size) {
            let hb = self
                .arena
                .worker_state(peer)?
                .heartbeat_ns
                .load(Ordering::Acquire);
            *slot_entry = (hb, start_now);
        }

        for rank in 0..world_size {
            if self.pending_done_signals[rank] > 0 {
                self.pending_done_signals[rank] -= 1;
            } else {
                loop {
                    if initializing
                        && self
                            .config
                            .launch
                            .cancel_flag
                            .as_ref()
                            .is_some_and(|flag| flag.load(Ordering::Acquire))
                    {
                        let _ = self.arena.signal_abort();
                        return Err(EngineError::Protocol(
                            "engine launch cancelled by shutdown signal".to_owned(),
                        ));
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        let _ = self.arena.signal_abort();
                        return Err(EngineError::Protocol(format!(
                            "rank {rank} timed out waiting for phase {step_id}"
                        )));
                    }
                    let slice_end = (now + Duration::from_millis(200)).min(deadline);
                    match self.done_events[rank].wait_until(slice_end) {
                        Ok(()) => break,
                        Err(_) => {
                            if let Err(err) = self.workers.check_alive() {
                                let _ = self.arena.signal_abort();
                                return Err(err);
                            }
                            if let Err(err) = check_peer_states_and_heartbeats(
                                &self.arena,
                                world_size,
                                step_id,
                                initializing,
                                stall_limit,
                                Instant::now(),
                                &mut hb_tracker[..world_size],
                            ) {
                                let _ = self.arena.signal_abort();
                                return Err(err);
                            }
                        }
                    }
                }
                let signals = self.done_events[rank].read()?;
                self.pending_done_signals[rank] += signals.saturating_sub(1);
            }
            if let Err(err) = verify_rank_ready_state(
                &self.arena,
                rank,
                step_id,
                self.last_published_step,
                initializing,
            ) {
                let _ = self.arena.signal_abort();
                return Err(err);
            }
        }
        Ok(())
    }

    fn shutdown(&mut self, step_id: u64) -> Result<()> {
        self.prepare_step(step_id, StepOpcode::Shutdown)?;
        self.publish_prepared(step_id)?;
        self.wait_all(step_id, self.config.step_timeout, false)
    }
}

impl Drop for WorkerCoordinator {
    fn drop(&mut self) {
        let _ = self.arena.signal_abort();
        self.workers.terminate_all();
        let _ = fs::remove_file(&self.rendezvous_file);
        for suffix in ["_ar", "_ar_argmax"] {
            if let Ok(c_name) = CString::new(format!("/{}{suffix}", self.config.shm_name)) {
                // SAFETY: `c_name` is a valid NUL-terminated POSIX shared-memory object name.
                unsafe {
                    let _ = libc::shm_unlink(c_name.as_ptr());
                }
            }
        }
    }
}

fn spawn_workers(
    config: &EngineConfig,
    source_shm_fd: i32,
    plan_events: &[EventFd],
    done_events: &[EventFd],
    rendezvous_file: &PathBuf,
) -> Result<WorkerProcesses> {
    let mut workers = WorkerProcesses::default();
    let allreduce_name = format!("{}_ar", config.shm_name);
    for rank in 0..config.geometry.world_size as usize {
        let inherited_plan_fd = INHERITED_PLAN_FD_BASE + rank as i32;
        let inherited_done_fd = INHERITED_DONE_FD_BASE + rank as i32;
        let inherited_shm_fd = INHERITED_SHM_FD_BASE + rank as i32;
        let source_plan_fd = plan_events[rank].as_raw_fd();
        let source_done_fd = done_events[rank].as_raw_fd();
        let mut command = Command::new(&config.launch.python_executable);
        command
            .arg("-u")
            .arg("-m")
            .arg("xengine_worker.runtime_loop")
            .arg("--shm-name")
            .arg(&config.shm_name)
            .arg("--shm-fd")
            .arg(inherited_shm_fd.to_string())
            .arg("--rank")
            .arg(rank.to_string())
            .arg("--plan-fd")
            .arg(inherited_plan_fd.to_string())
            .arg("--done-fd")
            .arg(inherited_done_fd.to_string())
            .arg("--allreduce-name")
            .arg(&allreduce_name)
            .arg("--dist-init-file")
            .arg(rendezvous_file)
            .arg("--hidden-size")
            .arg(config.launch.hidden_size.to_string())
            .arg("--output-features")
            .arg(config.launch.output_features.to_string())
            .arg("--router-experts")
            .arg(config.launch.router_experts.to_string())
            .arg("--router-top-k")
            .arg(config.launch.router_top_k.to_string())
            .arg("--allreduce-blocks")
            .arg(config.launch.allreduce_blocks.to_string())
            .arg("--allreduce-threads")
            .arg(config.launch.allreduce_threads.to_string())
            .arg("--num-kv-pages")
            .arg(config.launch.num_kv_pages.to_string());
        if config.launch.allreduce_blocks_explicit {
            command.arg("--allreduce-blocks-explicit");
        }
        if config.speculative.adaptive.enabled {
            let wheel = config.launch.adaptive_wheel.as_ref().ok_or_else(|| {
                EngineError::Protocol("active adaptive policy requires a worker wheel".into())
            })?;
            let sha = config
                .speculative
                .adaptive
                .wheel_sha256
                .as_ref()
                .ok_or_else(|| {
                    EngineError::Protocol("active adaptive policy requires a wheel digest".into())
                })?;
            command.arg("--adaptive-wheel").arg(wheel).arg(sha);
        }
        if config.launch.allreduce_threads_explicit {
            command.arg("--allreduce-threads-explicit");
        }
        if let Some(model_dir) = &config.launch.model_dir {
            command.arg("--model-dir").arg(model_dir);
        }
        let pythonpath = match std::env::var_os("PYTHONPATH") {
            Some(existing) if !existing.is_empty() => {
                let mut joined = config.launch.worker_root.as_os_str().to_os_string();
                joined.push(":");
                joined.push(existing);
                joined
            }
            _ => config.launch.worker_root.as_os_str().to_os_string(),
        };
        command
            .env("PYTHONPATH", pythonpath)
            .env("PYTHONUNBUFFERED", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        if std::env::var_os("NCCL_IB_DISABLE").is_none() {
            command.env("NCCL_IB_DISABLE", "1");
        }
        if let Some(max_model_len) = config.launch.max_model_len {
            command.env("XENGINE_MAX_MODEL_LEN", max_model_len.to_string());
        }
        if config.launch.num_recurrent_checkpoints > 0 {
            command.env(
                "XENGINE_NUM_RECURRENT_CHECKPOINTS",
                config.launch.num_recurrent_checkpoints.to_string(),
            );
        }
        if config.launch.dram_kv_blocks > 0 {
            command.env(
                "XENGINE_DRAM_KV_BLOCKS",
                config.launch.dram_kv_blocks.to_string(),
            );
        }
        command
            .env_remove("XENGINE_INTERNAL_KV_BUDGET")
            .env_remove("XENGINE_INTERNAL_AUTO_SWA");
        if let Some(calibration) = config.launch.kv_calibration {
            command.env(
                "XENGINE_INTERNAL_KV_BUDGET",
                calibration.utilization.to_string(),
            );
            command.env(
                "XENGINE_INTERNAL_AUTO_SWA",
                if calibration.auto_swa { "1" } else { "0" },
            );
        }
        if config.launch.swa_kv_pages > 0 {
            command.env(
                "XENGINE_SWA_KV_PAGES",
                config.launch.swa_kv_pages.to_string(),
            );
        } else {
            command.env_remove("XENGINE_SWA_KV_PAGES");
        }
        if config.launch.disable_vision {
            command.env("XENGINE_DISABLE_VISION", "1");
        } else {
            command.env_remove("XENGINE_DISABLE_VISION");
        }
        if config.launch.enable_sleep_mode {
            command.env("XENGINE_ENABLE_SLEEP_MODE", "1");
        } else {
            command.env_remove("XENGINE_ENABLE_SLEEP_MODE");
        }
        if !config.launch.ep_placement_scope.is_empty() {
            command.env(
                "XENGINE_EP_PLACEMENT_SCOPE",
                &config.launch.ep_placement_scope,
            );
        }
        command.env(
            "XENGINE_EP_ACTIVE_EXTRA_REPLICAS",
            config.launch.ep_active_extra_replicas.to_string(),
        );
        if config.launch.shared_l2.is_enabled() {
            command
                .env(
                    "XENGINE_SHARED_L2_BACKEND",
                    &config.launch.shared_l2.backend,
                )
                .env(
                    "XENGINE_SHARED_L2_MASTER",
                    &config.launch.shared_l2.master_addr,
                )
                .env(
                    "XENGINE_SHARED_L2_METADATA_SERVER",
                    &config.launch.shared_l2.metadata_server,
                )
                .env(
                    "XENGINE_SHARED_L2_PROTOCOL",
                    &config.launch.shared_l2.protocol,
                )
                .env(
                    "XENGINE_SHARED_L2_RDMA_DEVICES",
                    &config.launch.shared_l2.rdma_devices,
                )
                .env(
                    "XENGINE_SHARED_L2_LOCAL_HOSTNAME",
                    &config.launch.shared_l2.local_hostname,
                )
                .env(
                    "XENGINE_SHARED_L2_SEGMENT_MB",
                    config.launch.shared_l2.segment_mb.to_string(),
                )
                .env(
                    "XENGINE_SHARED_L2_LOCAL_BUFFER_MB",
                    config.launch.shared_l2.local_buffer_mb.to_string(),
                )
                .env(
                    "XENGINE_SHARED_L2_MODEL_KEY",
                    &config.launch.shared_l2.model_key,
                )
                .env(
                    "XENGINE_SHARED_L2_MIN_PULL_TOKENS",
                    config.launch.shared_l2.min_pull_tokens.to_string(),
                );
        } else {
            command.env_remove("XENGINE_SHARED_L2_BACKEND");
        }
        if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
            // DTK 26.10 / PyTorch 2.11 HIP 7.2 rejects expandable_segments during HIPGraph
            // capture & HIP IPC handle export (`hipErrorOutOfMemory`); disable it on DCU.
            let is_dcu =
                crate::is_dcu_backend_name(std::env::var("XENGINE_BACKEND").ok().as_deref())
                    || std::path::Path::new("/opt/dtk").is_dir();
            command.env(
                "PYTORCH_CUDA_ALLOC_CONF",
                if is_dcu {
                    "expandable_segments:False"
                } else {
                    "expandable_segments:True"
                },
            );
        }
        if config.launch.attention_dp_width >= 1 {
            let dp_w = config.launch.attention_dp_width.clamp(1, 4);
            command.env("XENGINE_SCHEDULER_ATTENTION_DP_WIDTH", dp_w.to_string());
            if crate::is_effective_ascend_backend_from_env() {
                command.env("XENGINE_ASCEND_DP_SIZE", dp_w.to_string());
                command.env("XENGINE_ASCEND_DP_ATTN", if dp_w > 1 { "1" } else { "0" });
            }
        }
        command
            .env("XENGINE_SPEC_METHOD", config.speculative.method.as_str())
            .env(
                "XENGINE_NUM_SPEC_TOKENS",
                config.speculative.num_speculative_tokens.to_string(),
            )
            .env(
                "XENGINE_MAX_SPEC_BATCH_SIZE",
                config.speculative.max_spec_batch_size.to_string(),
            )
            .env(
                "XENGINE_SPEC_HIGH_BATCH_THRESHOLD",
                config.speculative.high_batch_threshold.to_string(),
            )
            .env(
                "XENGINE_SPEC_HIGH_BATCH_TOKENS",
                config.speculative.high_batch_num_tokens.to_string(),
            );
        // SAFETY: the closure only calls async-signal-safe `prctl` and `dup2`; the targets are
        // disjoint from normal descriptors and `dup2` clears CLOEXEC on the inherited descriptors.
        unsafe {
            command.pre_exec(move || {
                #[cfg(target_os = "linux")]
                {
                    let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                }
                if libc::dup2(source_plan_fd, inherited_plan_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(source_done_fd, inherited_done_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(source_shm_fd, inherited_shm_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command.spawn().map_err(|error| {
            EngineError::Protocol(format!("failed to spawn GPU worker rank {rank}: {error}"))
        })?;
        workers.0.push(child);
    }
    Ok(workers)
}

fn validate_config(config: &EngineConfig) -> Result<()> {
    config
        .speculative
        .validate()
        .map_err(EngineError::Protocol)?;
    let expected_width = if config.speculative.enabled() {
        config.speculative.num_speculative_tokens + 1
    } else {
        6
    };
    if config.geometry.spec_verify_width as usize != expected_width {
        return Err(EngineError::Protocol(format!(
            "spec_verify_width={} does not match speculative K+1={expected_width}",
            config.geometry.spec_verify_width
        )));
    }
    if config.max_prefill_chunk == 0 {
        return Err(EngineError::Protocol(
            "max_prefill_chunk must be positive".to_owned(),
        ));
    }
    if config.steps == 0 {
        return Err(EngineError::Protocol("steps must be positive".to_owned()));
    }
    if config.token_counts.is_empty() || config.token_counts.contains(&0) {
        return Err(EngineError::Protocol(
            "token_counts must contain positive runtime values".to_owned(),
        ));
    }
    if config.launch.hidden_size == 0
        || config.launch.hidden_size % 32 != 0
        || config.launch.output_features < config.launch.router_experts
        || config.launch.router_experts == 0
        || config.launch.router_top_k == 0
        || config.launch.router_top_k > config.launch.router_experts
    {
        return Err(EngineError::Protocol(
            "invalid micro-step dimensions".to_owned(),
        ));
    }
    if config.ready_timeout.is_zero()
        || config.step_timeout.is_zero()
        || config.heartbeat_timeout.is_zero()
    {
        return Err(EngineError::Protocol(
            "timeouts must be positive".to_owned(),
        ));
    }
    if config.launch.num_recurrent_checkpoints > 255 {
        return Err(EngineError::Protocol(format!(
            "num_recurrent_checkpoints={} exceeds uint8 SHM replay_mask limit (255)",
            config.launch.num_recurrent_checkpoints
        )));
    }
    Ok(())
}

fn check_peer_states_and_heartbeats(
    arena: &SharedMemoryArena,
    world_size: usize,
    step_id: u64,
    initializing: bool,
    stall_limit: Duration,
    now: Instant,
    hb_tracker: &mut [(u64, Instant)],
) -> Result<()> {
    for (peer, tracker) in hb_tracker.iter_mut().enumerate().take(world_size) {
        let pstate = arena.worker_state(peer)?;
        let pstatus = pstate.status_code.load(Ordering::Acquire);
        let perror = pstate.error_code.load(Ordering::Acquire);
        if pstatus == WORKER_STATUS_ERROR || perror != 0 {
            return Err(EngineError::Protocol(format!(
                "rank {peer} reported worker error {perror} in phase {step_id}"
            )));
        }
        if !initializing {
            let cur_hb = pstate.heartbeat_ns.load(Ordering::Acquire);
            let pready = pstate.ready_step_id.load(Ordering::Acquire);
            if cur_hb != tracker.0 {
                *tracker = (cur_hb, now);
            } else if cur_hb != 0
                && pready < step_id
                && now.duration_since(tracker.1) >= stall_limit
            {
                let stalled_secs = now.duration_since(tracker.1).as_secs_f64();
                return Err(EngineError::Protocol(format!(
                    "rank {peer} heartbeat stalled for {stalled_secs:.2}s in phase {step_id}"
                )));
            }
        }
    }
    Ok(())
}

fn verify_rank_ready_state(
    arena: &SharedMemoryArena,
    rank: usize,
    step_id: u64,
    last_published_step: u64,
    initializing: bool,
) -> Result<()> {
    let state = arena.worker_state(rank)?;
    let status = state.status_code.load(Ordering::Acquire);
    let error_code = state.error_code.load(Ordering::Acquire);
    if status == WORKER_STATUS_ERROR || error_code != 0 {
        return Err(EngineError::Protocol(format!(
            "rank {rank} reported worker error {error_code} in phase {step_id}"
        )));
    }
    let ready_step = state.ready_step_id.load(Ordering::Acquire);
    let max_expected_step = last_published_step.max(step_id);
    let ahead_running = !initializing
        && status == WORKER_STATUS_RUNNING
        && last_published_step > step_id
        && ready_step >= step_id
        && ready_step <= max_expected_step;
    if !ahead_running {
        if !initializing && status == WORKER_STATUS_RUNNING {
            return Err(EngineError::Protocol(format!(
                "rank {rank} remained running in phase {step_id}"
            )));
        }
        if status != WORKER_STATUS_READY {
            return Err(EngineError::Protocol(format!(
                "rank {rank} has unexpected status {status} in phase {step_id}"
            )));
        }
    }
    if !initializing && (ready_step < step_id || ready_step > max_expected_step) {
        return Err(EngineError::Protocol(format!(
            "rank {rank} completed unexpected step {ready_step} in phase {step_id} (published up to {max_expected_step})"
        )));
    }
    Ok(())
}

fn slot(step_id: u64) -> usize {
    (step_id & 1) as usize
}

fn duration_us(duration: Duration) -> u64 {
    duration.as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests;

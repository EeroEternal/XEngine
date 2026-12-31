use super::*;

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

pub(super) fn is_hex_sha256(raw: &str) -> bool {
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
pub(super) struct PolicyApprovalRegistryFile {
    pub(super) schema: String,
    pub(super) records: Vec<PolicyApprovalRecord>,
}

#[derive(Debug, Deserialize)]
pub(super) struct PolicyApprovalRecord {
    pub(super) approval_id: String,
    pub(super) status: String,
    pub(super) policy_sha256: String,
    pub(super) model: String,
    pub(super) backend: String,
    pub(super) hardware: String,
    pub(super) tp_size: usize,
    pub(super) engine_revision: String,
    #[serde(default)]
    pub(super) wheel_sha256: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "deserialized for schema validation and audit provenance"
    )]
    pub(super) approved_by: Option<String>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "deserialized for schema validation and audit provenance"
    )]
    pub(super) issued_at: Option<String>,
}

/// Optional precomputed `(batch_size, kv_bucket) -> optimal_draft_width` lookup entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveDraftTableEntry {
    pub batch_size: usize,
    pub kv_bucket: u64,
    pub optimal_draft_width: usize,
}

pub(super) fn default_advisory_only() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub(super) struct AdaptiveDraftPolicyFile {
    pub(super) schema: String,
    pub(super) enabled: bool,
    #[serde(default = "default_advisory_only")]
    pub(super) advisory_only: bool,
    #[serde(default)]
    pub(super) approval_id: Option<String>,
    #[serde(default)]
    pub(super) policy_sha256: Option<String>,
    pub(super) model: String,
    pub(super) backend: String,
    #[serde(default)]
    pub(super) hardware: String,
    #[serde(default)]
    pub(super) tp_size: Option<usize>,
    #[serde(default)]
    pub(super) engine_revision: Option<String>,
    #[serde(default)]
    pub(super) wheel_sha256: Option<String>,
    pub(super) kv_bucket_unit: KvBucketUnit,
    #[serde(default)]
    pub(super) allow_mixed_step_adaptive: bool,
    pub(super) max_draft_tokens: usize,
    #[serde(default)]
    pub(super) cudagraph_limit: usize,
    pub(super) graph_buckets: Vec<usize>,
    pub(super) kv_ms_per_token: f64,
    #[serde(default)]
    pub(super) draft_kv_ms_per_token: f64,
    #[serde(default)]
    pub(super) max_decode_kv_tokens: u64,
    pub(super) dense_ms_curve: Vec<[f64; 2]>,
    #[serde(default)]
    pub(super) draft_ms_curve: Vec<[f64; 2]>,
    #[serde(default, alias = "acceptance_by_position")]
    pub(super) acceptance_by_pos: Option<Vec<f64>>,
    #[serde(default)]
    pub(super) ema_alpha: Option<f64>,
    #[serde(default)]
    pub(super) table: Vec<AdaptiveDraftTableEntry>,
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

pub(super) fn median_f64(values: &mut [f64]) -> f64 {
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

pub(super) fn monotone_curve(points: &[(usize, f64)]) -> Vec<(usize, f64)> {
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

pub(super) fn interpolate_piecewise(curve: &[(usize, f64)], x: usize) -> f64 {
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

    pub(super) fn select_draft_width_from_curves(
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

#[expect(
    clippy::too_many_arguments,
    reason = "verifies all parsed policy governance & identity fields against runtime expectations and external approval registry"
)]
pub(super) fn verify_active_policy_governance(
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

pub(super) fn normalize_policy_backend(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cuda" | "sm120" => "sm120".to_owned(),
        "ppu" | "sail" => "sail".to_owned(),
        "npu" | "ascend" => "ascend".to_owned(),
        "hip" | "rocm" | "dcu" => "dcu".to_owned(),
        other => other.to_owned(),
    }
}

pub(super) fn parse_cost_curve(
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

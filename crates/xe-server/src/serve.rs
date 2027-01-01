// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! `xengine serve` / `xe-server serve`: OpenAI-compatible HTTP/SSE front end for the
//! persistent online `ServeLoop` (Slices Z3 + Z4 of the Nebula integration plan).
//!
//! Contract source: `nebula/docs/dev/xengine.md` (four-state probes, `429` vs `503`,
//! request-id propagation, `/metrics` field names & histograms, SSE `[DONE]` uniqueness).

use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use xe_scheduler::{
    DEFAULT_BRANCH_TTL_MS, EngineState, KvRetentionOp, KvRetentionTable, LoopEvent,
    LoopFinishReason, OnlineConfig, OnlineMetrics, SamplingParams, ServeLoopHandle, ServingEngine,
    SharedKvRetentionTable, SpeculativeConfig, SpeculativeMethod, StagedMmItemSpec,
    StagedMmManifestSpec, SubmitError, SubmitRequest, TPOT_BUCKET_BOUNDS_SECS,
    TTFT_BUCKET_BOUNDS_SECS, TokenConstraint, now_unix_ms, parse_external_hash_hex,
    request_kv_page_demand, spawn_serve_loop_with_state, splitmix64, stage_multimodal_payload,
};
use xe_tokenizer::{
    ChatMessage, ChatTemplateFormat, ChatTemplateOptions, FinishReason as TokenizerFinishReason,
    MediaModality, Qwen4ToolChoiceConstraint, Qwen4ToolError, ReasoningPiece, ReasoningSplitter,
    ResolvedToolChoice, StreamDecoder, StreamToolEvent, StructuredOutputConstraint, ThinkingMode,
    Tokenizer, TokenizerError, ToolCallStreamParser, ToolChoice, ToolDefinition,
    VisionArchitecture, normalize_qwen4_thinking, parse_response_format,
    parse_tool_calls_with_tools, split_reasoning_content_for_format, validate_tools_and_choice,
};
use xe_wire::MAX_DECODE_GRAPH_SEQS;

const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_STOP_SEQUENCES: usize = 4;
const MAX_STOP_BYTES: usize = 256;
const SSE_CHANNEL_CAPACITY: usize = 256;
const MAX_HTTP_WORKERS: usize = 8;
static LONG_CHAT_SLOTS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_HTTP_WORKERS);
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

mod admin;
mod auth;
mod chat;
mod chat_handler;
pub(crate) mod cli;
mod cli_runtime;
mod completions;
mod kv_events;
mod metrics;
mod tokenize;
mod version;
mod vllm_compat;

use self::auth::*;
use self::cli::is_deepseek_v41_dir;
pub use self::cli::{SERVE_USAGE, SecretToken, ServeArgs};
use self::kv_events::KvEventPublisher;
use self::metrics::render_metrics;
use self::version::RuntimeIdentity;

use self::admin::*;
use self::chat::*;
use self::chat_handler::*;
// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaPdRole {
    Mixed,
    Prefill,
    Decode,
}

impl ReplicaPdRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mixed" | "both" => Some(Self::Mixed),
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PdRoleState {
    role: ReplicaPdRole,
    epoch: u64,
    draining_decode: bool,
    drain_timeout_secs: u64,
    ep_node_scoped: bool,
    configured_ep_extra_replicas: u32,
    ep_active_extra_replicas: u32,
    worker_lut_synced: bool,
    updated_at_ms: u64,
}

impl PdRoleState {
    fn with_ep_config(ep_placement_scope: &str, configured_ep_extra_replicas: u32) -> Self {
        let ep_node_scoped = ep_placement_scope.eq_ignore_ascii_case("node");
        Self {
            ep_node_scoped,
            configured_ep_extra_replicas,
            ep_active_extra_replicas: configured_ep_extra_replicas,
            worker_lut_synced: ep_node_scoped,
            ..Self::default()
        }
    }
}

impl Default for PdRoleState {
    fn default() -> Self {
        Self {
            role: ReplicaPdRole::Mixed,
            epoch: 0,
            draining_decode: false,
            drain_timeout_secs: 30,
            ep_node_scoped: false,
            configured_ep_extra_replicas: 0,
            ep_active_extra_replicas: 0,
            worker_lut_synced: false,
            updated_at_ms: 0,
        }
    }
}

struct AppState {
    phase: Arc<AtomicU8>,
    handle: Mutex<Option<ServeLoopHandle>>,
    shutdown_requested: Arc<AtomicBool>,
    api_key: Option<SecretToken>,
    tenant_auth: TenantAuthConfig,
    scope_binding: CacheScopeBinding,
    enable_hot_reload: bool,
    enable_sleep_mode: bool,
    allow_remote_metrics: bool,
    tokenizer: Tokenizer,
    served_model_name: String,
    tokenizer_mode: String,
    enable_prefix_caching: bool,
    speculative_enabled: bool,
    max_model_len: usize,
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    num_kv_pages: AtomicUsize,
    created_at: u64,
    started: Instant,
    request_counter: AtomicU64,
    kv_events_dropped: Arc<AtomicU64>,
    otlp: Option<crate::otlp::OtlpTraceExporter>,
    retention: SharedKvRetentionTable,
    pd_role: Mutex<PdRoleState>,
    identity: RuntimeIdentity,
}

impl AppState {
    fn phase(&self) -> EngineState {
        EngineState::from_u8(self.phase.load(Ordering::Acquire))
    }

    fn set_phase(&self, state: EngineState) {
        self.phase.store(state as u8, Ordering::Release);
    }

    fn transition_to_draining(&self) -> EngineState {
        transition_phase_to_draining_with(&self.phase, |_| {})
    }

    fn handle(&self) -> Option<ServeLoopHandle> {
        self.handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn metrics(&self) -> Option<Arc<OnlineMetrics>> {
        self.handle().map(|handle| handle.metrics())
    }

    fn pd_role_snapshot(&self) -> PdRoleState {
        *self
            .pd_role
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn render_fingerprint(&self) -> String {
        self.tokenizer
            .render_fingerprint(&self.tokenizer_mode, Some(self.max_model_len))
            .render_fingerprint
    }

    fn template_format(&self) -> ChatTemplateFormat {
        match self.tokenizer_mode.as_str() {
            "deepseek_v41" => ChatTemplateFormat::DeepSeekV41,
            "chatml" => ChatTemplateFormat::ChatMl,
            "qwen4" => ChatTemplateFormat::Qwen4,
            "hy_v4_flash" | "hy4_flash" => ChatTemplateFormat::HyV4Flash,
            _ => self.tokenizer.default_template_format(),
        }
    }

    fn internal_probe_scope(&self) -> xe_kv::CacheScope {
        if self.tenant_auth.multi_tenant {
            // Leading NUL byte is rejected by `is_valid_tenant_id` (and HTTP headers), so no
            // external tenant can ever collide with the internal readiness probe scope.
            const INTERNAL_PROBE_TENANT: &str = "\x00xengine-internal-probe";
            self.scope_binding
                .derive_for_tenant(INTERNAL_PROBE_TENANT)
                .unwrap_or_else(|_| {
                    xe_kv::CacheScope::for_tenant(INTERNAL_PROBE_TENANT, "", "", "", "")
                        .expect("non-empty internal probe tenant")
                })
        } else {
            xe_kv::CacheScope::default()
        }
    }
}

fn error_body(kind: &str, code: &str, message: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "code": code}})
}

fn error_response(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    (status, Json(error_body(kind, code, message))).into_response()
}

fn with_request_id(mut response: Response, request_id: &str) -> Response {
    let val = HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("req"));
    response.headers_mut().insert("x-request-id", val);
    response
}

fn with_identity_headers(mut response: Response, identity: &RuntimeIdentity) -> Response {
    identity.apply_headers(response.headers_mut());
    response
}

fn unavailable_code(state: EngineState) -> &'static str {
    match state {
        EngineState::Starting | EngineState::Ready => "engine_starting",
        EngineState::Draining => "engine_draining",
        EngineState::Faulted => "engine_faulted",
        EngineState::Sleeping => "engine_sleeping",
    }
}

fn lifecycle_error(state: &AppState) -> Option<Response> {
    let phase = state.phase();
    if phase == EngineState::Ready {
        return None;
    }
    Some(error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        unavailable_code(phase),
        "xengine replica is not ready to serve requests",
    ))
}

// ---------------------------------------------------------------------------
// Authentication, access control & routers
// ---------------------------------------------------------------------------
#[cfg(test)]
fn router(state: Arc<AppState>) -> Router {
    router_with_ops(state, true)
}

fn router_with_ops(state: Arc<AppState>, include_ops: bool) -> Router {
    let base = Router::new()
        .route("/livez", get(livez))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/ready", get(ready))
        .route("/version", get(version))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/tokenize", post(tokenize::tokenize))
        .route("/detokenize", post(tokenize::detokenize));
    if include_ops {
        base.route("/metrics", get(metrics))
            .route("/admin/drain", post(admin_drain))
            .route("/admin/hot-reload", post(admin_hot_reload))
            .route("/admin/sleep", get(admin_sleep_status).post(admin_sleep))
            .route("/admin/wake", post(admin_wake))
            .route("/admin/reset-prefix-cache", post(admin_reset_prefix_cache))
            .route("/admin/kv/retention", post(admin_kv_retention))
            .route(
                "/admin/pd-role",
                get(admin_pd_role_get).post(admin_pd_role_set),
            )
            .route("/admin/workload", get(admin_workload))
            .route("/admin/step-stats", get(admin_step_stats))
            .with_state(state)
    } else {
        base.with_state(state)
    }
}

fn admin_loopback_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/livez", get(livez))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/ready", get(ready))
        .route("/version", get(version))
        .route("/metrics", get(metrics))
        .route("/admin/drain", post(admin_drain))
        .route("/admin/hot-reload", post(admin_hot_reload))
        .route("/admin/sleep", get(admin_sleep_status).post(admin_sleep))
        .route("/admin/wake", post(admin_wake))
        .route("/admin/reset-prefix-cache", post(admin_reset_prefix_cache))
        .route("/admin/kv/retention", post(admin_kv_retention))
        .route(
            "/admin/pd-role",
            get(admin_pd_role_get).post(admin_pd_role_set),
        )
        .route("/admin/workload", get(admin_workload))
        .route("/admin/step-stats", get(admin_step_stats))
        .with_state(state)
}

fn publish_launched_handle(state: &AppState, handle: ServeLoopHandle) {
    let mut guard = state
        .handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(handle.clone());
    if let Err(cur) = state.phase.compare_exchange(
        EngineState::Starting as u8,
        EngineState::Ready as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) && EngineState::from_u8(cur) == EngineState::Draining
    {
        handle.drain();
    }
}

/// Atomically transition any non-faulted phase (`Starting` / `Ready` / `Sleeping`) into
/// `Draining` via a CAS loop while preserving `Faulted` as a terminal state.
fn transition_phase_to_draining_with<F: FnMut(EngineState)>(
    phase: &AtomicU8,
    mut before_cas: F,
) -> EngineState {
    let mut cur = phase.load(Ordering::Acquire);
    loop {
        let observed = EngineState::from_u8(cur);
        match observed {
            EngineState::Faulted => return EngineState::Faulted,
            EngineState::Draining => return EngineState::Draining,
            EngineState::Starting | EngineState::Ready | EngineState::Sleeping => {
                before_cas(observed);
                match phase.compare_exchange_weak(
                    cur,
                    EngineState::Draining as u8,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return EngineState::Draining,
                    Err(actual) => cur = actual,
                }
            }
        }
    }
}

fn request_drain(state: &AppState) -> EngineState {
    let guard = state
        .handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let resulting = state.transition_to_draining();
    if resulting != EngineState::Faulted
        && let Some(handle) = guard.as_ref()
    {
        handle.drain();
    }
    resulting
}

async fn livez() -> StatusCode {
    StatusCode::OK
}

fn with_render_fingerprint_header(mut response: Response, fingerprint: &str) -> Response {
    if let Ok(val) = HeaderValue::from_str(fingerprint) {
        response
            .headers_mut()
            .insert("x-xengine-render-fingerprint", val);
    }
    response
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let response = match state.phase() {
        EngineState::Ready => (StatusCode::OK, Json(json!({"status": "ok"}))).into_response(),
        // Draining MUST keep `/health == 200` once launched so Nebula continues scraping `/metrics`
        // until `pending_requests == 0` (`nebula/docs/dev/xengine.md` §3). If drained before engine
        // warmup completed (`handle == None`), stay `503 starting` until launch finishes.
        EngineState::Draining if state.handle().is_some() => {
            (StatusCode::OK, Json(json!({"status": "draining"}))).into_response()
        }
        EngineState::Sleeping if state.handle().is_some() => {
            (StatusCode::OK, Json(json!({"status": "sleeping"}))).into_response()
        }
        EngineState::Starting | EngineState::Draining | EngineState::Sleeping => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "starting"})),
        )
            .into_response(),
        EngineState::Faulted => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "faulted"})),
        )
            .into_response(),
    };
    with_render_fingerprint_header(response, &state.render_fingerprint())
}

/// Active end-to-end generation health probe (`GET /health_generate`): submits a minimal
/// 1-token greedy probe through the serving loop and returns 200 only once the engine
/// completes it cleanly, or 503 when starting/draining/faulted/overloaded/timed out.
async fn health_generate(State(state): State<Arc<AppState>>) -> Response {
    let fp = state.render_fingerprint();
    let phase = state.phase();
    if phase != EngineState::Ready {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": unavailable_code(phase),
                "render_fingerprint": fp,
            })),
        )
            .into_response();
    }
    let Some(handle) = state.handle() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "engine_starting",
                "render_fingerprint": fp,
            })),
        )
            .into_response();
    };
    let probe_token = state
        .tokenizer
        .encode("hi")
        .ok()
        .and_then(|ids| ids.into_iter().next())
        .map(|id| id as i32)
        .unwrap_or(1);
    let (tx, mut rx) = mpsc::unbounded_channel::<LoopEvent>();
    let sink: xe_scheduler::EventSink = Arc::new(move |event: LoopEvent| {
        let _ = tx.send(event);
    });
    let (_req_id, mut guard) = match submit_request_async(
        &handle,
        SubmitRequest {
            prompt_tokens: vec![probe_token],
            cache_key_tokens: None,
            cache_scope: state.internal_probe_scope(),
            multimodal: None,
            max_new_tokens: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink,
        },
    )
    .await
    {
        Ok(pair) => pair,
        Err(SubmitError::Overloaded) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "engine_overloaded",
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
        Err(SubmitError::InvalidDemand(msg)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "probe_invalid",
                    "message": msg,
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
        Err(SubmitError::Unavailable(st)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": unavailable_code(st),
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
    };

    let probe_timeout = Duration::from_secs(10);
    let wait_result = tokio::time::timeout(probe_timeout, async {
        let mut generated_tokens = 0usize;
        while let Some(event) = rx.recv().await {
            match event {
                LoopEvent::Token { .. } => {
                    generated_tokens += 1;
                }
                LoopEvent::Finished { reason, .. } => {
                    return Ok((generated_tokens, reason));
                }
                LoopEvent::Failed { message, .. } => {
                    return Err(message);
                }
            }
        }
        Err("serve loop closed channel before probe completed".to_owned())
    })
    .await;

    match wait_result {
        Ok(Ok((generated_tokens, LoopFinishReason::Length | LoopFinishReason::StopToken))) => {
            guard.disarm();
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "generated_tokens": generated_tokens,
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Ok(Ok((_, reason))) => {
            guard.disarm();
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": finish_reason_text(reason),
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Ok(Err(message)) => {
            guard.disarm();
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "engine_faulted",
                    "message": message,
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Err(_) => {
            // `CancelGuard` cancels the timed-out probe on drop so no slot leaks.
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "probe_timeout",
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
    }
}

async fn ready(State(state): State<Arc<AppState>>) -> Response {
    match state.phase() {
        EngineState::Ready => (StatusCode::OK, Json(json!({"status": "ready"}))).into_response(),
        EngineState::Draining => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "draining"})),
        )
            .into_response(),
        EngineState::Starting => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "starting"})),
        )
            .into_response(),
        EngineState::Faulted => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "faulted"})),
        )
            .into_response(),
        EngineState::Sleeping => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "sleeping"})),
        )
            .into_response(),
    }
}

async fn version(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(response) = authorize_bearer(&headers, &state) {
        return response;
    }
    let fp = state.render_fingerprint();
    let mut body = state.identity.json_body();
    if let Some(obj) = body.as_object_mut() {
        obj.insert("render_fingerprint".to_owned(), Value::String(fp.clone()));
    }
    let response = (StatusCode::OK, Json(body)).into_response();
    let response = with_identity_headers(response, &state.identity);
    with_render_fingerprint_header(response, &fp)
}

async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(response) = authorize_bearer(&headers, &state) {
        return response;
    }
    if let Some(response) = lifecycle_error(&state) {
        return response;
    }
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": [{
                "id": state.served_model_name,
                "object": "model",
                "created": state.created_at,
                "owned_by": "xengine",
                "max_model_len": state.max_model_len,
                "render_fingerprint": state.render_fingerprint(),
            }]
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Run `xengine serve`.
pub fn run(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = ServeArgs::parse(argv)?;
    let mut tokenizer = Tokenizer::from_model_dir(&args.model_dir)?;
    if args.disable_vision {
        tokenizer.disable_multimodal();
    }
    let identity = RuntimeIdentity::from_runtime();
    let git_sha = identity.commit_sha().unwrap_or("unknown").to_owned();
    let num_kv_pages = args.resolved_num_kv_pages() as usize;
    let max_pages_per_seq = args.resolved_max_pages_per_seq() as usize;

    // Cap HTTP worker threads to avoid scattering lightweight SSE framing across dozens
    // of NUMA-remote cores and contending with the latency-critical `xengine-serve-loop` thread.
    let http_worker_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .clamp(2, MAX_HTTP_WORKERS);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(http_worker_threads)
        .enable_all()
        .build()?;

    let otlp = match args.otlp_traces_endpoint.as_ref() {
        Some(endpoint) => {
            let cfg = crate::otlp::OtlpTraceConfig::new(
                endpoint.clone(),
                env!("CARGO_PKG_VERSION").to_owned(),
            )?;
            Some(crate::otlp::OtlpTraceExporter::spawn_on(
                cfg,
                runtime.handle(),
            )?)
        }
        None => None,
    };

    let scope_binding = CacheScopeBinding::from_serve_args(&args);
    let state = Arc::new(AppState {
        phase: Arc::new(AtomicU8::new(EngineState::Starting as u8)),
        handle: Mutex::new(None),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: args.api_key.clone(),
        tenant_auth: args.tenant_auth.clone(),
        scope_binding,
        enable_hot_reload: args.enable_hot_reload,
        enable_sleep_mode: args.enable_sleep_mode,
        allow_remote_metrics: args.allow_remote_metrics,
        tokenizer,
        served_model_name: args.served_model_name.clone(),
        tokenizer_mode: args.tokenizer_mode.clone(),
        enable_prefix_caching: args.enable_prefix_caching,
        speculative_enabled: args.speculative.enabled(),
        max_model_len: args.max_model_len,
        page_block_tokens: args.page_block_tokens as usize,
        max_pages_per_seq,
        num_kv_pages: AtomicUsize::new(num_kv_pages),
        created_at: now_secs(),
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::with_ep_config(
            &args.ep_placement_scope,
            args.ep_active_extra_replicas,
        )),
        identity,
    });
    runtime.block_on(async move {
        let address: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
        let listener = tokio::net::TcpListener::bind(address).await?;
        let bound = listener.local_addr()?;
        let admin_listener = if let Some(admin_port) = args.admin_port {
            let admin_addr = SocketAddr::from(([127, 0, 0, 1], admin_port));
            Some(tokio::net::TcpListener::bind(admin_addr).await?)
        } else {
            None
        };
        let admin_bound = match &admin_listener {
            Some(listener) => Some(listener.local_addr()?),
            None => None,
        };
        println!(
            "xengine_serve git_sha={git_sha} instance_id={} version_status={} listening={bound} admin_listening={admin_bound:?} auth_enabled={} model={} model_dir={} world_size={} page_block_tokens={} kv_page_limit={num_kv_pages} max_model_len={} max_seqs={} max_step_tokens={} kv_cache_dtype={} enable_prefix_caching={}",
            state.identity.instance_id(),
            state.identity.version_status(),
            args.api_key.is_some(),
            args.served_model_name,
            args.model_dir.display(),
            args.world_size,
            args.page_block_tokens,
            args.max_model_len,
            args.max_seqs,
            args.max_step_tokens,
            args.kv_cache_dtype,
            args.enable_prefix_caching,
        );
        println!(
            "{}",
            vllm_compat::format_serve_startup_summary_with_env(&args, |key| std::env::var(key)
                .ok())
        );
        if let Some(reason) = args.auto_mtp_disabled_reason.as_deref() {
            eprintln!("xengine_serve WARN: Qwen4 Ascend auto-MTP disabled ({reason})");
        }

        // Pre-warm `VocabConstraintIndex` in parallel with GPU/NPU worker startup so the first
        // structured-output / JSON tool-calling request never pays multi-second cold BPE indexing.
        let warmup_state = Arc::clone(&state);
        std::thread::Builder::new()
            .name("xengine-vocab-index-warmup".to_owned())
            .spawn(move || {
                let _ = warmup_state.tokenizer.constraint_index();
            })?;

        // Launch GPU workers after HTTP listener binds so Nebula observes `Starting`
        // (`/livez == 200`, `/health == 503`, `/v1/models == 503`).
        let (launch_done_tx, launch_done_rx) = oneshot::channel::<()>();
        let exit_thread_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let launch_exit_pair = Arc::clone(&exit_thread_pair);
        let launch_state = Arc::clone(&state);
        let launch_args = args.clone();
        let tokio_handle = tokio::runtime::Handle::current();
        let launch_join_handle = std::thread::Builder::new()
            .name("xengine-engine-launch".to_owned())
            .spawn(move || {
                launch_engine(
                    launch_state,
                    launch_args,
                    launch_done_tx,
                    launch_exit_pair,
                    tokio_handle,
                )
            })?;

        let (admin_stop_tx, mut admin_stop_rx) = watch::channel(false);
        let admin_task = if let Some(admin_listener) = admin_listener {
            let admin_app = admin_loopback_router(Arc::clone(&state))
                .into_make_service_with_connect_info::<SocketAddr>();
            Some(tokio::spawn(async move {
                let _ = axum::serve(admin_listener, admin_app)
                    .with_graceful_shutdown(async move {
                        let _ = admin_stop_rx.changed().await;
                    })
                    .await;
            }))
        } else {
            None
        };

        let launch_done_rx = Arc::new(tokio::sync::Mutex::new(Some(launch_done_rx)));
        let shutdown_launch_rx = Arc::clone(&launch_done_rx);
        let shutdown_state = Arc::clone(&state);
        let drain_timeout = args.drain_timeout;
        let app = router_with_ops(Arc::clone(&state), args.admin_port.is_none())
            .into_make_service_with_connect_info::<SocketAddr>();
        let serve_res = axum::serve(listener, app)
            .tcp_nodelay(true)
            .with_graceful_shutdown(async move {
                wait_for_shutdown_signal().await;
                println!(
                    "xengine_serve sigterm: draining (timeout={}s)",
                    drain_timeout.as_secs()
                );
                shutdown_state
                    .shutdown_requested
                    .store(true, Ordering::Release);
                request_drain(&shutdown_state);
                if let Some(rx) = shutdown_launch_rx.lock().await.take() {
                    let _ = rx.await;
                }
                if let Some(handle) = shutdown_state.handle() {
                    handle.drain();
                    let deadline = Instant::now() + drain_timeout;
                    loop {
                        if shutdown_state.phase() == EngineState::Faulted {
                            break;
                        }
                        let metrics = handle.metrics();
                        let pending = metrics.waiting.load(Ordering::Relaxed)
                            + metrics.running.load(Ordering::Relaxed);
                        if pending == 0 {
                            break;
                        }
                        if Instant::now() >= deadline {
                            println!("xengine_serve drain timeout with pending={pending}");
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    // Shut down `ServeLoop` before `with_graceful_shutdown` returns so any
                    // remaining SSE streams drop their event channels immediately when
                    // `drain_timeout` expires instead of holding `axum::serve` open.
                    handle.shutdown();
                    let _ = tokio::task::spawn_blocking(move || {
                        handle.join(Duration::from_secs(30))
                    })
                    .await;
                }
            })
            .await;

        // Unconditional idempotent teardown on both graceful signal exit and `axum::serve` errors
        // so `xengine-engine-launch`, `admin_task`, and SHM worker segments never leak.
        state.shutdown_requested.store(true, Ordering::Release);
        request_drain(&state);
        let _ = admin_stop_tx.send(true);
        if let Some(rx) = launch_done_rx.lock().await.take() {
            let _ = rx.await;
        }
        if let Some(handle) = state.handle() {
            handle.shutdown();
            let _ = tokio::task::spawn_blocking(move || handle.join(Duration::from_secs(30))).await;
        }
        {
            let (lock, cvar) = &*exit_thread_pair;
            let mut stop = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *stop = true;
            cvar.notify_all();
        }
        if let Some(admin_task) = admin_task {
            let _ = admin_task.await;
        }
        let _ = tokio::task::spawn_blocking(move || {
            let _ = launch_join_handle.join();
        })
        .await;
        serve_res?;
        Ok(())
    })
}

fn launch_engine(
    state: Arc<AppState>,
    args: ServeArgs,
    launch_done_tx: oneshot::Sender<()>,
    exit_thread_pair: Arc<(Mutex<bool>, Condvar)>,
    tokio_handle: tokio::runtime::Handle,
) {
    let config = args.engine_config(Some(Arc::clone(&state.shutdown_requested)));
    let is_dsv41 = is_deepseek_v41_dir(&args.model_dir);
    let is_qwen4 = cli::is_qwen4_exp_dir(&args.model_dir);
    let is_hy4 = cli::is_hy4_flash_dir(&args.model_dir);
    let is_sail = std::env::var("XENGINE_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("sail"));
    let is_ascend = xe_scheduler::is_effective_ascend_backend_from_env();
    let mixed = match args.max_mixed_step_tokens {
        Some(0) => None,
        Some(explicit) => Some(explicit),
        None if is_dsv41 => Some(3072usize.saturating_mul(args.attention_dp_width.max(1))),
        None if is_qwen4 && is_sail => Some(4096),
        None => None,
    };
    let spec_mixed_prefill = args.spec_mixed_prefill || (is_qwen4 && is_sail && mixed.is_some());
    let eos_token_ids = state.tokenizer.eos_token_ids().to_vec();
    let (apc_pages_per_node, apc_recurrent_checkpoints) =
        args.resolved_apc_geometry().unwrap_or((0, 0));
    match ServingEngine::launch(config) {
        Ok(mut engine) => {
            if state.shutdown_requested.load(Ordering::Acquire) {
                let _ = engine.shutdown();
                let _ = launch_done_tx.send(());
                return;
            }
            let (pages, swa_pages) = engine.kv_page_counts();
            state.num_kv_pages.store(pages, Ordering::Release);
            eprintln!("xengine_serve num_kv_pages={pages} swa_kv_pages={swa_pages}");
            engine.set_multi_tenant_isolation(args.tenant_auth.multi_tenant);
            engine.set_retention_table(Some(Arc::clone(&state.retention)));
            if apc_pages_per_node > 0 {
                if let Err(error) = engine
                    .enable_prefix_caching(apc_pages_per_node, apc_recurrent_checkpoints as usize)
                {
                    let _ = engine.shutdown();
                    if !state.shutdown_requested.load(Ordering::Acquire) {
                        eprintln!("xengine_serve prefix caching initialization failed: {error}");
                        state.set_phase(EngineState::Faulted);
                    }
                    let _ = launch_done_tx.send(());
                    return;
                }
                engine
                    .set_prefix_soft_pin_max_depth_tokens(args.dram_tier.soft_pin_max_depth_tokens);
                engine.set_prefix_eviction_policy(args.apc_eviction_policy);
                if let Some(ref endpoint) = args.kv_events_endpoint {
                    let topic = args
                        .kv_events_topic
                        .clone()
                        .unwrap_or_else(|| format!("{}/0", args.served_model_name));
                    let publisher = KvEventPublisher::spawn(
                        endpoint.clone(),
                        topic,
                        args.page_block_tokens,
                        Arc::clone(&state.kv_events_dropped),
                        &tokio_handle,
                    );
                    engine.set_prefix_event_sink(Some(publisher.sink()));
                }
                if is_dsv41 && swa_pages > 0 {
                    if args.dram_tier.is_enabled() && args.dram_tier.swa_skip_replay_blocks == 0 {
                        let _ = engine.shutdown();
                        if !state.shutdown_requested.load(Ordering::Acquire) {
                            eprintln!(
                                "xengine_serve: XENGINE_SWA_KV_PAGES ({swa_pages}) cannot be combined with --dram-kv-blocks > 0 when XENGINE_DRAM_SKIP_SWA=0"
                            );
                            state.set_phase(EngineState::Faulted);
                        }
                        let _ = launch_done_tx.send(());
                        return;
                    }
                    let min_active_swa = 3 * args.max_seqs as usize;
                    if swa_pages <= min_active_swa {
                        let _ = engine.shutdown();
                        if !state.shutdown_requested.load(Ordering::Acquire) {
                            eprintln!(
                                "xengine_serve: XENGINE_SWA_KV_PAGES ({swa_pages}) must exceed 3 * max_seqs ({min_active_swa})"
                            );
                            state.set_phase(EngineState::Faulted);
                        }
                        let _ = launch_done_tx.send(());
                        return;
                    }
                    let safe_cap = swa_pages - min_active_swa;
                    engine.set_swa_safe_capacity(Some(safe_cap));
                }
            }
            if args.dram_tier.is_enabled()
                && let Err(error) = engine.enable_dram_kv_cache(args.dram_tier)
            {
                let _ = engine.shutdown();
                if !state.shutdown_requested.load(Ordering::Acquire) {
                    eprintln!("xengine_serve Host DRAM KV tier initialization failed: {error}");
                    state.set_phase(EngineState::Faulted);
                }
                let _ = launch_done_tx.send(());
                return;
            }
            if args.shared_l2.is_enabled()
                && let Err(error) = engine.enable_shared_l2(args.shared_l2.clone())
            {
                let _ = engine.shutdown();
                if !state.shutdown_requested.load(Ordering::Acquire) {
                    eprintln!("xengine_serve Shared L2 KV initialization failed: {error}");
                    state.set_phase(EngineState::Faulted);
                }
                let _ = launch_done_tx.send(());
                return;
            }
            engine.set_max_mixed_step_tokens(mixed);
            engine.set_spec_mixed_prefill(spec_mixed_prefill);
            if let Some(wait_ms) = args.max_prefill_coalesce_wait_ms {
                engine.set_max_prefill_coalesce_wait_ms(wait_ms);
            }
            let mut idle_burst_gap_us = 0u64;
            if is_qwen4 && is_ascend && args.attention_dp_width == 1 {
                let first_gap = Duration::from_micros(2_000);
                let inter_gap = Duration::from_micros(2_000);
                engine.set_idle_burst_gaps(first_gap, inter_gap);
                idle_burst_gap_us = inter_gap.as_micros() as u64;
            } else if is_qwen4
                && is_sail
                && args.enable_prefix_caching
                && args.attention_dp_width == 1
            {
                // 10 ms covers 60K+ concurrent HTTP/JSON/tokenization arrival jitter so
                // shared-prefix bursts coalesce into a single prefill wave instead of
                // splitting across two ~110 ms prefill steps; steady c=1 warm traffic
                // bypasses this wait via BurstHistory::should_probe_apc_burst().
                let gap = Duration::from_millis(10);
                engine.set_adaptive_idle_burst_gap(gap);
                idle_burst_gap_us = gap.as_micros() as u64;
            }
            engine.set_prefill_scheduling_policy(args.prefill_policy);
            engine.set_prefill_chunk_align(cli::prefill_chunk_alignment(is_dsv41, is_hy4));
            if is_ascend
                && is_qwen4
                && !args.enable_prefix_caching
                && xe_scheduler::host_has_ascend_910c_npu()
                && std::path::Path::new("/usr/local/Ascend/cann")
                    .canonicalize()
                    .is_ok_and(|p| p.ends_with("cann-9.3.0.P257"))
            {
                // The eager Qwen4 prefill enters CANN chunk GDN at 64 rows.
                engine
                    .set_sampling_prefill_limit(std::num::NonZeroUsize::new(63).expect("positive"));
                eprintln!("xengine_serve Ascend 910C CANN 9.3.0.P257 sampling prefill limit=63");
            }
            engine.set_attention_dp_width(args.attention_dp_width);
            engine.set_device_token_overlap(
                std::env::var("XENGINE_DECODE_DEVICE_TOKENS").map_or(true, |v| v != "0"),
            );
            let online = OnlineConfig {
                eos_token_ids,
                max_waiting_requests: args.max_waiting_requests,
            };
            let handle = spawn_serve_loop_with_state(engine, online, Arc::clone(&state.phase));
            publish_launched_handle(&state, handle);
            println!(
                "xengine_serve engine ready (mixed_step_tokens={mixed:?}, enable_prefix_caching={}, apc_pages_per_node={apc_pages_per_node}, apc_recurrent_checkpoints={apc_recurrent_checkpoints}, idle_burst_gap_us={idle_burst_gap_us})",
                apc_pages_per_node > 0
            );
            let _ = launch_done_tx.send(());
            // Release `Arc<AppState>` before keeping this spawning thread alive until shutdown
            // completes (`PR_SET_PDEATHSIG` on Linux tracks the spawning thread's lifetime).
            drop(state);
            let (lock, cvar) = &*exit_thread_pair;
            let mut stop = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            while !*stop {
                stop = cvar
                    .wait(stop)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        Err(error) => {
            if !state.shutdown_requested.load(Ordering::Acquire) {
                eprintln!("xengine_serve engine launch failed: {error}");
                state.set_phase(EngineState::Faulted);
            }
            let _ = launch_done_tx.send(());
        }
    }
}

async fn wait_for_shutdown_signal() {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("install SIGTERM handler");
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .expect("install SIGINT handler");
    tokio::select! {
        _ = terminate.recv() => {}
        _ = interrupt.recv() => {}
    }
}

#[cfg(test)]
mod tests;

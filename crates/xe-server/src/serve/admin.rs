use super::*;

pub(super) async fn admin_drain(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    if request_drain(&state) == EngineState::Faulted {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_faulted",
            "xengine replica has faulted",
        );
    }
    (StatusCode::OK, Json(json!({"status": "draining"}))).into_response()
}

pub(super) struct StagedHotReloadFiles {
    pub(super) manifest_path: PathBuf,
    pub(super) status_path: PathBuf,
}

impl Drop for StagedHotReloadFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.manifest_path);
        let _ = std::fs::remove_file(&self.status_path);
    }
}

pub(super) fn hot_reload_staging_dir() -> PathBuf {
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        shm.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

pub(super) async fn admin_hot_reload(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    if !state.enable_hot_reload {
        return error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "hot_reload_disabled",
            "POST /admin/hot-reload requires --enable-hot-reload (or XENGINE_ENABLE_HOT_RELOAD=1)",
        );
    }
    if let Some(resp) = lifecycle_error(&state) {
        return resp;
    }
    let Some(handle) = state.handle() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_starting",
            "xengine replica is not ready for hot reload",
        );
    };
    let body = match axum::body::to_bytes(req.into_body(), 4 * 1024 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read hot-reload body: {err}"),
            );
        }
    };
    let mut payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid hot-reload JSON: {err}"),
            );
        }
    };
    let Some(obj) = payload.as_object_mut() else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            "hot-reload request body must be a JSON object",
        );
    };
    let action = obj
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("ping")
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        action.as_str(),
        "ping" | "apply" | "stats" | "disable_counters" | "rollback"
    ) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_action",
            &format!(
                "unsupported hot-reload action {action:?} (expected ping, apply, stats, disable_counters, or rollback)"
            ),
        );
    }
    let flush_prefix_cache = obj
        .get("flush_prefix_cache")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = hot_reload_staging_dir();
    let staged = StagedHotReloadFiles {
        manifest_path: dir.join(format!("xengine_reload_{pid}_{seq}.json")),
        status_path: dir.join(format!("xengine_reload_status_{pid}_{seq}.json")),
    };
    let manifest_str = staged.manifest_path.to_string_lossy().into_owned();
    let status_str = staged.status_path.to_string_lossy().into_owned();
    obj.insert("status_path".to_owned(), Value::String(status_str));

    let serialized = match serde_json::to_vec(&payload) {
        Ok(bytes) => bytes,
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "serialize_failed",
                &format!("failed to serialize hot-reload manifest: {err}"),
            );
        }
    };
    if let Err(err) = std::fs::write(&staged.manifest_path, &serialized) {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "stage_failed",
            &format!("failed to stage hot-reload manifest: {err}"),
        );
    }

    let reload_result =
        tokio::task::spawn_blocking(move || handle.hot_reload(manifest_str, flush_prefix_cache))
            .await;
    match reload_result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "hot_reload_failed",
                &err,
            );
        }
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "hot_reload_join_failed",
                &format!("hot-reload task failed: {err}"),
            );
        }
    }

    match std::fs::read_to_string(&staged.status_path) {
        Ok(raw) => match serde_json::from_str::<Value>(&raw) {
            Ok(status_json) => {
                let ok = status_json
                    .get("ok")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let code = if ok {
                    StatusCode::OK
                } else if status_json
                    .get("dirty")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    StatusCode::INTERNAL_SERVER_ERROR
                } else {
                    StatusCode::UNPROCESSABLE_ENTITY
                };
                (code, Json(status_json)).into_response()
            }
            Err(err) => error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "invalid_status_json",
                &format!("worker wrote invalid hot-reload status JSON: {err}"),
            ),
        },
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "missing_status",
            &format!("worker did not produce hot-reload status file: {err}"),
        ),
    }
}

pub(super) async fn parse_sleep_level(
    req: Request<Body>,
) -> std::result::Result<u32, Box<Response>> {
    let body = match axum::body::to_bytes(req.into_body(), 64 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return Err(Box::new(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read sleep/wake body: {err}"),
            )));
        }
    };
    if body.is_empty() || body.iter().all(|b| b.is_ascii_whitespace()) {
        return Ok(1);
    }
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return Err(Box::new(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid sleep/wake JSON: {err}"),
            )));
        }
    };
    let Some(obj) = payload.as_object() else {
        return Err(Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            "sleep/wake request body must be a JSON object",
        )));
    };
    let Some(raw_level) = obj.get("level") else {
        return Ok(1);
    };
    match raw_level.as_u64() {
        Some(1) => Ok(1),
        _ => Err(Box::new(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_level",
            "only sleep/wake level 1 (CPU-backed suspend/resume) is supported; level 2 reload is not implemented",
        ))),
    }
}

pub(super) async fn admin_sleep_status(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, true) {
        return response;
    }
    let phase = state.phase();
    let phase_str = match phase {
        EngineState::Starting => "starting",
        EngineState::Ready => "ready",
        EngineState::Draining => "draining",
        EngineState::Faulted => "faulted",
        EngineState::Sleeping => "sleeping",
    };
    (
        StatusCode::OK,
        Json(json!({
            "enabled": state.enable_sleep_mode,
            "sleeping": phase == EngineState::Sleeping,
            "phase": phase_str,
        })),
    )
        .into_response()
}

pub(super) async fn admin_sleep(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    if !state.enable_sleep_mode {
        return error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "sleep_mode_disabled",
            "POST /admin/sleep requires --enable-sleep-mode (or XENGINE_ENABLE_SLEEP_MODE=1)",
        );
    }
    let phase = state.phase();
    if !matches!(phase, EngineState::Ready | EngineState::Sleeping) {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            unavailable_code(phase),
            "xengine replica is not ready to sleep",
        );
    }
    let Some(handle) = state.handle() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_starting",
            "xengine replica is not ready to sleep",
        );
    };
    let level = match parse_sleep_level(req).await {
        Ok(lvl) => lvl,
        Err(resp) => return *resp,
    };
    match tokio::task::spawn_blocking(move || handle.sleep(level)).await {
        Ok(Ok(())) => (
            StatusCode::OK,
            Json(json!({"status": "sleeping", "level": level})),
        )
            .into_response(),
        Ok(Err(err)) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "sleep_failed",
            &err,
        ),
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "sleep_join_failed",
            &format!("sleep task failed: {err}"),
        ),
    }
}

pub(super) async fn admin_wake(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    if !state.enable_sleep_mode {
        return error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "sleep_mode_disabled",
            "POST /admin/wake requires --enable-sleep-mode (or XENGINE_ENABLE_SLEEP_MODE=1)",
        );
    }
    let phase = state.phase();
    if !matches!(phase, EngineState::Ready | EngineState::Sleeping) {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            unavailable_code(phase),
            "xengine replica is not ready to wake",
        );
    }
    let Some(handle) = state.handle() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_starting",
            "xengine replica is not ready to wake",
        );
    };
    let level = match parse_sleep_level(req).await {
        Ok(lvl) => lvl,
        Err(resp) => return *resp,
    };
    match tokio::task::spawn_blocking(move || handle.wake(level)).await {
        Ok(Ok(())) => (
            StatusCode::OK,
            Json(json!({"status": "ready", "level": level})),
        )
            .into_response(),
        Ok(Err(err)) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "wake_failed",
            &err,
        ),
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "wake_join_failed",
            &format!("wake task failed: {err}"),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct KvRetentionRequest {
    pub(super) op: String,
    #[serde(default)]
    pub(super) branch_id: Option<String>,
    #[serde(default)]
    pub(super) block_hashes: Vec<String>,
    #[serde(default)]
    pub(super) ttl_ms: Option<u64>,
}

pub(super) async fn admin_kv_retention(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let body = match axum::body::to_bytes(req.into_body(), 1024 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read retention body: {err}"),
            );
        }
    };
    let parsed: KvRetentionRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid retention JSON: {err}"),
            );
        }
    };
    let mut hashes = Vec::with_capacity(parsed.block_hashes.len());
    for raw in &parsed.block_hashes {
        let Some(h) = parse_external_hash_hex(raw) else {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_block_hash",
                &format!("invalid external block hash: {raw:?} (expected 16- or 64-char hex)"),
            );
        };
        hashes.push(h);
    }
    let op = match parsed.op.trim().to_ascii_lowercase().as_str() {
        "pin_root" | "pinroot" => KvRetentionOp::PinRoot {
            block_hashes: hashes,
        },
        "unpin_root" | "unpinroot" => KvRetentionOp::UnpinRoot {
            block_hashes: hashes,
        },
        "branch_acquire" | "branchacquire" => {
            let Some(branch_id) = parsed
                .branch_id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
            else {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "missing_branch_id",
                    "branch_acquire requires non-empty branch_id",
                );
            };
            KvRetentionOp::BranchAcquire {
                branch_id,
                block_hashes: hashes,
                ttl_ms: parsed.ttl_ms.unwrap_or(DEFAULT_BRANCH_TTL_MS),
            }
        }
        "branch_release" | "branchrelease" => {
            let Some(branch_id) = parsed
                .branch_id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
            else {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "missing_branch_id",
                    "branch_release requires non-empty branch_id",
                );
            };
            KvRetentionOp::BranchRelease {
                branch_id,
                block_hashes: hashes,
            }
        }
        other => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_op",
                &format!(
                    "unsupported retention op {other:?} (expected pin_root, unpin_root, branch_acquire, or branch_release)"
                ),
            );
        }
    };
    let summary = {
        let mut rt = state
            .retention
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rt.apply(op, now_unix_ms())
    };
    (
        StatusCode::OK,
        Json(json!({
            "affected_hashes": summary.affected_hashes,
            "active_branches": summary.active_branches,
            "tracked_hashes": summary.tracked_hashes,
            "pinned_roots": summary.pinned_roots,
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
pub(super) struct PdRoleUpdateRequest {
    pub(super) role: String,
    pub(super) epoch: u64,
    #[serde(default)]
    pub(super) drain_timeout_secs: Option<u64>,
    #[serde(default)]
    pub(super) finish_drain: bool,
    #[serde(default)]
    pub(super) ep_active_extra_replicas: Option<u32>,
    #[serde(default)]
    pub(super) participating_nodes: Option<u32>,
}

pub(super) fn pd_role_json(s: PdRoleState) -> Value {
    json!({
        "role": s.role.as_str(),
        "epoch": s.epoch,
        "draining_decode": s.draining_decode,
        "drain_timeout_secs": s.drain_timeout_secs,
        "ep_active_extra_replicas": s.ep_active_extra_replicas,
        "worker_lut_synced": s.worker_lut_synced,
        "updated_at_ms": s.updated_at_ms,
        "weight_migration_bytes": 0,
    })
}

pub(super) async fn admin_pd_role_get(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    (StatusCode::OK, Json(pd_role_json(state.pd_role_snapshot()))).into_response()
}

pub(super) async fn admin_pd_role_set(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let body = match axum::body::to_bytes(req.into_body(), 64 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read pd-role body: {err}"),
            );
        }
    };
    let parsed: PdRoleUpdateRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid pd-role JSON: {err}"),
            );
        }
    };
    let Some(target_role) = ReplicaPdRole::parse(&parsed.role) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_role",
            &format!(
                "unsupported pd role {:?} (expected prefill, decode, or mixed)",
                parsed.role
            ),
        );
    };

    let (previous, mut updated, ep_changed) = {
        let mut guard = state
            .pd_role
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = *guard;
        let is_stale = parsed.epoch < guard.epoch
            || (parsed.epoch == guard.epoch && target_role != guard.role);
        if is_stale {
            return error_response(
                StatusCode::CONFLICT,
                "invalid_request_error",
                "stale_pd_epoch",
                &format!(
                    "stale pd role epoch {} (current epoch is {}, role={})",
                    parsed.epoch,
                    guard.epoch,
                    guard.role.as_str()
                ),
            );
        }
        let d_to_p = matches!(guard.role, ReplicaPdRole::Decode | ReplicaPdRole::Mixed)
            && target_role == ReplicaPdRole::Prefill
            && !parsed.finish_drain;
        guard.role = target_role;
        guard.epoch = parsed.epoch;
        if let Some(timeout) = parsed.drain_timeout_secs {
            guard.drain_timeout_secs = timeout;
        }
        guard.draining_decode = if parsed.finish_drain {
            false
        } else if d_to_p {
            true
        } else if target_role != ReplicaPdRole::Prefill {
            false
        } else {
            guard.draining_decode
        };
        guard.ep_active_extra_replicas = match parsed.ep_active_extra_replicas {
            Some(explicit) => explicit,
            None if target_role == ReplicaPdRole::Prefill => 0,
            None => guard.configured_ep_extra_replicas,
        };
        let ep_changed = guard.ep_active_extra_replicas != previous.ep_active_extra_replicas
            || parsed.participating_nodes.is_some();
        guard.updated_at_ms = now_unix_ms();
        (previous, *guard, ep_changed)
    };

    if updated.ep_node_scoped && ep_changed {
        if let Some(handle) = state.handle() {
            let target_extra = updated.ep_active_extra_replicas;
            let participating_nodes = parsed.participating_nodes.unwrap_or(1).max(1);
            let sync_res = tokio::task::spawn_blocking(move || {
                handle.update_ep_active_extra_replicas(target_extra, participating_nodes)
            })
            .await
            .unwrap_or_else(|err| Err(format!("EP LUT update task failed: {err}")));
            match sync_res {
                Ok(()) => {
                    let mut guard = state
                        .pd_role
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.worker_lut_synced = true;
                    updated = *guard;
                }
                Err(err) => {
                    let mut guard = state
                        .pd_role
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    *guard = previous;
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "ep_lut_sync_failed",
                        &format!("failed to hot-switch worker EP dispatch LUT: {err}"),
                    );
                }
            }
        } else {
            let mut guard = state
                .pd_role
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.worker_lut_synced = false;
            updated = *guard;
        }
    }

    (StatusCode::OK, Json(pd_role_json(updated))).into_response()
}

pub(super) async fn admin_workload(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    let Some(metrics) = state.metrics().filter(|m| m.trace_interval() > 0) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    Json(workload_snapshot(
        &state.identity,
        metrics.trace_interval(),
        &metrics.recent_shapes(),
    ))
    .into_response()
}

pub(super) fn workload_snapshot(
    identity: &RuntimeIdentity,
    every: u64,
    rows: &[xe_scheduler::RequestShape],
) -> Value {
    let samples: Vec<_> = rows
        .iter()
        .map(|s| {
            json!({
                "sequence": s.sequence, "ts_ms": s.ts_ms,
                "cached_len": s.cached_len, "uncached_len": s.uncached_len,
                "output_len": s.output_len, "concurrency": s.concurrency,
                "ttft_us": s.ttft_us, "decode_us": s.decode_us,
            })
        })
        .collect();
    json!({
        "schema": "xengine.workload.v1", "commit": identity.commit_sha(),
        "instance": identity.instance_id(), "every": every,
        "samples": samples,
    })
}

pub(super) async fn admin_step_stats(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let Some(metrics) = state.metrics() else {
        return (
            StatusCode::OK,
            Json(json!({
                "prefill_steps": 0,
                "decode_steps": 0,
                "samples": [],
            })),
        )
            .into_response();
    };
    let samples: Vec<Value> = metrics
        .recent_step_samples()
        .into_iter()
        .map(|s| {
            json!({
                "ts_ms": s.ts_ms,
                "is_decode": s.is_decode,
                "batch_size": s.batch_size,
                "uncached_tokens": s.uncached_tokens,
                "cached_tokens": s.cached_tokens,
                "restored_tokens": s.restored_tokens,
                "step_ms": s.step_ms,
            })
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "prefill_steps": metrics.step_prefill_count.load(Ordering::Relaxed),
            "decode_steps": metrics.step_decode_count.load(Ordering::Relaxed),
            "mixed_steps": metrics.step_mixed_count.load(Ordering::Relaxed),
            "first_token_splits_total": metrics.first_token_splits.load(Ordering::Relaxed),
            "first_schedule_wait_us_total": metrics.first_schedule_wait_us.load(Ordering::Relaxed),
            "schedule_to_first_token_us_total": metrics.schedule_to_first_token_us.load(Ordering::Relaxed),
            "spec_mixed_staged_total": metrics.spec_mixed_staged.load(Ordering::Relaxed),
            "spec_mixed_decode_fallback_total": metrics.spec_mixed_decode_fallback.load(Ordering::Relaxed),
            "prefill_uncached_tokens_total": metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed),
            "prefill_cached_tokens_total": metrics.step_prefill_cached_tokens.load(Ordering::Relaxed),
            "prefill_restored_tokens_total": metrics.step_prefill_restored_tokens.load(Ordering::Relaxed),
            "decode_tokens_total": metrics.step_decode_tokens.load(Ordering::Relaxed),
            "decode_kv_tokens_total": metrics.step_decode_kv_tokens.load(Ordering::Relaxed),
            "step_duration_ms_total": metrics.step_duration_micros.load(Ordering::Relaxed) as f64 / 1000.0,
            "prefill_only_us_total": metrics.prefill_only_micros.load(Ordering::Relaxed),
            "decode_only_us_total": metrics.decode_only_micros.load(Ordering::Relaxed),
            "mixed_step_us_total": metrics.mixed_step_micros.load(Ordering::Relaxed),
            "samples": samples,
        })),
    )
        .into_response()
}

pub(super) async fn admin_reset_prefix_cache(
    State(state): State<Arc<AppState>>,
    req: Request<Body>,
) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    let phase = state.phase();
    if phase != EngineState::Ready {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            unavailable_code(phase),
            "xengine replica is not ready to reset prefix cache",
        );
    }
    let Some(handle) = state.handle() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_starting",
            "xengine replica is not ready to reset prefix cache",
        );
    };
    let apc_enabled = state.enable_prefix_caching;
    match tokio::task::spawn_blocking(move || handle.reset_prefix_cache()).await {
        Ok(Ok(outcome)) => (
            StatusCode::OK,
            Json(json!({
                "success": outcome.success,
                "evicted_pages": outcome.evicted_pages,
                "prefix_caching_enabled": apc_enabled,
            })),
        )
            .into_response(),
        Ok(Err(err)) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "reset_prefix_cache_failed",
            &err,
        ),
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "reset_prefix_cache_join_failed",
            &format!("prefix cache reset task failed: {err}"),
        ),
    }
}

pub(super) async fn metrics(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let text = render_metrics(&state);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        text,
    )
        .into_response()
}

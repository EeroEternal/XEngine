use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_kv_retention_and_step_stats_endpoints_work_end_to_end() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    handle
        .metrics()
        .record_step_roofline(xe_scheduler::StepRooflineSample {
            ts_ms: 1_700_000_000_000,
            is_decode: false,
            batch_size: 2,
            uncached_tokens: 512,
            cached_tokens: 1024,
            restored_tokens: 0,
            step_ms: 18.5,
        });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state).await;

    // 1. Acquire branch refcounts (accepts 16-hex external hashes).
    let acq = json!({
        "op": "branch_acquire",
        "branch_id": "sess-1:b0",
        "block_hashes": ["0123456789abcdef", "fedcba9876543210"],
        "ttl_ms": 60000
    })
    .to_string();
    let (st1, _, b1) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&acq), &[])
    })
    .await
    .expect("join");
    assert_eq!(st1, 200, "branch_acquire failed: {b1}");
    let v1: Value = serde_json::from_str(&b1).expect("json");
    assert_eq!(v1["active_branches"], 1);
    assert_eq!(v1["tracked_hashes"], 2);

    // 2. Compaction releases stale block while keeping shared root.
    let rel = json!({
        "op": "branch_release",
        "branch_id": "sess-1:b0",
        "block_hashes": ["fedcba9876543210"]
    })
    .to_string();
    let (st2, _, b2) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&rel), &[])
    })
    .await
    .expect("join");
    assert_eq!(st2, 200, "branch_release failed: {b2}");
    let v2: Value = serde_json::from_str(&b2).expect("json");
    assert_eq!(v2["active_branches"], 1);
    assert_eq!(v2["tracked_hashes"], 1);

    // 3. Invalid hash fails loudly with HTTP 400.
    let bad = json!({"op": "pin_root", "block_hashes": ["bad"]}).to_string();
    let (st3, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&bad), &[])
    })
    .await
    .expect("join");
    assert_eq!(st3, 400);

    // 4. GET /admin/step-stats returns recorded Roofline step summary.
    let (st4, _, b4) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/admin/step-stats", None, &[]))
            .await
            .expect("join");
    assert_eq!(st4, 200, "step-stats failed: {b4}");
    let v4: Value = serde_json::from_str(&b4).expect("json");
    assert_eq!(v4["prefill_steps"], 1);
    assert_eq!(v4["prefill_only_us_total"], 18500);
    assert_eq!(v4["decode_only_us_total"], 0);
    assert_eq!(v4["mixed_step_us_total"], 0);
    assert_eq!(v4["spec_mixed_staged_total"], 0);
    assert_eq!(v4["first_token_splits_total"], 0);
    assert_eq!(v4["first_schedule_wait_us_total"], 0);
    assert_eq!(v4["schedule_to_first_token_us_total"], 0);
    assert_eq!(v4["spec_mixed_decode_fallback_total"], 0);
    assert_eq!(v4["prefill_uncached_tokens_total"], 512);
    assert_eq!(v4["samples"].as_array().map(Vec::len), Some(1));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_pd_role_monotonic_epoch_drain_and_metrics_work() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state.clone()).await;

    // 1. Default role is mixed at epoch 0.
    let (st0, _, b0) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/admin/pd-role", None, &[]))
            .await
            .expect("join");
    assert_eq!(st0, 200);
    let v0: Value = serde_json::from_str(&b0).expect("json");
    assert_eq!(v0["role"], "mixed");
    assert_eq!(v0["epoch"], 0);
    assert_eq!(v0["draining_decode"], false);

    // Configure 2 node-scoped EP extra replicas to verify automatic P/D linkage.
    *state.pd_role.lock().expect("lock") = PdRoleState::with_ep_config("group", 2);

    // 2. Switch mixed -> decode at epoch 1 (retains configured 2 EP extra slots).
    let to_d = json!({"role": "decode", "epoch": 1}).to_string();
    let (st1, _, b1) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&to_d), &[]))
            .await
            .expect("join");
    assert_eq!(st1, 200, "decode switch failed: {b1}");
    let v1: Value = serde_json::from_str(&b1).expect("json");
    assert_eq!(v1["role"], "decode");
    assert_eq!(v1["epoch"], 1);
    assert_eq!(v1["draining_decode"], false);
    assert_eq!(v1["ep_active_extra_replicas"], 2);
    assert_eq!(v1["weight_migration_bytes"], 0);

    // 3. Switch decode -> prefill at epoch 2 enters non-destructive drain and masks EP extra slots to 0.
    let to_p = json!({"role": "prefill", "epoch": 2, "drain_timeout_secs": 30}).to_string();
    let (st2, _, b2) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&to_p), &[]))
            .await
            .expect("join");
    assert_eq!(st2, 200, "d->p switch failed: {b2}");
    let v2: Value = serde_json::from_str(&b2).expect("json");
    assert_eq!(v2["role"], "prefill");
    assert_eq!(v2["epoch"], 2);
    assert_eq!(v2["draining_decode"], true);
    assert_eq!(v2["ep_active_extra_replicas"], 0);
    assert_eq!(state.phase(), EngineState::Ready);

    // 4. Stale epoch OR same-epoch role change (even with finish_drain=true) must be rejected with HTTP 409.
    let stale = json!({"role": "decode", "epoch": 1}).to_string();
    let (st3, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/pd-role", Some(&stale), &[])
    })
    .await
    .expect("join");
    assert_eq!(st3, 409);

    let same_epoch_role_change =
        json!({"role": "decode", "epoch": 2, "finish_drain": true}).to_string();
    let (st3b, _, _) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(&same_epoch_role_change),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st3b, 409);
    assert_eq!(state.pd_role_snapshot().role, ReplicaPdRole::Prefill);
    assert!(state.pd_role_snapshot().draining_decode);

    // 5. Complete drain at epoch 2 clears draining_decode and updates /metrics.
    let fin = json!({"role": "prefill", "epoch": 2, "finish_drain": true}).to_string();
    let (st4, _, b4) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&fin), &[]))
            .await
            .expect("join");
    assert_eq!(st4, 200, "finish_drain failed: {b4}");
    let v4: Value = serde_json::from_str(&b4).expect("json");
    assert_eq!(v4["draining_decode"], false);

    let (stm, _, prom) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(stm, 200);
    assert!(prom.contains("xengine:pd_role_epoch 2\n"));
    assert!(prom.contains("xengine:pd_role_draining_decode 0\n"));
    assert!(prom.contains("xengine:pd_role_info{role=\"prefill\"} 1\n"));
    assert!(prom.contains("xengine:pd_role_ep_active_extra_replicas 0\n"));
    assert!(prom.contains("xengine:step_prefill_restored_tokens_total "));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn cli_parses_node_scoped_ep_flags_and_rejects_invalid_scope() {
    let dir = std::env::temp_dir().join(format!("xengine_ep_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--ep-placement-scope".into(),
        "node".into(),
        "--ep-active-extra-replicas".into(),
        "2".into(),
    ];
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("valid ep args");
    assert_eq!(parsed.ep_placement_scope, "node");
    assert_eq!(parsed.ep_active_extra_replicas, 2);

    let bad: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--ep-placement-scope".into(),
        "rack".into(),
    ];
    assert!(ServeArgs::parse_with_env(&bad, None, None).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_hot_reload_defaults_false_and_parses_enable_flag() {
    let dir = std::env::temp_dir().join(format!("xengine_hr_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base: Vec<String> = vec!["--model-dir".into(), dir.to_string_lossy().into_owned()];
    let defaults = ServeArgs::parse_with_env(&base, None, None).expect("default args");
    assert!(!defaults.enable_hot_reload);

    let enabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-hot-reload".into(),
    ];
    let enabled = ServeArgs::parse_with_env(&enabled_argv, None, None).expect("enabled args");
    assert!(enabled.enable_hot_reload);

    let disabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-hot-reload".into(),
        "--no-enable-hot-reload".into(),
    ];
    let disabled = ServeArgs::parse_with_env(&disabled_argv, None, None).expect("disabled args");
    assert!(!disabled.enable_hot_reload);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_hot_reload_enforces_opt_in_validation_and_roundtrip() {
    // 1) Disabled by default -> HTTP 403 hot_reload_disabled.
    let disabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let disabled_addr = spawn_server(test_state(
        EngineState::Ready,
        Some(disabled_handle.clone()),
    ))
    .await;
    let (st_off, _, body_off) = tokio::task::spawn_blocking(move || {
        http(
            disabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"ping"}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_off, 403, "expected 403 when disabled: {body_off}");
    assert!(body_off.contains("hot_reload_disabled"), "{body_off}");
    disabled_handle.shutdown();
    let _ = disabled_handle.join(Duration::from_secs(2));

    // 2) Enabled -> rejects invalid action (400) and succeeds on ping (200) via ServeLoop.
    let enabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    enabled_handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: enabled_handle.state_arc(),
        handle: Mutex::new(Some(enabled_handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: true,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-hr-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let enabled_addr = spawn_server(state).await;

    let (st_bad, _, body_bad) = tokio::task::spawn_blocking(move || {
        http(
            enabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"drop_database"}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_bad, 400, "invalid action must be 400: {body_bad}");
    assert!(body_bad.contains("invalid_action"), "{body_bad}");

    let (st_ok, _, body_ok) = tokio::task::spawn_blocking(move || {
        http(
            enabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"ping","flush_prefix_cache":true}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_ok, 200, "ping hot reload must succeed: {body_ok}");
    assert!(body_ok.contains("\"ok\":true"), "{body_ok}");

    enabled_handle.shutdown();
    let _ = enabled_handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn otlp_posthoc_tracing_exports_root_ttft_and_decode_spans_after_chat_completion() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let collector = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let collector_addr = collector.local_addr().expect("addr");
    let received = Arc::new(tokio::sync::Mutex::new(String::new()));
    let recv_bg = Arc::clone(&received);
    let collector_task = tokio::spawn(async move {
        let (mut sock, _) = collector.accept().await.expect("accept");
        let mut buf = vec![0u8; 16_384];
        let n = sock.read(&mut buf).await.expect("read");
        *recv_bg.lock().await = String::from_utf8_lossy(&buf[..n]).into_owned();
        let _ = sock
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            .await;
    });

    let mut cfg = crate::otlp::OtlpTraceConfig::new(
        format!("http://{collector_addr}/v1/traces"),
        "1.7.10".to_owned(),
    )
    .expect("otlp cfg");
    cfg.flush_interval = Duration::from_millis(20);
    let exporter = crate::otlp::OtlpTraceExporter::spawn(cfg).expect("spawn otlp");

    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-otlp-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: Some(exporter.clone()),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let addr = spawn_server(state).await;

    let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"xengine-otlp-test","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#),
            &[("traceparent", tp)],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "chat completion failed: {body}");

    tokio::time::timeout(Duration::from_secs(3), collector_task)
        .await
        .expect("collector timeout")
        .expect("collector join");
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(exporter.exported_spans(), 3);
    let raw = received.lock().await;
    assert!(raw.contains("4bf92f3577b34da6a3ce929d0e0e4736"), "{raw}");
    assert!(raw.contains("00f067aa0ba902b7"), "{raw}");
    assert!(raw.contains("xengine.chat_completions"), "{raw}");
    assert!(raw.contains("xengine.ttft"), "{raw}");
    assert!(raw.contains("xengine.decode"), "{raw}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn cli_parses_enable_sleep_mode_flags() {
    let dir = std::env::temp_dir().join(format!("xengine_sleep_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base_argv: Vec<String> = vec!["--model-dir".into(), dir.to_string_lossy().into_owned()];
    let defaults = ServeArgs::parse_with_env(&base_argv, None, None).expect("default args");
    assert!(!defaults.enable_sleep_mode);

    let enabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-sleep-mode".into(),
    ];
    let enabled = ServeArgs::parse_with_env(&enabled_argv, None, None).expect("enabled args");
    assert!(enabled.enable_sleep_mode);

    let disabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-sleep-mode".into(),
        "--no-enable-sleep-mode".into(),
    ];
    let disabled = ServeArgs::parse_with_env(&disabled_argv, None, None).expect("disabled args");
    assert!(!disabled.enable_sleep_mode);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_sleep_and_wake_enforce_opt_in_validation_and_lifecycle() {
    // 1) Disabled by default -> POST /admin/sleep and /admin/wake return 403; GET /admin/sleep works.
    let disabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let disabled_addr = spawn_server(test_state(
        EngineState::Ready,
        Some(disabled_handle.clone()),
    ))
    .await;
    let (st_off, _, body_off) =
        tokio::task::spawn_blocking(move || http(disabled_addr, "POST", "/admin/sleep", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_off, 403, "expected 403 when disabled: {body_off}");
    assert!(body_off.contains("sleep_mode_disabled"), "{body_off}");

    let (st_status, _, body_status) =
        tokio::task::spawn_blocking(move || http(disabled_addr, "GET", "/admin/sleep", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_status, 200, "GET /admin/sleep: {body_status}");
    assert!(body_status.contains("\"enabled\":false"), "{body_status}");
    assert!(body_status.contains("\"sleeping\":false"), "{body_status}");
    disabled_handle.shutdown();
    let _ = disabled_handle.join(Duration::from_secs(2));

    // 2) Enabled -> sleep/wake roundtrip updates /ready, /health, /v1/chat/completions, and /admin/sleep.
    let enabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    enabled_handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: enabled_handle.state_arc(),
        handle: Mutex::new(Some(enabled_handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: true,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-sleep-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let addr = spawn_server(state).await;

    let (st_bad, _, body_bad) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/sleep", Some(r#"{"level":2}"#), &[])
    })
    .await
    .expect("join");
    assert_eq!(st_bad, 400, "level 2 must be rejected with 400: {body_bad}");
    assert!(body_bad.contains("invalid_level"), "{body_bad}");

    let (st_sleep, _, body_sleep) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/sleep", Some(r#"{"level":1}"#), &[])
    })
    .await
    .expect("join");
    assert_eq!(st_sleep, 200, "sleep must succeed: {body_sleep}");
    assert!(
        body_sleep.contains("\"status\":\"sleeping\""),
        "{body_sleep}"
    );

    let (st_ready_s, _, body_ready_s) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/ready", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_ready_s, 503, "/ready while sleeping: {body_ready_s}");
    assert!(body_ready_s.contains("sleeping"), "{body_ready_s}");

    let (st_health_s, _, body_health_s) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_health_s, 200, "/health while sleeping: {body_health_s}");
    assert!(body_health_s.contains("sleeping"), "{body_health_s}");

    let (st_chat_s, _, body_chat_s) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"xengine-sleep-test","messages":[{"role":"user","content":"hi"}]}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_chat_s, 503, "chat while sleeping: {body_chat_s}");
    assert!(body_chat_s.contains("engine_sleeping"), "{body_chat_s}");

    // Idempotent second sleep stays 200.
    let (st_sleep2, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/sleep", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_sleep2, 200);

    // Wake restores Ready state and serving.
    let (st_wake, _, body_wake) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/wake", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_wake, 200, "wake must succeed: {body_wake}");
    assert!(body_wake.contains("\"status\":\"ready\""), "{body_wake}");

    let (st_ready_w, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/ready", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_ready_w, 200);

    let (st_chat_w, _, body_chat_w) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"xengine-sleep-test","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_chat_w, 200, "chat after wake: {body_chat_w}");

    enabled_handle.shutdown();
    let _ = enabled_handle.join(Duration::from_secs(2));
}

#[test]
fn cli_parses_shared_l2_flags_and_pull_hint_header() {
    let dir = std::env::temp_dir().join(format!("xengine_l2_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--shared-l2-backend".into(),
        "mooncake".into(),
        "--shared-l2-master".into(),
        "127.0.0.1:50051".into(),
        "--shared-l2-metadata-server".into(),
        "http://127.0.0.1:8089/metadata".into(),
        "--shared-l2-protocol".into(),
        "rdma".into(),
        "--shared-l2-segment-mb".into(),
        "8192".into(),
        "--shared-l2-min-pull-tokens".into(),
        "1024".into(),
    ];
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("valid shared_l2 args");
    assert!(parsed.shared_l2.is_enabled());
    assert_eq!(parsed.shared_l2.backend, "mooncake");
    assert_eq!(parsed.shared_l2.master_addr, "127.0.0.1:50051");
    assert_eq!(
        parsed.shared_l2.metadata_server,
        "http://127.0.0.1:8089/metadata"
    );
    assert_eq!(parsed.shared_l2.protocol, "rdma");
    assert_eq!(parsed.shared_l2.segment_mb, 8192);
    assert_eq!(parsed.shared_l2.min_pull_tokens, 1024);

    let bad: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--shared-l2-backend".into(),
        "mooncake".into(),
        "--shared-l2-master".into(),
        "127.0.0.1:50051".into(),
    ];
    assert!(ServeArgs::parse_with_env(&bad, None, None).is_err());

    let mut hdrs = HeaderMap::new();
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 0);
    hdrs.insert("x-nebula-kv-pull-hint", HeaderValue::from_static("4096"));
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 4096);
    hdrs.insert(
        "x-nebula-kv-pull-hint",
        HeaderValue::from_static("tokens=8192;source=shared_l2"),
    );
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 8192);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn admin_pd_role_hot_switches_node_scoped_ep_lut_via_serve_loop() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-ep-pd-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        otlp: None,
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::with_ep_config("node", 4)),
        identity: RuntimeIdentity::default_for_test(),
    });
    let addr = spawn_server(state).await;

    let (st_prefill, _, body_prefill) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(r#"{"role":"prefill","epoch":1}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_prefill, 200, "prefill switch failed: {body_prefill}");
    let v_p: Value = serde_json::from_str(&body_prefill).expect("json");
    assert_eq!(v_p["ep_active_extra_replicas"], 0);
    assert_eq!(v_p["worker_lut_synced"], true);
    assert_eq!(v_p["weight_migration_bytes"], 0);

    let (st_decode, _, body_decode) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(r#"{"role":"decode","epoch":2,"ep_active_extra_replicas":4,"participating_nodes":2}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_decode, 200, "decode switch failed: {body_decode}");
    let v_d: Value = serde_json::from_str(&body_decode).expect("json");
    assert_eq!(v_d["ep_active_extra_replicas"], 4);
    assert_eq!(v_d["worker_lut_synced"], true);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn ascend_950pr_attention_dp_width_scales_default_step_tokens() {
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, true, true),
        Ok(2)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, true, false),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(1, 8, true, true),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, false, true),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 16, true, false),
        Ok(2)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(4, 16, true, false),
        Ok(4)
    );

    let dsv41_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dsv41_dp2_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dsv41_dir.0).expect("dsv41 temp dir");
    std::fs::write(
        dsv41_dir.0.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write dsv41 config");
    let model_path = dsv41_dir.0.to_str().expect("utf8 path").to_owned();

    let args_950 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("950pr dp2 default parse");
    assert_eq!(args_950.attention_dp_width, 2);
    assert_eq!(args_950.max_step_tokens, 8_192);
    assert_eq!(args_950.engine_config(None).launch.attention_dp_width, 2);

    let args_910 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
    )
    .expect("910c dp1 default parse");
    assert_eq!(args_910.attention_dp_width, 1);
    assert_eq!(args_910.max_step_tokens, 4_096);
    assert_eq!(args_910.engine_config(None).launch.attention_dp_width, 1);

    // [P2-5] Invalid or world_size-incompatible Ascend DP sizes must fail explicitly.
    let err_dp4_on_w8 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        4,
        true,
    )
    .expect_err("DP=4 on world_size=8 must be rejected");
    assert!(err_dp4_on_w8.contains("XENGINE_ASCEND_DP_SIZE=4"));

    let err_dp3 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        3,
        true,
    )
    .expect_err("DP=3 must be rejected");
    assert!(err_dp3.contains("XENGINE_ASCEND_DP_SIZE=3"));

    // [Wave29-P2] Explicit `--attention-dp-width` CLI overrides on Ascend must enforce the same
    // `(world_size, dp_width)` topology table as env resolution and Python worker `resolve_ascend_dp_size`.
    let err_cli_w8_dp4 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "4".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Ascend --world-size 8 --attention-dp-width 4 must be rejected");
    assert!(err_cli_w8_dp4.contains("unsupported Ascend attention DP topology"));

    let err_cli_w4_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "4".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Ascend --world-size 4 --attention-dp-width 2 must be rejected");
    assert!(err_cli_w4_dp2.contains("unsupported Ascend attention DP topology"));

    let ok_cli_w8_dp1 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "1".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 8 --attention-dp-width 1 must succeed");
    assert_eq!(ok_cli_w8_dp1.attention_dp_width, 1);

    let ok_cli_w8_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 8 --attention-dp-width 2 must succeed");
    assert_eq!(ok_cli_w8_dp2.attention_dp_width, 2);

    let ok_cli_w16_dp4 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path,
            "--world-size".to_owned(),
            "16".to_owned(),
            "--attention-dp-width".to_owned(),
            "4".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 16 --attention-dp-width 4 must succeed");
    assert_eq!(ok_cli_w16_dp4.attention_dp_width, 4);

    // [Wave29B-P2] Non-DeepSeek-V4.1 Ascend models (e.g. Qwen4) do NOT implement multi-group
    // Attention DP and must reject `--attention-dp-width > 1` while accepting `1`.
    let qwen_model_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_dp1_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen_model_dir.0).expect("create qwen model dir");
    std::fs::write(
        qwen_model_dir.0.join("config.json"),
        r#"{"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForConditionalGeneration"]}"#,
    )
    .expect("write qwen config.json");
    let qwen_path = qwen_model_dir.0.to_string_lossy().into_owned();

    let err_qwen_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            qwen_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Qwen4 Ascend --world-size 8 --attention-dp-width 2 must be rejected");
    assert!(
        err_qwen_dp2.contains("non-DeepSeek-V4.1"),
        "unexpected error: {err_qwen_dp2}"
    );

    let ok_qwen_dp1 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            qwen_path,
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "1".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Qwen4 Ascend --world-size 8 --attention-dp-width 1 must succeed");
    assert_eq!(ok_qwen_dp1.attention_dp_width, 1);
}

#[test]
fn serve_http_handlers_never_block_tokio_workers_on_sync_submit() {
    for (rel, src) in [
        (
            "crates/xe-server/src/serve.rs",
            include_str!("../../serve.rs"),
        ),
        (
            "crates/xe-server/src/serve/admin.rs",
            include_str!("../admin.rs"),
        ),
        (
            "crates/xe-server/src/serve/chat.rs",
            include_str!("../chat.rs"),
        ),
        (
            "crates/xe-server/src/serve/chat_handler.rs",
            include_str!("../chat_handler.rs"),
        ),
    ] {
        assert!(
            !src.contains("handle.submit("),
            "[Server-NoBlockingSubmit] Async HTTP handlers in {rel} must never call blocking \
             ServeLoopHandle::submit() | Blocking std::sync::mpsc::Receiver::recv() freezes all 8 \
             Tokio worker threads while an engine step executes, serializing C32/C64 bursts into \
             250ms waves | Fix: call submit_request_async(&handle, ...).await via submit_with_reply."
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_submit_disconnect_before_admission_auto_cancels_request() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        per_token_delay: Duration::from_millis(1),
        ..Default::default()
    });
    let (started1_tx, started1_rx) = tokio::sync::oneshot::channel();
    let started1_tx = std::sync::Mutex::new(Some(started1_tx));
    let (unblock1_tx, unblock1_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let unblock1_rx = std::sync::Mutex::new(Some(unblock1_rx));
    let (done1_tx, done1_rx) = tokio::sync::oneshot::channel();
    let done1_tx = std::sync::Mutex::new(Some(done1_tx));

    let req1 = xe_scheduler::SubmitRequest {
        prompt_tokens: vec![10, 11],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        max_new_tokens: 2,
        sampling: xe_scheduler::SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(move |ev| match ev {
            xe_scheduler::LoopEvent::Token { .. } => {
                if let Some(tx) = started1_tx.lock().expect("lock").take() {
                    let _ = tx.send(());
                    if let Some(rx) = unblock1_rx.lock().expect("lock").take() {
                        let _ = rx.recv();
                    }
                }
            }
            xe_scheduler::LoopEvent::Finished { .. } | xe_scheduler::LoopEvent::Failed { .. } => {
                if let Some(tx) = done1_tx.lock().expect("lock").take() {
                    let _ = tx.send(());
                }
            }
        }),
    };
    let (_id1, _guard1) = super::submit_request_async(&handle, req1)
        .await
        .expect("admit req1");
    started1_rx
        .await
        .expect("mock loop paused inside req1 step");

    // Enqueue req2 while the serve loop thread is paused inside req1's step, then drop the
    // submit future before unblocking the serve loop (deterministic pre-admission disconnect).
    let leaked_tokens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let leaked_tokens_sink = Arc::clone(&leaked_tokens);
    let req2 = xe_scheduler::SubmitRequest {
        prompt_tokens: vec![20, 21],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        max_new_tokens: 4,
        sampling: xe_scheduler::SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(move |ev| {
            if matches!(ev, xe_scheduler::LoopEvent::Token { .. }) {
                leaked_tokens_sink.fetch_add(1, Ordering::Relaxed);
            }
        }),
    };
    let timed_out = tokio::time::timeout(
        Duration::from_millis(5),
        super::submit_request_async(&handle, req2),
    )
    .await;
    assert!(
        timed_out.is_err(),
        "req2 must remain queued while loop thread is paused"
    );

    let _ = unblock1_tx.send(());
    done1_rx.await.expect("req1 finished");
    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(
        leaked_tokens.load(Ordering::Relaxed),
        0,
        "disconnected async submission must be auto-cancelled before generating tokens"
    );
    assert_eq!(
        handle.metrics().cancelled.load(Ordering::Relaxed),
        1,
        "CancelGuard dropped inside unconsumed oneshot must record cancellation"
    );
    handle.shutdown();
}

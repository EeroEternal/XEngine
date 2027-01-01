use super::*;

#[test]
fn speculative_cli_validation_rejects_mismatched_knobs() {
    let tmp = std::env::temp_dir().join(format!(
        "xengine_serve_cli_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let qwen_dir = tmp.join("qwen35");
    let qwen4_dir = tmp.join("qwen4");
    let ds_dir = tmp.join("deepseek_v41");
    std::fs::create_dir_all(&qwen_dir).expect("mkdir qwen");
    std::fs::create_dir_all(&qwen4_dir).expect("mkdir qwen4");
    std::fs::create_dir_all(&ds_dir).expect("mkdir ds");
    std::fs::write(
        qwen_dir.join("config.json"),
        r#"{"model_type":"qwen3_5_moe"}"#,
    )
    .expect("write qwen config");
    std::fs::write(
        qwen4_dir.join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .expect("write qwen4 config");
    std::fs::write(
        ds_dir.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write ds config");

    let parse = |dir: &std::path::Path, extra: &[&str]| {
        let mut argv = vec!["--model-dir".to_owned(), dir.display().to_string()];
        argv.extend(extra.iter().map(|item| (*item).to_owned()));
        ServeArgs::parse(&argv)
    };

    // Explicit `--num-speculative-tokens` without `--speculative-method` (or with `none`) must fail.
    assert!(
        parse(&qwen_dir, &["--num-speculative-tokens", "3"])
            .unwrap_err()
            .contains("--num-speculative-tokens requires --speculative-method")
    );
    assert!(
        parse(
            &qwen_dir,
            &[
                "--speculative-method",
                "none",
                "--num-speculative-tokens",
                "0"
            ]
        )
        .unwrap_err()
        .contains("--num-speculative-tokens requires --speculative-method")
    );

    // `--prompt-lookup-max` / `--prompt-lookup-min` require `ngram`.
    assert!(
        parse(
            &qwen_dir,
            &["--speculative-method", "mtp", "--prompt-lookup-max", "4"]
        )
        .unwrap_err()
        .contains("require --speculative-method ngram")
    );
    assert!(
        parse(
            &ds_dir,
            &["--speculative-method", "dspark", "--prompt-lookup-min", "2"]
        )
        .unwrap_err()
        .contains("require --speculative-method ngram")
    );

    // Model-family compatibility checks.
    assert!(
        parse(&qwen_dir, &["--speculative-method", "dspark"])
            .unwrap_err()
            .contains("requires a deepseek_v41 model")
    );
    assert!(
        parse(&ds_dir, &["--speculative-method", "mtp"])
            .unwrap_err()
            .contains("requires a Qwen3.5 or Qwen4 runner")
    );
    let qwen4_mtp = parse(&qwen4_dir, &["--speculative-method", "mtp"]).expect("valid qwen4 mtp");
    assert_eq!(qwen4_mtp.speculative.num_speculative_tokens, 3);

    // Valid configurations parse cleanly with expected defaults and overrides.
    let mtp = parse(
        &qwen_dir,
        &[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--worker-root",
            "/opt/xengine/worker",
        ],
    )
    .expect("valid mtp");
    assert_eq!(mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(mtp.worker_root, std::path::Path::new("/opt/xengine/worker"));

    let dspark = parse(&ds_dir, &["--speculative-method", "dspark"]).expect("valid dspark");
    assert_eq!(dspark.speculative.method, SpeculativeMethod::Dspark);
    assert_eq!(dspark.speculative.num_speculative_tokens, 5);
    assert_eq!(dspark.speculative.effective_num_tokens(1), 5);
    assert_eq!(dspark.speculative.effective_num_tokens(12), 5);
    let is_ascend_env = xe_scheduler::is_effective_ascend_backend_from_env();
    assert_eq!(
        dspark.speculative.effective_num_tokens(64),
        if is_ascend_env { 5 } else { 0 }
    );

    // Dynamic high-batch speculative width CLI parsing, effective_num_tokens, and validation.
    let dspark_dyn = parse(
        &ds_dir,
        &[
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "4",
            "--max-spec-batch-size",
            "0",
            "--spec-high-batch-threshold",
            "32",
            "--spec-high-batch-tokens",
            "3",
        ],
    )
    .expect("valid dynamic high-batch dspark");
    assert_eq!(dspark_dyn.speculative.high_batch_threshold, 32);
    assert_eq!(dspark_dyn.speculative.high_batch_num_tokens, 3);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(1), 4);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(31), 4);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(32), 3);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(64), 3);

    assert!(
        parse(&ds_dir, &["--spec-high-batch-threshold", "32"])
            .unwrap_err()
            .contains("require --speculative-method")
    );
    assert!(
        parse(
            &ds_dir,
            &[
                "--speculative-method",
                "dspark",
                "--num-speculative-tokens",
                "4",
                "--spec-high-batch-threshold",
                "32",
            ]
        )
        .unwrap_err()
        .contains("must both be > 0")
    );
    assert!(
        parse(
            &ds_dir,
            &[
                "--speculative-method",
                "dspark",
                "--num-speculative-tokens",
                "4",
                "--spec-high-batch-threshold",
                "32",
                "--spec-high-batch-tokens",
                "5",
            ]
        )
        .unwrap_err()
        .contains("must be <= num_speculative_tokens")
    );

    let ngram = parse(
        &qwen_dir,
        &[
            "--speculative-method",
            "ngram",
            "--num-speculative-tokens",
            "4",
            "--prompt-lookup-max",
            "6",
            "--prompt-lookup-min",
            "2",
        ],
    )
    .expect("valid ngram");
    assert_eq!(ngram.speculative.method, SpeculativeMethod::Ngram);
    assert_eq!(ngram.speculative.num_speculative_tokens, 4);
    assert_eq!(ngram.speculative.prompt_lookup_max, 6);
    assert_eq!(ngram.speculative.prompt_lookup_min, 2);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn metrics_exposes_spec_decode_three_state_contract() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    // 1) `speculative_enabled == false`: strictly omit `xengine:spec_decode_*`.
    let disabled_state = test_state(EngineState::Ready, Some(handle.clone()));
    let prom_disabled = render_metrics(&disabled_state);
    assert!(
        !prom_disabled.contains("xengine:spec_decode_"),
        "{prom_disabled}"
    );

    // 2) `speculative_enabled == true` with `drafts == 0`: emit zero counters, omit gauge `tau`.
    let idle_spec_state = AppState {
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
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: true,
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
    };
    let prom_idle = render_metrics(&idle_spec_state);
    assert!(
        prom_idle.contains("xengine:spec_decode_num_drafts_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        prom_idle.contains("xengine:spec_decode_num_draft_tokens_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        prom_idle.contains("xengine:spec_decode_num_accepted_tokens_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        !prom_idle.contains("xengine:spec_decode_mean_acceptance_length"),
        "{prom_idle}"
    );

    // 3) `speculative_enabled == true` with `drafts > 0`: emit `1 + accepted / drafts`.
    let metrics = handle.metrics();
    metrics.spec_decode_num_drafts.store(10, Ordering::Relaxed);
    metrics
        .spec_decode_num_draft_tokens
        .store(30, Ordering::Relaxed);
    metrics
        .spec_decode_num_accepted_tokens
        .store(24, Ordering::Relaxed);
    let prom_active = render_metrics(&idle_spec_state);
    assert!(
        prom_active.contains("xengine:spec_decode_num_drafts_total 10\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_num_draft_tokens_total 30\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_num_accepted_tokens_total 24\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_mean_acceptance_length 3.4\n"),
        "{prom_active}"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn default_host_is_loopback_and_security_flags_validate_and_redact() {
    let raw = vec!["--model-dir".to_owned(), "/tmp/qwen35".to_owned()];
    let defaults = ServeArgs::parse_with_env(&raw, None, None).expect("defaults");
    assert_eq!(defaults.host, "127.0.0.1");
    assert_eq!(defaults.port, 43537);
    assert!(defaults.api_key.is_none());
    assert!(defaults.admin_port.is_none());
    assert!(defaults.allow_remote_metrics);

    // `XENGINE_API_KEY` env fallback + `XENGINE_ALLOW_REMOTE_METRICS=0` opt-out + redacted Debug.
    let from_env = ServeArgs::parse_with_env(&raw, Some("  sk-env-secret-123  "), Some(false))
        .expect("env key");
    assert_eq!(
        from_env.api_key.as_ref().map(SecretToken::as_bytes),
        Some(b"sk-env-secret-123".as_slice())
    );
    assert!(!from_env.allow_remote_metrics);
    let dbg = format!("{from_env:?}");
    assert!(
        !dbg.contains("sk-env-secret-123"),
        "secret leaked in Debug: {dbg}"
    );
    assert!(dbg.contains("[REDACTED]"), "{dbg}");

    // CLI `--api-key` overrides `XENGINE_API_KEY` (including non-flag tokens beginning with `--`),
    // and `--no-allow-remote-metrics` overrides `env_remote_metrics = Some(true)`.
    let cli_override: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--api-key",
        "--leading-dash-token",
        "--admin-port",
        "9100",
        "--no-allow-remote-metrics",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let parsed =
        ServeArgs::parse_with_env(&cli_override, Some("sk-env"), Some(true)).expect("cli override");
    assert_eq!(
        parsed.api_key.as_ref().map(SecretToken::as_bytes),
        Some(b"--leading-dash-token".as_slice())
    );
    assert_eq!(parsed.admin_port, Some(9100));
    assert!(!parsed.allow_remote_metrics);

    // Empty `--api-key`, missing `--api-key` value swallowing a known flag, and colliding
    // `--admin-port == --port` must all fail loudly.
    let empty_key: Vec<String> = ["--model-dir", "/tmp/qwen35", "--api-key", "   "]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert!(ServeArgs::parse_with_env(&empty_key, None, None).is_err());

    let swallowed_flag: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--api-key",
        "--enable-prefix-caching",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    assert!(ServeArgs::parse_with_env(&swallowed_flag, None, None).is_err());

    let colliding_port: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--port",
        "43537",
        "--admin-port",
        "43537",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    assert!(ServeArgs::parse_with_env(&colliding_port, None, None).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bearer_auth_protects_v1_admin_and_metrics_while_keeping_probes_open() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        ..Default::default()
    });
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: Some(SecretToken::new("sk-top-secret".to_owned())),
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: false,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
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
    let address = spawn_server(state).await;

    // Operational health probes remain accessible without credentials.
    for path in ["/livez", "/health", "/ready"] {
        let (code, _, _) =
            tokio::task::spawn_blocking(move || http(address, "GET", path, None, &[]))
                .await
                .expect("join");
        assert_eq!(code, 200, "probe {path} must stay 200");
    }

    // Missing or wrong Bearer token returns 401 + WWW-Authenticate on /v1/*, /metrics, /admin/drain.
    let body = chat_body("hi", false, "");
    for (method, path, payload) in [
        ("GET", "/v1/models", None),
        ("POST", "/v1/chat/completions", Some(body.as_str())),
        ("GET", "/metrics", None),
        ("POST", "/admin/drain", None),
    ] {
        let p = payload.map(str::to_owned);
        let (code_missing, hdrs_missing, err_missing) = tokio::task::spawn_blocking(move || {
            http(
                address,
                method,
                path,
                p.as_deref(),
                &[("x-request-id", "req_auth_401")],
            )
        })
        .await
        .expect("join");
        assert_eq!(code_missing, 401, "{method} {path}: {err_missing}");
        assert!(
            hdrs_missing
                .to_lowercase()
                .contains("www-authenticate: bearer"),
            "{hdrs_missing}"
        );
        assert!(err_missing.contains("invalid_api_key"), "{err_missing}");

        let p_wrong = payload.map(str::to_owned);
        let (code_wrong, _, _) = tokio::task::spawn_blocking(move || {
            http(
                address,
                method,
                path,
                p_wrong.as_deref(),
                &[("Authorization", "Bearer wrong-token")],
            )
        })
        .await
        .expect("join");
        assert_eq!(code_wrong, 401, "{method} {path} wrong token");
    }

    // Valid case-insensitive `bearer` scheme succeeds across /v1/*, /metrics, and /admin/drain.
    let auth_hdr = [("Authorization", "bearer sk-top-secret")];
    let (models_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/v1/models", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(models_ok, 200);

    let chat_ok_body = chat_body("hi", false, r#","max_tokens":2"#);
    let (chat_ok, _, _) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&chat_ok_body),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(chat_ok, 200);

    let (metrics_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(metrics_ok, 200);

    let (drain_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(drain_ok, 200);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn separate_admin_port_and_remote_peer_guard_block_unauthenticated_lan_drain() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));

    // 1) Non-loopback peer (`172.17.0.1:51000`, e.g. Docker bridge NAT / K8s Pod scraper)
    //    without `api_key`: mutating `/admin/drain` is strictly 403, read-only `/metrics` is
    //    200 by default (`allow_remote_metrics = true`) and 403 when `--no-allow-remote-metrics`.
    let mut remote_drain_req = Request::builder()
        .method("POST")
        .uri("/admin/drain")
        .body(Body::empty())
        .expect("req");
    remote_drain_req
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51000))));
    let drain_resp = admin_drain(State(state.clone()), remote_drain_req).await;
    assert_eq!(drain_resp.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        state.phase(),
        EngineState::Ready,
        "remote 403 must not drain"
    );

    let mut traces = Request::builder()
        .uri("/admin/workload")
        .body(Body::empty())
        .expect("req");
    traces
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([192, 0, 2, 1], 51001))));
    assert_eq!(
        admin_workload(State(state.clone()), traces).await.status(),
        StatusCode::FORBIDDEN
    );
    let mut remote_metrics_default = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("req");
    remote_metrics_default
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51001))));
    let metrics_default_resp = metrics(State(state.clone()), remote_metrics_default).await;
    assert_eq!(metrics_default_resp.status(), StatusCode::OK);

    let locked_metrics_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: false,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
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
    let mut remote_metrics_locked = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("req");
    remote_metrics_locked
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51002))));
    let metrics_locked_resp = metrics(State(locked_metrics_state), remote_metrics_locked).await;
    assert_eq!(metrics_locked_resp.status(), StatusCode::FORBIDDEN);

    // 2) Dedicated `--admin-port`: public router omits `/metrics` and `/admin/drain` (404),
    //    while loopback admin router serves both cleanly AND enforces `--api-key` when set.
    let pub_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind pub");
    let pub_addr = pub_listener.local_addr().expect("pub addr");
    let pub_state = state.clone();
    tokio::spawn(async move {
        let svc =
            router_with_ops(pub_state, false).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(pub_listener, svc).await;
    });

    let adm_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind adm");
    let adm_addr = adm_listener.local_addr().expect("adm addr");
    let adm_state = state.clone();
    tokio::spawn(async move {
        let svc =
            admin_loopback_router(adm_state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(adm_listener, svc).await;
    });

    let (pub_metrics, _, _) =
        tokio::task::spawn_blocking(move || http(pub_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (pub_drain, _, _) =
        tokio::task::spawn_blocking(move || http(pub_addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((pub_metrics, pub_drain), (404, 404));

    let (adm_metrics, _, _) =
        tokio::task::spawn_blocking(move || http(adm_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (adm_drain, _, _) =
        tokio::task::spawn_blocking(move || http(adm_addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((adm_metrics, adm_drain), (200, 200));
    assert_eq!(state.phase(), EngineState::Draining);

    // 3) `--admin-port` combined with `--api-key` still enforces Bearer auth on loopback.
    handle.set_state(EngineState::Ready);
    let keyed_adm_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: Some(SecretToken::new("sk-admin-key".to_owned())),
        tenant_auth: TenantAuthConfig::default(),
        scope_binding: CacheScopeBinding::default(),
        enable_hot_reload: false,
        enable_sleep_mode: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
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
    let keyed_adm_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind keyed adm");
    let keyed_adm_addr = keyed_adm_listener.local_addr().expect("keyed adm addr");
    tokio::spawn(async move {
        let svc = admin_loopback_router(keyed_adm_state)
            .into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(keyed_adm_listener, svc).await;
    });

    let (keyed_unauth_m, _, _) =
        tokio::task::spawn_blocking(move || http(keyed_adm_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (keyed_unauth_d, _, _) = tokio::task::spawn_blocking(move || {
        http(keyed_adm_addr, "POST", "/admin/drain", None, &[])
    })
    .await
    .expect("join");
    assert_eq!((keyed_unauth_m, keyed_unauth_d), (401, 401));

    let auth = [("Authorization", "Bearer sk-admin-key")];
    let (keyed_ok_m, _, _) =
        tokio::task::spawn_blocking(move || http(keyed_adm_addr, "GET", "/metrics", None, &auth))
            .await
            .expect("join");
    let (keyed_ok_d, _, _) = tokio::task::spawn_blocking(move || {
        http(keyed_adm_addr, "POST", "/admin/drain", None, &auth)
    })
    .await
    .expect("join");
    assert_eq!((keyed_ok_m, keyed_ok_d), (200, 200));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn poisoned_handle_mutex_recovers_without_panicking_handlers() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let poison_ref = Arc::clone(&state);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = poison_ref.handle.lock().unwrap();
        panic!("simulate panic while holding handle mutex");
    }));
    assert!(state.handle.is_poisoned());

    let address = spawn_server(state.clone()).await;
    let (health_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("join");
    let (metrics_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (drain_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((health_code, metrics_code, drain_code), (200, 200, 200));
    assert_eq!(state.phase(), EngineState::Draining);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn valid_sampling_params_accepted_for_stochastic_and_greedy_requests() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let cases = [
        chat_body("hi", false, r#","temperature":0.0,"top_p":1.0,"top_k":0"#),
        chat_body(
            "hi",
            false,
            r#","temperature":0.7,"top_p":0.9,"top_k":40,"seed":42"#,
        ),
        chat_body("hi", false, r#","temperature":1.2,"top_k":-1"#),
        chat_body("hi", false, r#","temperature":2.0,"top_p":0.01,"seed":-7"#),
        chat_body(
            "hi",
            false,
            r#","temperature":0.0,"presence_penalty":0.5,"frequency_penalty":-0.5,"ignore_eos":true"#,
        ),
        chat_body(
            "hi",
            false,
            r#","presence_penalty":2.0,"frequency_penalty":-2.0,"ignore_eos":false"#,
        ),
    ];
    for body in cases {
        let request_body = body.clone();
        let (status, _, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 200, "body={body} response={response}");
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logprobs_and_top_logprobs_non_streaming_and_streaming() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1. Non-streaming with logprobs: true, top_logprobs: 2
    let body_non_stream = chat_body("hi", false, r#","logprobs":true,"top_logprobs":2"#);
    let (status, _, resp_str) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_non_stream),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "resp={resp_str}");
    let resp: serde_json::Value = serde_json::from_str(&resp_str).expect("json");
    let choice = &resp["choices"][0];
    assert!(choice["logprobs"].is_object(), "must have logprobs object");
    let content = choice["logprobs"]["content"]
        .as_array()
        .expect("content array");
    assert!(!content.is_empty(), "content array must be non-empty");
    for item in content {
        assert!(item["token"].is_string());
        assert!(item["logprob"].as_f64().unwrap() <= 0.0);
        assert!(item["bytes"].is_array());
        let top_lps = item["top_logprobs"].as_array().expect("top_logprobs array");
        assert!(!top_lps.is_empty());
        for cand in top_lps {
            assert!(cand["token"].is_string());
            assert!(cand["logprob"].as_f64().unwrap() <= 0.0);
            assert!(cand["bytes"].is_array());
        }
    }

    // 2. Non-streaming without logprobs -> choices[0].logprobs is null
    let body_no_lp = chat_body("hi", false, "");
    let (status, _, resp_str) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_no_lp),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    let resp: serde_json::Value = serde_json::from_str(&resp_str).expect("json");
    assert!(
        resp["choices"][0]["logprobs"].is_null(),
        "must be null when not requested"
    );

    // 3. Streaming with logprobs: true, top_logprobs: 1
    let body_stream = chat_body("hi", true, r#","logprobs":true,"top_logprobs":1"#);
    let (status, _, stream_resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_stream),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    let chunks: Vec<serde_json::Value> = stream_resp
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.starts_with("data: ") && !line.ends_with("[DONE]") {
                serde_json::from_str(line.strip_prefix("data: ").unwrap()).ok()
            } else {
                None
            }
        })
        .collect();
    assert!(!chunks.is_empty());
    // Role chunk should have null logprobs
    assert!(chunks[0]["choices"][0]["logprobs"].is_null());
    // Content chunk should have valid logprobs
    let mut saw_logprobs = false;
    for chunk in &chunks[1..] {
        if let Some(choices) = chunk["choices"].as_array()
            && let Some(c) = choices.first()
            && let Some(lp) = c.get("logprobs")
            && !lp.is_null()
        {
            saw_logprobs = true;
            let content = lp["content"].as_array().expect("content array");
            assert!(!content.is_empty());
            assert!(content[0]["token"].is_string());
            assert!(content[0]["logprob"].as_f64().unwrap() <= 0.0);
            assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 1);
        }
    }
    assert!(saw_logprobs, "at least one chunk must contain logprobs");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn serve_cli_parses_prefill_scheduling_policy_flags() {
    let tmp = std::env::temp_dir().join("xengine_prefill_policy_cli_test");
    let _ = std::fs::create_dir_all(&tmp);
    let model_dir = tmp.to_string_lossy().into_owned();

    let default_args =
        ServeArgs::parse_with_env(&["--model-dir".to_owned(), model_dir.clone()], None, None)
            .expect("default serve args");
    assert!(default_args.prefill_policy.srpt_enabled);
    assert_eq!(
        default_args.prefill_policy.starvation_cap_ms,
        xe_scheduler::DEFAULT_PREFILL_STARVATION_CAP_MS
    );
    assert!(default_args.prefill_policy.dynamic_budget_enabled);

    let fifo_args = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "fifo".to_owned(),
        ],
        None,
        None,
    )
    .expect("fifo serve args");
    assert!(!fifo_args.prefill_policy.srpt_enabled);
    assert_eq!(fifo_args.prefill_policy.starvation_cap_ms, 0);
    assert!(!fifo_args.prefill_policy.dynamic_budget_enabled);

    let custom_srpt = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "srpt".to_owned(),
            "--fused-prefill-window-us".to_owned(),
            "500".to_owned(),
            "--prefill-starvation-cap-ms".to_owned(),
            "15000".to_owned(),
            "--no-dynamic-prefill-budget".to_owned(),
        ],
        None,
        None,
    )
    .expect("custom srpt serve args");
    assert_eq!(fifo_args.prefill_policy.fused_prefill_window_us, 0);
    assert_eq!(custom_srpt.prefill_policy.fused_prefill_window_us, 500);
    assert!(custom_srpt.prefill_policy.srpt_enabled);
    assert_eq!(custom_srpt.prefill_policy.starvation_cap_ms, 15_000);
    assert!(!custom_srpt.prefill_policy.dynamic_budget_enabled);

    let err = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "sjf".to_owned(),
        ],
        None,
        None,
    )
    .unwrap_err();
    assert!(err.contains("unsupported --prefill-policy"));

    let dram_args = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--dram-kv-blocks".to_owned(),
            "1024".to_owned(),
            "--kv-loading-area-ratio".to_owned(),
            "0.15".to_owned(),
        ],
        None,
        None,
    )
    .expect("dram tier serve args");
    assert!(dram_args.dram_tier.is_enabled());
    assert_eq!(dram_args.dram_tier.num_dram_blocks, 1024);
    assert!((dram_args.dram_tier.loading_area_ratio - 0.15).abs() < 1e-9);
    assert_eq!(dram_args.engine_config(None).launch.dram_kv_blocks, 1024);

    let dram_without_apc = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir,
            "--no-enable-prefix-caching".to_owned(),
            "--dram-kv-blocks".to_owned(),
            "256".to_owned(),
        ],
        None,
        None,
    )
    .unwrap_err();
    assert!(dram_without_apc.contains("--enable-prefix-caching"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calling_non_streaming_and_streaming_deepseek_dsml() {
    const DSML_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "hi": 1,
          "<｜DSML｜ calls>": 2,
          "<｜DSML｜ invoke": 3,
          "name=\"get_weather\">": 4,
          "<｜DSML｜ parameter": 5,
          "name=\"city\"": 6,
          "string=\"true\">Paris</｜DSML｜ parameter>": 7,
          "</｜DSML｜ invoke>": 8,
          "</｜DSML｜ calls>": 9,
          "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
        },
        "unk_token": "[UNK]"
      }
    }"#;

    let dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_serve_dsml_tok_{}", std::process::id(),)),
    );
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), DSML_TOKENIZER).expect("write tokenizer");
    let tok = Tokenizer::from_model_dir(&dir.0).expect("load dsml tokenizer");

    let script = xe_scheduler::MockScript {
        tokens: vec![2, 3, 4, 5, 6, 7, 8, 9],
        finish: LoopFinishReason::StopToken,
        ..xe_scheduler::MockScript::default()
    };
    let handle = xe_scheduler::spawn_mock(script);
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
        tokenizer: tok,
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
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
    let address = spawn_server(state).await;

    let tools_extra = r#","tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"auto","parallel_tool_calls":true"#;

    // 1. Non-streaming tool call response
    let non_stream_body = chat_body("hi", false, tools_extra);
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
    assert!(parsed["choices"][0]["message"]["content"].is_null());
    let tc = &parsed["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).expect("args json");
    assert_eq!(args["city"], "Paris");

    // 2. Streaming SSE tool call response
    let stream_body = chat_body("hi", true, tools_extra);
    let (status, _, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "sse={sse}");
    assert!(
        !sse.contains("DSML"),
        "raw DSML markup must not leak into SSE stream: {sse}"
    );
    assert!(
        sse.contains("\"tool_calls\""),
        "missing tool_calls delta: {sse}"
    );
    assert!(
        sse.contains("\"get_weather\""),
        "missing function name: {sse}"
    );
    assert!(
        sse.contains("\"finish_reason\":\"tool_calls\""),
        "missing finish_reason=tool_calls: {sse}"
    );
    assert!(sse.contains("data: [DONE]"));

    // 3. Multi-turn request containing assistant.tool_calls + role=tool result
    let multiturn_body = serde_json::json!({
        "model": "xengine-test",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "{\"temp\": 20}"}
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }],
        "tool_choice": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&multiturn_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "multiturn response={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

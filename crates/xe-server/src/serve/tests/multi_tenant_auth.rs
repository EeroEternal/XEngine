// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

#[test]
fn multi_tenant_cli_requires_trusted_identity_and_propagates_shared_l2_flag() {
    let dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_mt_cli_test_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dir.0).expect("mkdir");
    let model_dir = dir.0.to_string_lossy().into_owned();

    // Fail closed: --multi-tenant without --trusted-proxy-secret or --tenant-api-keys is rejected.
    let err = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--multi-tenant".to_owned(),
        ],
        None,
        None,
    )
    .expect_err("multi-tenant without identity source must fail");
    assert!(err.contains("--trusted-proxy-secret"), "unexpected: {err}");

    // Succeeds with --trusted-proxy-secret and propagates shared_l2.multi_tenant = true.
    let args = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--multi-tenant".to_owned(),
            "--trusted-proxy-secret".to_owned(),
            "proxy-secret-1".to_owned(),
            "--tenant-api-keys".to_owned(),
            "tok-a=tenant-a,tok-b=tenant-b".to_owned(),
        ],
        None,
        None,
    )
    .expect("valid multi-tenant CLI");
    assert!(args.tenant_auth.multi_tenant);
    assert!(args.shared_l2.multi_tenant);
    assert_eq!(args.tenant_auth.tenant_api_keys.len(), 2);
    assert_eq!(args.tenant_auth.tenant_api_keys[0].tenant_id, "tenant-a");
    assert_eq!(args.tenant_auth.tenant_api_keys[1].tenant_id, "tenant-b");

    // Duplicate token in --tenant-api-keys is rejected.
    let dup_err = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir,
            "--tenant-api-keys".to_owned(),
            "same=t1,same=t2".to_owned(),
        ],
        None,
        None,
    )
    .expect_err("duplicate token must fail");
    assert!(dup_err.contains("duplicate token"), "unexpected: {dup_err}");
}

#[test]
fn trusted_tenant_auth_derives_isolated_scopes_and_fails_closed() {
    let mut state = Arc::try_unwrap(test_state(EngineState::Ready, None))
        .ok()
        .expect("unique");
    state.scope_binding = CacheScopeBinding {
        model_id: "ds41@/models/ds41".to_owned(),
        adapter_id: String::new(),
        layout_id: "fp8:b128:deepseek_v41".to_owned(),
        tp_shard: "tp4:dp1".to_owned(),
    };

    // 1. Single-tenant mode strictly ignores forged x-nebula-tenant-id headers.
    let mut forged = HeaderMap::new();
    forged.insert(HEADER_TENANT_ID, HeaderValue::from_static("spoofed"));
    let default_scope = authorize_inference_request(&forged, &state).expect("single-tenant ok");
    assert!(default_scope.is_default());
    assert_eq!(default_scope.namespace_id(), 0);

    // 2. Enable strict multi-tenant mode with both trusted proxy HMAC and per-tenant API keys.
    let secret = "top-secret-proxy-key";
    state.tenant_auth = TenantAuthConfig {
        multi_tenant: true,
        trusted_proxy_secret: Some(SecretToken::new(secret.to_owned())),
        tenant_api_keys: parse_tenant_api_keys("sk-a=tenant-a,sk-b=tenant-b").expect("keys"),
    };

    // Internal probe scope must be non-default and isolated from real tenants.
    let probe_scope = state.internal_probe_scope();
    assert!(!probe_scope.is_default());
    assert_ne!(probe_scope.namespace_id(), 0);

    // Missing identity -> 401 (never falls back to default domain 0).
    let empty_err = authorize_inference_request(&HeaderMap::new(), &state)
        .expect_err("missing tenant identity must fail");
    assert_eq!(empty_err.status(), StatusCode::UNAUTHORIZED);

    // Unsigned or tampered x-nebula-tenant-id -> 403.
    let unsigned_err =
        authorize_inference_request(&forged, &state).expect_err("unsigned tenant header must fail");
    assert_eq!(unsigned_err.status(), StatusCode::FORBIDDEN);
    let mut bad_sig = HeaderMap::new();
    bad_sig.insert(HEADER_TENANT_ID, HeaderValue::from_static("acme"));
    bad_sig.insert(HEADER_TENANT_SIG, HeaderValue::from_static("v1=deadbeef"));
    let tampered_err = authorize_inference_request(&bad_sig, &state)
        .expect_err("tampered tenant signature must fail");
    assert_eq!(tampered_err.status(), StatusCode::FORBIDDEN);

    // Valid HMAC-signed tenant headers match the Nebula cross-repo golden vectors (both <=64B
    // and >64B keys) and derive distinct non-zero scopes per tenant.
    let sig_acme = sign_trusted_tenant_header(secret.as_bytes(), "acme").expect("sig acme");
    assert_eq!(
        sig_acme,
        "v1=4e80f9c8e5ae9e765ae852fb8a63dc49071c6cc196d38fdc9b3b1857cf3e72a0"
    );
    let long_secret = "k".repeat(80);
    assert_eq!(
        sign_trusted_tenant_header(long_secret.as_bytes(), "acme").as_deref(),
        Some("v1=b9b39eab2507213ee08dc96805b8a79dc410826c5026b4c0f141248f1f101473")
    );
    // Internal probe tenant cannot be signed externally (control chars rejected).
    assert!(sign_trusted_tenant_header(secret.as_bytes(), "\x00xengine-internal-probe").is_none());
    let sig_beta = sign_trusted_tenant_header(secret.as_bytes(), "beta").expect("sig beta");
    assert!(verify_trusted_tenant_header(
        secret.as_bytes(),
        "acme",
        &sig_acme
    ));
    let mut hdr_acme = HeaderMap::new();
    hdr_acme.insert(HEADER_TENANT_ID, HeaderValue::from_static("acme"));
    hdr_acme.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_acme).expect("hdr"),
    );
    let mut hdr_beta = HeaderMap::new();
    hdr_beta.insert(HEADER_TENANT_ID, HeaderValue::from_static("beta"));
    hdr_beta.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_beta).expect("hdr"),
    );
    let scope_acme = authorize_inference_request(&hdr_acme, &state).expect("acme ok");
    let scope_beta = authorize_inference_request(&hdr_beta, &state).expect("beta ok");
    assert!(!scope_acme.is_default());
    assert!(!scope_beta.is_default());
    assert_ne!(scope_acme, scope_beta);
    assert_ne!(scope_acme, probe_scope);

    // Per-tenant bearer tokens authenticate directly and bind to their configured tenant.
    let mut bearer_a = HeaderMap::new();
    bearer_a.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-a"),
    );
    let mut bearer_b = HeaderMap::new();
    bearer_b.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-b"),
    );
    let scope_a = authorize_inference_request(&bearer_a, &state).expect("sk-a ok");
    let scope_b = authorize_inference_request(&bearer_b, &state).expect("sk-b ok");
    assert_ne!(scope_a, scope_b);
    assert_ne!(scope_a.namespace_id(), 0);
    assert_ne!(scope_b.namespace_id(), 0);

    // UTF-8 tenant ID (matching Nebula #149 UTF-8 signing contract) succeeds via raw UTF-8 header.
    let utf8_tenant = "租户-acme";
    let sig_utf8 = sign_trusted_tenant_header(secret.as_bytes(), utf8_tenant).expect("sig utf8");
    assert_eq!(
        sig_utf8,
        "v1=692ddde9bf1331ca17721a8ed7d1f262af3f038040a0c2e6276b4f754eff5f73"
    );
    let mut hdr_utf8 = HeaderMap::new();
    hdr_utf8.insert(
        HEADER_TENANT_ID,
        HeaderValue::from_bytes(utf8_tenant.as_bytes()).expect("utf8 hdr"),
    );
    hdr_utf8.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_utf8).expect("sig hdr"),
    );
    let scope_utf8 = authorize_inference_request(&hdr_utf8, &state).expect("utf8 tenant ok");
    assert!(!scope_utf8.is_default());
    assert_ne!(scope_utf8, scope_acme);

    // Invalid non-UTF-8 tenant header fails closed with 403.
    let mut hdr_non_utf8 = HeaderMap::new();
    hdr_non_utf8.insert(
        HEADER_TENANT_ID,
        HeaderValue::from_bytes(&[0xff, 0xfe]).expect("raw bytes hdr"),
    );
    hdr_non_utf8.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_acme).expect("sig hdr"),
    );
    assert_eq!(
        authorize_inference_request(&hdr_non_utf8, &state)
            .expect_err("non-utf8 tenant must fail")
            .status(),
        StatusCode::FORBIDDEN
    );

    // Dual identity (per-tenant Bearer + proxy headers): matching succeeds; mismatch or missing
    // signature fails closed with 403.
    let sig_ta = sign_trusted_tenant_header(secret.as_bytes(), "tenant-a").expect("sig ta");
    let mut dual_ok = HeaderMap::new();
    dual_ok.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-a"),
    );
    dual_ok.insert(HEADER_TENANT_ID, HeaderValue::from_static("tenant-a"));
    dual_ok.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_ta).expect("sig"),
    );
    assert_eq!(
        authorize_inference_request(&dual_ok, &state).expect("dual matching ok"),
        scope_a
    );

    let mut dual_conflict = HeaderMap::new();
    dual_conflict.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-a"),
    );
    dual_conflict.insert(HEADER_TENANT_ID, HeaderValue::from_static("acme"));
    dual_conflict.insert(
        HEADER_TENANT_SIG,
        HeaderValue::from_str(&sig_acme).expect("sig"),
    );
    assert_eq!(
        authorize_inference_request(&dual_conflict, &state)
            .expect_err("dual conflicting tenant must fail")
            .status(),
        StatusCode::FORBIDDEN
    );

    let mut dual_unsigned = HeaderMap::new();
    dual_unsigned.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-a"),
    );
    dual_unsigned.insert(HEADER_TENANT_ID, HeaderValue::from_static("tenant-a"));
    assert_eq!(
        authorize_inference_request(&dual_unsigned, &state)
            .expect_err("dual missing sig must fail")
            .status(),
        StatusCode::FORBIDDEN
    );

    // Unknown bearer token fails with 401.
    let mut bearer_bad = HeaderMap::new();
    bearer_bad.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer sk-unknown"),
    );
    let bad_err =
        authorize_inference_request(&bearer_bad, &state).expect_err("unknown bearer must fail");
    assert_eq!(bad_err.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn multi_tenant_http_endpoints_enforce_trusted_identity_end_to_end() {
    // Enforce fail-closed multi-tenant isolation inside ServeLoopHandle too so any handler
    // accidentally passing CacheScope::default() would fail submission.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![5, 2],
        finish: LoopFinishReason::StopToken,
        multi_tenant_isolation: true,
        ..xe_scheduler::MockScript::default()
    });
    let mut state = Arc::try_unwrap(test_state(EngineState::Ready, Some(handle.clone())))
        .ok()
        .expect("unique");
    let secret = "e2e-proxy-secret";
    state.tenant_auth = TenantAuthConfig {
        multi_tenant: true,
        trusted_proxy_secret: Some(SecretToken::new(secret.to_owned())),
        tenant_api_keys: parse_tenant_api_keys("sk-tenant-a=tenant-a").expect("keys"),
    };
    state.scope_binding = CacheScopeBinding {
        model_id: "xengine-test@/tmp/model".to_owned(),
        adapter_id: String::new(),
        layout_id: "bf16:b16:chatml".to_owned(),
        tp_shard: "tp1:dp1".to_owned(),
    };
    let state = Arc::new(state);
    let address = spawn_server(Arc::clone(&state)).await;

    let body = chat_body("hi", false, "");
    // 1. Missing identity -> 401 on /v1/chat/completions
    let b1 = body.clone();
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&b1), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 401, "resp={resp}");
    assert!(resp.contains("missing_tenant_identity"), "resp={resp}");

    // 2. Forged x-nebula-tenant-id -> 403 on /v1/completions
    let cmpl_body = serde_json::json!({
        "model": "xengine-test",
        "prompt": "hi",
        "max_tokens": 2
    })
    .to_string();
    let c1 = cmpl_body.clone();
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/completions",
            Some(&c1),
            &[("x-nebula-tenant-id", "victim")],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 403, "resp={resp}");
    assert!(resp.contains("invalid_tenant_signature"), "resp={resp}");

    // 3. Valid HMAC-signed ASCII and UTF-8 tenants -> 200 on /v1/chat/completions
    let sig = sign_trusted_tenant_header(secret.as_bytes(), "acme").expect("sig");
    let b2 = body.clone();
    let sig_clone = sig.clone();
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&b2),
            &[
                ("x-nebula-tenant-id", "acme"),
                ("x-nebula-tenant-sig", &sig_clone),
            ],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "resp={resp}");

    let utf8_sig = sign_trusted_tenant_header(secret.as_bytes(), "租户-中文").expect("utf8 sig");
    let b3 = body.clone();
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&b3),
            &[
                ("x-nebula-tenant-id", "租户-中文"),
                ("x-nebula-tenant-sig", &utf8_sig),
            ],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "utf8 resp={resp}");

    // 4. Conflicting Bearer tenant + signed proxy tenant -> 403 tenant_identity_mismatch
    let b4 = body.clone();
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&b4),
            &[
                ("Authorization", "Bearer sk-tenant-a"),
                ("x-nebula-tenant-id", "acme"),
                ("x-nebula-tenant-sig", &sig),
            ],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 403, "mismatch resp={resp}");
    assert!(resp.contains("tenant_identity_mismatch"), "resp={resp}");

    // 5. Valid per-tenant API key -> 200 on /v1/completions
    let (status, _, resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/completions",
            Some(&cmpl_body),
            &[("Authorization", "Bearer sk-tenant-a")],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "resp={resp}");

    // 6. Internal readiness probe uses non-default probe scope and succeeds under strict isolation
    let (status, _, resp) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health?probe=1", None, &[]))
            .await
            .expect("join");
    assert_eq!(status, 200, "probe resp={resp}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

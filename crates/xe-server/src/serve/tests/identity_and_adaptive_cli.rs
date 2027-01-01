use super::*;

fn header_value<'a>(raw_headers: &'a str, name: &str) -> Option<&'a str> {
    let target = name.to_ascii_lowercase();
    for line in raw_headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case(&target)
        {
            return Some(v.trim());
        }
    }
    None
}

fn test_state_with_identity(
    phase: EngineState,
    handle: Option<ServeLoopHandle>,
    api_key: Option<&str>,
    identity: RuntimeIdentity,
) -> Arc<AppState> {
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(phase);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(phase as u8))
    };
    Arc::new(AppState {
        phase: phase_arc,
        handle: Mutex::new(handle),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: api_key.map(|k| SecretToken::new(k.to_owned())),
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
        identity,
    })
}

#[test]
fn runtime_identity_validation_rejects_unknown_and_leaky_values() {
    use super::version::{InstanceId, VerifiedCommitSha, VerifiedImageDigest};

    // Valid commits normalize to lowercase hex.
    assert_eq!(
        VerifiedCommitSha::parse("2D4FB9AC0").map(|v| v.as_str().to_owned()),
        Some("2d4fb9ac0".to_owned())
    );
    let sha40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
    assert_eq!(
        VerifiedCommitSha::parse(sha40).map(|v| v.as_str().to_owned()),
        Some(sha40.to_owned())
    );

    // Invalid / unknown / host-leaking commit values are rejected.
    for bad_commit in [
        "",
        "   ",
        "unknown",
        "UNKNOWN",
        "0000000",
        "0000000000000000000000000000000000000000",
        "abc123",
        "g123456",
        "v1.7.5",
        "/home/user/XEngine",
        "node-01.internal:43537",
    ] {
        assert!(
            VerifiedCommitSha::parse(bad_commit).is_none(),
            "commit `{bad_commit}` must be rejected as unverifiable"
        );
    }

    // Valid OCI digests normalize to lowercase `<algo>:<hex>`.
    let sha256_valid = format!("SHA256:{}", "AB".repeat(32));
    assert_eq!(
        VerifiedImageDigest::parse(&sha256_valid).map(|v| v.as_str().to_owned()),
        Some(format!("sha256:{}", "ab".repeat(32)))
    );
    let sha512_valid = format!("sha512:{}", "cd".repeat(64));
    assert_eq!(
        VerifiedImageDigest::parse(&sha512_valid).map(|v| v.as_str().to_owned()),
        Some(sha512_valid.clone())
    );

    // Registry URLs, tags, unknown, and all-zero digests are rejected (prevents host leakage).
    for bad_digest in [
        "",
        "unknown",
        "xengine:v1.7.5",
        &format!("registry.internal:5000/xengine@sha256:{}", "ab".repeat(32)),
        &format!("sha256:{}", "00".repeat(32)),
        "sha256:abcd",
        &format!("md5:{}", "ab".repeat(16)),
    ] {
        assert!(
            VerifiedImageDigest::parse(bad_digest).is_none(),
            "digest `{bad_digest}` must be rejected"
        );
    }

    // Opaque instance ID format contains zero host/IP/path/PID information.
    let id_a = InstanceId::generate();
    let id_b = InstanceId::generate();
    assert_ne!(id_a, id_b);
    for id in [&id_a, &id_b] {
        let s = id.as_str();
        assert_eq!(s.len(), 35);
        assert!(s.starts_with("xe-"));
        assert!(
            s[3..]
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
    }

    // `unknown` is never treated as a verifiable version.
    let unverified = RuntimeIdentity::from_raw_provenance(
        Some("unknown"),
        Some("unknown"),
        InstanceId::from_test_seed(42),
    );
    assert!(!unverified.is_verifiable());
    assert_eq!(unverified.version_status(), "unverifiable");
    assert_eq!(unverified.commit_sha(), None);
    assert_eq!(unverified.image_digest(), None);

    // Digest-only provenance is verifiable even without a git commit SHA.
    let digest_only = RuntimeIdentity::from_raw_provenance(
        Some("unknown"),
        Some(&sha256_valid),
        InstanceId::from_test_seed(43),
    );
    assert!(digest_only.is_verifiable());
    assert_eq!(digest_only.version_status(), "verified");
    assert_eq!(digest_only.commit_sha(), None);
    assert_eq!(
        digest_only.image_digest(),
        Some(format!("sha256:{}", "ab".repeat(32)).as_str())
    );
}

#[tokio::test]
async fn version_endpoint_and_chat_headers_cover_valid_missing_auth_streaming_and_non_streaming() {
    use super::version::InstanceId;

    let commit = "2d4fb9ac0123456789abcdef0123456789abcdef";
    let digest = format!("sha256:{}", "1a".repeat(32));
    let instance = InstanceId::from_test_seed(1001);
    let expected_instance = instance.as_str().to_owned();
    let identity = RuntimeIdentity::from_raw_provenance(Some(commit), Some(&digest), instance);

    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state_with_identity(
        EngineState::Ready,
        Some(handle.clone()),
        Some("secret-evolith-key"),
        identity,
    );
    let addr = spawn_server(Arc::clone(&state)).await;

    // 1. Access control: unauthenticated `/version` and `/v1/chat/completions` return 401
    //    without leaking version or instance identity headers.
    let (status_unauth, hdrs_unauth, _) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(status_unauth, 401);
    assert!(header_value(&hdrs_unauth, "x-evolith-engine").is_none());
    assert!(header_value(&hdrs_unauth, "x-xengine-commit").is_none());
    assert!(header_value(&hdrs_unauth, "x-xengine-instance-id").is_none());

    let body_non_stream = chat_body("hello", false, "");
    let body_unauth = body_non_stream.clone();
    let (chat_unauth, chat_unauth_hdrs, _) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_unauth),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(chat_unauth, 401);
    assert!(header_value(&chat_unauth_hdrs, "x-xengine-commit").is_none());
    assert!(header_value(&chat_unauth_hdrs, "x-xengine-instance-id").is_none());

    // 2. Existing `/health` and `/ready` contracts stay unchanged.
    let (h_status, _, h_body) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(h_status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&h_body).expect("health json"),
        json!({"status": "ok"})
    );

    let auth_hdr = [("Authorization", "Bearer secret-evolith-key")];

    // 3. Authenticated `GET /version` returns verified build metadata and matching headers.
    let (v_status, v_hdrs, v_body) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(v_status, 200);
    let v_json: Value = serde_json::from_str(&v_body).expect("version json");
    assert_eq!(v_json["engine"], "xengine");
    assert_eq!(v_json["engine_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(v_json["commit_sha"], commit);
    assert_eq!(v_json["image_digest"], digest);
    assert_eq!(v_json["instance_id"], expected_instance);
    assert_eq!(v_json["verifiable"], true);
    assert_eq!(v_json["version_status"], "verified");
    assert_eq!(header_value(&v_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&v_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 4. Non-streaming Chat Completions keeps OpenAI body intact and exposes identical headers.
    let (ns_status, ns_hdrs, ns_body) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_non_stream),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(ns_status, 200);
    let ns_json: Value = serde_json::from_str(&ns_body).expect("chat json");
    assert_eq!(ns_json["object"], "chat.completion");
    assert!(ns_json.get("instance_id").is_none());
    assert_eq!(header_value(&ns_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&ns_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 5. Streaming SSE Chat Completions keeps SSE format intact and exposes identical headers.
    let body_stream = chat_body("hello", true, "");
    let (st_status, st_hdrs, st_body) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_stream),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(st_status, 200);
    assert_eq!(
        header_value(&st_hdrs, "content-type"),
        Some("text/event-stream")
    );
    assert_eq!(st_body.matches("data: [DONE]\n\n").count(), 1);
    assert_eq!(header_value(&st_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&st_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 6. Admin loopback router also serves `GET /version` with the same auth check.
    let admin_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind admin");
    let admin_addr = admin_listener.local_addr().expect("admin addr");
    let admin_state = Arc::clone(&state);
    tokio::spawn(async move {
        let svc =
            admin_loopback_router(admin_state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(admin_listener, svc).await;
    });
    let (adm_status, _, adm_body) =
        tokio::task::spawn_blocking(move || http(admin_addr, "GET", "/version", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(adm_status, 200);
    let adm_json: Value = serde_json::from_str(&adm_body).expect("admin version json");
    assert_eq!(adm_json["instance_id"], expected_instance);

    handle.shutdown();

    // 7. Missing / `unknown` build version is explicitly marked unverifiable and never emits
    //    `unknown` as a valid commit or digest on `/version` or chat completions.
    let unv_instance = InstanceId::from_test_seed(2002);
    let unv_expected_id = unv_instance.as_str().to_owned();
    let unv_identity = RuntimeIdentity::from_raw_provenance(Some("unknown"), None, unv_instance);
    let unv_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let unv_state = test_state_with_identity(
        EngineState::Ready,
        Some(unv_handle.clone()),
        None,
        unv_identity,
    );
    let unv_addr = spawn_server(unv_state).await;

    let (uv_status, uv_hdrs, uv_body) =
        tokio::task::spawn_blocking(move || http(unv_addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(uv_status, 200);
    assert!(!uv_body.to_ascii_lowercase().contains("unknown"));
    assert!(!uv_hdrs.to_ascii_lowercase().contains("unknown"));
    let uv_json: Value = serde_json::from_str(&uv_body).expect("unverified json");
    assert_eq!(uv_json["engine"], "xengine");
    assert_eq!(uv_json["commit_sha"], Value::Null);
    assert_eq!(uv_json["image_digest"], Value::Null);
    assert_eq!(uv_json["instance_id"], unv_expected_id);
    assert_eq!(uv_json["verifiable"], false);
    assert_eq!(uv_json["version_status"], "unverifiable");
    assert_eq!(header_value(&uv_hdrs, "x-evolith-engine"), Some("xengine"));
    assert!(header_value(&uv_hdrs, "x-xengine-commit").is_none());
    assert!(header_value(&uv_hdrs, "x-xengine-image-digest").is_none());
    assert_eq!(
        header_value(&uv_hdrs, "x-xengine-instance-id"),
        Some(unv_expected_id.as_str())
    );
    assert_eq!(
        header_value(&uv_hdrs, "x-xengine-version-status"),
        Some("unverifiable")
    );

    for stream_flag in [false, true] {
        let req_body = chat_body("hello", stream_flag, "");
        let (c_status, c_hdrs, _) = tokio::task::spawn_blocking(move || {
            http(
                unv_addr,
                "POST",
                "/v1/chat/completions",
                Some(&req_body),
                &[],
            )
        })
        .await
        .expect("join");
        assert_eq!(c_status, 200);
        assert!(header_value(&c_hdrs, "x-xengine-commit").is_none());
        assert!(header_value(&c_hdrs, "x-xengine-image-digest").is_none());
        assert_eq!(
            header_value(&c_hdrs, "x-xengine-instance-id"),
            Some(unv_expected_id.as_str())
        );
        assert_eq!(
            header_value(&c_hdrs, "x-xengine-version-status"),
            Some("unverifiable")
        );
    }

    unv_handle.shutdown();
}

#[tokio::test]
async fn isolated_two_replica_cutover_and_rollback_identifies_active_version_and_rejects_unknown() {
    use super::version::InstanceId;

    let v1_commit = "1111111111111111111111111111111111111111";
    let v2_commit = "2222222222222222222222222222222222222222";
    let v2_digest = format!("sha256:{}", "2b".repeat(32));

    let v1_id = InstanceId::from_test_seed(3001);
    let v2_id = InstanceId::from_test_seed(3002);
    let unk_id = InstanceId::from_test_seed(3003);
    let v1_id_str = v1_id.as_str().to_owned();
    let v2_id_str = v2_id.as_str().to_owned();
    let unk_id_str = unk_id.as_str().to_owned();
    assert_ne!(v1_id_str, v2_id_str);

    let h_v1 = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let h_v2 = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let h_unk = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    let addr_v1 = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_v1.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some(v1_commit), None, v1_id),
    ))
    .await;
    let addr_v2 = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_v2.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some(v2_commit), Some(&v2_digest), v2_id),
    ))
    .await;
    let addr_unk = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_unk.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some("unknown"), None, unk_id),
    ))
    .await;

    let probe_replica = |target: SocketAddr,
                         expected_commit: Option<&'static str>,
                         expected_digest: Option<String>,
                         expected_instance: String,
                         expected_verifiable: bool| async move {
        let (vs, vhdr, vbody) =
            tokio::task::spawn_blocking(move || http(target, "GET", "/version", None, &[]))
                .await
                .expect("join");
        assert_eq!(vs, 200);
        let vj: Value = serde_json::from_str(&vbody).expect("version json");
        let expected_status = if expected_verifiable {
            "verified"
        } else {
            "unverifiable"
        };
        assert_eq!(vj["verifiable"], expected_verifiable);
        assert_eq!(vj["version_status"], expected_status);
        assert_eq!(vj["instance_id"], expected_instance);
        assert_eq!(vj["commit_sha"].as_str(), expected_commit);
        assert_eq!(vj["image_digest"].as_str(), expected_digest.as_deref());
        assert_eq!(
            header_value(&vhdr, "x-xengine-version-status"),
            Some(expected_status)
        );

        for stream in [false, true] {
            let payload = chat_body("hello", stream, "");
            let (cs, chdr, _) = tokio::task::spawn_blocking(move || {
                http(target, "POST", "/v1/chat/completions", Some(&payload), &[])
            })
            .await
            .expect("join");
            assert_eq!(cs, 200);
            assert_eq!(header_value(&chdr, "x-evolith-engine"), Some("xengine"));
            assert_eq!(header_value(&chdr, "x-xengine-commit"), expected_commit);
            assert_eq!(
                header_value(&chdr, "x-xengine-image-digest"),
                expected_digest.as_deref()
            );
            assert_eq!(
                header_value(&chdr, "x-xengine-instance-id"),
                Some(expected_instance.as_str())
            );
            assert_eq!(
                header_value(&chdr, "x-xengine-version-status"),
                Some(expected_status)
            );
        }
    };

    // Phase 1: Baseline traffic routed to v1 incumbent.
    let mut active_route = addr_v1;
    probe_replica(active_route, Some(v1_commit), None, v1_id_str.clone(), true).await;

    // Phase 2: Canary cutover to v2 candidate.
    active_route = addr_v2;
    probe_replica(
        active_route,
        Some(v2_commit),
        Some(v2_digest.clone()),
        v2_id_str.clone(),
        true,
    )
    .await;

    // Phase 3: Rollback back to v1 incumbent.
    active_route = addr_v1;
    probe_replica(active_route, Some(v1_commit), None, v1_id_str, true).await;

    // Phase 4: Unverifiable replica (`unknown`) is never treated as a valid version.
    active_route = addr_unk;
    probe_replica(active_route, None, None, unk_id_str, false).await;

    h_v1.shutdown();
    h_v2.shutdown();
    h_unk.shutdown();
}

#[test]
fn child_probe_runtime_identity_in_foreign_cwd() {
    if std::env::var_os("XENGINE_RUN_CWD_IDENTITY_PROBE").is_none() {
        return;
    }
    let identity = RuntimeIdentity::from_runtime();
    println!("IDENTITY_JSON={}", identity.json_body());
}

#[tokio::test]
async fn runtime_identity_ignores_launch_cwd_git_head_and_missing_build_info() {
    use super::version::{InstanceId, VerifiedCommitSha, VerifiedImageDigest};
    use std::process::Command;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let foreign_repo = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_foreign_cwd_{}_{}",
        std::process::id(),
        unique
    )));
    std::fs::create_dir_all(&foreign_repo.0).expect("mkdir foreign repo");

    let run_git = |args: &[&str]| -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(&foreign_repo.0)
            .env("GIT_AUTHOR_NAME", "xengine-test")
            .env("GIT_AUTHOR_EMAIL", "test@xengine.invalid")
            .env("GIT_COMMITTER_NAME", "xengine-test")
            .env("GIT_COMMITTER_EMAIL", "test@xengine.invalid")
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .expect("utf8")
            .trim()
            .to_owned()
    };

    run_git(&["init", "-b", "main"]);
    run_git(&["commit", "--allow-empty", "-m", "foreign commit B"]);
    let sha_b = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(sha_b.len(), 40);
    // Sanity-check: `resolve_git_revision_in` WOULD pick up commit B from the launch directory.
    assert_eq!(
        xe_wire::resolve_git_revision_in(&foreign_repo.0, None, xe_wire::BUILD_GIT_SHA, false)
            .expect("resolve in foreign repo"),
        sha_b
    );

    // 1. Binary A launched from foreign checkout B (even with runtime `XENGINE_GIT_SHA=B`)
    //    must report compile-time `BUILD_GIT_SHA`, NEVER foreign checkout B.
    let child = Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "serve::tests::identity_and_adaptive_cli::child_probe_runtime_identity_in_foreign_cwd",
            "--nocapture",
        ])
        .current_dir(&foreign_repo.0)
        .env("XENGINE_RUN_CWD_IDENTITY_PROBE", "1")
        .env("XENGINE_GIT_SHA", &sha_b)
        .env_remove("XENGINE_IMAGE_DIGEST")
        .output()
        .expect("spawn child probe");
    assert!(
        child.status.success(),
        "child probe failed: {}",
        String::from_utf8_lossy(&child.stderr)
    );
    let stdout = String::from_utf8(child.stdout).expect("utf8 stdout");
    let json_line = stdout
        .lines()
        .find_map(|line| line.strip_prefix("IDENTITY_JSON="))
        .expect("missing IDENTITY_JSON line");
    let child_json: Value = serde_json::from_str(json_line).expect("parse child identity");

    let expected_build_sha = xe_wire::BUILD_GIT_SHA
        .and_then(VerifiedCommitSha::parse)
        .map(|s| s.as_str().to_owned());
    let expected_build_digest = xe_wire::BUILD_IMAGE_DIGEST
        .and_then(VerifiedImageDigest::parse)
        .map(|d| d.as_str().to_owned());
    assert_ne!(
        child_json["commit_sha"].as_str(),
        Some(sha_b.as_str()),
        "from_runtime() must never misreport launch cwd's Git HEAD B as binary version"
    );
    assert_eq!(
        child_json["commit_sha"].as_str(),
        expected_build_sha.as_deref()
    );
    assert_eq!(
        child_json["image_digest"].as_str(),
        expected_build_digest.as_deref()
    );
    assert_eq!(
        child_json["verifiable"].as_bool(),
        Some(expected_build_sha.is_some() || expected_build_digest.is_some())
    );

    // 2. Binary built without build SHA/digest launched from a checkout that HAS Git HEAD B
    //    must report `unverifiable` (and null commit_sha), never adopting checkout B.
    let missing_build = RuntimeIdentity::resolve_from_build_inputs(
        None,
        None,
        None,
        InstanceId::from_test_seed(4001),
    );
    assert!(!missing_build.is_verifiable());
    assert_eq!(missing_build.version_status(), "unverifiable");
    assert_eq!(missing_build.commit_sha(), None);
    assert_eq!(missing_build.image_digest(), None);

    // Verify end-to-end HTTP `/version` and Chat Completions for missing build provenance.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let addr = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(handle.clone()),
        None,
        missing_build,
    ))
    .await;
    let (vs, vhdr, vbody) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(vs, 200);
    let vj: Value = serde_json::from_str(&vbody).expect("version json");
    assert_eq!(vj["commit_sha"], Value::Null);
    assert_eq!(vj["verifiable"], false);
    assert_eq!(vj["version_status"], "unverifiable");
    assert!(header_value(&vhdr, "x-xengine-commit").is_none());
    assert_eq!(
        header_value(&vhdr, "x-xengine-version-status"),
        Some("unverifiable")
    );
    handle.shutdown();

    // 3. Build-bound digest takes precedence over runtime env digest; runtime env digest is used
    //    only when no build-bound digest is embedded.
    let build_digest = format!("sha256:{}", "aa".repeat(32));
    let runtime_digest = format!("sha256:{}", "bb".repeat(32));
    let prefer_build = RuntimeIdentity::resolve_from_build_inputs(
        None,
        Some(&build_digest),
        Some(&runtime_digest),
        InstanceId::from_test_seed(4002),
    );
    assert_eq!(prefer_build.image_digest(), Some(build_digest.as_str()));
    assert!(prefer_build.is_verifiable());

    let fallback_runtime = RuntimeIdentity::resolve_from_build_inputs(
        None,
        None,
        Some(&runtime_digest),
        InstanceId::from_test_seed(4003),
    );
    assert_eq!(
        fallback_runtime.image_digest(),
        Some(runtime_digest.as_str())
    );
    assert!(fallback_runtime.is_verifiable());
}

#[test]
fn workload_snapshot_allowlists_numeric_shapes() {
    let id = RuntimeIdentity::default_for_test();
    let rows = [xe_scheduler::RequestShape {
        sequence: 1,
        ts_ms: 59001,
        cached_len: 10,
        uncached_len: 32769,
        output_len: 2,
        concurrency: 2,
        ttft_us: 1000,
        decode_us: 100,
    }];
    assert_eq!(
        workload_snapshot(&id, 1, &rows),
        json!({
            "schema": "xengine.workload.v1", "commit": id.commit_sha(), "instance": id.instance_id(), "every":1,
            "samples":[{"sequence":1,"ts_ms":59001,"cached_len":10,"uncached_len":32769,
                "output_len":2,"concurrency":2,"ttft_us":1000,"decode_us":100}]
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_generate_render_fingerprint_and_vllm036_prometheus_metrics() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        finish: LoopFinishReason::Length,
        per_token_delay: Duration::from_millis(1),
        ..Default::default()
    });
    let m = handle.metrics();
    m.record_step_workload(xe_scheduler::StepWorkload {
        ts_ms: 1_700_000_000_000,
        prefill_requests: 1,
        prefill_uncached_tokens: 128,
        prefill_cached_tokens: 64,
        prefill_restored_tokens: 16,
        decode_requests: 3,
        decode_kv_tokens: 900,
        var_decode_kv_tokens: 250.0,
        var_prefill_length: 0.0,
        draft_tokens: 6,
        verified_tokens: 9,
        accepted_tokens: 4,
        emitted_tokens: 7,
        scheduled_rows: 137,
        graph_rows: 256,
        step_wall_us: 3_500,
        is_mixed: true,
    });
    m.record_spec_position_outcomes(4, 2);
    m.update_queued_workload(xe_scheduler::QueuedWorkload {
        num_prefill_requests: 2,
        sum_prefill_tokens: 512,
        var_prefill_length: 64.0,
        num_decode_requests: 1,
        sum_decode_kv_tokens: 256,
        var_decode_kv_tokens: 0.0,
    });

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
    });
    let expected_fp = state.render_fingerprint();
    assert!(expected_fp.starts_with("rf1:"));
    let addr = spawn_server(Arc::clone(&state)).await;

    // 1. /health (header), /version (body + header), and /v1/models expose deterministic rf1 render_fingerprint.
    let (st_h, hdrs_h, body_h) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_h, 200);
    let vh: Value = serde_json::from_str(&body_h).expect("health json");
    assert_eq!(vh["status"], "ok");
    assert_eq!(
        header_value(&hdrs_h, "x-xengine-render-fingerprint"),
        Some(expected_fp.as_str())
    );

    let (st_v, hdrs_v, body_v) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_v, 200);
    let vv: Value = serde_json::from_str(&body_v).expect("version json");
    assert_eq!(vv["render_fingerprint"], expected_fp);
    assert_eq!(
        header_value(&hdrs_v, "x-xengine-render-fingerprint"),
        Some(expected_fp.as_str())
    );

    let (st_m, _, body_m) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/v1/models", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_m, 200);
    let vm: Value = serde_json::from_str(&body_m).expect("models json");
    assert_eq!(vm["data"][0]["render_fingerprint"], expected_fp);

    // 2. /health_generate completes 1-token probe with 200 OK when Ready.
    let (st_hg, _, body_hg) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_hg, 200, "health_generate failed: {body_hg}");
    let vhg: Value = serde_json::from_str(&body_hg).expect("hg json");
    assert_eq!(vhg["status"], "ok");
    assert_eq!(vhg["generated_tokens"], 1);
    assert_eq!(vhg["render_fingerprint"], expected_fp);

    // 3. /metrics exports all vLLM-0.36 observability families cleanly.
    let (st_prom, _, prom) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_prom, 200);
    for needle in [
        "xengine:step_mixed_count_total 1",
        "xengine:step_decode_tokens_total 3",
        "xengine:step_decode_kv_tokens_total 900",
        "xengine:scheduled_decode_kv_tokens 900",
        "xengine:queued_prefill_requests ",
        "xengine:queued_prefill_tokens ",
        "xengine:queued_decode_requests ",
        "xengine:queued_decode_kv_tokens ",
        "xengine:engine_idle ",
        "xengine:engine_idle_seconds_total ",
        "xengine:engine_busy_seconds_total ",
        "xengine:engine_draining_seconds_total ",
        "xengine:engine_idle_transitions_total ",
        "xengine:last_completed_step_timestamp_seconds ",
        "xengine:spec_proposed_by_position_total{position=\"1\"} 1",
        "xengine:spec_proposed_by_position_total{position=\"4\"} 1",
        "xengine:spec_proposed_by_position_total{position=\"5\"} 0",
        "xengine:spec_accepted_by_position_total{position=\"1\"} 1",
        "xengine:spec_accepted_by_position_total{position=\"2\"} 1",
        "xengine:spec_accepted_by_position_total{position=\"3\"} 0",
        &format!("xengine:render_fingerprint_info{{fingerprint=\"{expected_fp}\"}} 1"),
    ] {
        assert!(
            prom.contains(needle),
            "expected Prometheus metric `{needle}` in:\n{prom}"
        );
    }

    // 4. Draining / Faulted causes /health_generate to return 503 cleanly.
    state.set_phase(EngineState::Draining);
    let (st_drain, _, body_drain) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_drain, 503, "draining health_generate: {body_drain}");

    state.set_phase(EngineState::Faulted);
    let (st_fault, _, body_fault) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_fault, 503, "faulted health_generate: {body_fault}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn cli_spec_adaptive_policy_loads_valid_json_rejects_bad_cli_and_falls_back_on_env() {
    let dir = std::env::temp_dir().join(format!("xe_cli_adapt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen4"}"#).expect("cfg");
    let vendor = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../worker/third_party");
    let pin = std::fs::read_to_string(vendor.join("evokernels.sha256")).expect("read pin");
    let mut fields = pin.split_whitespace();
    let pinned_sha = fields.next().expect("wheel digest");
    let pinned_wheel = vendor.join(fields.next().expect("wheel filename"));
    let pinned_rev = "f60e986c5f1599282e64003a681ec5f026f23a1a";
    let write_policy = |name: &str, body: &str| -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).expect("write policy");
        p
    };
    let valid_json = format!(
        r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]],
                "draft_ms_curve": [[1, 0.1], [4, 0.15]],
                "table": [
                    {{"batch_size": 1, "kv_bucket": 4096, "optimal_draft_width": 3}},
                    {{"batch_size": 1, "kv_bucket": 32768, "optimal_draft_width": 1}}
                ]
            }}"#
    );
    let valid_path = write_policy("adaptive_policy.json", &valid_json);
    let valid_digest =
        xe_scheduler::compute_adaptive_draft_policy_sha256(&valid_json).expect("cli valid digest");
    let forged_path = write_policy(
        "forged_approval_policy.json",
        &valid_json.replace("apr-cli-001", "not-an-issued-approval"),
    );
    let revoked_path = write_policy(
        "revoked_approval_policy.json",
        &valid_json.replace("apr-cli-001", "apr-cli-revoked"),
    );
    let tampered_path = write_policy(
        "tampered_table_policy.json",
        &valid_json.replace("\"optimal_draft_width\": 1", "\"optimal_draft_width\": 3"),
    );
    let registry_path = write_policy(
        "approval_registry.json",
        &format!(
            r#"{{
                "schema": "{}",
                "records": [
                    {{
                        "approval_id": "apr-cli-001",
                        "status": "approved",
                        "policy_sha256": "{valid_digest}",
                        "model": "qwen4-served",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 1,
                        "engine_revision": "{pinned_rev}",
                        "wheel_sha256": "{pinned_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }},
                    {{
                        "approval_id": "apr-cli-revoked",
                        "status": "revoked",
                        "policy_sha256": "{valid_digest}",
                        "model": "qwen4-served",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 1,
                        "engine_revision": "{pinned_rev}",
                        "wheel_sha256": "{pinned_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }}
                ]
            }}"#,
            xe_scheduler::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    );
    let disabled_path = write_policy(
        "disabled_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": false,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let advisory_path = write_policy(
        "advisory_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": true,
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_hw_path = write_policy(
        "wrong_hw_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "unrelated-device",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_tp_path = write_policy(
        "wrong_tp_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 8,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_rev_path = write_policy(
        "wrong_rev_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "deadbeef",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_sha_path = write_policy(
        "wrong_sha_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let missing_approval_path = write_policy(
        "missing_approval_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );

    let base_argv = |extra: &[&str]| -> Vec<String> {
        let mut argv = vec![
            "--model-dir".to_owned(),
            dir.to_string_lossy().into_owned(),
            "--served-model-name".to_owned(),
            "qwen4-served".to_owned(),
            "--world-size".to_owned(),
            "1".to_owned(),
            "--max-seqs".to_owned(),
            "4".to_owned(),
            "--max-step-tokens".to_owned(),
            "64".to_owned(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_owned()));
        argv
    };
    let runtime_ctx = |env_policy: Option<&Path>| super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: env_policy.map(|p| p.to_string_lossy().into_owned()),
        env_approval_registry_path: Some(registry_path.to_string_lossy().into_owned()),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(pinned_sha.to_owned()),
        actual_wheel_path: Some(pinned_wheel.to_string_lossy().into_owned()),
        actual_wheel_sha256: Some(pinned_sha.to_owned()),
        auto_probe_wheel_sha256: false,
    };

    // 1. Valid governed CLI `--spec-adaptive-policy` + `--spec-adaptive-approval-registry` loads and enables adaptive policy.
    let mut cli_reg_ctx = runtime_ctx(None);
    cli_reg_ctx.env_approval_registry_path = None;
    let ok_args = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-approval-registry",
            &registry_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &cli_reg_ctx,
    )
    .expect("valid adaptive policy CLI");
    assert!(ok_args.speculative.adaptive.enabled);
    assert_eq!(
        ok_args
            .speculative
            .effective_num_tokens_for_step(1, 2048, false),
        3
    );
    assert_eq!(
        ok_args
            .speculative
            .effective_num_tokens_for_step(1, 16_384, false),
        1
    );

    // 2. enabled=false stays disabled via BOTH CLI and env.
    let disabled_cli = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &disabled_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    )
    .expect("disabled policy CLI must stay disabled");
    assert!(!disabled_cli.speculative.adaptive.enabled);

    let disabled_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&disabled_path)),
    )
    .expect("disabled policy env must stay disabled");
    assert!(!disabled_env.speculative.adaptive.enabled);

    // 3. advisory_only=true is rejected on live CLI and falls back safely to static on env.
    let adv_cli_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &advisory_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    )
    .expect_err("advisory_only=true must be rejected on live CLI");
    assert!(adv_cli_err.contains("advisory_only"), "err={adv_cli_err}");

    let adv_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&advisory_path)),
    )
    .expect("advisory_only=true env must fall back safely");
    assert!(!adv_env.speculative.adaptive.enabled);

    // 4. Wrong hardware, wrong tp_size, wrong engine_revision, wrong wheel_sha256, missing approval_id,
    //    incompatible backend, and missing --speculative-method are ALL rejected on CLI.
    for (label, bad_path, expected_needle) in [
        ("hardware", &wrong_hw_path, "hardware"),
        ("tp_size", &wrong_tp_path, "tp_size"),
        ("engine_revision", &wrong_rev_path, "engine_revision"),
        ("wheel_sha256", &wrong_sha_path, "wheel_sha256"),
        ("approval_id", &missing_approval_path, "approval_id"),
        (
            "forged_approval_id",
            &forged_path,
            "not found in approval registry",
        ),
        ("revoked_approval", &revoked_path, "revoked"),
        ("tampered_table", &tampered_path, "policy_sha256"),
    ] {
        let err = match ServeArgs::parse_with_adaptive_runtime_context(
            &base_argv(&[
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
                "--spec-adaptive-policy",
                &bad_path.to_string_lossy(),
            ]),
            None,
            None,
            None,
            None,
            Some("sm120"),
            true,
            0,
            false,
            &runtime_ctx(None),
        ) {
            Err(e) => e,
            Ok(_) => panic!("{label} mismatch must be rejected on CLI"),
        };
        assert!(
            err.contains(expected_needle),
            "{label}: expected `{expected_needle}` in `{err}`"
        );

        let env_fb = ServeArgs::parse_with_adaptive_runtime_context(
            &base_argv(&[
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
            ]),
            None,
            None,
            None,
            None,
            Some("sm120"),
            true,
            0,
            false,
            &runtime_ctx(Some(bad_path)),
        )
        .unwrap_or_else(|e| panic!("{label} mismatch on env must fall back safely: {e}"));
        assert!(!env_fb.speculative.adaptive.enabled);
    }

    // 4b. R26 fail-closed CLI gates: missing approval registry, missing runtime hardware,
    //     and declared wheel pin vs actual loaded wheel mismatch.
    let no_reg_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &cli_reg_ctx,
    )
    .expect_err("missing approval registry must fail closed on CLI");
    assert!(
        no_reg_err.contains("approval_registry_path"),
        "err={no_reg_err}"
    );

    let mut no_hw_ctx = runtime_ctx(None);
    no_hw_ctx.env_hardware = None;
    let no_hw_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &no_hw_ctx,
    )
    .expect_err("missing runtime hardware identity must fail closed on CLI");
    assert!(no_hw_err.contains("hardware"), "err={no_hw_err}");

    let mut actual_wheel_mismatch_ctx = runtime_ctx(None);
    actual_wheel_mismatch_ctx.actual_wheel_sha256 =
        Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned());
    let wheel_pin_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &actual_wheel_mismatch_ctx,
    )
    .expect_err("declared wheel pin vs actual loaded wheel mismatch must fail closed on CLI");
    assert!(
        wheel_pin_err.contains("disagrees with `XENGINE_ACTUAL_WHEEL_SHA256`"),
        "err={wheel_pin_err}"
    );

    // 4c. R32 repro: declared pin alone (`actual_wheel_sha256 = None`, even with
    //     `auto_probe_wheel_sha256 = true` and a valid `third_party/evokernels.sha256` file!)
    //     MUST be rejected on CLI and fall back safely to static draft width on env.
    let fake_worker_root = dir.join("fake_worker");
    std::fs::create_dir_all(fake_worker_root.join("third_party")).expect("mkdir third_party");
    std::fs::write(fake_worker_root.join("third_party/evokernels.sha256"), &pin)
        .expect("write evokernels.sha256");

    let mut pin_only_cli_ctx = runtime_ctx(None);
    pin_only_cli_ctx.wheel_sha256 = None;
    pin_only_cli_ctx.actual_wheel_path = None;
    pin_only_cli_ctx.actual_wheel_sha256 = None;
    pin_only_cli_ctx.auto_probe_wheel_sha256 = true;
    let pin_only_cli_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--worker-root",
            &fake_worker_root.to_string_lossy(),
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &pin_only_cli_ctx,
    )
    .expect_err("R32: declared pin alone without actual loaded wheel must fail closed on CLI");
    assert!(
        pin_only_cli_err.contains(
            "active adaptive draft policy requires verified actual loaded wheel SHA-256 (`actual_wheel_sha256`); declared pin alone is insufficient"
        ),
        "err={pin_only_cli_err}"
    );

    let mut pin_only_env_ctx = runtime_ctx(Some(&valid_path));
    pin_only_env_ctx.wheel_sha256 = None;
    pin_only_env_ctx.actual_wheel_path = None;
    // A claimed digest without an artifact must also fall back to static mode.
    pin_only_env_ctx.actual_wheel_sha256 = Some(pinned_sha.to_owned());
    pin_only_env_ctx.auto_probe_wheel_sha256 = true;
    let pin_only_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--worker-root",
            &fake_worker_root.to_string_lossy(),
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &pin_only_env_ctx,
    )
    .expect("R32: declared pin alone on env must fall back safely to static draft width");
    assert!(!pin_only_env.speculative.adaptive.enabled);

    // 4d. R32: invalid non-64-hex XENGINE_ACTUAL_WHEEL_SHA256 MUST fail explicitly.
    let mut bad_hex_ctx = runtime_ctx(None);
    bad_hex_ctx.actual_wheel_sha256 = Some("not-a-64-hex-sha".to_owned());
    let bad_hex_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &bad_hex_ctx,
    )
    .expect_err("R32: invalid non-64-hex XENGINE_ACTUAL_WHEEL_SHA256 must be rejected");
    assert!(
        bad_hex_err.contains("XENGINE_ACTUAL_WHEEL_SHA256"),
        "err={bad_hex_err}"
    );

    // 4e. R32: real wheel file hashing via `--spec-adaptive-actual-wheel` and `XENGINE_ACTUAL_WHEEL_PATH`:
    //     - empty/missing file rejected
    //     - mismatched wheel file bytes vs declared pin rejected
    //     - disagreement between wheel file SHA-256 and XENGINE_ACTUAL_WHEEL_SHA256 rejected
    //     - genuine wheel file whose real SHA-256 matches pin, policy, and approval record ACCEPTED!
    let empty_wheel_path = dir.join("empty.whl");
    std::fs::write(&empty_wheel_path, b"").expect("write empty whl");
    let mut wheel_file_ctx = runtime_ctx(None);
    wheel_file_ctx.actual_wheel_sha256 = None;
    let empty_wheel_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &empty_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &wheel_file_ctx,
    )
    .expect_err("empty wheel file must be rejected");
    assert!(empty_wheel_err.contains("empty"), "err={empty_wheel_err}");

    let mismatched_wheel_path = dir.join("evokernels-tampered.whl");
    std::fs::write(&mismatched_wheel_path, b"PK\x03\x04tampered-wheel-payload")
        .expect("write mismatched wheel");
    let mismatched_wheel_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &mismatched_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &wheel_file_ctx,
    )
    .expect_err("mismatched wheel file bytes vs declared pin must be rejected");
    assert!(
        mismatched_wheel_err.contains("does not match actual loaded wheel"),
        "err={mismatched_wheel_err}"
    );

    // Genuine wheel file hashed on disk matching declared pin, policy, and approval record.
    let genuine_wheel_path = dir.join("evokernels-genuine.whl");
    std::fs::write(
        &genuine_wheel_path,
        b"PK\x03\x04genuine-evokernels-wheel-bytes-v0.2.10",
    )
    .expect("write genuine wheel");
    let genuine_wheel_sha =
        super::cli::compute_wheel_file_sha256(&genuine_wheel_path).expect("hash genuine wheel");
    let genuine_wheel_policy_json = format!(
        r#"{{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-cli-real-whl",
            "model": "qwen4-served",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 1,
            "engine_revision": "{pinned_rev}",
            "wheel_sha256": "{genuine_wheel_sha}",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 16,
            "graph_buckets": [1, 4, 8, 16],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
        }}"#
    );
    let genuine_wheel_policy_path =
        write_policy("genuine_wheel_policy.json", &genuine_wheel_policy_json);
    let genuine_wheel_policy_digest =
        xe_scheduler::compute_adaptive_draft_policy_sha256(&genuine_wheel_policy_json)
            .expect("genuine wheel policy digest");
    let genuine_wheel_registry_path = dir.join("genuine_wheel_registry.json");
    std::fs::write(
        &genuine_wheel_registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-cli-real-whl",
                    "status": "approved",
                    "policy_sha256": "{genuine_wheel_policy_digest}",
                    "model": "qwen4-served",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 1,
                    "engine_revision": "{pinned_rev}",
                    "wheel_sha256": "{genuine_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            xe_scheduler::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write genuine wheel registry");

    // Both XENGINE_ACTUAL_WHEEL_PATH and XENGINE_ACTUAL_WHEEL_SHA256 set and disagreeing -> explicit error!
    let disagree_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: None,
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha.clone()),
        actual_wheel_path: Some(genuine_wheel_path.to_string_lossy().into_owned()),
        actual_wheel_sha256: Some(pinned_sha.to_owned()),
        auto_probe_wheel_sha256: false,
    };
    let disagree_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &genuine_wheel_policy_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &disagree_ctx,
    )
    .expect_err(
        "disagreement between XENGINE_ACTUAL_WHEEL_PATH and XENGINE_ACTUAL_WHEEL_SHA256 must fail",
    );
    assert!(
        disagree_err.contains("disagrees with `XENGINE_ACTUAL_WHEEL_SHA256`"),
        "err={disagree_err}"
    );

    // Accepted via `--spec-adaptive-actual-wheel <PATH>`!
    let real_whl_cli_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: None,
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha.clone()),
        actual_wheel_path: None,
        actual_wheel_sha256: None,
        auto_probe_wheel_sha256: false,
    };
    let real_whl_cli_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &genuine_wheel_policy_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &genuine_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &real_whl_cli_ctx,
    )
    .expect("genuine wheel file hashed via --spec-adaptive-actual-wheel must activate");
    assert!(real_whl_cli_ok.speculative.adaptive.enabled);

    // Accepted via `XENGINE_ACTUAL_WHEEL_PATH` env!
    let real_whl_env_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: Some(genuine_wheel_policy_path.to_string_lossy().into_owned()),
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha),
        actual_wheel_path: Some(genuine_wheel_path.to_string_lossy().into_owned()),
        actual_wheel_sha256: None,
        auto_probe_wheel_sha256: false,
    };
    let real_whl_env_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &real_whl_env_ctx,
    )
    .expect("genuine wheel file hashed via XENGINE_ACTUAL_WHEEL_PATH must activate");
    assert!(real_whl_env_ok.speculative.adaptive.enabled);

    let bad_backend = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
        &runtime_ctx(None),
    );
    assert!(bad_backend.is_err());

    let no_spec = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&["--spec-adaptive-policy", &valid_path.to_string_lossy()]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    );
    assert!(no_spec.is_err());

    // 5. Optional env `XENGINE_SPEC_ADAPTIVE_POLICY` loads when governed & compatible, falls back on mismatch.
    let env_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&valid_path)),
    )
    .expect("valid env policy");
    assert!(env_ok.speculative.adaptive.enabled);

    let env_fallback = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
        &runtime_ctx(Some(&valid_path)),
    )
    .expect("incompatible env policy must fall back safely");
    assert!(!env_fallback.speculative.adaptive.enabled);
    assert_eq!(
        env_fallback
            .speculative
            .effective_num_tokens_for_step(1, 16_384, false),
        3
    );

    let _ = std::fs::remove_dir_all(&dir);
}

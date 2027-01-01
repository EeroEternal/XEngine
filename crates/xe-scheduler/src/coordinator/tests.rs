use super::*;

#[test]
fn calibration_requires_consensus_and_safe_capacity() {
    let calibration = KvCalibration {
        utilization: 0.95,
        auto_swa: true,
    };
    let check = |reports: &[(u32, usize)]| calibration.validate(reports, 1024, 2048, 24, 128);
    assert_eq!(check(&[(1100, 96); 8]).expect("matching ranks"), (1100, 96));
    for invalid in [(0, 0), (1023, 96), (2049, 96), (1100, 24), (1100, 129)] {
        assert!(check(&[invalid; 8]).is_err());
    }
    assert!(check(&[]).is_err());
    assert!(check(&[(1100, 96), (1100, 97)]).is_err());
    assert!(check(&[(1100, 96), (1101, 96)]).is_err());
    let fixed = KvCalibration {
        auto_swa: false,
        ..calibration
    };
    assert!(fixed.validate(&[(1100, 96)], 1024, 2048, 24, 128).is_err());
    assert!(fixed.validate(&[(1100, 0)], 1024, 2048, 24, 0).is_ok());
}

#[test]
fn percentiles_are_deterministic() {
    assert_eq!(percentile(&[10, 20, 30, 40], 50), 20);
    assert_eq!(percentile(&[10, 20, 30, 40], 95), 30);
    assert_eq!(percentile(&[], 99), 0);
}

#[test]
fn slot_alternates_for_depth_one_overlap() {
    assert_eq!(slot(1), 1);
    assert_eq!(slot(2), 0);
    assert_eq!(slot(3), 1);
}

#[test]
fn heartbeat_watchdog_detects_stalled_peer_without_false_positive_on_ready_peer() {
    let geom = xe_wire::ShmGeometry {
        world_size: 2,
        max_seqs: 2,
        max_step_tokens: 8,
        max_decoder_rows: 8,
        max_pages_per_seq: 4,
        page_block_tokens: 64,
        spec_verify_width: 1,
    };
    let layout = ShmLayout::compute(geom).expect("layout");
    let name = format!("xengine_hb_test_{}", std::process::id());
    let mut arena = SharedMemoryArena::create(&name, layout.total_bytes).expect("arena");
    arena.initialize(&layout).expect("init");
    arena.unlink_now().expect("unlink");

    let t0 = Instant::now();
    // Rank 0 finished step 5 (`ready_step_id = 5`); rank 1 is still on step 4 with hb=1000.
    arena
        .worker_state(0)
        .expect("r0")
        .heartbeat_ns
        .store(1000, Ordering::Release);
    arena
        .worker_state(0)
        .expect("r0")
        .ready_step_id
        .store(5, Ordering::Release);
    arena
        .worker_state(1)
        .expect("r1")
        .heartbeat_ns
        .store(2000, Ordering::Release);
    arena
        .worker_state(1)
        .expect("r1")
        .ready_step_id
        .store(4, Ordering::Release);

    let mut tracker = vec![(1000u64, t0), (2000u64, t0)];
    let limit = Duration::from_secs(5);

    // At t0 + 3s, neither rank exceeds the 5s stall limit.
    assert!(
        check_peer_states_and_heartbeats(
            &arena,
            2,
            5,
            false,
            limit,
            t0 + Duration::from_secs(3),
            &mut tracker,
        )
        .is_ok()
    );

    // Rank 1 advances heartbeat at t0 + 4s -> resets timer.
    arena
        .worker_state(1)
        .expect("r1")
        .heartbeat_ns
        .store(2500, Ordering::Release);
    assert!(
        check_peer_states_and_heartbeats(
            &arena,
            2,
            5,
            false,
            limit,
            t0 + Duration::from_secs(6),
            &mut tracker,
        )
        .is_ok()
    );

    // Rank 1 freezes after its heartbeat was observed at t0 + 6s -> detected at t0 + 11.5s (5.5s >= 5s),
    // while rank 0 (`ready_step_id = 5`) is not falsely flagged.
    let err = check_peer_states_and_heartbeats(
        &arena,
        2,
        5,
        false,
        limit,
        t0 + Duration::from_millis(11_500),
        &mut tracker,
    )
    .expect_err("stalled rank 1 must fail fast");
    assert!(
        err.to_string().contains("rank 1 heartbeat stalled"),
        "unexpected error: {err}"
    );
}

#[test]
fn done_signal_backlog_preserves_prepublished_completions() {
    let geom = xe_wire::ShmGeometry {
        world_size: 1,
        max_seqs: 2,
        max_step_tokens: 8,
        max_decoder_rows: 8,
        max_pages_per_seq: 4,
        page_block_tokens: 16,
        spec_verify_width: 1,
    };
    let layout = ShmLayout::compute(geom).expect("layout");
    let shm_name = format!("xengine_prepub_done_{}", std::process::id());
    let mut arena = SharedMemoryArena::create(&shm_name, layout.total_bytes).expect("arena");
    arena.initialize(&layout).expect("init");
    arena.unlink_now().expect("unlink");

    let done_fd = EventFd::new().expect("eventfd");
    let mut pending_done = 0u64;

    // Simulate worker completing step 10 AND pre-published tail step 11 (`promise == false`)
    // before master drains `done_fd` for step 10.
    {
        let st = arena.worker_state(0).expect("r0");
        st.status_code.store(WORKER_STATUS_READY, Ordering::Release);
        st.ready_step_id.store(10, Ordering::Release);
        done_fd.write(1).expect("signal 10");

        st.ready_step_id.store(11, Ordering::Release);
        done_fd.write(1).expect("signal 11");
    }

    // Phase 10 (`last_published_step = 11`): coalesced read (`2`) must bank `1` signal
    // and accept `ready_step_id == 11` in `10..=11`.
    let signals = done_fd.read().expect("read coalesced");
    assert_eq!(signals, 2);
    pending_done += signals.saturating_sub(1);
    assert_eq!(pending_done, 1);
    verify_rank_ready_state(&arena, 0, 10, 11, false).expect("phase 10 valid");

    // Phase 11 (`last_published_step = 11`): banked signal resolves without blocking on empty fd.
    assert!(pending_done > 0);
    pending_done -= 1;
    assert_eq!(pending_done, 0);
    verify_rank_ready_state(&arena, 0, 11, 11, false).expect("phase 11 valid");

    // Rogue `ready_step_id` beyond `last_published_step` must still fail fast.
    arena
        .worker_state(0)
        .expect("r0")
        .ready_step_id
        .store(12, Ordering::Release);
    let err = verify_rank_ready_state(&arena, 0, 11, 11, false)
        .expect_err("step beyond published must fail");
    assert!(
        err.to_string().contains("completed unexpected step 12"),
        "unexpected error: {err}"
    );
}

#[test]
fn adaptive_draft_policy_graph_bucket_free_slots_and_discontinuity() {
    let policy = AdaptiveDraftPolicy {
        enabled: true,
        max_draft_tokens: 0,
        graph_buckets: vec![1, 4, 8, 16, 32],
        cudagraph_limit: 32,
        verify_dense_curve: vec![
            (1, 1.0),
            (4, 1.5),
            (8, 2.5),
            (16, 4.0),
            (32, 7.0),
            (48, 14.0),
            (64, 18.0),
        ],
        draft_curve: vec![(1, 0.05), (4, 0.05), (8, 0.1)],
        kv_ms_per_token: 0.0,
        draft_kv_ms_per_token: 0.0,
        max_decode_kv_tokens: 0,
        acceptance_by_pos: [0.35, 0.35, 0.35, 0.1, 0.1, 0.1, 0.1],
        ema_alpha: 0.2,
        table: Vec::new(),
        ..AdaptiveDraftPolicy::default()
    };
    // Step function inside graph buckets: 2, 3, and 4 tokens all pad to bucket 4 (1.5 ms).
    assert_eq!(policy.bucket_tokens(2), 4);
    assert_eq!(policy.bucket_tokens(4), 4);
    assert!((policy.verify_dense_ms(2) - 1.5).abs() < 1e-9);
    assert!((policy.verify_dense_ms(3) - 1.5).abs() < 1e-9);
    assert!((policy.verify_dense_ms(4) - 1.5).abs() < 1e-9);
    // Above cudagraph_limit (32), no padding & continuous interpolation strictly above 32.
    assert_eq!(policy.bucket_tokens(56), 56);
    assert!((policy.verify_dense_ms(56) - 16.0).abs() < 1e-9);

    // N = 2 sequences: K=0 -> 2 tokens (bucket 4, 1.5ms), K=1 -> 4 tokens (bucket 4, 1.5ms!).
    // Zero marginal dense compute inside bucket 4 means K=1 easily beats K=0 despite modest p=0.35.
    // K=2 -> 6 tokens jumps to bucket 8 (2.5ms, +67% verify latency) for only +0.1225 expected tokens,
    // so optimal width stays at K=1!
    let k = policy.select_draft_width(2, 0, 5);
    assert_eq!(
        k, 1,
        "should exploit free slots inside graph bucket 4 without crossing into bucket 8"
    );
}

#[test]
fn adaptive_draft_policy_high_kv_and_low_acceptance_bypass() {
    // 1. Low-acceptance bypass: when p_1 is near zero, draft overhead exceeds expected gain -> K=0.
    let low_acc = AdaptiveDraftPolicy {
        enabled: true,
        max_draft_tokens: 0,
        graph_buckets: vec![1, 4, 8, 16],
        cudagraph_limit: 16,
        verify_dense_curve: vec![(1, 1.0), (4, 1.2), (8, 2.0), (16, 4.0)],
        draft_curve: vec![(1, 0.4), (4, 0.5)],
        kv_ms_per_token: 0.0001,
        draft_kv_ms_per_token: 0.0,
        max_decode_kv_tokens: 0,
        acceptance_by_pos: [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
        ema_alpha: 0.1,
        table: Vec::new(),
        ..AdaptiveDraftPolicy::default()
    };
    assert_eq!(low_acc.select_draft_width(1, 1024, 5), 0);

    // 2. High-KV bypass via draft KV cost (autoregressive drafter reading large KV per step).
    let high_kv_cost = AdaptiveDraftPolicy {
        enabled: true,
        max_draft_tokens: 0,
        graph_buckets: vec![1, 4, 8, 16],
        cudagraph_limit: 16,
        verify_dense_curve: vec![(1, 1.0), (4, 1.0), (8, 1.0), (16, 1.0)],
        draft_curve: vec![(1, 0.1)],
        kv_ms_per_token: 0.00002,
        draft_kv_ms_per_token: 0.00005,
        max_decode_kv_tokens: 0,
        acceptance_by_pos: [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1],
        ema_alpha: 0.1,
        table: Vec::new(),
        ..AdaptiveDraftPolicy::default()
    };
    // Short KV -> drafts aggressively.
    assert!(high_kv_cost.select_draft_width(1, 512, 5) >= 2);
    // Very large KV -> autoregressive draft KV cost dominates -> bypasses to K=0.
    assert_eq!(high_kv_cost.select_draft_width(1, 500_000, 5), 0);

    // 3. Hard high-KV bypass threshold.
    let capped_kv = AdaptiveDraftPolicy {
        enabled: true,
        max_decode_kv_tokens: 32_768,
        verify_dense_curve: vec![(1, 1.0), (8, 1.0)],
        acceptance_by_pos: [0.9; 7],
        ..AdaptiveDraftPolicy::default()
    };
    assert!(capped_kv.select_draft_width(1, 16_384, 5) > 0);
    assert_eq!(capped_kv.select_draft_width(1, 32_769, 5), 0);
}

#[test]
fn draft_context_is_lazy_for_static_and_bypassed_steps() {
    let mut config = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        high_batch_threshold: 4,
        high_batch_num_tokens: 2,
        max_spec_batch_size: 8,
        ..SpeculativeConfig::default()
    };
    for (batch, expected) in [(1, 3), (4, 2), (8, 2), (9, 0)] {
        assert_eq!(
            config.draft_width_with_context(batch, || panic!("static scan")),
            expected
        );
    }
    config.adaptive.enabled = true;
    assert_eq!(
        config.draft_width_with_context(9, || panic!("bypassed scan")),
        0
    );
    let mut scanned = false;
    let k = config.draft_width_with_context(4, || {
        scanned = true;
        (4096, true)
    });
    assert!(scanned);
    assert_eq!(k, config.effective_num_tokens_for_step(4, 4096, true));
}

#[test]
fn adaptive_draft_policy_ema_fit_and_disabled_backward_compatibility() {
    // Fit verify cost curve separating dense_ms and kv_ms_per_token.
    let samples = vec![
        (4, 1_000, 1.0 + 0.0002 * 1_000.0),
        (4, 11_000, 1.0 + 0.0002 * 11_000.0),
        (16, 1_000, 2.5 + 0.0002 * 1_000.0),
        (16, 11_000, 2.5 + 0.0002 * 11_000.0),
    ];
    let (curve, kv_ms) = AdaptiveDraftPolicy::fit_verify_cost_model(&samples);
    assert!((kv_ms - 0.0002).abs() < 1e-9);
    assert_eq!(curve.len(), 2);
    assert_eq!(curve[0].0, 4);
    assert!((curve[0].1 - 1.0).abs() < 1e-9);
    assert_eq!(curve[1].0, 16);
    assert!((curve[1].1 - 2.5).abs() < 1e-9);

    // Live EMA updates only positions reached conditionally.
    let mut cfg = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 4,
        high_batch_threshold: 8,
        high_batch_num_tokens: 2,
        adaptive: AdaptiveDraftPolicy {
            enabled: false,
            acceptance_by_pos: [0.5; 7],
            ema_alpha: 0.5,
            ..AdaptiveDraftPolicy::default()
        },
        ..SpeculativeConfig::default()
    };
    assert!(cfg.validate().is_ok());
    // Disabled adaptive preserves exact static behavior regardless of decode_kv_tokens.
    assert_eq!(cfg.effective_num_tokens_for_step(4, 999_999, false), 4);
    assert_eq!(cfg.effective_num_tokens_for_step(8, 999_999, false), 2);
    cfg.observe_acceptance(4, 0);
    assert_eq!(cfg.adaptive.acceptance_by_pos[0], 0.5);

    // Enabling adaptive updates EMA on reached positions only.
    cfg.adaptive.enabled = true;
    cfg.observe_acceptance(4, 2); // pos 0 -> 0.75, pos 1 -> 0.75, pos 2 -> 0.25, pos 3 untouched (0.5)
    assert!((cfg.adaptive.acceptance_by_pos[0] - 0.75).abs() < 1e-9);
    assert!((cfg.adaptive.acceptance_by_pos[1] - 0.75).abs() < 1e-9);
    assert!((cfg.adaptive.acceptance_by_pos[2] - 0.25).abs() < 1e-9);
    assert!((cfg.adaptive.acceptance_by_pos[3] - 0.5).abs() < 1e-9);
}

#[test]
fn adaptive_draft_policy_r19_governance_and_identity_gates() {
    let dir = std::env::temp_dir().join(format!(
        "xe_r19_gov_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let write = |name: &str, content: &str| -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, content).expect("write policy");
        p
    };
    let good_rev = "f60e986c5f1599282e64003a681ec5f026f23a1a";
    let good_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let registry_path = dir.join("approval_registry.json");
    let write_registry = |records_json: &str| {
        std::fs::write(
            &registry_path,
            format!(
                r#"{{"schema": "{POLICY_APPROVAL_REGISTRY_SCHEMA}", "records": [{records_json}]}}"#
            ),
        )
        .expect("write registry");
    };
    let expected = AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(8),
        engine_revision: Some(good_rev.to_owned()),
        wheel_sha256: Some(good_sha.to_owned()),
        actual_wheel_sha256: Some(good_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };

    // 1. enabled=false stays disabled (even with advisory_only=true & unrelated hardware).
    let disabled_path = write(
        "disabled.json",
        r#"{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": false,
            "advisory_only": true,
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "unrelated-device",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }"#,
    );
    let disabled = AdaptiveDraftPolicy::load_from_json_file(&disabled_path, &expected)
        .expect("disabled policy loads without activating");
    assert!(!disabled.enabled);
    assert!(disabled.advisory_only);

    // 2. advisory_only=true (or omitted) is rejected for live execution, and shadow-only when allowed.
    let advisory_path = write(
        "advisory.json",
        r#"{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": true,
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "approval_id": "apr-001",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }"#,
    );
    let adv_err = AdaptiveDraftPolicy::load_from_json_file(&advisory_path, &expected)
        .expect_err("advisory_only=true must be rejected for live execution");
    assert!(adv_err.contains("advisory_only"), "err={adv_err}");

    let mut shadow_expected = expected.clone();
    shadow_expected.allow_advisory_shadow = true;
    let shadow = AdaptiveDraftPolicy::load_from_json_file(&advisory_path, &shadow_expected)
        .expect("advisory shadow loads read-only");
    assert!(!shadow.enabled);
    assert!(shadow.shadow_only);
    assert!(shadow.advisory_only);

    // Omitted advisory_only defaults fail-safe to true -> rejected for live execution.
    let omitted_adv_path = write(
        "omitted_adv.json",
        r#"{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "approval_id": "apr-001",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }"#,
    );
    let omitted_err = AdaptiveDraftPolicy::load_from_json_file(&omitted_adv_path, &expected)
        .expect_err("omitted advisory_only must fail-safe reject live activation");
    assert!(omitted_err.contains("advisory_only"), "err={omitted_err}");

    // 3. Active policy requires approval_id, hardware match, tp_size match, engine_revision match, wheel_sha256 match.
    let make_active = |approval: &str, hw: &str, tp: usize, rev: &str, sha: &str| -> String {
        format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "{approval}",
                "model": "qwen4-test",
                "backend": "sm120",
                "hardware": "{hw}",
                "tp_size": {tp},
                "engine_revision": "{rev}",
                "wheel_sha256": "{sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 32,
                "graph_buckets": [1, 8, 32],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
            }}"#
        )
    };
    let valid_json = make_active("apr-2026-01", "RTX 5090", 8, good_rev, good_sha);
    let valid_digest = compute_adaptive_draft_policy_sha256(&valid_json).expect("canonical digest");
    write_registry(&format!(
        r#"{{
            "approval_id": "apr-2026-01",
            "status": "approved",
            "policy_sha256": "{valid_digest}",
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "engine_revision": "{good_rev}",
            "wheel_sha256": "{good_sha}",
            "approved_by": "evolith-judge",
            "issued_at": "2026-12-27T08:00:00Z"
        }}"#
    ));

    let no_approval = write(
        "no_approval.json",
        &make_active("  ", "RTX 5090", 8, good_rev, good_sha),
    );
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&no_approval, &expected)
            .expect_err("missing approval_id")
            .contains("approval_id")
    );

    let wrong_hw = write(
        "wrong_hw.json",
        &make_active("apr-1", "unrelated-device", 8, good_rev, good_sha),
    );
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&wrong_hw, &expected)
            .expect_err("wrong hardware")
            .contains("hardware")
    );

    let wrong_tp = write(
        "wrong_tp.json",
        &make_active("apr-1", "RTX 5090", 4, good_rev, good_sha),
    );
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&wrong_tp, &expected)
            .expect_err("wrong tp_size")
            .contains("tp_size")
    );

    let wrong_rev = write(
        "wrong_rev.json",
        &make_active("apr-1", "RTX 5090", 8, "deadbeef", good_sha),
    );
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&wrong_rev, &expected)
            .expect_err("wrong engine_revision")
            .contains("engine_revision")
    );

    let wrong_sha = write(
        "wrong_sha.json",
        &make_active(
            "apr-1",
            "RTX 5090",
            8,
            good_rev,
            "0000000000000000000000000000000000000000000000000000000000000000",
        ),
    );
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&wrong_sha, &expected)
            .expect_err("wrong wheel_sha256")
            .contains("wheel_sha256")
    );

    let valid_path = write("valid.json", &valid_json);
    let active = AdaptiveDraftPolicy::load_from_json_file(&valid_path, &expected)
        .expect("fully governed active policy must load");
    assert!(active.enabled);
    assert!(!active.advisory_only);
    assert!(!active.shadow_only);
    assert_eq!(active.approval_id.as_deref(), Some("apr-2026-01"));
    assert_eq!(active.policy_sha256.as_deref(), Some(valid_digest.as_str()));
    assert_eq!(active.tp_size, Some(8));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_draft_policy_r26_external_approval_registry_digest_and_fail_closed_identity() {
    let dir = std::env::temp_dir().join(format!(
        "xe_r26_gov_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let good_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let good_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let other_sha = "1111111111111111111111111111111111111111111111111111111111111111";

    let base_policy_json = |approval_id: &str, width_at_1024: usize| -> String {
        format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "{approval_id}",
                "model": "qwen4-test",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 8,
                "engine_revision": "{good_rev}",
                "wheel_sha256": "{good_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 32,
                "graph_buckets": [1, 8, 32],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]],
                "table": [
                    {{"batch_size": 8, "kv_bucket": 1024, "optimal_draft_width": {width_at_1024}}}
                ]
            }}"#
        )
    };

    let genuine_json = base_policy_json("apr-r26-approved", 3);
    let genuine_digest =
        compute_adaptive_draft_policy_sha256(&genuine_json).expect("canonical digest");
    // Envelope keys (`approval_id`, `policy_sha256`) and key ordering / whitespace must not change canonical digest.
    let reordered_json = format!(
        r#"{{"table":[{{"optimal_draft_width":3,"kv_bucket":1024,"batch_size":8}}],"dense_ms_curve":[[1,1],[8,2],[32,6]],"kv_ms_per_token":0.0001,"graph_buckets":[1,8,32],"cudagraph_limit":32,"max_draft_tokens":3,"kv_bucket_unit":"per_request_mean_tokens","wheel_sha256":"{good_sha}","engine_revision":"{good_rev}","tp_size":8,"hardware":"RTX 5090","backend":"sm120","model":"qwen4-test","advisory_only":false,"enabled":true,"schema":"evolith.adaptive_draft_policy.v1","approval_id":"different-envelope-id","policy_sha256":"{genuine_digest}"}}"#
    );
    assert_eq!(
        compute_adaptive_draft_policy_sha256(&reordered_json).expect("reordered digest"),
        genuine_digest
    );

    let registry_path = dir.join("registry.json");
    std::fs::write(
        &registry_path,
        format!(
            r#"{{
                "schema": "{POLICY_APPROVAL_REGISTRY_SCHEMA}",
                "records": [
                    {{
                        "approval_id": "apr-r26-approved",
                        "status": "approved",
                        "policy_sha256": "{genuine_digest}",
                        "model": "qwen4-test",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 8,
                        "engine_revision": "{good_rev}",
                        "wheel_sha256": "{good_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }},
                    {{
                        "approval_id": "apr-r26-revoked",
                        "status": "revoked",
                        "policy_sha256": "{genuine_digest}",
                        "model": "qwen4-test",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 8,
                        "engine_revision": "{good_rev}",
                        "wheel_sha256": "{good_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }}
                ]
            }}"#
        ),
    )
    .expect("write registry");

    let base_exp = AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(8),
        engine_revision: Some(good_rev.to_owned()),
        wheel_sha256: Some(good_sha.to_owned()),
        actual_wheel_sha256: Some(good_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };

    let genuine_path = dir.join("genuine.json");
    std::fs::write(&genuine_path, &genuine_json).expect("write genuine");

    // 1. Forged `not-an-issued-approval` MUST be rejected.
    let forged_path = dir.join("forged.json");
    std::fs::write(&forged_path, base_policy_json("not-an-issued-approval", 3))
        .expect("write forged");
    let forged_err = AdaptiveDraftPolicy::load_from_json_file(&forged_path, &base_exp)
        .expect_err("forged approval_id must be rejected");
    assert!(
        forged_err.contains("not found in approval registry"),
        "err={forged_err}"
    );

    // 2. Missing approval registry path MUST be rejected even for an approved policy.
    let mut no_reg_exp = base_exp.clone();
    no_reg_exp.approval_registry_path = None;
    let no_reg_err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &no_reg_exp)
        .expect_err("missing approval registry must be rejected");
    assert!(
        no_reg_err.contains("approval_registry_path"),
        "err={no_reg_err}"
    );

    // 3. Revoked approval MUST be rejected.
    let revoked_path = dir.join("revoked.json");
    std::fs::write(&revoked_path, base_policy_json("apr-r26-revoked", 3)).expect("write revoked");
    let revoked_err = AdaptiveDraftPolicy::load_from_json_file(&revoked_path, &base_exp)
        .expect_err("revoked approval must be rejected");
    assert!(revoked_err.contains("revoked"), "err={revoked_err}");

    // 4. Post-approval table tamper MUST be rejected via canonical policy_sha256 mismatch.
    let tampered_path = dir.join("tampered.json");
    std::fs::write(&tampered_path, base_policy_json("apr-r26-approved", 1))
        .expect("write tampered");
    let tamper_err = AdaptiveDraftPolicy::load_from_json_file(&tampered_path, &base_exp)
        .expect_err("post-approval tamper must be rejected");
    assert!(tamper_err.contains("policy_sha256"), "err={tamper_err}");

    // 5. Missing runtime identity fields MUST fail closed.
    for (label, mutate) in [
        (
            "model",
            Box::new(|e: &mut AdaptiveDraftPolicyExpectations| e.model = None)
                as Box<dyn Fn(&mut AdaptiveDraftPolicyExpectations)>,
        ),
        (
            "backend",
            Box::new(|e: &mut AdaptiveDraftPolicyExpectations| e.backend = None),
        ),
        (
            "hardware",
            Box::new(|e: &mut AdaptiveDraftPolicyExpectations| e.hardware = None),
        ),
        (
            "tp_size",
            Box::new(|e: &mut AdaptiveDraftPolicyExpectations| e.tp_size = None),
        ),
        (
            "engine_revision",
            Box::new(|e: &mut AdaptiveDraftPolicyExpectations| e.engine_revision = None),
        ),
    ] {
        let mut missing_exp = base_exp.clone();
        mutate(&mut missing_exp);
        let err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &missing_exp)
            .expect_err("missing runtime identity must fail closed");
        assert!(
            err.contains(label),
            "missing runtime `{label}` should mention `{label}`, got: {err}"
        );
    }

    // 6. Declared wheel pin vs actual loaded wheel mismatch MUST be rejected.
    let mut wheel_mismatch_exp = base_exp.clone();
    wheel_mismatch_exp.actual_wheel_sha256 = Some(other_sha.to_owned());
    let wheel_err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &wheel_mismatch_exp)
        .expect_err("declared wheel pin vs actual loaded wheel mismatch must be rejected");
    assert!(
        wheel_err.contains("does not match actual loaded wheel"),
        "err={wheel_err}"
    );

    // 6b. R32 repro: declared pin alone (`wheel_sha256: Some(good_sha), actual_wheel_sha256: None`)
    //     MUST be rejected (never activate from declared pin without verified actual loaded wheel).
    let mut pin_only_exp = base_exp.clone();
    pin_only_exp.actual_wheel_sha256 = None;
    let pin_only_err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &pin_only_exp)
        .expect_err("R32: declared pin alone (actual_wheel_sha256=None) must be rejected");
    assert!(
        pin_only_err.contains(
            "active adaptive draft policy requires verified actual loaded wheel SHA-256 (`actual_wheel_sha256`); declared pin alone is insufficient"
        ),
        "err={pin_only_err}"
    );

    // 6c. R32: invalid non-64-hex `actual_wheel_sha256` MUST be rejected.
    let mut bad_actual_exp = base_exp.clone();
    bad_actual_exp.actual_wheel_sha256 = Some("not-a-valid-sha256".to_owned());
    let bad_actual_err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &bad_actual_exp)
        .expect_err("R32: invalid non-64-hex actual_wheel_sha256 must be rejected");
    assert!(
        bad_actual_err.contains("valid 64-hex `actual_wheel_sha256`"),
        "err={bad_actual_err}"
    );

    // 6d. R32: unconditionally fail-closed even when policy/record/pin all omit `wheel_sha256`
    //     if `actual_wheel_sha256` is missing, and also reject policy/record missing `wheel_sha256`.
    let no_wheel_policy_json = format!(
        r#"{{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-r32-nowheel",
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "engine_revision": "{good_rev}",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }}"#
    );
    let no_wheel_digest =
        compute_adaptive_draft_policy_sha256(&no_wheel_policy_json).expect("no_wheel digest");
    let no_wheel_policy_path = dir.join("no_wheel_policy.json");
    std::fs::write(&no_wheel_policy_path, &no_wheel_policy_json).expect("write no_wheel");
    let no_wheel_reg_path = dir.join("no_wheel_registry.json");
    std::fs::write(
        &no_wheel_reg_path,
        format!(
            r#"{{
                "schema": "{POLICY_APPROVAL_REGISTRY_SCHEMA}",
                "records": [
                    {{
                        "approval_id": "apr-r32-nowheel",
                        "status": "approved",
                        "policy_sha256": "{no_wheel_digest}",
                        "model": "qwen4-test",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 8,
                        "engine_revision": "{good_rev}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }},
                    {{
                        "approval_id": "apr-r26-approved",
                        "status": "approved",
                        "policy_sha256": "{genuine_digest}",
                        "model": "qwen4-test",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 8,
                        "engine_revision": "{good_rev}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }}
                ]
            }}"#
        ),
    )
    .expect("write no_wheel registry");
    let mut no_wheel_exp = base_exp.clone();
    no_wheel_exp.wheel_sha256 = None;
    no_wheel_exp.actual_wheel_sha256 = None;
    no_wheel_exp.approval_registry_path = Some(no_wheel_reg_path.clone());
    let no_wheel_none_err =
        AdaptiveDraftPolicy::load_from_json_file(&no_wheel_policy_path, &no_wheel_exp)
            .expect_err("R32: active policy with no actual_wheel_sha256 must always fail");
    assert!(
        no_wheel_none_err.contains("actual_wheel_sha256"),
        "err={no_wheel_none_err}"
    );
    no_wheel_exp.actual_wheel_sha256 = Some(good_sha.to_owned());
    no_wheel_exp.wheel_sha256 = Some(good_sha.to_owned());
    let missing_policy_wheel_err =
        AdaptiveDraftPolicy::load_from_json_file(&no_wheel_policy_path, &no_wheel_exp)
            .expect_err("R32: policy missing wheel_sha256 must fail");
    assert!(
        missing_policy_wheel_err.contains("missing required `wheel_sha256`"),
        "err={missing_policy_wheel_err}"
    );
    let missing_rec_wheel_err =
        AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &no_wheel_exp)
            .expect_err("R32: approval record missing wheel_sha256 must fail");
    assert!(
        missing_rec_wheel_err.contains("missing required `wheel_sha256`"),
        "err={missing_rec_wheel_err}"
    );

    let mut actual_only_exp = base_exp.clone();
    actual_only_exp.wheel_sha256 = None;
    let err = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &actual_only_exp)
        .expect_err("verified artifact without declared pin must fail closed");
    assert!(err.contains("requires a declared wheel pin"), "{err}");

    // 7. Genuine approved policy with matching registry record & runtime identity activates (`enabled=true`).
    let loaded = AdaptiveDraftPolicy::load_from_json_file(&genuine_path, &base_exp)
        .expect("genuine approved policy must activate");
    assert!(loaded.enabled);
    assert_eq!(loaded.approval_id.as_deref(), Some("apr-r26-approved"));
    assert_eq!(
        loaded.policy_sha256.as_deref(),
        Some(genuine_digest.as_str())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_draft_policy_r20_kv_unit_contract_boundaries_heterogeneous_mixed_and_out_of_range() {
    let dir = std::env::temp_dir().join(format!(
        "xe_r20_unit_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let r20_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let r20_wheel_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let per_req_json = format!(
        r#"{{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-r20",
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "engine_revision": "{r20_rev}",
            "wheel_sha256": "{r20_wheel_sha}",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "draft_kv_ms_per_token": 0.0005,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0], [64, 20.0]],
            "draft_ms_curve": [[1, 0.1], [8, 0.3], [16, 4.0]],
            "acceptance_by_position": [0.5, 0.3, 0.2],
            "table": [
                {{"batch_size": 8, "kv_bucket": 1024, "optimal_draft_width": 3}},
                {{"batch_size": 8, "kv_bucket": 8192, "optimal_draft_width": 0}}
            ]
        }}"#
    );
    let per_req_digest = compute_adaptive_draft_policy_sha256(&per_req_json).expect("r20 digest");
    let r20_registry = dir.join("r20_registry.json");
    std::fs::write(
        &r20_registry,
        format!(
            r#"{{
                "schema": "{POLICY_APPROVAL_REGISTRY_SCHEMA}",
                "records": [{{
                    "approval_id": "apr-r20",
                    "status": "approved",
                    "policy_sha256": "{per_req_digest}",
                    "model": "qwen4-test",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 8,
                    "engine_revision": "{r20_rev}",
                    "wheel_sha256": "{r20_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#
        ),
    )
    .expect("write r20 registry");
    let expected = AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(8),
        engine_revision: Some(r20_rev.to_owned()),
        wheel_sha256: Some(r20_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(r20_wheel_sha.to_owned()),
        approval_registry_path: Some(r20_registry),
        allow_advisory_shadow: false,
    };

    // 1. Missing or unknown kv_bucket_unit MUST be rejected.
    let missing_unit = dir.join("missing_unit.json");
    std::fs::write(
        &missing_unit,
        r#"{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-r20",
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }"#,
    )
    .expect("write");
    assert!(
        AdaptiveDraftPolicy::load_from_json_file(&missing_unit, &expected)
            .expect_err("missing kv_bucket_unit must fail")
            .contains("kv_bucket_unit")
    );

    let unknown_unit = dir.join("unknown_unit.json");
    std::fs::write(
        &unknown_unit,
        r#"{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-r20",
            "model": "qwen4-test",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 8,
            "kv_bucket_unit": "mystery_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 32,
            "graph_buckets": [1, 8, 32],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]]
        }"#,
    )
    .expect("write");
    assert!(AdaptiveDraftPolicy::load_from_json_file(&unknown_unit, &expected).is_err());

    // 2. Exact R20 case: table=[(8, 1024)->3, (8, 8192)->0] with per_request_mean_tokens.
    let per_req_path = dir.join("per_req.json");
    std::fs::write(&per_req_path, &per_req_json).expect("write");
    let per_req = AdaptiveDraftPolicy::load_from_json_file(&per_req_path, &expected)
        .expect("load per_request_mean_tokens policy");
    assert_eq!(per_req.kv_bucket_unit, KvBucketUnit::PerRequestMeanTokens);

    // Exact R20 parity: 8 reqs x 1024 KV = 8192 total -> query_kv = 1024 -> K=3 (matches Evolith!).
    assert_eq!(per_req.table_query_kv(8, 8 * 1024), 1024);
    assert_eq!(per_req.select_draft_width(8, 8 * 1024, 3), 3);
    // Boundary 1025: 8 * 1024 + 1 = 8193 -> ceil(8193 / 8) = 1025 -> ceiling bucket 8192 -> K=0.
    assert_eq!(per_req.table_query_kv(8, 8 * 1024 + 1), 1025);
    assert_eq!(per_req.select_draft_width(8, 8 * 1024 + 1, 3), 0);
    // Boundary 8192: 8 * 8192 = 65536 -> query_kv = 8192 -> K=0.
    assert_eq!(per_req.select_draft_width(8, 8 * 8192, 3), 0);
    // Above max bucket (8193): 8 * 8193 = 65544 -> conservative cap <= largest bucket (0) -> K=0.
    assert_eq!(per_req.select_draft_width(8, 8 * 8193, 3), 0);

    // 3. Heterogeneous contexts: 7*512 + 1*4096 = 7680 total -> mean 960 <= 1024 -> K=3,
    //    whereas 7*512 + 1*16384 = 19968 total -> mean 2496 -> ceiling 8192 -> K=0.
    assert_eq!(per_req.table_query_kv(8, 7 * 512 + 4096), 960);
    assert_eq!(per_req.select_draft_width(8, 7 * 512 + 4096, 3), 3);
    assert_eq!(per_req.table_query_kv(8, 7 * 512 + 16_384), 2496);
    assert_eq!(per_req.select_draft_width(8, 7 * 512 + 16_384, 3), 0);

    // 4. Explicit batch_total_tokens unit treats decode_kv_tokens directly as total batch KV.
    let mut batch_total = per_req.clone();
    batch_total.kv_bucket_unit = KvBucketUnit::BatchTotalTokens;
    assert_eq!(batch_total.table_query_kv(8, 8192), 8192);
    assert_eq!(batch_total.select_draft_width(8, 8192, 3), 0);
    assert_eq!(batch_total.select_draft_width(8, 1024, 3), 3);

    // 5. Mixed steps fall back to static max_k unless allow_mixed_step_adaptive is true.
    assert_eq!(
        per_req.select_draft_width_for_step(8, 8 * 8192, 3, true),
        3,
        "mixed step must fall back to static width by default"
    );
    let mut allow_mixed = per_req.clone();
    allow_mixed.allow_mixed_step_adaptive = true;
    assert_eq!(
        allow_mixed.select_draft_width_for_step(8, 8 * 8192, 3, true),
        0
    );

    // 6. Out-of-range batch size (num_seqs=16 > max declared batch_size=8):
    //    lookup_table_draft_width returns None; runtime evaluates cost curve (heavy draft cost -> K=0).
    assert_eq!(per_req.lookup_table_draft_width(16, 16 * 512), None);
    assert_eq!(per_req.lookup_table_draft_width(8, 8 * 8193), None);
    assert_eq!(
        per_req.select_draft_width(16, 16 * 512, 3),
        0,
        "out-of-range batch_size must evaluate cost curve instead of silently reusing batch=8"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_draft_policy_r27_out_of_range_lookup_and_runtime_curve_parity() {
    // Exact R27 case: table=[(8, 1024 -> 3), (8, 8192 -> 0)], acceptance=[0.9, 0.8, 0.7],
    // dense=[(8, 1.0), (32, 2.0)], draft=[(8, 0.1)], kv_ms=0.0, cudagraph_limit=32, max_k=3.
    let policy = AdaptiveDraftPolicy {
        enabled: true,
        kv_bucket_unit: KvBucketUnit::PerRequestMeanTokens,
        max_draft_tokens: 3,
        graph_buckets: vec![8, 32],
        cudagraph_limit: 32,
        verify_dense_curve: vec![(8, 1.0), (32, 2.0)],
        draft_curve: vec![(8, 0.1)],
        kv_ms_per_token: 0.0,
        draft_kv_ms_per_token: 0.0,
        acceptance_by_pos: [0.9, 0.8, 0.7, 0.0, 0.0, 0.0, 0.0],
        table: vec![
            AdaptiveDraftTableEntry {
                batch_size: 8,
                kv_bucket: 1024,
                optimal_draft_width: 3,
            },
            AdaptiveDraftTableEntry {
                batch_size: 8,
                kv_bucket: 8192,
                optimal_draft_width: 0,
            },
        ],
        ..AdaptiveDraftPolicy::default()
    };

    // In-range table cells match directly.
    assert_eq!(policy.lookup_table_draft_width(8, 8 * 1024), Some(3));
    assert_eq!(policy.select_draft_width_for_step(8, 8 * 1024, 3, false), 3);
    assert_eq!(policy.lookup_table_draft_width(8, 8 * 8192), Some(0));
    assert_eq!(policy.select_draft_width_for_step(8, 8 * 8192, 3, false), 0);

    // Out-of-range batch (9 > max declared batch 8) with total_kv=73728:
    // lookup_table_draft_width returns None, and select_draft_width_for_step evaluates cost curve -> K=3.
    assert_eq!(policy.lookup_table_draft_width(9, 73_728), None);
    assert_eq!(policy.select_draft_width_for_step(9, 73_728, 3, false), 3);

    // Out-of-range KV (8 * 8193 = 65544 -> mean 8193 > max declared kv_bucket 8192):
    // lookup_table_draft_width returns None, and runtime evaluates cost curve (kv_ms=0.0 -> K=3).
    assert_eq!(policy.lookup_table_draft_width(8, 8 * 8193), None);
    assert_eq!(policy.select_draft_width_for_step(8, 8 * 8193, 3, false), 3);

    // Explicit unit comparison on 8 * 1024 = 8192 total KV:
    // - PerRequestMeanTokens: query_kv = ceil(8192 / 8) = 1024 -> bucket 1024 -> Some(3)
    // - BatchTotalTokens:     query_kv = 8192                  -> bucket 8192 -> Some(0)
    let mut batch_total = policy.clone();
    batch_total.kv_bucket_unit = KvBucketUnit::BatchTotalTokens;
    assert_eq!(policy.table_query_kv(8, 8 * 1024), 1024);
    assert_eq!(batch_total.table_query_kv(8, 8 * 1024), 8192);
    assert_eq!(policy.lookup_table_draft_width(8, 8 * 1024), Some(3));
    assert_eq!(batch_total.lookup_table_draft_width(8, 8 * 1024), Some(0));
    assert_eq!(
        batch_total.select_draft_width_for_step(8, 8 * 1024, 3, false),
        0
    );
}

#[test]
fn online_adaptive_verify_enforces_n2_lag_hysteresis_and_bypass_probe() {
    let mut policy = AdaptiveDraftPolicy {
        enabled: true,
        advisory_only: false,
        graph_buckets: vec![1, 2, 4, 8, 16],
        verify_dense_curve: vec![(1, 1.0), (2, 1.15), (4, 1.45), (8, 2.2)],
        draft_curve: vec![(1, 0.35)],
        kv_ms_per_token: 0.0,
        draft_kv_ms_per_token: 0.0,
        acceptance_by_pos: [0.85, 0.80, 0.75, 0.0, 0.0, 0.0, 0.0],
        ema_alpha: 0.5,
        ..AdaptiveDraftPolicy::default()
    };
    let mut ctrl = OnlineAdaptiveVerifyController::new(OnlineAdaptiveVerifyConfig {
        feedback_lag_steps: 2,
        min_steps_between_changes: 3,
        hysteresis_ratio: 0.03,
        bypass_probe_interval_steps: 10,
        max_pending_records: 16,
    });

    assert_eq!(
        ctrl.select_width_for_step(1, 1, 512, 3, false, &mut policy),
        3
    );

    ctrl.enqueue_harvest(1, 3, 0);
    assert_eq!(ctrl.apply_due_feedback(2, &mut policy), 0);
    assert_eq!(ctrl.pending_len(), 1);
    assert_eq!(ctrl.apply_due_feedback(3, &mut policy), 1);
    assert_eq!(ctrl.pending_len(), 0);
    assert_eq!(ctrl.applied_observations(), 1);

    for s in 2..=6 {
        ctrl.enqueue_harvest(s, 3, 0);
    }
    assert_eq!(
        ctrl.select_width_for_step(3, 1, 512, 3, false, &mut policy),
        3
    );
    let k_bypass = ctrl.select_width_for_step(8, 1, 512, 3, false, &mut policy);
    assert_eq!(k_bypass, 0);
    assert_eq!(ctrl.current_width(), Some(0));

    assert_eq!(
        ctrl.select_width_for_step(15, 1, 512, 3, false, &mut policy),
        0
    );
    assert_eq!(
        ctrl.select_width_for_step(18, 1, 512, 3, false, &mut policy),
        1
    );
    assert_eq!(
        ctrl.select_width_for_step(19, 1, 512, 3, false, &mut policy),
        0
    );

    for s in 18..=25 {
        ctrl.enqueue_harvest(s, 3, 3);
    }
    let k_recovered = ctrl.select_width_for_step(28, 1, 512, 3, false, &mut policy);
    assert!(
        k_recovered >= 2,
        "expected recovered width >= 2, got {k_recovered}"
    );
}

#[test]
fn online_adaptive_verify_honors_disabled_advisory_shadow_and_policy_table_hard_constraints() {
    let cfg = OnlineAdaptiveVerifyConfig {
        feedback_lag_steps: 2,
        min_steps_between_changes: 5,
        hysteresis_ratio: 0.03,
        bypass_probe_interval_steps: 4,
        max_pending_records: 16,
    };

    for (enabled, advisory_only, shadow_only) in [
        (false, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        let mut pol = AdaptiveDraftPolicy {
            enabled,
            advisory_only,
            shadow_only,
            acceptance_by_pos: [0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0],
            ..AdaptiveDraftPolicy::default()
        };
        let mut ctrl = OnlineAdaptiveVerifyController::new(cfg);
        ctrl.enqueue_harvest(1, 3, 0);
        assert_eq!(
            ctrl.select_width_for_step(5, 2, 1024, 3, false, &mut pol),
            3
        );
        assert_eq!(ctrl.applied_observations(), 0);
        assert!((pol.acceptance_by_pos[0] - 0.9).abs() < 1e-12);
    }

    let mut table_policy = AdaptiveDraftPolicy {
        enabled: true,
        advisory_only: false,
        shadow_only: false,
        verify_dense_curve: Vec::new(),
        table: vec![
            AdaptiveDraftTableEntry {
                batch_size: 4,
                kv_bucket: 1024,
                optimal_draft_width: 3,
            },
            AdaptiveDraftTableEntry {
                batch_size: 4,
                kv_bucket: 4096,
                optimal_draft_width: 0,
            },
        ],
        ..AdaptiveDraftPolicy::default()
    };
    let mut ctrl = OnlineAdaptiveVerifyController::new(cfg);
    assert_eq!(
        ctrl.select_width_for_step(1, 4, 4 * 1024, 3, false, &mut table_policy),
        3
    );
    // Step 2 is inside cooldown (2 - 1 < 5), but table hit K=0 is a hard constraint -> immediate 0.
    assert_eq!(
        ctrl.select_width_for_step(2, 4, 4 * 4096, 3, false, &mut table_policy),
        0
    );
    // Past probe interval -> hard table=0 MUST NOT probe K=1.
    assert_eq!(
        ctrl.select_width_for_step(20, 4, 4 * 4096, 3, false, &mut table_policy),
        0
    );
    // Table-only miss (batch=8 > max declared 4) -> returns 0 and never probes K=1.
    assert_eq!(
        ctrl.select_width_for_step(30, 8, 8 * 1024, 3, false, &mut table_policy),
        0
    );
}

#[test]
fn ascend_worker_env_defaults_apply_only_on_ascend_and_preserve_user_overrides() {
    use std::ffi::OsString;

    assert!(ascend_worker_env_defaults(false, |_| None).is_empty());

    let unset = ascend_worker_env_defaults(true, |_| None);
    assert_eq!(
        unset,
        vec![
            ("TASK_QUEUE_ENABLE", "1"),
            ("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True"),
        ]
    );

    let whitespace_only = ascend_worker_env_defaults(true, |k| match k {
        "TASK_QUEUE_ENABLE" => Some(OsString::from("   ")),
        "PYTORCH_NPU_ALLOC_CONF" => Some(OsString::from("max_split_size_mb:128")),
        _ => None,
    });
    assert_eq!(whitespace_only, vec![("TASK_QUEUE_ENABLE", "1")]);

    let explicit = ascend_worker_env_defaults(true, |k| match k {
        "TASK_QUEUE_ENABLE" => Some(OsString::from("0")),
        "PYTORCH_NPU_ALLOC_CONF" => Some(OsString::from("expandable_segments:False")),
        _ => None,
    });
    assert!(explicit.is_empty());
}

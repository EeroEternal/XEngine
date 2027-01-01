use super::*;

#[test]
fn worker_kv_transfer_error_prevents_apc_publish_drains_stale_outputs_and_releases_ledger_resources()
 {
    let cfg = make_in_memory_engine_config("kv_err", SpeculativeConfig::default(), 16, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("in-memory engine");
    engine.enable_prefix_caching(1, 0).expect("enable apc");
    let dram_cfg = xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram cfg");
    engine
        .enable_dram_kv_cache(dram_cfg)
        .expect("enable dram cache");

    // Seed Host DRAM index with one 16-token prefix block that will be requested for H2D reload.
    let prompt: Vec<i32> = (100..133).collect();
    {
        let dram = engine.dram_cache.as_mut().expect("dram cache");
        let op = dram
            .admit_victim(prompt[..16].to_vec(), 0)
            .expect("admit victim into dram");
        assert!(!op.is_h2d);
    }

    // Also attach an active sequence holding private XeLedger pages + stale pre_staged/published_ahead state.
    let max_seqs = 4usize;
    let max_pages_per_seq = 16usize;
    let page_block_tokens = 16usize;
    let dummy_page = dummy_page_value(&engine);
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let recorded_events = Arc::new(Mutex::new(Vec::new()));
    let sink_ref = Arc::clone(&recorded_events);
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::from([(99u64, LoopFinishReason::Length)]),
        eos_tokens: vec![2],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(42),
        published_ahead: Some((41, true)),
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: vec![HarvestedOutput {
            req_slot: 0,
            accepted_tokens: [777, 0, 0, 0, 0, 0, 0, 0],
            accepted_len: 1,
            accepted_logprobs_bits: [0; 8],
            next_draft_tokens: [0; 8],
            next_draft_len: 0,
            runner_up_token: -1,
            runner_up_logprob_bits: 0,
        }],
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );
    let slot = engine.slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![5; 16],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 16,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 17,
        last_token: 5,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 8,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        17,
        page_block_tokens,
        max_pages_per_seq,
        &engine.kv_pool,
        engine.prefix_tree.as_mut(),
        &mut evictions,
        Some(&mut engine.ledger),
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
    )
    .expect("active seq pages");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);
    assert_eq!(engine.ledger.counts().private, 2);

    // Simulate worker failing StepOpcode::KvTransfer (e.g. DramKvTransferError / DramKvChecksumError):
    // worker sets WORKER_STATUS_ERROR + error_code=1 for step 1 and signals done_fd.
    {
        let st = engine.coordinator.arena().worker_state(0).expect("r0");
        st.ready_step_id.store(1, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_ERROR, Ordering::Release);
        st.error_code.store(1, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("signal done");
    }

    let err = engine
        .reload_dram_prefix_into_hbm(&prompt)
        .expect_err("worker KV transfer error must fail-stop reload_dram_prefix_into_hbm");
    assert!(
        err.to_string().contains("reported worker error"),
        "unexpected error: {err}"
    );
    let counters = &engine.restore_metrics.dram;
    assert_eq!(counters.calls.load(Ordering::Relaxed), 1);
    assert_eq!(counters.requested_blocks.load(Ordering::Relaxed), 1);
    assert_eq!(counters.confirmed_blocks.load(Ordering::Relaxed), 0);
    assert_eq!(counters.errors.load(Ordering::Relaxed), 1);
    // Failed H2D page MUST NOT be promoted into APC PrefixTree or Shared L2!
    assert_eq!(
        engine
            .prefix_tree
            .as_ref()
            .expect("prefix tree")
            .cached_kv_pages(),
        0
    );
    assert_eq!(engine.ledger.counts().shared, 0);

    // Now invoke serve-loop fault handler (`fail_all`): drains stale outputs, notifies requests,
    // clears shadow page table + slot map, and releases all active XeLedger/slot/KV resources.
    let mut page_table = ShadowPageTableHandle::new(
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    fail_all(
        &mut page_table,
        Some(&mut engine.ledger),
        &mut online,
        &metrics,
        &err.to_string(),
    );

    assert!(online.pre_staged.is_none());
    assert!(online.published_ahead.is_none());
    assert!(online.draining_finished.is_empty());
    assert!(online.harvest_scratch.is_empty());
    assert!(online.active.is_empty());
    assert!(online.meta.is_empty());
    assert_eq!(online.slot_to_active[slot_id], usize::MAX);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.failed.load(Ordering::Relaxed), 1);
    assert_eq!(engine.slot_pool.available(), max_seqs);
    assert_eq!(engine.kv_pool.available(), 16);
    assert!(engine.shadow_page_table.iter().all(|&p| p == dummy_page));
    assert_eq!(engine.ledger.counts().private, 0);
    assert_eq!(engine.ledger.counts().shared, 0);
    engine
        .ledger
        .verify_full_conservation()
        .expect("ledger conservation after worker fault");
    assert!(matches!(
        recorded_events.lock().expect("lock").as_slice(),
        [LoopEvent::Failed { request_id: 1, .. }]
    ));
}

#[test]
fn adaptive_draft_policy_json_changes_scheduled_step_plan_draft_tokens_and_falls_back_safely() {
    let policy_path = std::env::temp_dir().join(format!(
        "xe_adaptive_policy_e2e_{}.json",
        std::process::id()
    ));
    let registry_path = std::env::temp_dir().join(format!(
        "xe_adaptive_policy_e2e_reg_{}.json",
        std::process::id()
    ));
    let e2e_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let e2e_wheel_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let policy_json = format!(
        r#"{{
        "schema": "evolith.adaptive_draft_policy.v1",
        "enabled": true,
        "advisory_only": false,
        "approval_id": "apr-e2e-01",
        "model": "qwen4-test",
        "backend": "sm120",
        "hardware": "RTX 5090",
        "tp_size": 1,
        "engine_revision": "{e2e_rev}",
        "wheel_sha256": "{e2e_wheel_sha}",
        "kv_bucket_unit": "per_request_mean_tokens",
        "max_draft_tokens": 3,
        "cudagraph_limit": 16,
        "graph_buckets": [1, 4, 8, 16],
        "kv_ms_per_token": 0.0,
        "draft_kv_ms_per_token": 0.0,
        "max_decode_kv_tokens": 100,
        "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 4.5], [16, 9.0]],
        "draft_ms_curve": [[1, 0.05], [4, 0.05], [8, 0.1]],
        "acceptance_by_pos": [0.35, 0.35, 0.35, 0.1, 0.1, 0.1, 0.1],
        "ema_alpha": 0.2
    }}"#
    );
    std::fs::write(&policy_path, &policy_json).expect("write policy");
    let e2e_digest =
        crate::compute_adaptive_draft_policy_sha256(&policy_json).expect("e2e policy digest");
    std::fs::write(
        &registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-e2e-01",
                    "status": "approved",
                    "policy_sha256": "{e2e_digest}",
                    "model": "qwen4-test",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 1,
                    "engine_revision": "{e2e_rev}",
                    "wheel_sha256": "{e2e_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            crate::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write e2e registry");

    let build_two_active_seqs =
        |engine: &mut ServingEngine, seq_len: usize| -> Vec<ActiveSequence> {
            let mut seqs = Vec::new();
            for rid in 1..=2usize {
                let slot = engine.slot_pool.allocate().expect("slot");
                let mut seq = ActiveSequence {
                    request_id: rid,
                    slot_lease: slot,
                    prefix_lease: None,
                    kv_leases: Vec::new(),
                    page_ids: Vec::new(),
                    prompt_tokens: vec![10; seq_len],
                    cache_key_tokens: None,
                    cache_scope: xe_kv::CacheScope::default(),
                    multimodal: None,
                    prefilled_tokens: seq_len,
                    computed_prompt_tokens: seq_len,
                    cached_prefix_tokens: 0,
                    initial_uncached_prompt_tokens: seq_len,
                    chunk_share_ceded_tokens: 0,
                    restore_checkpoint_id: -1,
                    pending_checkpoints: Vec::new(),
                    checkpoint_alloc_stopped: false,
                    current_seq_len: seq_len,
                    last_token: 42,
                    generated_tokens: Vec::new(),
                    generated_top2: Vec::new(),
                    ngram_index: None,
                    pending_draft_tokens: vec![101, 102, 103],
                    dspark_ctx_valid: true,
                    staged_verify: None,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    target_output_len: 16,
                    reserved_pages: 8,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                    first_token_time: None,
                    last_token_time: None,
                };
                let mut evictions = 0u64;
                seq.ensure_kv_pages_with_cache(
                    seq_len,
                    16,
                    16,
                    &engine.kv_pool,
                    None,
                    &mut evictions,
                    Some(&mut engine.ledger),
                    &mut engine.shadow_page_table,
                    &mut engine.dirty_pt_slots,
                )
                .expect("seed pages");
                seqs.push(seq);
            }
            seqs
        };

    // 1. Static / incompatible policy fallback keeps full static draft width K=3 -> 2 * (1 + 3) = 8 rows.
    let wrong_model_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("wrong-model".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (incompat_policy, fallback_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(&policy_path, &wrong_model_exp);
    assert!(!incompat_policy.enabled);
    assert!(
        fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("does not match expected model"))
    );
    let pin_only_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: None,
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (pin_only_policy, pin_only_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(&policy_path, &pin_only_exp);
    assert!(!pin_only_policy.enabled);
    assert!(
        pin_only_reason
            .as_deref()
            .is_some_and(|r| r.contains("actual_wheel_sha256"))
    );
    let valid_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (missing_policy, missing_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(
            std::path::Path::new("/nonexistent/evolith_policy.json"),
            &valid_exp,
        );
    assert!(!missing_policy.enabled);
    assert!(missing_reason.is_some());

    let static_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: incompat_policy,
        ..SpeculativeConfig::default()
    };
    let mut static_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_static",
        static_spec,
        32,
        0,
    ))
    .expect("static engine");
    let mut static_active = build_two_active_seqs(&mut static_engine, 16);
    static_engine
        .stage_decode_step(1, &mut static_active, 16, 16, true)
        .expect("stage static decode");
    let mut static_slot = static_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let static_header = static_slot.header_mut().expect("hdr");
    assert_eq!(static_header.num_seqs, 2);
    assert_eq!(
        static_header.num_encoder_tokens, 8,
        "static K=3 across 2 seqs must schedule 2*(1+3)=8 verify rows"
    );

    // 2. Valid Evolith JSON policy loaded: bucket-4 cliff reduces K=3 -> K=1 -> 2 * (1 + 1) = 4 rows!
    let loaded_policy = crate::AdaptiveDraftPolicy::load_from_json_file(&policy_path, &valid_exp)
        .expect("load valid adaptive policy");
    assert!(loaded_policy.enabled);
    let adapt_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: loaded_policy.clone(),
        ..SpeculativeConfig::default()
    };
    let mut adapt_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_cliff",
        adapt_spec,
        32,
        0,
    ))
    .expect("adaptive engine");
    let mut adapt_active = build_two_active_seqs(&mut adapt_engine, 16);
    adapt_engine
        .stage_decode_step(1, &mut adapt_active, 16, 16, true)
        .expect("stage adaptive bucket-cliff decode");
    let mut cliff_slot = adapt_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let cliff_header = cliff_slot.header_mut().expect("hdr");
    assert_eq!(cliff_header.num_seqs, 2);
    assert_eq!(
        cliff_header.num_encoder_tokens, 4,
        "bucket-4 cliff must narrow draft width from 3 to 1 (2*(1+1)=4 rows)"
    );

    // 3. Under high KV (2 seqs * 64 tokens = 128 > max_decode_kv_tokens=100), adaptive bypasses to K=0 -> 2 rows!
    let high_kv_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: loaded_policy,
        ..SpeculativeConfig::default()
    };
    let mut high_kv_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_hikv",
        high_kv_spec,
        32,
        0,
    ))
    .expect("high-kv adaptive engine");
    let mut high_kv_active = build_two_active_seqs(&mut high_kv_engine, 64);
    high_kv_engine
        .stage_decode_step(1, &mut high_kv_active, 16, 16, true)
        .expect("stage high-kv bypass decode");
    let mut bypass_slot = high_kv_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let bypass_header = bypass_slot.header_mut().expect("hdr");
    assert_eq!(bypass_header.num_seqs, 2);
    assert_eq!(
        bypass_header.num_encoder_tokens, 2,
        "high-KV adaptive bypass must narrow draft width to K=0 (2 pure-decode rows)"
    );
    assert_eq!(bypass_header.is_dspark_verify, 0);

    let _ = std::fs::remove_file(&policy_path);
    let _ = std::fs::remove_file(&registry_path);
}

#[test]
fn adaptive_draft_policy_r20_step_plan_kv_unit_parity_heterogeneous_and_mixed_step() {
    let policy_path =
        std::env::temp_dir().join(format!("xe_r20_step_plan_{}.json", std::process::id()));
    let registry_path =
        std::env::temp_dir().join(format!("xe_r20_step_plan_reg_{}.json", std::process::id()));
    let r20_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let r20_wheel_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let policy_json = format!(
        r#"{{
        "schema": "evolith.adaptive_draft_policy.v1",
        "enabled": true,
        "advisory_only": false,
        "approval_id": "apr-r20-step-plan",
        "model": "qwen4-test",
        "backend": "sm120",
        "hardware": "RTX 5090",
        "tp_size": 8,
        "engine_revision": "{r20_rev}",
        "wheel_sha256": "{r20_wheel_sha}",
        "kv_bucket_unit": "per_request_mean_tokens",
        "max_draft_tokens": 3,
        "cudagraph_limit": 32,
        "graph_buckets": [1, 4, 8, 16, 32],
        "kv_ms_per_token": 0.0001,
        "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]],
        "draft_ms_curve": [[1, 0.1], [8, 0.2]],
        "table": [
            {{"batch_size": 8, "kv_bucket": 1024, "optimal_draft_width": 3}},
            {{"batch_size": 8, "kv_bucket": 8192, "optimal_draft_width": 0}}
        ]
    }}"#
    );
    std::fs::write(&policy_path, &policy_json).expect("write policy");
    let r20_digest =
        crate::compute_adaptive_draft_policy_sha256(&policy_json).expect("r20 step plan digest");
    std::fs::write(
        &registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-r20-step-plan",
                    "status": "approved",
                    "policy_sha256": "{r20_digest}",
                    "model": "qwen4-test",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 8,
                    "engine_revision": "{r20_rev}",
                    "wheel_sha256": "{r20_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            crate::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write r20 registry");
    let expectations = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(8),
        engine_revision: Some(r20_rev.to_owned()),
        wheel_sha256: Some(r20_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(r20_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let policy = crate::AdaptiveDraftPolicy::load_from_json_file(&policy_path, &expectations)
        .expect("load R20 policy");

    let build_engine_and_seqs =
        |tag: &str, seq_lens: &[usize]| -> (ServingEngine, Vec<ActiveSequence>) {
            let mut cfg = make_in_memory_engine_config(
                tag,
                SpeculativeConfig {
                    method: SpeculativeMethod::Mtp,
                    num_speculative_tokens: 3,
                    adaptive: policy.clone(),
                    ..SpeculativeConfig::default()
                },
                64,
                0,
            );
            cfg.geometry.max_seqs = 16;
            cfg.geometry.max_pages_per_seq = 1024;
            cfg.launch.num_kv_pages = 8192;
            cfg.launch.max_model_len = Some(16_384);
            let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
            let mut seqs = Vec::with_capacity(seq_lens.len());
            for (idx, &seq_len) in seq_lens.iter().enumerate() {
                let slot = engine.slot_pool.allocate().expect("slot");
                let mut seq = ActiveSequence {
                    request_id: idx + 1,
                    slot_lease: slot,
                    prefix_lease: None,
                    kv_leases: Vec::new(),
                    page_ids: Vec::new(),
                    prompt_tokens: vec![7; seq_len],
                    cache_key_tokens: None,
                    cache_scope: xe_kv::CacheScope::default(),
                    multimodal: None,
                    prefilled_tokens: seq_len,
                    computed_prompt_tokens: seq_len,
                    cached_prefix_tokens: 0,
                    initial_uncached_prompt_tokens: seq_len,
                    chunk_share_ceded_tokens: 0,
                    restore_checkpoint_id: -1,
                    pending_checkpoints: Vec::new(),
                    checkpoint_alloc_stopped: false,
                    current_seq_len: seq_len,
                    last_token: 42,
                    generated_tokens: Vec::new(),
                    generated_top2: Vec::new(),
                    ngram_index: None,
                    pending_draft_tokens: vec![101, 102, 103],
                    dspark_ctx_valid: true,
                    staged_verify: None,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    target_output_len: 16,
                    reserved_pages: 600,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                    first_token_time: None,
                    last_token_time: None,
                };
                let mut evictions = 0u64;
                seq.ensure_kv_pages_with_cache(
                    seq_len,
                    16,
                    1024,
                    &engine.kv_pool,
                    None,
                    &mut evictions,
                    Some(&mut engine.ledger),
                    &mut engine.shadow_page_table,
                    &mut engine.dirty_pt_slots,
                )
                .expect("seed pages");
                seqs.push(seq);
            }
            (engine, seqs)
        };

    // 1. Exact R20 case: 8 seqs x 1024 KV = 8192 total -> per-req mean 1024 -> K=3 -> 8*(1+3)=32 verify rows!
    let (mut eng_1024, mut seqs_1024) = build_engine_and_seqs("r20_8x1024", &[1024; 8]);
    eng_1024
        .stage_decode_step(1, &mut seqs_1024, 16, 1024, true)
        .expect("stage 8x1024");
    let mut slot_1024 = eng_1024.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_1024 = slot_1024.header_mut().expect("hdr");
    assert_eq!(hdr_1024.num_seqs, 8);
    assert_eq!(
        hdr_1024.num_encoder_tokens, 32,
        "R20: 8 seqs x 1024 KV must select K=3 -> 8*(1+3)=32 verify rows (matching Evolith lookup(8, 1024)=3)"
    );

    // 2. High-KV case: 8 seqs x 8192 KV = 65536 total -> per-req mean 8192 -> K=0 -> 8 pure-decode rows!
    let (mut eng_8192, mut seqs_8192) = build_engine_and_seqs("r20_8x8192", &[8192; 8]);
    eng_8192
        .stage_decode_step(1, &mut seqs_8192, 16, 1024, true)
        .expect("stage 8x8192");
    let mut slot_8192 = eng_8192.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_8192 = slot_8192.header_mut().expect("hdr");
    assert_eq!(hdr_8192.num_seqs, 8);
    assert_eq!(
        hdr_8192.num_encoder_tokens, 8,
        "R20: 8 seqs x 8192 KV must select K=0 -> 8 pure-decode rows"
    );

    // 3. Heterogeneous contexts: 7x512 + 1x4096 = 7680 total -> mean 960 <= 1024 -> K=3 -> 32 verify rows!
    let (mut eng_het, mut seqs_het) =
        build_engine_and_seqs("r20_het", &[512, 512, 512, 512, 512, 512, 512, 4096]);
    eng_het
        .stage_decode_step(1, &mut seqs_het, 16, 1024, true)
        .expect("stage heterogeneous");
    let mut slot_het = eng_het.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_het = slot_het.header_mut().expect("hdr");
    assert_eq!(hdr_het.num_seqs, 8);
    assert_eq!(
        hdr_het.num_encoder_tokens, 32,
        "R20 heterogeneous 7x512 + 1x4096 (mean 960) must select K=3 -> 32 verify rows"
    );

    // 4. Mixed-step fallback: even at 8x8192 KV where decode table selects K=0, mixed step falls back to static K=3.
    let spec_cfg = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: policy,
        ..SpeculativeConfig::default()
    };
    assert_eq!(
        spec_cfg.effective_num_tokens_for_step(8, 8 * 8192, false),
        0
    );
    assert_eq!(spec_cfg.effective_num_tokens_for_step(8, 8 * 8192, true), 3);

    let _ = std::fs::remove_file(&policy_path);
    let _ = std::fs::remove_file(&registry_path);
}

#[test]
fn mixed_wall_time_is_not_double_counted() {
    let m = OnlineMetrics::default();
    for (prefill_requests, decode_requests, step_wall_us) in [(1, 0, 31), (0, 2, 47), (1, 2, 61)] {
        m.record_step_workload(StepWorkload {
            prefill_requests,
            decode_requests,
            step_wall_us,
            is_mixed: prefill_requests > 0 && decode_requests > 0,
            ..Default::default()
        });
    }
    assert_eq!(m.prefill_only_micros.load(Ordering::Relaxed), 31);
    assert_eq!(m.decode_only_micros.load(Ordering::Relaxed), 47);
    assert_eq!(m.mixed_step_micros.load(Ordering::Relaxed), 61);
    assert_eq!(m.step_duration_micros.load(Ordering::Relaxed), 139);
}

#[test]
fn first_token_split_preserves_initial_admission_and_excludes_unmeasured_waits() {
    let metrics = OnlineMetrics::default();
    let permit = Instant::now();
    let start = permit + std::time::Duration::from_nanos(2_700);
    let end = start + std::time::Duration::from_nanos(3_800);
    let mut token = FirstToken::Waiting;
    token.schedule(start);
    token.schedule(end);
    token.observe(&metrics, permit, end);
    token.schedule(end);
    token.observe(&metrics, permit, end);
    FirstToken::Waiting.observe(&metrics, permit, end);
    FirstToken::Scheduled(end).observe(&metrics, permit, start);
    FirstToken::Scheduled(permit).observe(&metrics, start, end);
    assert_eq!(metrics.first_token_splits.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.first_schedule_wait_us.load(Ordering::Relaxed), 2);
    assert_eq!(
        metrics.schedule_to_first_token_us.load(Ordering::Relaxed),
        4
    );
}

#[test]
fn mixed_step_with_stochastic_seq_suppresses_multi_row_drafts_and_aligns_sampling_params() {
    let make_decode_seq = |engine: &mut ServingEngine,
                           request_id: usize,
                           sampling: SamplingParams,
                           drafts: Vec<i32>|
     -> ActiveSequence {
        let now = Instant::now();
        let slot_lease = engine.slot_pool.allocate().expect("slot");
        let kv_lease = engine.kv_pool.allocate(2).expect("kv pages");
        let page_ids = kv_lease.ids().to_vec();
        engine
            .ledger
            .sync_allocate_private(request_id as u64, &page_ids)
            .expect("ledger private");
        ActiveSequence {
            request_id,
            slot_lease,
            prefix_lease: None,
            kv_leases: vec![kv_lease],
            page_ids,
            prompt_tokens: vec![7; 8],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            prefilled_tokens: 8,
            computed_prompt_tokens: 8,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 8,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 8,
            last_token: 42,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: drafts,
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling,
            constraint: None,
            target_output_len: 16,
            reserved_pages: 2,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        }
    };

    for prefill_len in [4usize, 1usize] {
        let spec = SpeculativeConfig {
            method: SpeculativeMethod::Dspark,
            num_speculative_tokens: 5,
            allow_stochastic_verify: true,
            ..SpeculativeConfig::default()
        };
        let mut engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
            &format!("mixed_stoch_{prefill_len}"),
            spec,
            32,
            0,
        ))
        .expect("engine");
        let greedy_a = make_decode_seq(
            &mut engine,
            1,
            SamplingParams {
                temperature: 0.0,
                seed: 11,
                ..SamplingParams::default()
            },
            vec![101, 102],
        );
        let stoch_b = make_decode_seq(
            &mut engine,
            2,
            SamplingParams {
                temperature: 0.7,
                top_p: 0.95,
                top_k: 40,
                seed: 22,
                ..SamplingParams::default()
            },
            Vec::new(),
        );
        let mut active = vec![greedy_a, stoch_b];
        let mut slot_to_active = vec![usize::MAX; 32];
        for (idx, seq) in active.iter().enumerate() {
            slot_to_active[seq.slot_lease.id() as usize] = idx;
        }
        let now = Instant::now();
        let mut waiting = VecDeque::from([PendingRequest {
            request_id: 3,
            prompt_tokens: vec![9; prefill_len],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 8,
            sampling: SamplingParams {
                temperature: 0.4,
                top_p: 0.85,
                top_k: 10,
                seed: 33,
                ..SamplingParams::default()
            },
            constraint: None,
            permit_time: now,
            submit_time: now,
        }]);
        engine
            .stage_mixed_step(1, 64, &mut active, &mut slot_to_active, &mut waiting, now)
            .expect("stage mixed step");
        let mut plan = engine.coordinator.plan_slot_mut(1).expect("slot 1");
        let (num_seqs, num_sample_rows, num_decoder_rows, flags, is_dspark_verify) = {
            let hdr = plan.header_mut().expect("hdr");
            (
                hdr.num_seqs,
                hdr.num_sample_rows,
                hdr.num_decoder_rows,
                hdr.flags,
                hdr.is_dspark_verify,
            )
        };
        assert_eq!(num_seqs, 3);
        assert_eq!(num_sample_rows, 3);
        assert_eq!(num_decoder_rows, (2 + prefill_len) as u32);
        assert_ne!(flags & xe_wire::STEP_FLAG_SAMPLING, 0);
        assert_eq!(is_dspark_verify, 1);
        assert_eq!(
            &plan.query_start_loc_mut().expect("qsl")[..4],
            &[0, 1, 2, (2 + prefill_len) as i32]
        );
        assert_eq!(
            &plan.sample_row_indices_mut().expect("srows")[..3],
            &[0, 1, (1 + prefill_len) as i32]
        );
        assert_eq!(
            &plan.temperatures_mut().expect("temps")[..3],
            &[0.0f32, 0.7f32, 0.4f32]
        );
        assert_eq!(
            &plan.top_p_mut().expect("top_p")[..3],
            &[1.0f32, 0.95f32, 0.85f32]
        );
        assert_eq!(&plan.top_k_mut().expect("top_k")[..3], &[0, 40, 10]);
        assert_eq!(active[0].staged_verify, Some((8, 0)));
        assert_eq!(active[1].staged_verify, Some((8, 0)));
    }

    // Pure-greedy mixed batches must still preserve greedy multi-row drafts.
    let spec_greedy = SpeculativeConfig {
        method: SpeculativeMethod::Dspark,
        num_speculative_tokens: 5,
        allow_stochastic_verify: true,
        ..SpeculativeConfig::default()
    };
    let mut engine_g = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "mixed_pure_greedy",
        spec_greedy,
        32,
        0,
    ))
    .expect("engine");
    let greedy_a = make_decode_seq(&mut engine_g, 1, SamplingParams::default(), vec![101, 102]);
    let mut active_g = vec![greedy_a];
    let mut slot_to_active_g = vec![usize::MAX; 32];
    slot_to_active_g[active_g[0].slot_lease.id() as usize] = 0;
    let now = Instant::now();
    let mut waiting_g = VecDeque::from([PendingRequest {
        request_id: 2,
        prompt_tokens: vec![9; 4],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 8,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    }]);
    engine_g
        .stage_mixed_step(
            1,
            64,
            &mut active_g,
            &mut slot_to_active_g,
            &mut waiting_g,
            now,
        )
        .expect("stage pure greedy mixed step");
    let mut plan_g = engine_g.coordinator.plan_slot_mut(1).expect("slot 1");
    let flags_g = plan_g.header_mut().expect("hdr").flags;
    assert_eq!(flags_g & xe_wire::STEP_FLAG_SAMPLING, 0);
    assert_eq!(&plan_g.query_start_loc_mut().expect("qsl")[..3], &[0, 3, 7]);
    assert_eq!(active_g[0].staged_verify, Some((8, 2)));
}

#[test]
fn fusion_window_keeps_decode_running_until_wait_deadline() {
    let mut engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "fusion_window",
        SpeculativeConfig::default(),
        32,
        0,
    ))
    .expect("engine");
    let mut policy = engine.prefill_scheduling_policy();
    policy.fused_prefill_window_us = 500;
    engine.set_prefill_scheduling_policy(policy);
    engine.set_max_prefill_coalesce_wait_ms(3);
    let now = Instant::now();
    let request = |request_id| PendingRequest {
        request_id,
        prompt_tokens: vec![9; 4],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 8,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };
    let mut active = Vec::new();
    let mut slots = vec![usize::MAX; 32];
    let mut waiting = VecDeque::from([request(1)]);
    let idle = engine
        .stage_mixed_step(1, 64, &mut active, &mut slots, &mut waiting, now)
        .expect("idle");
    assert!(matches!(
        idle,
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: false,
            ..
        }
    ));
    assert!(waiting.is_empty());
    active[0].last_token = 42;
    let before = active[0].current_seq_len;
    waiting.push_back(request(2));
    let delayed = engine
        .stage_mixed_step(
            2,
            64,
            &mut active,
            &mut slots,
            &mut waiting,
            now + std::time::Duration::from_micros(2999),
        )
        .expect("decode");
    assert!(matches!(delayed, MixedStepOutcome::PureDecodeFallback));
    assert_eq!(waiting.len(), 1);
    assert_eq!(active[0].current_seq_len, before + 1);
    let mixed = engine
        .stage_mixed_step(
            3,
            64,
            &mut active,
            &mut slots,
            &mut waiting,
            now + std::time::Duration::from_millis(3),
        )
        .expect("deadline");
    assert!(matches!(
        mixed,
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: true,
            ..
        }
    ));
    assert!(waiting.is_empty());
    assert_eq!(active.len(), 2);
    assert_eq!(active[0].current_seq_len, before + 2);
}

#[test]
fn shared_l2_only_promotes_confirmed_prefix_and_releases_missing_suffix() {
    for replay in [0, 1] {
        check_partial_l2_replay(replay);
    }
}

fn check_partial_l2_replay(replay: usize) {
    let cfg = make_in_memory_engine_config("restore", SpeculativeConfig::default(), 16, 0);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine
        .enable_shared_l2(xe_kv::SharedL2Config {
            backend: "xcache".to_owned(),
            segment_mb: 1,
            min_pull_tokens: 16,
            probe_on_miss: true,
            swa_skip_replay_blocks: replay,
            ..Default::default()
        })
        .expect("shared l2");
    let prompt: Vec<i32> = (100..165).collect();
    for (step, count) in [(1, 2), (2, 0), (3, 3)] {
        let mut slot = engine.coordinator.result_slot_mut(step).expect("result");
        let receipt = &mut slot.outputs_mut().expect("outputs")[0];
        receipt.req_slot = 0;
        receipt.num_accepted = 1;
        receipt.accepted_tokens[0] = count;
        let hdr = slot.header_mut().expect("header");
        hdr.num_seq_results = 1;
        hdr.status_code = 0;
        hdr.completed_step_id.store(step, Ordering::Release);
        let st = engine.coordinator.arena().worker_state(0).expect("rank");
        st.ready_step_id.store(step, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("done");
        let result = engine.pull_shared_l2_prefix_into_hbm(step as usize, &prompt);
        std::fs::remove_file(engine.shared_l2_manifest_path("pull", step)).expect("manifest");
        if step == 3 {
            assert!(
                result
                    .expect_err("oversized receipt")
                    .to_string()
                    .contains("malformed")
            );
        } else {
            assert_eq!(result.expect("pull"), count as usize);
            assert_eq!(
                engine
                    .pull_shared_l2_prefix_into_hbm(step as usize, &prompt)
                    .expect("already probed"),
                0
            );
        }
        let tree = engine.prefix_tree.as_ref().expect("apc");
        let (_, cached, extra, _) =
            crate::serving::peek_request_admission(&prompt, 1, 16, &engine.kv_pool, Some(tree));
        assert_eq!((cached, extra), ((2 - replay) * 16, 3 + replay));
        let lease = tree.match_prefix_bounded(&prompt, 4);
        assert_eq!(lease.matched_tokens() as usize, cached);
        assert_eq!(lease.block_ids().len(), 2 - replay);
        assert_eq!(tree.evictable_kv_pages(), replay);
        drop(lease);
        assert_eq!(tree.evictable_kv_pages(), 2);
        assert_eq!(engine.kv_pool.available(), 14);
        assert_eq!(engine.ledger_counts().private, 0);
        assert_eq!(engine.ledger_counts().shared, 2);
    }
    let counters = &engine.restore_metrics.shared_l2;
    assert_eq!(counters.calls.load(Ordering::Relaxed), 3);
    assert_eq!(counters.requested_blocks.load(Ordering::Relaxed), 8);
    assert_eq!(counters.confirmed_blocks.load(Ordering::Relaxed), 2);
    assert_eq!(counters.errors.load(Ordering::Relaxed), 1);
    assert_eq!(engine.shared_l2_stats().expect("l2").pull_hits_tokens, 32);
}

#[test]
fn multi_tenant_cache_scope_isolates_apc_and_shared_l2_and_fails_closed() {
    let cfg = make_in_memory_engine_config("mt-scope", SpeculativeConfig::default(), 16, 0);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine.set_multi_tenant_isolation(true);
    engine
        .enable_shared_l2(xe_kv::SharedL2Config {
            backend: "xcache".to_owned(),
            segment_mb: 1,
            min_pull_tokens: 16,
            probe_on_miss: true,
            swa_skip_replay_blocks: 0,
            multi_tenant: true,
            ..Default::default()
        })
        .expect("shared l2");

    let scope_a =
        xe_kv::CacheScope::for_tenant("tenant-a", "model-1", "", "bf16:p16", "tp1").expect("a");
    let scope_b =
        xe_kv::CacheScope::for_tenant("tenant-b", "model-1", "", "bf16:p16", "tp1").expect("b");
    let prompt: Vec<i32> = (200..265).collect();

    // Fail closed: multi-tenant mode forbids default namespace 0 on both Shared L2 pull and put.
    assert!(
        engine
            .pull_shared_l2_prefix_into_hbm_scoped(1, xe_kv::CacheScope::default(), &prompt)
            .expect_err("default pull forbidden")
            .to_string()
            .contains("default namespace 0")
    );
    assert!(
        engine
            .publish_shared_l2_blocks(&[(0, [1u8; 32], 0)])
            .expect_err("default put forbidden")
            .to_string()
            .contains("default namespace 0")
    );

    // Stage a 2-block Shared L2 pull receipt for Tenant A and inspect the emitted manifest.
    let mut slot = engine.coordinator.result_slot_mut(1).expect("result");
    let receipt = &mut slot.outputs_mut().expect("outputs")[0];
    receipt.req_slot = 0;
    receipt.num_accepted = 1;
    receipt.accepted_tokens[0] = 2;
    let hdr = slot.header_mut().expect("header");
    hdr.num_seq_results = 1;
    hdr.status_code = 0;
    hdr.completed_step_id.store(1, Ordering::Release);
    let st = engine.coordinator.arena().worker_state(0).expect("rank");
    st.ready_step_id.store(1, Ordering::Release);
    st.status_code
        .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
    engine.coordinator.signal_rank_done(0).expect("done");

    let pulled = engine
        .pull_shared_l2_prefix_into_hbm_scoped(10, scope_a, &prompt)
        .expect("tenant a pull");
    assert_eq!(pulled, 2);

    let manifest_path = engine.shared_l2_manifest_path("pull", 1);
    let manifest = std::fs::read_to_string(&manifest_path).expect("read manifest");
    std::fs::remove_file(&manifest_path).expect("cleanup manifest");
    assert!(
        manifest.contains(&format!("\"namespace_id\":{}", scope_a.namespace_id())),
        "manifest missing tenant A namespace_id: {manifest}"
    );
    assert!(
        manifest.contains(&format!(
            "\"namespaces\":[{},{}]",
            scope_a.namespace_id(),
            scope_a.namespace_id()
        )) || manifest.contains(&format!(
            "\"namespaces\":[{},{},{},{}]",
            scope_a.namespace_id(),
            scope_a.namespace_id(),
            scope_a.namespace_id(),
            scope_a.namespace_id()
        )),
        "manifest missing per-block namespaces: {manifest}"
    );

    // Tenant A now hits 2 blocks (32 tokens) in local HBM APC; Tenant B and default scope miss completely!
    let tree = engine.prefix_tree.as_ref().expect("apc");
    assert_eq!(tree.peek_prefix_bounded_scoped(scope_a, &prompt, 4), (2, 2));
    assert_eq!(tree.peek_prefix_bounded_scoped(scope_b, &prompt, 4), (0, 0));
    assert_eq!(tree.peek_prefix_bounded(&prompt, 4), (0, 0));

    // Also verify ServeLoopHandle rejects default scope in multi-tenant mode before queueing.
    let handle = spawn_with_state(
        engine,
        OnlineConfig {
            eos_token_ids: vec![2],
            max_waiting_requests: 8,
        },
        Arc::new(AtomicU8::new(EngineState::Ready as u8)),
    );
    let err = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![1, 2, 3],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(|_| {}),
        })
        .expect_err("default scope must be rejected");
    assert!(
        matches!(err, SubmitError::InvalidDemand(ref msg) if msg.contains("non-default cache scope")),
        "unexpected error: {err:?}"
    );
    handle.shutdown();
    assert!(handle.join(Duration::from_secs(5)));
}

#[test]
fn multi_tenant_isolation_rejects_unscoped_offline_driver_and_dram_without_shared_l2() {
    let cfg = make_in_memory_engine_config("mt-nol2", SpeculativeConfig::default(), 16, 0);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine.set_multi_tenant_isolation(true);

    // Offline generate_greedy and benchmark paths build default-scoped PendingRequests and
    // must fail closed even when Shared L2 is disabled.
    let err = engine
        .generate_greedy(&[vec![1, 2, 3, 4]], 1)
        .expect_err("generate_greedy must reject default scope in multi-tenant mode");
    assert!(
        err.to_string().contains("non-default cache scope"),
        "unexpected error: {err}"
    );
    let bench_err = engine
        .run_benchmark_tier(&BenchmarkTierSpec {
            label: "mt-nol2".to_owned(),
            concurrency: 1,
            num_prompts: 1,
            input_len: 4,
            output_len: 1,
        })
        .expect_err("run_benchmark_tier must reject default scope in multi-tenant mode");
    assert!(
        bench_err.to_string().contains("non-default cache scope"),
        "unexpected error: {bench_err}"
    );
    let dram_err = engine
        .reload_dram_prefix_into_hbm_scoped(xe_kv::CacheScope::default(), &[1, 2, 3, 4])
        .expect_err("dram reload must reject default scope in multi-tenant mode");
    assert!(
        dram_err.to_string().contains("default namespace 0"),
        "unexpected error: {dram_err}"
    );
}

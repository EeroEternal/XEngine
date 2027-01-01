use super::*;

#[test]
fn provenance_collects_xengine_env_overrides_and_redacts_secrets() {
    let overrides = collect_xengine_env_overrides([
        ("PATH", "/usr/bin"),
        ("XENGINE_P2P_MODE", "auto"),
        ("XENGINE_NUM_SPEC_TOKENS", "5"),
        ("XENGINE_REQUIRE_SM120_EXP", "1"),
        ("XENGINE_API_KEY", "sk-live-secret"),
        ("XENGINE_SECRET_KEY", "sk-secondary"),
        ("XENGINE_PASSWORD", "pw-123"),
        ("XENGINE_CUSTOM_TOKEN", "tok-123"),
    ]);
    assert_eq!(overrides.len(), 7);
    assert_eq!(
        overrides.get("XENGINE_P2P_MODE").map(String::as_str),
        Some("auto")
    );
    assert_eq!(
        overrides.get("XENGINE_NUM_SPEC_TOKENS").map(String::as_str),
        Some("5")
    );
    for secret_key in [
        "XENGINE_API_KEY",
        "XENGINE_SECRET_KEY",
        "XENGINE_PASSWORD",
        "XENGINE_CUSTOM_TOKEN",
    ] {
        assert_eq!(
            overrides.get(secret_key).map(String::as_str),
            Some("[REDACTED]"),
            "{secret_key} must be redacted"
        );
    }

    let prov = BenchmarkProvenance {
        git_commit: "deadbeef".to_owned(),
        nvidia_driver_version: "595.99.02".to_owned(),
        gpu_graphics_clocks_mhz: vec![2400],
        gpu_mem_clocks_mhz: vec![14000],
        seed: 42,
        repeats: 3,
        warmup_prompts: 16,
        max_step_tokens: 4096,
        max_prefill_chunk: 2048,
        env_overrides: overrides,
    };
    let json = prov.to_json();
    assert!(json.contains("\"env_overrides\": {"));
    assert!(json.contains("\"XENGINE_P2P_MODE\": \"auto\""));
    assert!(json.contains("\"XENGINE_API_KEY\": \"[REDACTED]\""));
    assert!(!json.contains("sk-live-secret"));
}

#[test]
fn verify_respects_runner_up_and_sampler_requirements() {
    for allow_stochastic_verify in [false, true] {
        let config = SpeculativeConfig {
            method: SpeculativeMethod::Mtp,
            num_speculative_tokens: 3,
            allow_stochastic_verify,
            ..SpeculativeConfig::default()
        };
        for temperature in [0.0, 0.7] {
            let eligible = temperature == 0.0 || allow_stochastic_verify;
            let mut params = SamplingParams {
                temperature,
                logprobs: true,
                top_logprobs: 1,
                ..SamplingParams::default()
            };
            assert_eq!(params.permits_verify(&config, false), eligible);
            assert!(!params.permits_verify(&config, true));
            params.top_logprobs = 2;
            assert!(!params.permits_verify(&config, false));
            params.logprobs = false;
            assert_eq!(params.permits_verify(&config, false), eligible);
            params.frequency_penalty = 0.25;
            assert!(!params.permits_verify(&config, false));
        }
    }
}

#[test]
fn sampling_params_step_seed_is_deterministic_and_suppresses_spec_drafts() {
    let greedy = SamplingParams::default();
    assert!(!greedy.is_stochastic());
    let stochastic = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 40,
        seed: 42,
        ..SamplingParams::default()
    };
    assert!(stochastic.is_stochastic());
    assert!(!stochastic.has_penalty());
    assert!(stochastic.needs_sampler());
    let penalized_greedy = SamplingParams {
        presence_penalty: 0.5,
        ..SamplingParams::default()
    };
    assert!(!penalized_greedy.is_stochastic());
    assert!(penalized_greedy.has_penalty());
    assert!(penalized_greedy.needs_sampler());
    assert_eq!(stochastic.step_seed(0), stochastic.step_seed(0));
    assert_ne!(stochastic.step_seed(0), stochastic.step_seed(1));
    assert_ne!(stochastic.step_seed(1), stochastic.step_seed(2));

    let slot_pool = SlotPool::new(2);
    let now = Instant::now();
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![1, 2, 3],
        prefilled_tokens: 3,
        computed_prompt_tokens: 3,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 3,
        last_token: 3,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: vec![10, 11],
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: stochastic,
        constraint: None,
        target_output_len: 8,
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };
    let spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        ..SpeculativeConfig::default()
    };
    seq.refresh_draft_tokens(&[100, 101, 102], &spec);
    assert!(
        seq.pending_draft_tokens.is_empty(),
        "stochastic requests must suppress speculative draft submission when disabled"
    );

    let spec_stochastic = SpeculativeConfig {
        allow_stochastic_verify: true,
        ..spec.clone()
    };
    seq.refresh_draft_tokens(&[100, 101, 102], &spec_stochastic);
    assert_eq!(
        seq.pending_draft_tokens,
        vec![100, 101, 102],
        "stochastic requests without penalties/constraints must preserve drafts when enabled"
    );
    seq.sampling.presence_penalty = 0.5;
    seq.refresh_draft_tokens(&[100, 101, 102], &spec_stochastic);
    assert!(
        seq.pending_draft_tokens.is_empty(),
        "penalties must still suppress speculative draft submission"
    );

    seq.sampling = greedy;
    seq.refresh_draft_tokens(&[100, 101, 102], &spec);
    assert_eq!(seq.pending_draft_tokens, vec![100, 101, 102]);

    // `-2` device-resident draft sentinel is preserved while `-1` padding is filtered out
    seq.refresh_draft_tokens(&[-2, -2, -1], &spec);
    assert_eq!(seq.pending_draft_tokens, vec![-2, -2]);
    seq.sampling.logprobs = true;
    seq.sampling.top_logprobs = 2;
    seq.refresh_draft_tokens(&[100, 101], &spec_stochastic);
    assert!(seq.pending_draft_tokens.is_empty());

    // Stochastic verify batch cap: 0 = unlimited; > 0 caps only when any_sampling == true.
    let max_b = crate::coordinator::ASCEND_QWEN4_STOCHASTIC_VERIFY_MAX_BATCH_SIZE;
    assert!(!spec_stochastic.is_stochastic_verify_batch_bypassed(max_b + 1, true));
    let spec_capped = SpeculativeConfig {
        stochastic_max_spec_batch_size: max_b,
        ..spec_stochastic.clone()
    };
    assert!(spec_capped.is_stochastic_verify_batch_bypassed(max_b + 1, true));
    assert!(!spec_capped.is_stochastic_verify_batch_bypassed(max_b, true));
    assert!(!spec_capped.is_stochastic_verify_batch_bypassed(1, true));
    assert!(
        !spec_capped.is_stochastic_verify_batch_bypassed(max_b + 1, false),
        "greedy-only batches must never hit the stochastic batch bypass"
    );
    assert!(!spec.is_stochastic_verify_batch_bypassed(max_b + 1, true));
}

#[test]
fn srpt_prefers_shorter_and_apc_hit_requests_over_cold_long_prompt() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
    let tree = PrefixTree::with_pages_per_node(16, 1).expect("prefix tree");

    // Populate APC with a 48-token prefix (3 blocks of 16).
    let shared_prefix: Vec<i32> = (100..148).collect();
    let leases: Vec<BlockLease> = (0..3).map(|_| kv_pool.allocate(1).expect("page")).collect();
    let empty_lease = tree.match_prefix(&shared_prefix);
    let _pinned = tree
        .extend_prefix(empty_lease, &shared_prefix, leases)
        .expect("extend prefix");

    let now = Instant::now();
    // Request 1: cold 64-token prompt (64 uncached).
    let cold_long = PendingRequest {
        request_id: 1,
        prompt_tokens: (1..=64).collect(),
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };
    // Request 2: cold 32-token prompt (32 uncached).
    let cold_mid = PendingRequest {
        request_id: 2,
        prompt_tokens: (1000..1032).collect(),
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };
    // Request 3: 56-token prompt hitting 48 cached tokens -> only 8 uncached tokens!
    let mut apc_hit_prompt = shared_prefix.clone();
    apc_hit_prompt.extend(500..508);
    let apc_hit = PendingRequest {
        request_id: 3,
        prompt_tokens: apc_hit_prompt,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };

    let waiting = VecDeque::from([cold_long, cold_mid, apc_hit]);
    let policy = PrefillSchedulingPolicy::default();

    // SRPT must pick request 3 (index 2, 8 uncached tokens) even though its raw prompt (56)
    // is longer than request 2 (32).
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("candidate");
    assert_eq!(sel.index, 2);
    assert_eq!(sel.cached_tokens, 48);

    // FIFO policy still picks index 0.
    let sel_fifo = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
        0,
        1,
        PrefillSchedulingPolicy::fifo(),
        false,
        now,
        None,
    )
    .expect("fifo candidate");
    assert_eq!(sel_fifo.index, 0);
}

#[test]
fn srpt_tie_breaks_equal_uncached_lengths_in_fifo_order() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
    let t0 = Instant::now();
    let t1 = t0 + std::time::Duration::from_millis(5);
    let waiting = VecDeque::from([
        PendingRequest {
            request_id: 10,
            prompt_tokens: vec![1; 32],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0,
            submit_time: t0,
        },
        PendingRequest {
            request_id: 11,
            prompt_tokens: vec![2; 32],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t1,
            submit_time: t1,
        },
    ]);
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        None,
        4,
        16,
        0,
        1,
        PrefillSchedulingPolicy::default(),
        false,
        t1,
        None,
    )
    .expect("candidate");
    assert_eq!(sel.index, 0);
}

#[test]
fn starvation_cap_promotes_aged_request_and_holds_kv_until_it_fits() {
    let slot_pool = SlotPool::new(4);
    let now = Instant::now();
    let aged_submit = now - std::time::Duration::from_secs(65);
    let waiting = VecDeque::from([
        // Aged long request: needs 4 pages (64 tokens / 16).
        PendingRequest {
            request_id: 1,
            prompt_tokens: vec![1; 64],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: aged_submit,
            submit_time: aged_submit,
        },
        // Fresh short request: needs 1 page (8 tokens / 16).
        PendingRequest {
            request_id: 2,
            prompt_tokens: vec![2; 8],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
    ]);
    let policy = PrefillSchedulingPolicy {
        srpt_enabled: true,
        starvation_cap_ms: 60_000,
        ..PrefillSchedulingPolicy::default()
    };

    // Case A: KV pool has 8 pages -> aged request fits and preempts the shorter request.
    let kv_plenty = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_plenty,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("starved candidate");
    assert_eq!(sel.index, 0, "aged request must preempt SRPT");

    // Case B: KV pool has only 2 pages -> aged request (needs 4) cannot fit yet.
    // Admission must hold (return None) rather than letting the short request starve it further.
    let kv_tight = BlockPool::new(CacheGroupKind::GlobalAndIndex, 2);
    let held = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    );
    assert!(
        held.is_none(),
        "must hold admission while starved request waits for KV pages to drain"
    );

    // Case C: If the long request is NOT starved yet, the shorter request that fits in 2 pages
    // can bypass KV head-of-line blocking.
    let mut fresh_waiting = waiting;
    fresh_waiting[0].submit_time = now;
    let bypass = select_next_waiting_candidate(
        &[],
        &fresh_waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("short request bypass");
    assert_eq!(bypass.index, 1);

    // Case D: 10% Loading Area reserve (e.g., 2 pages reserved out of 2 free pages) prevents
    // regular admission from consuming the DRAM reload reserve.
    let blocked_by_loading_area = select_next_waiting_candidate(
        &[],
        &fresh_waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        2,
        1,
        policy,
        false,
        now,
        None,
    );
    assert!(
        blocked_by_loading_area.is_none(),
        "regular admission must never consume the reserved HBM Loading Area"
    );
}

#[test]
fn dynamic_mixed_step_budget_ramps_linearly_between_backlog_thresholds() {
    let policy = PrefillSchedulingPolicy {
        srpt_enabled: true,
        starvation_cap_ms: 60_000,
        dynamic_budget_enabled: true,
        backlog_low_tokens: 2000,
        backlog_high_tokens: 10000,
        max_consecutive_prefills: 1,
        ..PrefillSchedulingPolicy::default()
    };
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 0, policy),
        2048
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 2000, policy),
        2048
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 6000, policy),
        3072
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 10000, policy),
        4096
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 50000, policy),
        4096
    );

    let fixed = PrefillSchedulingPolicy::fifo();
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 50000, fixed),
        2048
    );
}

#[test]
fn ordered_partial_prefill_indices_uses_srpt_with_starvation_promotion() {
    let slot_pool = SlotPool::new(4);
    let now = Instant::now();
    let mk_seq =
        |request_id: usize, prompt_len: usize, prefilled: usize, submit: Instant| ActiveSequence {
            request_id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled,
            last_token: 1,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 4,
            reserved_pages: 1,
            permit_time: submit,
            submit_time: submit,
            first_token_time: None,
            last_token_time: None,
        };
    let active = vec![
        mk_seq(1, 1000, 100, now), // 900 remaining
        mk_seq(2, 500, 300, now),  // 200 remaining
        mk_seq(3, 4000, 100, now - std::time::Duration::from_secs(70)), // 3900 remaining, STARVED
        mk_seq(4, 128, 128, now),  // prompt-complete (excluded)
    ];
    let order = ordered_partial_prefill_indices(&active, PrefillSchedulingPolicy::default(), now);
    assert_eq!(order, vec![2, 1, 0]);
}

#[test]
fn kpool_chunk_align_keeps_non_final_chunks_multiple_of_4_and_allows_unaligned_tail() {
    // Non-final chunk with odd mixed budget (19 tokens) rounds down to 16 (multiple of 4).
    assert_eq!(
        prefill_chunk_range_aligned(50, 0, 19, 2048, 4),
        Some((0, 16))
    );
    // Subsequent chunk with budget 19 advances to 32 (still multiple of 4).
    assert_eq!(
        prefill_chunk_range_aligned(50, 16, 19, 2048, 4),
        Some((16, 32))
    );
    // Final chunk reaches prompt_len=50 exactly even though 50 % 4 != 0.
    assert_eq!(
        prefill_chunk_range_aligned(50, 32, 19, 2048, 4),
        Some((32, 50))
    );
    // Tiny leftover mixed budget (< 4) for a non-final chunk defers rather than splitting a kpool group.
    assert_eq!(prefill_chunk_range_aligned(50, 16, 3, 2048, 4), None);
}

#[test]
fn pp_1f1b_cohorts_ready_requires_four_prompt_complete_sequences_with_headroom() {
    let slot_pool = SlotPool::new(8);
    let now = std::time::Instant::now();
    let mk =
        |prompt_len: usize, prefilled: usize, generated: usize, target_out: usize| ActiveSequence {
            request_id: 1,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled + generated,
            last_token: 1,
            generated_tokens: vec![2; generated],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: target_out,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };

    let ready = vec![
        mk(16, 16, 0, 4),
        mk(16, 16, 1, 4),
        mk(16, 16, 2, 4),
        mk(16, 16, 0, 4),
    ];
    assert!(pp_1f1b_cohorts_ready(&ready, 2, 128, false));
    assert!(pp_1f1b_cohorts_ready(&ready, 2, 128, true));
    assert!(!pp_1f1b_cohorts_ready(&ready[..3], 2, 128, false));

    let near_eos = vec![
        mk(16, 16, 3, 4),
        mk(16, 16, 0, 4),
        mk(16, 16, 0, 4),
        mk(16, 16, 0, 4),
    ];
    assert!(!pp_1f1b_cohorts_ready(&near_eos, 2, 128, false));
}

#[test]
fn adaptive_pure_prefill_chunk_bursts_only_without_active_decodes_and_preserves_small_caps() {
    assert_eq!(effective_prefill_chunk_cap(0, 1, 2048, 8192), 8192);
    assert_eq!(effective_prefill_chunk_cap(0, 1, 2048, 4096), 4096);
    assert_eq!(effective_prefill_chunk_cap(0, 2, 2048, 4096), 2048);
    assert_eq!(effective_prefill_chunk_cap(1, 1, 2048, 8192), 2048);
    assert_eq!(effective_prefill_chunk_cap(0, 1, 24, 8192), 24);
    assert_eq!(
        effective_prefill_chunk_cap(0, 1, usize::MAX, 8192),
        usize::MAX
    );
}

struct DummyConstraint;

impl TokenConstraint for DummyConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        if let Some(first) = bitmask.first_mut() {
            *first = 1;
        }
        true
    }

    fn advance(&mut self, _token_id: u32) {}
}

#[test]
fn decode_mask_scratch_resets_sparse_rows_and_preserves_unmasked_rows() {
    struct Declined;
    impl TokenConstraint for Declined {
        fn fill_allowed_mask(&self, bits: &mut [u32]) -> bool {
            bits.fill(u32::MAX);
            false
        }
        fn advance(&mut self, _: u32) {}
    }

    let layout = xe_shm::ShmLayout::compute(xe_wire::ShmGeometry {
        world_size: 1,
        max_seqs: 2,
        max_step_tokens: 2,
        max_decoder_rows: 2,
        max_pages_per_seq: 1,
        page_block_tokens: 64,
        spec_verify_width: 1,
    })
    .unwrap();
    let name = format!("xe_decode_mask_{}", std::process::id());
    let mut arena = xe_shm::SharedMemoryArena::create(&name, layout.total_bytes).unwrap();
    arena.unlink_now().unwrap();
    arena.initialize(&layout).unwrap();
    let mut scratch = Vec::new();
    for slot in [0, 1, 0] {
        let mut plan = arena.plan_slot_mut(&layout, slot).unwrap();
        plan.logit_mask_bits_mut().unwrap().fill(42);
        assert!(!stage_decode_mask(&mut plan, 0, &Declined, &mut scratch).unwrap());
        assert!(stage_decode_mask(&mut plan, 1, &DummyConstraint, &mut scratch).unwrap());
        let bits = plan.logit_mask_bits_mut().unwrap();
        assert!(bits[..LOGIT_MASK_WORDS].iter().all(|&b| b == 42));
        assert_eq!(bits[LOGIT_MASK_WORDS], 1);
        assert!(bits[LOGIT_MASK_WORDS + 1..].iter().all(|&b| b == 0));
    }
}

#[test]
fn token_constraint_disables_decode_overlap_and_pp_1f1b_pipelining() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let mk = |constrained: bool| ActiveSequence {
        request_id: 1,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![1; 16],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 16,
        last_token: 1,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        target_output_len: 8,
        sampling: SamplingParams::default(),
        constraint: constrained.then(|| Box::new(DummyConstraint) as Box<dyn TokenConstraint>),
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };

    let unconstrained = vec![mk(false), mk(false), mk(false), mk(false)];
    assert!(decode_continues_for_all(&unconstrained, false, 0, false));
    assert!(pp_1f1b_cohorts_ready(&unconstrained, 2, 128, false));

    let mixed_constrained = vec![mk(false), mk(true), mk(false), mk(false)];
    assert!(!decode_continues_for_all(
        &mixed_constrained,
        false,
        0,
        false
    ));
    assert!(!pp_1f1b_cohorts_ready(&mixed_constrained, 2, 128, false));
}

#[test]
fn optimistic_admission_and_lifo_decode_preemption_preserves_tokens_constraint_and_ledger_conservation()
 {
    let page_block = 16usize;
    let max_pages_per_seq = 16usize;
    let kv_capacity = 6usize;
    let dummy_page = kv_capacity as i32;

    // Conservative reserves full worst-case `(16 + 127) / 16 = 9` pages; optimistic reserves
    // only `prompt_pages + 1 headroom page = 2` pages so multiple high-max_tokens agents admit.
    assert_eq!(request_kv_admission_demand(16, 128, page_block, false), 9);
    assert_eq!(request_kv_admission_demand(16, 128, page_block, true), 2);

    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; 4 * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut slot_to_active = vec![usize::MAX; 4];
    let t0 = Instant::now();

    let mut waiting = VecDeque::from([
        PendingRequest {
            request_id: 101,
            prompt_tokens: vec![10; 16],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0,
            submit_time: t0,
        },
        PendingRequest {
            request_id: 102,
            prompt_tokens: vec![20; 16],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0 + std::time::Duration::from_millis(5),
            submit_time: t0 + std::time::Duration::from_millis(5),
        },
        PendingRequest {
            request_id: 103,
            prompt_tokens: vec![30; 16],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: Some(Box::new(DummyConstraint) as Box<dyn TokenConstraint>),
            permit_time: t0 + std::time::Duration::from_millis(10),
            submit_time: t0 + std::time::Duration::from_millis(10),
        },
    ]);

    // Conservative mode admits 0 requests into a 6-page pool; optimistic admits all 3!
    assert!(
        select_next_waiting_candidate(
            &[],
            &waiting,
            &slot_pool,
            &kv_pool,
            None,
            4,
            page_block,
            0,
            1,
            PrefillSchedulingPolicy::fifo(),
            false,
            t0,
            None,
        )
        .is_none()
    );

    let mut active = Vec::new();
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    while let Some(sel) = select_next_waiting_candidate(
        &active,
        &waiting,
        &slot_pool,
        &kv_pool,
        None,
        4,
        page_block,
        0,
        1,
        PrefillSchedulingPolicy::fifo(),
        true,
        t0,
        None,
    ) {
        let req = waiting.remove(sel.index).expect("selected waiting");
        let slot_lease = slot_pool.allocate().expect("slot");
        let slot_id = slot_lease.id() as usize;
        let mut seq = admit_request_into_sequence(
            req,
            slot_lease,
            sel.demand_pages,
            max_pages_per_seq,
            None,
            false,
            &mut queries,
            &mut hits,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("admit optimistic");
        seq.prefilled_tokens = seq.prompt_tokens.len();
        seq.current_seq_len = 32; // grew to 2 pages each -> 6 / 6 pages occupied!
        seq.generated_tokens = vec![1000 + seq.request_id as i32; 16];
        seq.last_token = *seq.generated_tokens.last().unwrap();
        seq.ensure_kv_pages_with_cache(
            seq.current_seq_len,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("allocate 2 pages");
        slot_to_active[slot_id] = active.len();
        active.push(seq);
    }

    assert_eq!(active.len(), 3);
    assert_eq!(kv_pool.available(), 0);
    ledger.verify_full_conservation().expect("ledger full");
    let counts_full = ledger.counts();
    assert_eq!((counts_full.free, counts_full.private), (0, 6));

    // All 3 sequences are at len=32 (page boundary); next decode step needs 3 extra pages.
    assert_eq!(decode_extra_kv_pages_needed(&active, page_block, 1), 3);
    // LIFO selects newest request (103, index 2).
    let victim_idx = select_preemption_victim(&active).expect("lifo victim");
    assert_eq!(active[victim_idx].request_id, 103);
    let victim_slot = active[victim_idx].slot_lease.id() as usize;

    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block,
        max_pages_per_seq,
        dummy_page,
    );
    let preempted_id = preempt_active_sequence_for_recompute(
        victim_idx,
        &mut active,
        &mut slot_to_active,
        &mut waiting,
        &mut page_table,
        Some(&mut ledger),
    )
    .expect("preempt victim");
    assert_eq!(preempted_id, 103);
    assert_eq!(active.len(), 2);
    assert_eq!(kv_pool.available(), 2);
    assert_eq!(slot_to_active[victim_slot], usize::MAX);
    assert!(
        shadow_pt[victim_slot * max_pages_per_seq..(victim_slot + 1) * max_pages_per_seq]
            .iter()
            .all(|&p| p == dummy_page)
    );
    ledger
        .verify_full_conservation()
        .expect("ledger after preempt");
    let counts_after = ledger.counts();
    assert_eq!((counts_after.free, counts_after.private), (2, 4));

    // Preempted victim sits at the front of `waiting` with original prompt + generated tokens,
    // exact remaining target_output_len (128 - 16 = 112), and intact structured constraint.
    let resumed = waiting.front().expect("requeued victim");
    assert_eq!(resumed.request_id, 103);
    assert_eq!(resumed.prompt_tokens.len(), 32);
    assert_eq!(&resumed.prompt_tokens[..16], &[30; 16]);
    assert_eq!(&resumed.prompt_tokens[16..], &[1103; 16]);
    assert_eq!(resumed.target_output_len, 112);
    assert!(
        resumed.constraint.is_some(),
        "preemption must preserve structured decoding constraint state"
    );

    // Remaining 2 sequences now fit (`decode_extra_kv_pages_needed == 2 <= kv_pool.available() == 2`).
    assert_eq!(decode_extra_kv_pages_needed(&active, page_block, 1), 2);
    // Single surviving sequence is never preempted (starvation-free progress).
    assert_eq!(select_preemption_victim(&active[..1]), None);
}

#[test]
fn admission_headroom_grows_on_preemption_and_decays_on_clean_completions() {
    let mut headroom = admission::AdmissionHeadroom::new(1, 8, 3);
    assert_eq!(headroom.current_pages(), 1);
    assert_eq!(headroom.admission_demand_pages(16, 128, 16, true), 2);
    assert_eq!(headroom.admission_demand_pages(16, 128, 16, false), 9);

    headroom.record_preemption();
    assert_eq!(headroom.current_pages(), 2);
    assert_eq!(headroom.admission_demand_pages(16, 128, 16, true), 3);

    headroom.record_preemption();
    headroom.record_preemption();
    headroom.record_preemption();
    assert_eq!(headroom.current_pages(), 8);
    assert_eq!(headroom.preemption_count(), 4);

    // 2 clean completions are not enough to decay; 3rd halves 8 -> 4.
    headroom.record_completion();
    headroom.record_completion();
    assert_eq!(headroom.current_pages(), 8);
    headroom.record_completion();
    assert_eq!(headroom.current_pages(), 4);
}

#[test]
fn snapshot_retraction_and_restore_preserves_state_and_fails_closed_on_bad_receipt() {
    use xe_wire::{
        KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_SLOT_D2H,
        KV_TRANSFER_DIR_SLOT_H2D, KV_TRANSFER_STATUS_CHECKSUM_MISMATCH, KV_TRANSFER_STATUS_OK,
        SeqStepOutput,
    };

    let page_block = 16usize;
    let max_pages_per_seq = 8usize;
    let kv_capacity = 4usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; 4 * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut active = Vec::new();
    let mut slot_to_active = vec![usize::MAX; 4];

    let slot_lease = slot_pool.allocate().expect("slot");
    let orig_admission = slot_lease.admission_id();
    let slot_idx = slot_lease.id() as usize;
    let l0 = kv_pool.allocate(1).expect("p0");
    let l1 = kv_pool.allocate(1).expect("p1");
    let p0 = l0.ids()[0];
    let p1 = l1.ids()[0];
    ledger.allocate_private_page(p0, 501).expect("alloc p0");
    ledger.allocate_private_page(p1, 501).expect("alloc p1");
    let page_ids = vec![p0, p1];
    {
        let mut pt = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty,
            page_block,
            max_pages_per_seq,
            dummy_page,
        );
        pt.write_row(slot_idx, &page_ids);
    }
    let now = Instant::now();
    active.push(ActiveSequence {
        request_id: 501,
        slot_lease,
        prefix_lease: None,
        kv_leases: vec![l0, l1],
        page_ids,
        prompt_tokens: vec![7; 16],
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
        current_seq_len: 28,
        last_token: 99,
        generated_tokens: (100..112).collect(),
        generated_top2: Vec::new(),
        pending_draft_tokens: Vec::new(),
        ngram_index: None,
        dspark_ctx_valid: false,
        staged_verify: None,
        target_output_len: 64,
        sampling: SamplingParams::default(),
        constraint: None,
        reserved_pages: 5,
        permit_time: now,
        submit_time: now,
        first_token_time: Some(now),
        last_token_time: Some(now),
    });
    slot_to_active[slot_idx] = 0;

    // 1) Decode receipts from SeqStepOutput wire structs (require exact num_accepted == 3)
    //    and verify duplicate op_index, truncated receipts, wrong direction, and wrong dram_slot fail closed.
    let truncated_wire = [SeqStepOutput {
        req_slot: 0,
        num_accepted: 1,
        accepted_tokens: [
            KV_TRANSFER_STATUS_OK,
            KV_TRANSFER_DIR_D2H,
            10,
            0,
            0,
            0,
            0,
            0,
        ],
        next_draft_tokens: [0; 8],
        accepted_logprobs_bits: [0; 8],
    }];
    assert!(admission::decode_kv_transfer_receipts(&truncated_wire).is_empty());

    let wire_outs = [SeqStepOutput {
        req_slot: 0,
        num_accepted: 3,
        accepted_tokens: [
            KV_TRANSFER_STATUS_OK,
            KV_TRANSFER_DIR_D2H,
            10,
            0,
            0,
            0,
            0,
            0,
        ],
        next_draft_tokens: [0; 8],
        accepted_logprobs_bits: [0; 8],
    }];
    let decoded = admission::decode_kv_transfer_receipts(&wire_outs);
    assert_eq!(decoded.len(), 1);
    assert!(decoded[0].is_ok());
    assert_eq!(decoded[0].dram_slot_id, 10);

    let two_ops = [
        admission::SnapshotTransferOp {
            device_id: 0,
            dram_slot_id: 10,
            direction: KV_TRANSFER_DIR_D2H,
            admission_id: 0,
        },
        admission::SnapshotTransferOp {
            device_id: 1,
            dram_slot_id: 11,
            direction: KV_TRANSFER_DIR_D2H,
            admission_id: 0,
        },
    ];
    // Duplicate op0 OK receipt MUST NOT mask missing op1.
    let dup_receipts = [
        admission::KvTransferReceipt {
            op_index: 0,
            status: KV_TRANSFER_STATUS_OK,
            direction: KV_TRANSFER_DIR_D2H,
            dram_slot_id: 10,
        },
        admission::KvTransferReceipt {
            op_index: 0,
            status: KV_TRANSFER_STATUS_OK,
            direction: KV_TRANSFER_DIR_D2H,
            dram_slot_id: 10,
        },
    ];
    assert!(!admission::all_kv_transfer_receipts_ok(
        &two_ops,
        &dup_receipts
    ));
    // Wrong direction on op1 MUST fail closed.
    let wrong_dir = [
        dup_receipts[0],
        admission::KvTransferReceipt {
            op_index: 1,
            status: KV_TRANSFER_STATUS_OK,
            direction: KV_TRANSFER_DIR_H2D,
            dram_slot_id: 11,
        },
    ];
    assert!(!admission::all_kv_transfer_receipts_ok(
        &two_ops, &wrong_dir
    ));
    // Wrong dram_slot_id on op1 MUST fail closed.
    let wrong_slot = [
        dup_receipts[0],
        admission::KvTransferReceipt {
            op_index: 1,
            status: KV_TRANSFER_STATUS_OK,
            direction: KV_TRANSFER_DIR_D2H,
            dram_slot_id: 99,
        },
    ];
    assert!(!admission::all_kv_transfer_receipts_ok(
        &two_ops,
        &wrong_slot
    ));

    // 2) Failed D2H receipt keeps active sequence untouched.
    let mut pt = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block,
        max_pages_per_seq,
        dummy_page,
    );
    let mut ctx = admission::SnapshotStateContext {
        active: &mut active,
        slot_to_active: &mut slot_to_active,
        page_table: &mut pt,
        ledger: Some(&mut ledger),
    };
    let rejected =
        admission::retract_active_sequence_to_snapshot(0, &mut ctx, vec![10, 11], Some(3), |ops| {
            assert_eq!(ops.len(), 3);
            assert_eq!(ops[2].direction, KV_TRANSFER_DIR_SLOT_D2H);
            assert_eq!(ops[2].admission_id, orig_admission);
            Ok(vec![
                admission::KvTransferReceipt {
                    op_index: 0,
                    status: KV_TRANSFER_STATUS_OK,
                    direction: KV_TRANSFER_DIR_D2H,
                    dram_slot_id: 10,
                },
                admission::KvTransferReceipt {
                    op_index: 1,
                    status: KV_TRANSFER_STATUS_CHECKSUM_MISMATCH,
                    direction: KV_TRANSFER_DIR_D2H,
                    dram_slot_id: 11,
                },
                admission::KvTransferReceipt {
                    op_index: 2,
                    status: KV_TRANSFER_STATUS_OK,
                    direction: KV_TRANSFER_DIR_SLOT_D2H,
                    dram_slot_id: 3,
                },
            ])
        })
        .expect("retract call");
    assert!(rejected.is_none());
    assert_eq!(ctx.active.len(), 1);

    // 3) All-OK D2H retracts sequence, frees HBM pages, and preserves admission_id.
    let snapshot =
        admission::retract_active_sequence_to_snapshot(0, &mut ctx, vec![10, 11], Some(3), |ops| {
            Ok(ops
                .iter()
                .enumerate()
                .map(|(idx, op)| admission::KvTransferReceipt {
                    op_index: idx as u32,
                    status: KV_TRANSFER_STATUS_OK,
                    direction: op.direction,
                    dram_slot_id: op.dram_slot_id,
                })
                .collect())
        })
        .expect("retract")
        .expect("snapshot");
    assert!(ctx.active.is_empty());
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(snapshot.required_hbm_pages(), 2);
    assert_eq!(snapshot.admission_id, orig_admission);
    ctx.ledger
        .as_ref()
        .expect("ledger")
        .verify_full_conservation()
        .expect("conservation after retract");

    // 4) Restore succeeds with zero recomputation and identical admission_id.
    let restored = admission::restore_retracted_snapshot(
        snapshot,
        1,
        page_block,
        &kv_pool,
        &slot_pool,
        &mut ctx,
        |ops| {
            assert_eq!(ops.len(), 3);
            assert_eq!(ops[0].direction, KV_TRANSFER_DIR_H2D);
            assert_eq!(ops[2].direction, KV_TRANSFER_DIR_SLOT_H2D);
            assert_eq!(ops[2].admission_id, orig_admission);
            Ok(ops
                .iter()
                .enumerate()
                .map(|(idx, op)| admission::KvTransferReceipt {
                    op_index: idx as u32,
                    status: KV_TRANSFER_STATUS_OK,
                    direction: op.direction,
                    dram_slot_id: op.dram_slot_id,
                })
                .collect())
        },
    )
    .expect("restore");
    let restored_idx = match restored {
        Ok(idx) => idx,
        Err(_) => panic!("expected zero-recompute restore to succeed"),
    };
    assert_eq!(ctx.active[restored_idx].request_id, 501);
    assert_eq!(
        ctx.active[restored_idx].slot_lease.admission_id(),
        orig_admission
    );
    assert_eq!(ctx.active[restored_idx].current_seq_len, 28);
    assert_eq!(ctx.active[restored_idx].generated_tokens.len(), 12);
    assert_eq!(ctx.active[restored_idx].prefilled_tokens, 16);
    ctx.ledger
        .as_ref()
        .expect("ledger")
        .verify_full_conservation()
        .expect("conservation after restore");

    // 5) Retract again, then corrupt H2D receipt -> fails closed into recompute PendingRequest with zero leaked leases.
    let snap2 = admission::retract_active_sequence_to_snapshot(
        restored_idx,
        &mut ctx,
        vec![20, 21],
        Some(4),
        |ops| {
            Ok(ops
                .iter()
                .enumerate()
                .map(|(idx, op)| admission::KvTransferReceipt {
                    op_index: idx as u32,
                    status: KV_TRANSFER_STATUS_OK,
                    direction: op.direction,
                    dram_slot_id: op.dram_slot_id,
                })
                .collect())
        },
    )
    .expect("retract2")
    .expect("snap2");
    let fallback = admission::restore_retracted_snapshot(
        snap2,
        1,
        page_block,
        &kv_pool,
        &slot_pool,
        &mut ctx,
        |ops| {
            Ok(ops
                .iter()
                .enumerate()
                .map(|(idx, op)| admission::KvTransferReceipt {
                    op_index: idx as u32,
                    status: if idx == 2 {
                        KV_TRANSFER_STATUS_CHECKSUM_MISMATCH
                    } else {
                        KV_TRANSFER_STATUS_OK
                    },
                    direction: op.direction,
                    dram_slot_id: op.dram_slot_id,
                })
                .collect())
        },
    )
    .expect("restore fallback");
    let pending = match fallback {
        Err(req) => req,
        Ok(_) => panic!("corrupted restore must fail closed into recompute"),
    };
    assert_eq!(pending.request_id, 501);
    assert_eq!(pending.prompt_tokens.len(), 28);
    assert_eq!(pending.target_output_len, 52);
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(slot_pool.available(), 4);
}

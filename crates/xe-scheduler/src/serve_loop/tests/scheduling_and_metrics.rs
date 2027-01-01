use super::*;

#[test]
fn test_compute_step_logprob_greedy_and_top_logprobs() {
    let t1 = 42i32;
    let z1 = 20.0f32;
    let t2 = 99i32;
    let z2 = 15.0f32;

    let lp = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 2);
    assert_eq!(lp.token, 42);
    assert!(lp.logprob < 0.0 && lp.logprob > -0.01);
    assert_eq!(lp.top_logprobs.len(), 2);
    assert_eq!(lp.top_logprobs[0].token, 42);
    assert_eq!(lp.top_logprobs[1].token, 99);
    assert!(lp.top_logprobs[0].logprob > lp.top_logprobs[1].logprob);

    // top_logprobs: 0 returns empty candidate list
    let lp0 = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 0);
    assert_eq!(lp0.top_logprobs.len(), 0);
    assert_eq!(lp0.token, 42);

    // Stochastic sampled token runner up sorting
    let lp_stoch = compute_step_logprob(t2, z2.to_bits(), t1, z1.to_bits(), 2);
    assert_eq!(lp_stoch.token, 99);
    assert!(lp_stoch.logprob < -4.5);
    // Candidate 0 should be t1 (highest probability), candidate 1 should be t2
    assert_eq!(lp_stoch.top_logprobs[0].token, 42);
    assert_eq!(lp_stoch.top_logprobs[1].token, 99);

    // [Wave29B-P2] Masked-out (-inf) runner-up must be omitted from public top_logprobs
    let lp_masked = compute_step_logprob(0, (1.0_f32).to_bits(), 1, f32::NEG_INFINITY.to_bits(), 2);
    assert_eq!(lp_masked.token, 0);
    assert_eq!(lp_masked.logprob, 0.0);
    assert_eq!(lp_masked.top_logprobs.len(), 1);
    assert_eq!(lp_masked.top_logprobs[0].token, 0);
    assert_eq!(lp_masked.top_logprobs[0].logprob, 0.0);

    // [Wave29B-P2] Finite negative runner-up logit must still return both tokens
    let lp_neg_finite = compute_step_logprob(7, (-1.5_f32).to_bits(), 11, (-3.0_f32).to_bits(), 2);
    assert_eq!(lp_neg_finite.token, 7);
    assert_eq!(lp_neg_finite.top_logprobs.len(), 2);
    assert_eq!(lp_neg_finite.top_logprobs[0].token, 7);
    assert_eq!(lp_neg_finite.top_logprobs[1].token, 11);
    assert!(lp_neg_finite.top_logprobs[0].logprob > lp_neg_finite.top_logprobs[1].logprob);
}

#[test]
fn test_pp_1f1b_cohorts_eligible_guards() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let make_seq =
        |id: usize, gen_len: usize, target_len: usize, prefilled: usize| ActiveSequence {
            request_id: id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![10, 20, 30, 40],
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled + gen_len,
            last_token: 1,
            generated_tokens: vec![1; gen_len],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: target_len,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: Some(now),
            last_token_time: Some(now),
        };

    // Fewer than 4 sequences -> ineligible
    let small = vec![
        make_seq(0, 1, 32, 4),
        make_seq(1, 1, 32, 4),
        make_seq(2, 1, 32, 4),
    ];
    assert!(!pp_1f1b_cohorts_eligible(&small, 2, 1024, 4));
    drop(small);

    // 4 prompt-complete sequences with headroom -> eligible
    let mut ready = vec![
        make_seq(0, 1, 32, 4),
        make_seq(1, 1, 32, 4),
        make_seq(2, 1, 32, 4),
        make_seq(3, 1, 32, 4),
    ];
    assert!(pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));

    // Near max_ctx margin -> ineligible
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 12, 4));

    // Partial prefill in any sequence -> ineligible
    ready[3].prefilled_tokens = 2;
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
    ready[3].prefilled_tokens = 4;

    // Cohort B nearly finished (within width of target_output_len) -> ineligible
    ready[2].generated_tokens = vec![1; 29];
    ready[3].generated_tokens = vec![1; 29];
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
}

#[test]
fn test_should_use_spec_mixed_step_guards() {
    let make_req = |id: usize, prompt_len: usize, age_ms: u64| PendingRequest {
        request_id: id,
        prompt_tokens: vec![7; prompt_len],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 128,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now() - Duration::from_millis(age_ms),
        submit_time: Instant::now() - Duration::from_millis(age_ms),
    };
    let base_gate = SpecMixedStepGate {
        spec_enabled: true,
        spec_mixed_prefill: true,
        num_spec_tokens: 3,
        decode_active_count: 62,
        total_active_count: 62,
        has_partial_prefill: false,
        max_seqs: 64,
        mixed_cap: 4096,
        max_prefill_coalesce_wait_ms: 25,
    };

    // 1. High-concurrency saturation (active=62/64, 10 queued 1K reqs, free_slots=2 <= 4):
    //    admits via mixed-step immediately even though active > 32 and waiting.len() > 4.
    let mut q = VecDeque::new();
    for i in 0..10 {
        q.push_back(make_req(i, 1280, 0));
    }
    assert!(should_use_spec_mixed_step(base_gate, &q));

    // 2. Single-slot refill (active=63/64, 1 fresh req, age=0ms): free_slots=1 == waiting.len(),
    //    so no coalesce delay is wasted.
    let mut q1 = VecDeque::new();
    q1.push_back(make_req(0, 1280, 0));
    assert!(should_use_spec_mixed_step(
        SpecMixedStepGate {
            decode_active_count: 63,
            total_active_count: 63,
            ..base_gate
        },
        &q1
    ));

    // 3. Large 32K prompt must NOT be chopped into a small 4K mixed-step chunk.
    let mut q_big = VecDeque::new();
    q_big.push_back(make_req(0, 32768, 100));
    assert!(!should_use_spec_mixed_step(base_gate, &q_big));

    // 4. Bulk burst with many free slots (active=4/64, 10 waiting): stay on full prefill step.
    assert!(!should_use_spec_mixed_step(
        SpecMixedStepGate {
            decode_active_count: 4,
            total_active_count: 4,
            ..base_gate
        },
        &q
    ));

    // 5. Partial prefill in flight -> skip mixed-step.
    assert!(!should_use_spec_mixed_step(
        SpecMixedStepGate {
            has_partial_prefill: true,
            ..base_gate
        },
        &q1
    ));
}

#[test]
fn single_dp_gap_is_bounded_by_age_and_capacity() {
    let state = IdleBurstCoalesceState {
        single_dp_gap: Duration::from_millis(4),
        short_burst: false,
        first_gap: Duration::from_millis(2),
        attention_dp_width: 1,
        max_prefill_coalesce_wait_ms: 10,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 128,
        max_step_tokens: 8192,
        active_empty: true,
        waiting_len: 3,
        front_elapsed: Some(Duration::from_millis(6)),
        last_elapsed: Some(Duration::from_millis(1)),
    };
    let wait = idle_burst_coalesce_remaining;
    let first = IdleBurstCoalesceState {
        waiting_len: 1,
        front_elapsed: Some(Duration::from_millis(1)),
        ..state
    };
    assert_eq!(wait(first), Some(Duration::from_millis(1)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 2,
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            single_dp_gap: Duration::ZERO,
            ..first
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            first_gap: Duration::from_millis(1),
            ..first
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            first_gap: Duration::from_millis(9),
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 1,
            queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
            ..first
        }),
        None
    );
    let cached = IdleBurstCoalesceState {
        short_burst: true,
        queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
        ..first
    };
    assert_eq!(wait(cached), Some(Duration::from_millis(1)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            max_step_tokens: cached.queued_prefill_tokens,
            ..cached
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 2,
            queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(wait(state), Some(Duration::from_millis(3)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            front_elapsed: Some(Duration::from_millis(9)),
            ..state
        }),
        Some(Duration::from_millis(1))
    );
    for skip in [
        IdleBurstCoalesceState {
            active_empty: false,
            ..state
        },
        IdleBurstCoalesceState {
            max_seqs: 3,
            ..state
        },
        IdleBurstCoalesceState {
            max_waiting: 3,
            ..state
        },
        IdleBurstCoalesceState {
            max_step_tokens: 128,
            ..state
        },
        IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 0,
            ..state
        },
        IdleBurstCoalesceState {
            front_elapsed: Some(Duration::from_millis(10)),
            ..state
        },
        IdleBurstCoalesceState {
            last_elapsed: Some(Duration::from_millis(4)),
            ..state
        },
        IdleBurstCoalesceState {
            single_dp_gap: Duration::ZERO,
            ..state
        },
    ] {
        assert_eq!(wait(skip), None);
    }
}

#[test]
fn idle_burst_coalesce_remaining_bounds_multi_dp_step1_window() {
    let base = IdleBurstCoalesceState {
        single_dp_gap: Duration::ZERO,
        short_burst: false,
        first_gap: Duration::ZERO,
        attention_dp_width: 2,
        max_prefill_coalesce_wait_ms: 25,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 128,
        max_step_tokens: 8192,
        active_empty: true,
        waiting_len: 1,
        front_elapsed: Some(Duration::from_micros(100)),
        last_elapsed: Some(Duration::from_micros(100)),
    };
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            attention_dp_width: 1,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 0,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            active_empty: false,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 0,
            front_elapsed: None,
            last_elapsed: None,
            ..base
        }),
        None
    );
    // Never wait when waiting queue is already at max_waiting (prevents spurious HTTP 429).
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_waiting: 1,
            waiting_len: 1,
            ..base
        }),
        None
    );
    // Never wait when queued prefill tokens already saturate max_step_tokens.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 8192,
            waiting_len: 4,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 64,
            ..base
        }),
        None
    );
    // Single arrival (`waiting_len == 1`) uses a 2.5 ms probe window (sufficient to cover
    // concurrent 32K prompt tokenization without prematurely firing Request #1 alone).
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 1,
            front_elapsed: Some(Duration::from_micros(400)),
            ..base
        }),
        Some(Duration::from_micros(2_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 1,
            front_elapsed: Some(Duration::from_micros(2_500)),
            ..base
        }),
        None
    );
    // Confirmed active burst (`waiting_len >= 2`) keeps extending past 2.5 ms up to 13.5 ms
    // while inter-arrival gap `< 1.2 ms` (so full C32 ~10 ms 32-request bursts coalesce into
    // one 16/DP prefill NPUGraph step instead of splitting in two at 6.5 ms), and fires
    // immediately once inter-arrival silence reaches 1.2 ms after the 2.5 ms initial probe.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 256,
            waiting_len: 2,
            front_elapsed: Some(Duration::from_micros(400)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        Some(Duration::from_micros(2_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_500,
            waiting_len: 30,
            front_elapsed: Some(Duration::from_micros(3_000)),
            last_elapsed: Some(Duration::from_micros(200)),
            ..base
        }),
        Some(Duration::from_micros(1_000))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_096,
            waiting_len: 2,
            front_elapsed: Some(Duration::from_micros(2_800)),
            last_elapsed: Some(Duration::from_micros(1_200)),
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 1,
            front_elapsed: Some(Duration::from_micros(400)),
            last_elapsed: Some(Duration::from_micros(400)),
            ..base
        }),
        Some(Duration::from_micros(600))
    );
    // Small bursts (<12) cap at 5.5ms; medium bursts (12..31) extend to 10.5ms; >=32 fires immediately.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 384,
            waiting_len: 3,
            front_elapsed: Some(Duration::from_micros(5_500)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 2_048,
            waiting_len: 16,
            front_elapsed: Some(Duration::from_micros(6_500)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        Some(Duration::from_micros(1_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_096,
            waiting_len: 32,
            front_elapsed: Some(Duration::from_micros(4_000)),
            last_elapsed: Some(Duration::from_micros(50)),
            ..base
        }),
        None
    );
}

#[test]
fn retire_and_reclaim_propagate_ledger_violations_instead_of_swallowing() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let mut ledger = xe_kv::XeLedger::new(8, 2, false).expect("ledger");

    let slot_lease = slot_pool.allocate().expect("slot");
    let kv_lease = kv_pool.allocate(2).expect("2 pages");
    let page_ids = kv_lease.ids().to_vec();
    // Deliberately register pages under a mismatched owner (999) instead of seq request_id (1)
    // so both speculative rewind and retirement encounter real `LedgerViolation::OwnerMismatch`.
    ledger
        .sync_allocate_private(999, &page_ids)
        .expect("sync alloc under wrong owner");

    let mut shadow_pt = vec![8i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 8);

    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease,
        prefix_lease: None,
        kv_leases: kv_lease.split_individual(),
        page_ids,
        prompt_tokens: vec![1; 16],
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 16,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 20,
        last_token: 5,
        generated_tokens: vec![5],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 2,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };

    // 1) Post-EOS suffix rewind must propagate `LedgerViolation`.
    let rewind_err = rewind_post_eos_pages(&mut seq, Some(&mut ledger), &mut page_table)
        .expect_err("rewind_post_eos_pages must propagate ledger violation");
    assert!(
        rewind_err.to_string().contains("XeLedger"),
        "unexpected error: {rewind_err}"
    );

    // 2) Active retirement via `reclaim_stopped_and_cancelled` must propagate `LedgerViolation`.
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![5],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::new(AtomicU64::new(1)),
        harvest_scratch: Vec::new(),
    };
    online.slot_to_active[seq.slot_lease.id() as usize] = 0;
    // Align `current_seq_len` so `rewind_post_eos_pages` is a no-op and `retire_active_at` runs.
    seq.current_seq_len = 16;
    online.active.push(seq);
    online.cancelled.insert(1);
    let metrics = OnlineMetrics::default();

    let reclaim_err =
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect_err("reclaim_stopped_and_cancelled must propagate ledger violation");
    assert!(
        reclaim_err.to_string().contains("XeLedger"),
        "unexpected error: {reclaim_err}"
    );
}

#[test]
fn short_prefill_uses_uncached_suffix_and_reserves_sampling_token() {
    let mut history = BurstHistory {
        previous: IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS,
        current: 1,
        ..BurstHistory::default()
    };
    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let mut req = PendingRequest {
        request_id: 1,
        prompt_tokens: vec![1; block + 1],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 1,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert!(!history.should_wait(&req, &tree, block, block));
    let lease = tree
        .extend_prefix(
            tree.match_prefix(&[]),
            &req.prompt_tokens[..block],
            vec![pool.allocate(1).expect("page")],
        )
        .expect("extend");
    drop(lease);
    let before = tree.peek_prefix_bounded(&req.prompt_tokens, 1);
    assert!(history.should_wait(&req, &tree, block, block));
    assert_eq!(tree.peek_prefix_bounded(&req.prompt_tokens, 1), before);
    req.cache_key_tokens = Some(vec![2; block + 1]);
    assert!(!history.should_wait(&req, &tree, block, block));
    req.cache_key_tokens = None;
    req.prompt_tokens.resize(2 * block, 1);
    assert!(!history.should_wait(&req, &tree, block, block));
    let tail = block + 15;
    req.prompt_tokens.resize(block + tail, 1);
    let budget = tail * history.previous;
    assert!(history.should_wait(&req, &tree, tail, budget));
    assert!(!history.should_wait(&req, &tree, tail, budget - 1));
    assert!(!history.should_wait(&req, &tree, tail - 1, budget));
    req.cache_key_tokens = Some(vec![2; block + tail]);
    assert!(!history.should_wait(&req, &tree, budget, budget));
    req.cache_key_tokens = None;
    req.prompt_tokens.truncate(block);
    assert_eq!(req.uncached_prompt_tokens(&tree), block);

    req.prompt_tokens.truncate(7);
    assert!(history.should_wait(&req, &tree, block, block));
    for _ in 0..IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS {
        history.observe_submit(false, false);
    }
    history.observe_submit(true, false);
    assert!(!history.should_wait(&req, &tree, block, block));
    req.prompt_tokens.resize(block + 1, 1);
    assert!(history.should_wait(&req, &tree, block, block));
    let waiting = VecDeque::from([req]);
    assert_eq!(
        idle_prefill_estimate(&waiting, block * 2, block, None),
        block + 1
    );
    assert_eq!(
        idle_prefill_estimate(&waiting, block * 2, block, Some(&tree)),
        1
    );
    assert_eq!(
        tree.peek_prefix_bounded(&waiting[0].prompt_tokens, 1),
        before
    );
}

#[test]
fn isolated_requests_skip_idle_wait_until_overlap_is_observed() {
    let mut history = BurstHistory::default();
    for _ in 0..3 {
        history.observe_submit(true, false);
        assert!(!history.expect_overlap());
    }
    history.observe_submit(false, false);
    assert!(history.expect_overlap());
    history.observe_submit(true, false);
    assert!(history.expect_overlap());
    history.observe_submit(true, false);
    assert!(!history.expect_overlap());
}

#[test]
fn apc_prefix_hit_coalesces_after_isolated_prewarm() {
    let mut history = BurstHistory::default();
    // Simulate a cold c=1 prewarm followed by the first request of a shared-prefix c=8 burst.
    history.observe_submit(true, false);
    history.observe_submit(true, true);
    assert!(!history.expect_overlap());

    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let shared_prefix = vec![7i32; block * 4];
    let pages = (0..4)
        .map(|_| pool.allocate(1).expect("page"))
        .collect::<Vec<_>>();
    let lease = tree
        .extend_prefix(tree.match_prefix(&[]), &shared_prefix, pages)
        .expect("extend");
    drop(lease);

    let mut prompt = shared_prefix;
    prompt.extend_from_slice(&[9i32; 527]);
    let gap = Duration::from_millis(10);
    let warm_req = PendingRequest {
        request_id: 2,
        prompt_tokens: prompt,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let burst_tree =
        adaptive_idle_burst_tree(Some(&tree), true, gap, true, &history, Some(&warm_req));
    assert!(burst_tree.is_some());
    let short_burst = burst_tree.is_some_and(|t| history.should_wait(&warm_req, t, 16_384, 16_384));
    assert!(short_burst);
    let wait_rem = idle_burst_coalesce_remaining(IdleBurstCoalesceState {
        short_burst,
        single_dp_gap: gap,
        first_gap: gap,
        attention_dp_width: 1,
        max_prefill_coalesce_wait_ms: 25,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 527,
        max_step_tokens: 16_384,
        active_empty: true,
        waiting_len: 1,
        front_elapsed: Some(Duration::ZERO),
        last_elapsed: Some(Duration::ZERO),
    });
    assert!(wait_rem.is_some());

    // Cold long prompt after isolated prewarm must NOT enter adaptive idle wait.
    let cold_req = PendingRequest {
        request_id: 3,
        prompt_tokens: vec![42i32; block * 4],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert!(
        adaptive_idle_burst_tree(Some(&tree), true, gap, true, &history, Some(&cold_req)).is_none()
    );
    // Disabled adaptive flag or non-empty active batch also skips burst coalescing.
    assert!(
        adaptive_idle_burst_tree(Some(&tree), false, gap, true, &history, Some(&warm_req))
            .is_none()
    );
    assert!(
        adaptive_idle_burst_tree(Some(&tree), true, gap, false, &history, Some(&warm_req))
            .is_none()
    );
}

#[test]
fn steady_warm_c1_skips_idle_wait_while_interleaved_prewarm_bursts_coalesce() {
    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let shared_prefix = vec![7i32; block * 4];
    let pages = (0..4)
        .map(|_| pool.allocate(1).expect("page"))
        .collect::<Vec<_>>();
    let lease = tree
        .extend_prefix(tree.match_prefix(&[]), &shared_prefix, pages)
        .expect("extend");
    drop(lease);

    let mut prompt = shared_prefix;
    prompt.extend_from_slice(&[9i32; 527]);
    let gap = Duration::from_millis(10);
    let warm_req = PendingRequest {
        request_id: 10,
        prompt_tokens: prompt,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };

    // 1. Steady warm c=1 after a cold prewarm: probes once on r1, then r2/r3 skip idle wait.
    let mut c1 = BurstHistory::default();
    c1.observe_submit(true, false); // cold prewarm
    c1.observe_submit(true, true); // warm c=1 r1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_some());
    c1.observe_submit(true, true); // warm c=1 r2 (or per-round warm prewarm)
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_none());
    c1.observe_submit(true, true); // warm c=1 r3
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_none());

    // 2. Repeated c=8 warm bursts with a single-request warm prewarm between every round.
    let mut c8 = BurstHistory::default();
    c8.observe_submit(true, false); // r1 cold prewarm
    c8.observe_submit(true, true); // r1 req #1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    for _ in 1..8 {
        c8.observe_submit(false, true);
    }
    // Round 2: warm c=1 prewarm followed by r2 req #1 must still coalesce.
    c8.observe_submit(true, true); // r2 warm prewarm (single request)
    c8.observe_submit(true, true); // r2 req #1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    for _ in 1..8 {
        c8.observe_submit(false, true);
    }

    // 3. Transition from c=8 burst to steady warm c=1 without a cold prewarm decays after
    // two isolated APC requests.
    c8.observe_submit(true, true); // single warm #1
    c8.observe_submit(true, true); // single warm #2 (still probes once after burst)
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    c8.observe_submit(true, true); // single warm #3 -> steady c=1, no idle wait
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_none());
}

#[test]
fn mixed_step_workload_credits_both_prefill_and_decode_with_exact_variances() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let make_prefill =
        |id: usize, prompt_len: usize, computed: usize, prefilled: usize| ActiveSequence {
            request_id: id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: computed,
            cached_prefix_tokens: computed,
            initial_uncached_prompt_tokens: prompt_len - computed,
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
            target_output_len: 16,
            reserved_pages: 4,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };
    let make_decode = |id: usize, kv_before: usize, staged: Option<(usize, usize)>| {
        let cur_len = match staged {
            Some((start, k)) => start + 1 + k,
            None => kv_before + 1,
        };
        ActiveSequence {
            request_id: id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![2; 16],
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
            current_seq_len: cur_len,
            last_token: 7,
            generated_tokens: vec![7],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: staged,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 8,
            permit_time: now,
            submit_time: now,
            first_token_time: Some(now),
            last_token_time: Some(now),
        }
    };

    // Mixed step: 2 prefill sequences (lengths 0+100 -> mean 50, 40+60 -> mean 70; var = 100.0)
    // and 2 decode sequences (kv=100, kv=300; mean=200, var=10000.0; one with 3 speculative drafts).
    let active = vec![
        make_prefill(1, 100, 0, 100),
        make_prefill(2, 100, 40, 100),
        make_decode(3, 100, None),
        make_decode(4, 300, Some((300, 3))),
    ];
    let mut w = build_step_workload(&active, 40, 165, 256, 4_200, 1_700_000_000_000);
    w.accepted_tokens = 2;
    w.emitted_tokens = 4;

    assert!(w.is_mixed);
    assert_eq!(w.prefill_requests, 2);
    assert_eq!(w.prefill_uncached_tokens, 160);
    assert_eq!(w.prefill_cached_tokens, 40);
    assert_eq!(w.prefill_restored_tokens, 40);
    assert_eq!(w.decode_requests, 2);
    assert_eq!(w.decode_kv_tokens, 400);
    assert!((w.var_prefill_length - 100.0).abs() < 1e-9);
    assert!((w.var_decode_kv_tokens - 10_000.0).abs() < 1e-9);
    assert_eq!(w.draft_tokens, 3);
    assert_eq!(w.verified_tokens, 5);
    assert_eq!(w.scheduled_rows, 165);
    assert_eq!(w.graph_rows, 256);

    let metrics = OnlineMetrics::default();
    metrics.record_step_workload(w);
    // Mixed step MUST credit both prefill AND decode counters + step_mixed_count + decode KV tokens!
    assert_eq!(metrics.step_mixed_count.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.step_prefill_count.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.step_decode_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed),
        160
    );
    assert_eq!(
        metrics.step_prefill_cached_tokens.load(Ordering::Relaxed),
        40
    );
    assert_eq!(
        metrics.step_prefill_restored_tokens.load(Ordering::Relaxed),
        40
    );
    assert_eq!(metrics.step_decode_tokens.load(Ordering::Relaxed), 2);
    assert_eq!(metrics.step_decode_kv_tokens.load(Ordering::Relaxed), 400);
    assert_eq!(
        metrics.scheduled_decode_kv_tokens.load(Ordering::Relaxed),
        400
    );
    assert!((metrics.scheduled_prefill_length_variance() - 100.0).abs() < 1e-9);
    assert!((metrics.scheduled_decode_kv_variance() - 10_000.0).abs() < 1e-9);
    assert_eq!(metrics.recent_step_workloads().len(), 1);
    assert_eq!(metrics.recent_step_samples().len(), 1);
}

#[test]
fn queued_workload_tally_tracks_prefill_decode_refresh_and_variances_in_o1() {
    let mut tally = QueuedWorkloadTally::default();
    assert!(tally.is_empty());
    assert_eq!(tally.summary(), QueuedWorkload::default());

    // Add 2 prefill requests (lengths 100 and 300 -> sum=400, pop var=10000).
    tally.add(1, false, 100);
    tally.add(2, false, 300);
    // Add 2 preempted decode requests (KV lengths 50 and 150 -> sum=200, pop var=2500).
    tally.add(3, true, 50);
    tally.add(4, true, 150);

    let s = tally.summary();
    assert_eq!(s.num_prefill_requests, 2);
    assert_eq!(s.sum_prefill_tokens, 400);
    assert!((s.var_prefill_length - 10_000.0).abs() < 1e-9);
    assert_eq!(s.num_decode_requests, 2);
    assert_eq!(s.sum_decode_kv_tokens, 200);
    assert!((s.var_decode_kv_tokens - 2_500.0).abs() < 1e-9);

    // Refresh request 2 from prefill(300) -> decode(250) moves buckets cleanly.
    tally.refresh(2, true, 250);
    let s2 = tally.summary();
    assert_eq!(s2.num_prefill_requests, 1);
    assert_eq!(s2.sum_prefill_tokens, 100);
    assert_eq!(s2.var_prefill_length, 0.0);
    assert_eq!(s2.num_decode_requests, 3);
    assert_eq!(s2.sum_decode_kv_tokens, 450);

    // Discard all requests -> exact zero sums and variances (no drift/underflow).
    for id in [1, 2, 3, 4, 999] {
        tally.discard(id);
    }
    assert!(tally.is_empty());
    assert_eq!(tally.summary(), QueuedWorkload::default());
}

#[test]
fn engine_activity_state_tracks_idle_busy_transitions_and_timestamps_lock_free() {
    let metrics = OnlineMetrics::default();
    let t0 = Instant::now();
    let s0 = metrics.activity_snapshot_at(t0);
    assert!(s0.is_idle);
    assert_eq!(s0.idle_transitions_total, 0);

    // 200ms idle -> transition to Executing.
    let t1 = t0 + Duration::from_millis(200);
    metrics.transition_activity_at(EngineActivityState::Executing, t1);
    // Repeated transition to same state is a no-op.
    metrics.transition_activity_at(
        EngineActivityState::Executing,
        t1 + Duration::from_millis(50),
    );
    let s1 = metrics.activity_snapshot_at(t1 + Duration::from_millis(300));
    assert!(!s1.is_idle);
    assert_eq!(s1.idle_transitions_total, 1);
    assert!(s1.idle_seconds_total >= 0.19);
    assert!(s1.busy_seconds_total >= 0.29);
    assert!((s1.draining_seconds_total - 0.0).abs() < 1e-9);

    // Executing -> Draining stays non-idle (no idle transition increment),
    // and accumulates live draining time mutually exclusively from active execution.
    let t2 = t1 + Duration::from_millis(300);
    metrics.transition_activity_at(EngineActivityState::Draining, t2);
    let s2_live = metrics.activity_snapshot_at(t2 + Duration::from_millis(60));
    assert!(!s2_live.is_idle);
    assert_eq!(s2_live.idle_transitions_total, 1);
    assert!(s2_live.draining_seconds_total >= 0.055 && s2_live.draining_seconds_total < 0.12);
    assert!(s2_live.busy_seconds_total >= 0.29 && s2_live.busy_seconds_total < 0.35);

    // Draining -> Idle after 100ms increments idle transitions to 2.
    let t3 = t2 + Duration::from_millis(100);
    metrics.transition_activity_at(EngineActivityState::Idle, t3);
    metrics.record_step_completed_at_unix_secs(1_735_000_000.5);

    let s3 = metrics.activity_snapshot_at(t3 + Duration::from_millis(100));
    assert!(s3.is_idle);
    assert_eq!(s3.idle_transitions_total, 2);
    assert!(s3.busy_seconds_total >= 0.29 && s3.busy_seconds_total < 0.40);
    assert!(s3.draining_seconds_total >= 0.09 && s3.draining_seconds_total < 0.20);
    assert!(s3.idle_seconds_total >= 0.29);
    let total_secs = s3.idle_seconds_total + s3.busy_seconds_total + s3.draining_seconds_total;
    assert!((0.68..0.85).contains(&total_secs));
    assert!((s3.last_completed_step_timestamp_seconds - 1_735_000_000.5).abs() < 1e-6);
}

#[test]
fn per_position_spec_metrics_record_proposed_and_accepted_counts() {
    let metrics = OnlineMetrics::default();
    // 5 proposed, 3 accepted -> positions 1..5 proposed, positions 1..3 accepted.
    metrics.record_spec_position_outcomes(5, 3);
    // 3 proposed, 0 accepted -> positions 1..3 proposed, 0 accepted.
    metrics.record_spec_position_outcomes(3, 0);
    // 7 proposed, 7 accepted -> positions 1..7 proposed and accepted.
    metrics.record_spec_position_outcomes(7, 7);

    let expected_proposed = [3u64, 3, 3, 2, 2, 1, 1];
    let expected_accepted = [2u64, 2, 2, 1, 1, 1, 1];
    for pos in 0..MAX_SPEC_POSITION_DEPTH {
        assert_eq!(
            metrics.spec_proposed_by_position[pos].load(Ordering::Relaxed),
            expected_proposed[pos],
            "mismatch proposed at position {}",
            pos + 1
        );
        assert_eq!(
            metrics.spec_accepted_by_position[pos].load(Ordering::Relaxed),
            expected_accepted[pos],
            "mismatch accepted at position {}",
            pos + 1
        );
    }
}

#[test]
fn capacity_gauges_distinguish_pinned_evictable_and_reserved_pages() {
    let cfg = make_in_memory_engine_config("kv_capacity", SpeculativeConfig::default(), 16, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    let m = OnlineMetrics::default();
    let read = |v: &AtomicU64| v.load(Ordering::Relaxed);
    update_capacity_gauges(&engine, 0, &m);
    assert_eq!(read(&m.kv_allocatable_tokens), 256);
    assert_eq!(read(&m.dram_kv_blocks_capacity), 0);
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("config"))
        .expect("dram");
    engine
        .dram_cache
        .as_mut()
        .expect("cache")
        .replace_exclusive_slots(&[], &[0, 1])
        .expect("reserve");
    let tree = engine.prefix_tree.as_ref().expect("tree");
    let lease = tree
        .extend_prefix(
            tree.match_prefix(&[]),
            &[1; 16],
            vec![engine.kv_pool.allocate(1).expect("page")],
        )
        .expect("extend");
    let slot = engine.slot_pool.allocate().expect("slot");
    update_capacity_gauges(&engine, 2, &m);
    assert_eq!(read(&m.kv_pages_free), 15);
    assert_eq!(read(&m.kv_pages_evictable), 0);
    assert_eq!(read(&m.kv_loading_area_pages), 4);
    assert_eq!(read(&m.kv_allocatable_tokens), 9 * 16);
    assert_eq!(read(&m.sequence_slots_free), 3);
    assert_eq!(read(&m.dram_kv_blocks_free), 2);
    assert_eq!(read(&m.dram_kv_blocks_reserved), 2);
    assert_eq!(m.kv_cache_usage(), 1.0 / 16.0);
    drop(lease);
    drop(slot);
    update_capacity_gauges(&engine, 2, &m);
    assert_eq!(read(&m.sequence_slots_free), 4);
    assert_eq!(read(&m.kv_pages_free), 15);
    assert_eq!(read(&m.kv_pages_evictable), 1);
    assert_eq!(read(&m.kv_allocatable_tokens), 10 * 16);
    assert_eq!(m.kv_cache_usage(), 0.0);
    update_capacity_gauges(&engine, usize::MAX, &m);
    assert_eq!(read(&m.kv_allocatable_tokens), 0);
}

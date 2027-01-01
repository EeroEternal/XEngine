use super::*;

#[test]
fn speculative_mixed_plans_exclude_prefill_only_and_completed_steps() {
    let metrics = OnlineMetrics::default();
    for had_decodes in [false, true] {
        let outcome = MixedStepOutcome::MixedOrPrefill {
            had_decodes,
            had_chunk: false,
        };
        record_spec_mixed_plan(&metrics, &outcome);
    }
    record_spec_mixed_plan(&metrics, &MixedStepOutcome::PureDecodeFallback);
    assert_eq!(metrics.spec_mixed_staged.load(Ordering::Relaxed), 1);
    assert_eq!(
        metrics.spec_mixed_decode_fallback.load(Ordering::Relaxed),
        1
    );
    assert_eq!(metrics.step_mixed_count.load(Ordering::Relaxed), 0);
}

#[test]
fn random_50_percent_cancellation_across_prefill_and_decode_leaks_zero_slots_or_kv_pages() {
    let max_seqs = 8usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 48usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 1,
        max_waiting: 64,
        pre_staged: Some(7),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for step in 0..160u64 {
        // Submit 1..=3 synthetic requests each step.
        rng = splitmix64(rng);
        let arrivals = (rng % 3) + 1;
        for _ in 0..arrivals {
            let id = online.next_request_id;
            online.next_request_id += 1;
            rng = splitmix64(rng);
            let prompt_len = 8 + (rng as usize % 32);
            let target_out = 4 + (rng as usize % 20);
            pending.fetch_add(1, Ordering::Relaxed);
            online.meta.insert(
                id,
                OnlineSequenceMeta {
                    sink: Arc::new(|_| {}),
                    first_token: FirstToken::Waiting,
                    last_token_time: None,
                },
            );
            online.waiting.push_back(PendingRequest {
                request_id: id as usize,
                prompt_tokens: vec![11; prompt_len],
                cache_key_tokens: None,
                cache_scope: xe_kv::CacheScope::default(),
                multimodal: None,
                target_output_len: target_out,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: Instant::now(),
                submit_time: Instant::now(),
            });
        }

        // Admit admissible waiting requests into `active` (whole-request KV reservation).
        while front_request_admissible_in_pools(
            &online.active,
            &online.waiting,
            &slot_pool,
            &kv_pool,
            None,
            max_seqs,
            page_block_tokens,
        ) {
            let req = online.waiting.pop_front().expect("front");
            let slot_lease = slot_pool.allocate().expect("slot");
            let slot_id = slot_lease.id() as usize;
            let demand = request_kv_page_demand(
                req.prompt_tokens.len(),
                req.target_output_len,
                page_block_tokens,
            );
            let mut seq = ActiveSequence {
                request_id: req.request_id,
                slot_lease,
                prefix_lease: None,
                kv_leases: Vec::new(),
                page_ids: Vec::new(),
                prefilled_tokens: req.prompt_tokens.len() / 2,
                cache_key_tokens: None,
                cache_scope: xe_kv::CacheScope::default(),
                multimodal: None,
                computed_prompt_tokens: req.prompt_tokens.len() / 2,
                cached_prefix_tokens: 0,
                initial_uncached_prompt_tokens: 0,
                chunk_share_ceded_tokens: 0,
                restore_checkpoint_id: -1,
                pending_checkpoints: Vec::new(),
                checkpoint_alloc_stopped: false,
                current_seq_len: req.prompt_tokens.len() / 2,
                last_token: 11,
                prompt_tokens: req.prompt_tokens,
                generated_tokens: Vec::new(),
                generated_top2: Vec::new(),
                ngram_index: None,
                pending_draft_tokens: Vec::new(),
                dspark_ctx_valid: true,
                staged_verify: None,
                sampling: SamplingParams::default(),
                constraint: None,
                target_output_len: req.target_output_len,
                reserved_pages: demand,
                permit_time: req.permit_time,
                submit_time: req.submit_time,
                first_token_time: None,
                last_token_time: None,
            };
            let init_len = seq.current_seq_len.max(1);
            seq.ensure_kv_pages(
                init_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("initial pages");
            online.slot_to_active[slot_id] = online.active.len();
            online.active.push(seq);
        }

        // Advance active prefill / decode sequences by one step.
        for seq in &mut online.active {
            if seq.prefilled_tokens < seq.prompt_tokens.len() {
                seq.prefilled_tokens = seq.prompt_tokens.len();
                seq.current_seq_len = seq.prompt_tokens.len();
            } else {
                seq.current_seq_len += 1;
            }
            seq.ensure_kv_pages(
                seq.current_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("step kv growth");
            seq.generated_tokens.push(42);
            seq.last_token = 42;
        }
        online.pre_staged = Some(step + 100);

        // Randomly cancel ~50% of active and waiting requests at the step boundary.
        for req in &online.waiting {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(req.request_id as u64);
            }
        }
        for seq in &online.active {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                if rng & 2 == 0 {
                    online.cancelled.insert(seq.request_id as u64);
                } else {
                    online.completed_stops.insert(seq.request_id as u64);
                }
            }
        }

        let had_active_cancel = online.active.iter().any(|seq| {
            let id = seq.request_id as u64;
            online.cancelled.contains(&id) || online.completed_stops.contains(&id)
        });
        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim");
        if had_active_cancel {
            assert!(
                online.pre_staged.is_none(),
                "active cancellation must invalidate pre_staged plan"
            );
        }

        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire");
    }

    // Cancel everything left and verify 100% of slots, KV pages, and page-table cells return.
    for req in &online.waiting {
        online.cancelled.insert(req.request_id as u64);
    }
    for seq in &online.active {
        online.cancelled.insert(seq.request_id as u64);
    }
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
        .expect("reclaim all");

    assert!(online.active.is_empty());
    assert!(online.waiting.is_empty());
    assert!(online.meta.is_empty());
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(kv_pool.available(), kv_capacity);
    assert!(shadow_pt.iter().all(|&cell| cell == dummy_page));
}

#[test]
fn eos_retirement_invalidates_prestaged_decode_step() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_sink = Arc::clone(&events);

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(42),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| events_sink.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    let slot = slot_pool.allocate().expect("slot");
    let page_lease = kv_pool.allocate(1).expect("kv page");
    let page_id = page_lease.ids()[0];
    online.slot_to_active[slot.id() as usize] = 0;
    online.active.push(ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: vec![page_lease],
        page_ids: vec![page_id],
        prompt_tokens: vec![10, 11],
        prefilled_tokens: 2,
        computed_prompt_tokens: 2,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 2,
        last_token: 151645,
        generated_tokens: vec![151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    let retired =
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire");
    assert!(retired);
    assert!(online.pre_staged.is_none());
    assert!(online.active.is_empty());
    assert_eq!(slot_pool.available(), 4);
    assert_eq!(kv_pool.available(), 16);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    let recorded = events.lock().expect("lock");
    assert!(matches!(
        recorded.as_slice(),
        [LoopEvent::Finished {
            request_id: 1,
            reason: LoopFinishReason::StopToken,
            cached_tokens: 0,
        }]
    ));
}

#[test]
fn retire_and_reclaim_propagate_nonzero_cached_prefix_tokens() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let events: Arc<Mutex<Vec<LoopEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let metrics = OnlineMetrics::default();
    let pending = Arc::new(AtomicU64::new(2));

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 3,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    for req_id in [1u64, 2u64] {
        let sink_ref = Arc::clone(&events);
        online.meta.insert(
            req_id,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
                first_token: FirstToken::Observed,
                last_token_time: Some(Instant::now()),
            },
        );
    }

    // Seq 1: completes normally via EOS with 128 cached prefix tokens
    let slot1 = slot_pool.allocate().expect("slot1");
    let lease1 = kv_pool.allocate(1).expect("kv1");
    let page1 = lease1.ids()[0];
    online.slot_to_active[slot1.id() as usize] = 0;
    online.active.push(ActiveSequence {
        request_id: 1,
        slot_lease: slot1,
        prefix_lease: None,
        kv_leases: vec![lease1],
        page_ids: vec![page1],
        prompt_tokens: vec![10; 144],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 144,
        computed_prompt_tokens: 144,
        cached_prefix_tokens: 128,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 145,
        last_token: 151645,
        generated_tokens: vec![151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    // Seq 2: stopped early via completed_stops with 96 cached prefix tokens
    let slot2 = slot_pool.allocate().expect("slot2");
    let lease2 = kv_pool.allocate(1).expect("kv2");
    let page2 = lease2.ids()[0];
    online.slot_to_active[slot2.id() as usize] = 1;
    online.active.push(ActiveSequence {
        request_id: 2,
        slot_lease: slot2,
        prefix_lease: None,
        kv_leases: vec![lease2],
        page_ids: vec![page2],
        prompt_tokens: vec![20; 112],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 112,
        computed_prompt_tokens: 112,
        cached_prefix_tokens: 96,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 113,
        last_token: 42,
        generated_tokens: vec![42],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    let mut metrics = metrics;
    assert!(metrics.sample(&online.active[0], 2).is_none());
    metrics.trace_every = 1;
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    assert!(
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire")
    );
    online.completed_stops.insert(2);
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim")
    );
    let shapes = metrics.recent_shapes();
    assert_eq!(shapes.len(), 2);
    assert_eq!(
        (
            shapes[0].cached_len,
            shapes[0].uncached_len,
            shapes[0].concurrency
        ),
        (128, 16, 2)
    );
    assert_eq!(shapes[1].cached_len, 96);
    metrics.record_shape(Some(shapes[0]), LoopFinishReason::Cancelled);
    assert_eq!(metrics.recent_shapes().len(), 2);
    for _ in 0..300 {
        metrics.record_shape(Some(shapes[0]), LoopFinishReason::Length);
    }
    assert_eq!(metrics.recent_shapes().len(), 256);

    let recorded = events.lock().expect("lock");
    assert!(matches!(
        recorded.as_slice(),
        [
            LoopEvent::Finished {
                request_id: 1,
                reason: LoopFinishReason::StopToken,
                cached_tokens: 128,
            },
            LoopEvent::Finished {
                request_id: 2,
                reason: LoopFinishReason::StopToken,
                cached_tokens: 96,
            }
        ]
    ));
}

#[test]
fn mock_drain_keeps_loop_alive_until_shutdown_and_tracks_stop_outcomes() {
    let handle = spawn_mock(MockScript {
        tokens: vec![1, 2, 3, 4, 5],
        per_token_delay: Duration::from_millis(20),
        max_waiting: 2,
        max_seqs: 2,
        ..Default::default()
    });
    let done = Arc::new(Mutex::new(Vec::new()));
    let done_clone = Arc::clone(&done);
    let req_id = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![1, 2],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 10,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| done_clone.lock().expect("lock").push(ev)),
        })
        .expect("submit");
    handle.complete_stop(req_id);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(handle.metrics().finished.load(Ordering::Relaxed), 1);
    assert_eq!(handle.metrics().cancelled.load(Ordering::Relaxed), 0);

    // `drain()` transitions state to Draining and rejects new work, while keeping loop alive.
    handle.drain();
    assert_eq!(handle.state(), EngineState::Draining);
    let rejected = handle.submit(SubmitRequest {
        prompt_tokens: vec![1],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        max_new_tokens: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(|_| {}),
    });
    assert_eq!(
        rejected,
        Err(SubmitError::Unavailable(EngineState::Draining))
    );

    // `shutdown()` + `join()` cleanly terminates the loop thread.
    handle.shutdown();
    assert!(handle.join(Duration::from_secs(2)));
    assert_eq!(handle.state(), EngineState::Draining);
}

#[test]
fn sleep_then_wake_while_request_active_executes_in_strict_fifo_order() {
    let script = MockScript {
        tokens: vec![11, 12, 13, 14],
        per_token_delay: Duration::from_millis(25),
        ..MockScript::default()
    };
    let handle = spawn_mock(script);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    let emitted = Arc::new(Mutex::new(Vec::new()));
    let emitted_cb = Arc::clone(&emitted);
    let _req_id = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![1, 2],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| match ev {
                LoopEvent::Token { token, .. } => {
                    emitted_cb.lock().expect("lock").push(token);
                }
                LoopEvent::Finished { .. } => {
                    let _ = done_tx.send(true);
                }
                LoopEvent::Failed { .. } => {
                    let _ = done_tx.send(false);
                }
            }),
        })
        .expect("submit active request");

    let h_sleep = handle.clone();
    let sleep_thread = std::thread::spawn(move || h_sleep.sleep(1));
    std::thread::sleep(Duration::from_millis(10));
    let h_wake = handle.clone();
    let wake_thread = std::thread::spawn(move || h_wake.wake(1));

    assert!(
        done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("active request completes before sleep")
    );
    assert_eq!(emitted.lock().expect("lock").as_slice(), &[11, 12, 13, 14]);
    sleep_thread.join().expect("join sleep").expect("sleep ok");
    wake_thread.join().expect("join wake").expect("wake ok");
    assert_eq!(handle.state(), EngineState::Ready);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn hot_reload_queued_behind_pending_sleep_is_rejected_instead_of_running_while_sleeping() {
    let script = MockScript {
        tokens: vec![21, 22, 23, 24],
        per_token_delay: Duration::from_millis(25),
        ..MockScript::default()
    };
    let handle = spawn_mock(script);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    let _req_id = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![1, 2],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| {
                if matches!(ev, LoopEvent::Finished { .. }) {
                    let _ = done_tx.send(true);
                }
            }),
        })
        .expect("submit active request");

    let h_sleep = handle.clone();
    let sleep_thread = std::thread::spawn(move || h_sleep.sleep(1));
    std::thread::sleep(Duration::from_millis(10));
    // Engine is still Ready while the active request drains; HotReload arrives behind Sleep.
    let reload_res = handle.hot_reload("/nonexistent/manifest.json".to_owned(), false);
    assert!(
        reload_res.is_err(),
        "hot_reload queued behind pending sleep must be rejected: {reload_res:?}"
    );
    assert!(
        reload_res.unwrap_err().contains("sleeping"),
        "expected sleeping rejection error"
    );

    assert!(
        done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("active request completes")
    );
    sleep_thread.join().expect("join sleep").expect("sleep ok");
    assert_eq!(handle.state(), EngineState::Sleeping);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn apc_hybrid_cancellation_across_prefill_and_decode_leaks_zero_kv_or_checkpoint_slots() {
    let max_seqs = 6usize;
    let max_pages_per_seq = 16usize;
    let page_block_tokens = 16usize;
    let pages_per_node = 4usize; // 64 tokens per hybrid node
    let kv_capacity = 64usize;
    let ckpt_capacity = 12usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, ckpt_capacity);
    let mut tree = PrefixTree::with_pages_per_node(64, pages_per_node).expect("tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 1,
        max_waiting: 64,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..120u64 {
        rng = splitmix64(rng);
        let arrivals = (rng % 3) + 1;
        for _ in 0..arrivals {
            let id = online.next_request_id;
            online.next_request_id += 1;
            rng = splitmix64(rng);
            let prefix_family = (rng % 3) as i32;
            let suffix_len = 8 + (rng as usize % 24);
            let mut prompt = vec![100 + prefix_family; 64];
            prompt.extend(std::iter::repeat_n(200 + (id as i32 % 7), suffix_len));
            let target_out = 4 + (rng as usize % 16);
            pending.fetch_add(1, Ordering::Relaxed);
            online.meta.insert(
                id,
                OnlineSequenceMeta {
                    sink: Arc::new(|_| {}),
                    first_token: FirstToken::Waiting,
                    last_token_time: None,
                },
            );
            online.waiting.push_back(PendingRequest {
                request_id: id as usize,
                prompt_tokens: prompt,
                cache_key_tokens: None,
                cache_scope: xe_kv::CacheScope::default(),
                multimodal: None,
                target_output_len: target_out,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: Instant::now(),
                submit_time: Instant::now(),
            });
        }

        while front_request_admissible_in_pools(
            &online.active,
            &online.waiting,
            &slot_pool,
            &kv_pool,
            Some(&tree),
            max_seqs,
            page_block_tokens,
        ) {
            let req = online.waiting.pop_front().expect("front");
            let slot_lease = slot_pool.allocate().expect("slot");
            let slot_id = slot_lease.id() as usize;
            let demand = request_kv_page_demand(
                req.prompt_tokens.len(),
                req.target_output_len,
                page_block_tokens,
            );
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                demand,
                max_pages_per_seq,
                Some(&mut tree),
                true,
                &mut queries,
                &mut hits,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("admit");
            let first_end = if seq.prefilled_tokens == 0 {
                64
            } else {
                seq.prompt_tokens.len()
            };
            seq.prefilled_tokens = first_end;
            seq.current_seq_len = first_end;
            seq.ensure_kv_pages_with_cache(
                first_end,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                Some(&mut tree),
                &mut evictions,
                Some(&mut ledger),
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("initial prefill pages");
            if first_end == 64 && seq.cached_prefix_tokens == 0 {
                if ckpt_pool.available() == 0 {
                    for victim in tree.evict_lru_victims(1) {
                        for &pid in victim.lease.ids() {
                            ledger.release_shared_ref(pid).expect("ledger evict ckpt");
                        }
                    }
                }
                if let Some(ckpt) = ckpt_pool.allocate(1) {
                    seq.pending_checkpoints.push((64, ckpt));
                }
            }
            online.slot_to_active[slot_id] = online.active.len();
            online.active.push(seq);
        }

        promote_completed_prefixes_in_batch(
            &mut online.active,
            Some(&mut tree),
            true,
            false,
            pages_per_node,
            max_pages_per_seq,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty_pt_slots,
        )
        .expect("promote completed prefixes");

        for seq in &mut online.active {
            if seq.prefilled_tokens < seq.prompt_tokens.len() {
                seq.prefilled_tokens = seq.prompt_tokens.len();
                seq.current_seq_len = seq.prompt_tokens.len();
            } else {
                seq.current_seq_len += 1;
                seq.generated_tokens.push(42);
                seq.last_token = 42;
            }
            seq.ensure_kv_pages_with_cache(
                seq.current_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                Some(&mut tree),
                &mut evictions,
                Some(&mut ledger),
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("step kv growth");
        }

        for seq in &online.active {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(seq.request_id as u64);
            }
        }
        for req in &online.waiting {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(req.request_id as u64);
            }
        }

        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("reclaim fuzz step");
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire fuzz step");
        ledger
            .verify_full_conservation()
            .expect("ledger conservation each fuzz step");
    }

    for req in &online.waiting {
        online.cancelled.insert(req.request_id as u64);
    }
    for seq in &online.active {
        online.cancelled.insert(seq.request_id as u64);
    }
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
        .expect("reclaim fuzz end");

    assert!(online.active.is_empty());
    assert!(online.waiting.is_empty());
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(tree.cached_kv_pages(), tree.evictable_kv_pages());
    assert_eq!(kv_pool.available() + tree.cached_kv_pages(), kv_capacity);
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("final evict");
        }
    }
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(ckpt_pool.available(), ckpt_capacity);
    ledger.verify_full_conservation().expect("final ledger");
    let counts = ledger.counts();
    assert_eq!(counts.free, kv_capacity);
    assert_eq!(counts.private, 0);
    assert_eq!(counts.shared, 0);
    assert_eq!(counts.draining, 0);
    assert_eq!(counts.quarantined, 0);
    assert!(hits > 0, "expected warm APC prefix hits across 120 steps");
}

#[test]
fn published_ahead_defers_eos_and_cancel_reclamation_until_drained_with_zero_leaks() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(2));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_eos = Arc::clone(&events);
    let sink_cancel = Arc::clone(&events);

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 3,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: Some((9, false)),
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 2,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_eos.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    online.meta.insert(
        2,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_cancel.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );

    // Seq 1 hit EOS at len=16, while pre-published step 9 already allocated a 2nd KV page (len=17).
    let slot1 = slot_pool.allocate().expect("slot1");
    let slot1_id = slot1.id() as usize;
    online.slot_to_active[slot1_id] = 0;
    let mut seq1 = ActiveSequence {
        request_id: 1,
        slot_lease: slot1,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![10; 15],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 15,
        computed_prompt_tokens: 15,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 17,
        last_token: 151645,
        generated_tokens: vec![42, 151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    seq1.ensure_kv_pages(17, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("pages seq1");
    assert_eq!(seq1.page_ids.len(), 2);
    online.active.push(seq1);

    // Seq 2 receives Cancel while step 9 is still in flight on the GPUs.
    let slot2 = slot_pool.allocate().expect("slot2");
    let slot2_id = slot2.id() as usize;
    online.slot_to_active[slot2_id] = 1;
    let mut seq2 = ActiveSequence {
        request_id: 2,
        slot_lease: slot2,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![20; 8],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 8,
        computed_prompt_tokens: 8,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 10,
        last_token: 77,
        generated_tokens: vec![76, 77],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    seq2.ensure_kv_pages(10, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("pages seq2");
    online.active.push(seq2);
    online.cancelled.insert(2);

    // While `published_ahead` is Some, neither EOS nor Cancel may drop leases prematurely.
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    assert!(
        !reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim deferred")
    );
    assert!(
        !retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
            .expect("retire deferred")
    );
    assert_eq!(online.active.len(), 2);
    assert_eq!(slot_pool.available(), 2);
    assert_eq!(kv_pool.available(), 13);
    assert_eq!(
        online.draining_finished.get(&1),
        Some(&LoopFinishReason::StopToken)
    );
    assert_eq!(
        online.draining_finished.get(&2),
        Some(&LoopFinishReason::Cancelled)
    );
    assert!(events.lock().expect("lock").is_empty());

    // Once step 9 finishes (`published_ahead` becomes None), both sequences rewind & retire cleanly.
    online.published_ahead = None;
    assert!(
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
            .expect("retire after drain")
    );
    assert!(online.active.is_empty());
    assert!(online.draining_finished.is_empty());
    assert_eq!(slot_pool.available(), 4);
    assert_eq!(kv_pool.available(), 16);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.finished.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
    assert!(shadow_pt.iter().all(|&cell| cell == 16));
}

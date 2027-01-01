use super::*;

#[test]
fn snapshot_kv_transfer_end_to_end_shm_receipt_validation_and_config_guards() {
    use xe_wire::{
        KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_SLOT_D2H, KV_TRANSFER_STATUS_OK, SeqStepOutput,
    };

    let cfg = make_in_memory_engine_config("snap_e2e", SpeculativeConfig::default(), 16, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("in-memory engine");

    // 1) Enabling snapshot preemption without Host DRAM KV tier must fail explicitly.
    let err_no_dram = engine
        .enable_snapshot_preemption(vec![0, 1], vec![0])
        .expect_err("must reject snapshot preemption without dram_cache");
    assert!(err_no_dram.to_string().contains("Host DRAM KV cache"));

    engine.enable_prefix_caching(1, 0).expect("enable apc");
    let dram_cfg = xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram cfg");
    engine.enable_dram_kv_cache(dram_cfg).expect("enable dram");
    assert!(
        engine
            .enable_snapshot_preemption(vec![0, 0], vec![])
            .is_err()
    );
    assert!(engine.enable_snapshot_preemption(vec![-1], vec![]).is_err());
    engine
        .enable_snapshot_preemption(vec![0, 1, 2], vec![0])
        .expect("valid snapshot preemption config");

    // 2) End-to-end SHM StepPlanSlot -> StepResultSlot receipt verification for step 1 (valid 1-to-1).
    let ops = vec![
        SnapshotTransferOp {
            device_id: 2,
            dram_slot_id: 0,
            direction: KV_TRANSFER_DIR_D2H,
            admission_id: 0,
        },
        SnapshotTransferOp {
            device_id: 1,
            dram_slot_id: 0,
            direction: KV_TRANSFER_DIR_SLOT_D2H,
            admission_id: 42,
        },
    ];
    {
        let mut rslot = engine.coordinator.result_slot_mut(1).expect("res slot 1");
        let outs = rslot.outputs_mut().expect("outs");
        outs[0] = SeqStepOutput {
            req_slot: 0,
            num_accepted: 3,
            accepted_tokens: [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 0, 0, 0, 0, 0, 0],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        outs[1] = SeqStepOutput {
            req_slot: 1,
            num_accepted: 3,
            accepted_tokens: [
                KV_TRANSFER_STATUS_OK,
                KV_TRANSFER_DIR_SLOT_D2H,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        let hdr = rslot.header_mut().expect("hdr");
        hdr.num_seq_results = 2;
        hdr.status_code = 0;
        hdr.completed_step_id.store(1, Ordering::Release);
        let st = engine.coordinator.arena().worker_state(0).expect("r0");
        st.ready_step_id.store(1, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
        st.error_code.store(0, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("done 1");
    }
    let receipts_ok = engine
        .execute_snapshot_kv_transfers_with_receipts(&ops)
        .expect("e2e transfer 1");
    assert!(all_kv_transfer_receipts_ok(&ops, &receipts_ok));

    // 3) Step 2: worker returns duplicate op0 OK receipts masking op1 -> must fail closed!
    {
        let mut rslot = engine.coordinator.result_slot_mut(2).expect("res slot 2");
        let outs = rslot.outputs_mut().expect("outs");
        outs[0] = SeqStepOutput {
            req_slot: 0,
            num_accepted: 3,
            accepted_tokens: [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 0, 0, 0, 0, 0, 0],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        outs[1] = outs[0];
        let hdr = rslot.header_mut().expect("hdr");
        hdr.num_seq_results = 2;
        hdr.status_code = 0;
        hdr.completed_step_id.store(2, Ordering::Release);
        let st = engine.coordinator.arena().worker_state(0).expect("r0");
        st.ready_step_id.store(2, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
        st.error_code.store(0, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("done 2");
    }
    let receipts_dup = engine
        .execute_snapshot_kv_transfers_with_receipts(&ops)
        .expect("e2e transfer 2");
    assert!(!all_kv_transfer_receipts_ok(&ops, &receipts_dup));
}

#[test]
fn retracted_snapshot_only_resumes_cancels_drains_and_blocks_sleep_reload() {
    use std::sync::atomic::AtomicBool;
    use xe_wire::{
        KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_SLOT_D2H,
        KV_TRANSFER_DIR_SLOT_H2D, KV_TRANSFER_STATUS_OK, SeqStepOutput, StepOpcode,
    };

    // 1) Real `serve_loop::spawn` + background SHM fake worker:
    //    4 KV pages of 16 tokens each, optimistic KV admission.
    //    Request A (prompt 16 -> 1 page, max_new_tokens 18 -> grows to 3 pages) and
    //    Request B (prompt 32 -> 2 pages, max_new_tokens 2 -> grows to 3 pages).
    //    Initially both admit (1 + 2 = 3 pages <= 4). As decode crosses page boundaries,
    //    combined demand exceeds 4 pages -> Request B (LIFO victim) is retracted into
    //    `retracted_snapshots`. Request A then finishes -> ONLY Request B remains in
    //    `retracted_snapshots` (`active.is_empty() && waiting.is_empty()`).
    //    A pending `sleep(1)` sent while Request B is retracted MUST wait until Request B
    //    restores (H2D + SLOT_H2D) and completes!
    let mut cfg = make_in_memory_engine_config("snap_loop_e2e", SpeculativeConfig::default(), 6, 4);
    cfg.geometry.max_step_tokens = 64;
    cfg.geometry.max_decoder_rows = 64;
    cfg.max_prefill_chunk = 64;
    let (mut engine, mut worker) =
        ServingEngine::new_for_in_memory_worker_test(cfg).expect("in-memory worker engine");
    engine.enable_prefix_caching(1, 0).expect("enable apc");
    let dram_cfg = xe_kv::DramTierConfig::enabled(8, 0.05).expect("dram cfg");
    engine.enable_dram_kv_cache(dram_cfg).expect("enable dram");
    engine
        .enable_snapshot_preemption(vec![0, 1, 2, 3, 4, 5], vec![10, 11])
        .expect("enable snapshot preemption");

    type RecordedOpLog = Arc<Mutex<Vec<(u32, Vec<i32>)>>>;
    let recorded_ops: RecordedOpLog = Arc::new(Mutex::new(Vec::new()));
    let worker_ops = Arc::clone(&recorded_ops);
    let saw_d2h = Arc::new(AtomicBool::new(false));
    let worker_saw_d2h = Arc::clone(&saw_d2h);
    let worker_thread = std::thread::spawn(move || {
        let mut expected_step = 1u64;
        loop {
            if worker.arena.is_aborted().unwrap_or(true) {
                break;
            }
            if let Ok(st) = worker.arena.worker_state(0) {
                let now_ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(1, |d| d.as_nanos() as u64);
                st.heartbeat_ns.store(now_ns, Ordering::Release);
            }
            if worker.plan_event.wait(Duration::from_millis(50)).is_err() {
                continue;
            }
            let _ = worker.plan_event.read();
            loop {
                let slot_idx = (expected_step & 1) as usize;
                let sid = {
                    let s = worker
                        .arena
                        .plan_slot(&worker.layout, slot_idx)
                        .expect("plan ro");
                    s.published_step_id().expect("sid")
                };
                if sid < expected_step {
                    break;
                }
                let (opcode, num_seqs, num_sample_rows) = {
                    let s = worker
                        .arena
                        .plan_slot(&worker.layout, slot_idx)
                        .expect("plan ro");
                    let hdr = s.header().expect("hdr");
                    (
                        hdr.opcode,
                        hdr.num_seqs as usize,
                        hdr.num_sample_rows as usize,
                    )
                };
                let pslot = worker
                    .arena
                    .plan_slot_mut(&worker.layout, slot_idx)
                    .expect("plan slot");
                let dirs: Vec<i32> = if opcode == StepOpcode::KvTransfer as u32 {
                    pslot.req_slot_ids().expect("dirs")[..num_seqs].to_vec()
                } else {
                    Vec::new()
                };
                let dram_ids: Vec<i32> = if opcode == StepOpcode::KvTransfer as u32 {
                    pslot.positions().expect("dram")[..num_seqs].to_vec()
                } else {
                    Vec::new()
                };
                let sample_slots: Vec<i32> = if opcode == StepOpcode::NormalStep as u32 {
                    let row_indices = pslot.sample_row_indices().expect("sample_rows");
                    let req_slots = pslot.req_slot_ids().expect("req_slots");
                    (0..num_sample_rows)
                        .map(|i| req_slots[row_indices[i] as usize])
                        .collect()
                } else {
                    Vec::new()
                };
                worker_ops
                    .lock()
                    .expect("lock")
                    .push((opcode, dirs.clone()));

                let mut rslot = worker
                    .arena
                    .result_slot_mut(&worker.layout, slot_idx)
                    .expect("res slot");
                let outs = rslot.outputs_mut().expect("outs");
                let mut n_out = 0u32;
                if opcode == StepOpcode::KvTransfer as u32 {
                    if dirs.contains(&KV_TRANSFER_DIR_D2H) {
                        worker_saw_d2h.store(true, Ordering::Release);
                    }
                    if num_sample_rows != 0 {
                        for i in 0..num_seqs {
                            outs[i] = SeqStepOutput {
                                req_slot: i as u32,
                                num_accepted: 3,
                                accepted_tokens: [
                                    KV_TRANSFER_STATUS_OK,
                                    dirs[i],
                                    dram_ids[i],
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ],
                                next_draft_tokens: [0; 8],
                                accepted_logprobs_bits: [0; 8],
                            };
                        }
                        n_out = num_seqs as u32;
                    }
                } else if opcode == StepOpcode::NormalStep as u32 {
                    for (i, &req_slot) in sample_slots.iter().enumerate() {
                        outs[i] = SeqStepOutput {
                            req_slot: req_slot as u32,
                            num_accepted: 1,
                            accepted_tokens: [77, 0, 0, 0, 0, 0, 0, 0],
                            next_draft_tokens: [0; 8],
                            accepted_logprobs_bits: [0; 8],
                        };
                    }
                    n_out = sample_slots.len() as u32;
                }
                let rhdr = rslot.header_mut().expect("rhdr");
                rhdr.num_seq_results = n_out;
                rhdr.status_code = 0;
                rhdr.completed_step_id.store(sid, Ordering::Release);
                let st = worker.arena.worker_state(0).expect("st");
                st.ready_step_id.store(sid, Ordering::Release);
                st.status_code
                    .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
                st.error_code.store(0, Ordering::Release);
                worker.done_event.write(1).expect("done");
                expected_step += 1;
                if opcode == StepOpcode::Shutdown as u32 {
                    return;
                }
            }
        }
    });

    let handle = spawn(
        engine,
        OnlineConfig {
            eos_token_ids: Vec::new(),
            max_waiting_requests: 16,
        },
    );
    let (done_a_tx, done_a_rx) = std::sync::mpsc::sync_channel(1);
    let (done_b_tx, done_b_rx) = std::sync::mpsc::sync_channel(1);
    let _id_a = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![11; 16],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 35,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| {
                if let LoopEvent::Finished { reason, .. } = ev {
                    let _ = done_a_tx.send(reason);
                }
            }),
        })
        .expect("submit A");
    let _id_b = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![22; 16],
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            max_new_tokens: 35,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| {
                if let LoopEvent::Finished { reason, .. } = ev {
                    let _ = done_b_tx.send(reason);
                }
            }),
        })
        .expect("submit B");

    // Enqueue a sleep barrier as soon as D2H retraction has occurred (or concurrently).
    let sleep_handle = handle.clone();
    let sleep_d2h = Arc::clone(&saw_d2h);
    let sleep_thread = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(3);
        while !sleep_d2h.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        sleep_handle.sleep(1)
    });

    assert_eq!(
        done_a_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("req A completes"),
        LoopFinishReason::Length
    );
    assert_eq!(
        done_b_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("retracted req B restores and completes without stalling in idle"),
        LoopFinishReason::Length
    );
    sleep_thread
        .join()
        .expect("join sleep")
        .expect("sleep completes after retracted snapshot finishes");
    handle.wake(1).expect("wake");
    handle.shutdown();
    assert!(handle.join(Duration::from_secs(5)), "join loop");
    worker_thread.join().expect("join worker");

    let ops = recorded_ops.lock().expect("lock");
    let d2h_idx = ops
        .iter()
        .position(|(op, dirs)| {
            *op == StepOpcode::KvTransfer as u32
                && dirs.contains(&KV_TRANSFER_DIR_D2H)
                && dirs.contains(&KV_TRANSFER_DIR_SLOT_D2H)
        })
        .expect("expected snapshot D2H + SLOT_D2H transfer");
    let h2d_idx = ops
        .iter()
        .position(|(op, dirs)| {
            *op == StepOpcode::KvTransfer as u32
                && dirs.contains(&KV_TRANSFER_DIR_H2D)
                && dirs.contains(&KV_TRANSFER_DIR_SLOT_H2D)
        })
        .expect("expected snapshot H2D + SLOT_H2D restore transfer");
    let sleep_idx = ops
        .iter()
        .position(|(op, _)| *op == StepOpcode::Sleep as u32)
        .expect("expected Sleep opcode");
    assert!(d2h_idx < h2d_idx, "D2H must precede H2D restore");
    assert!(
        h2d_idx < sleep_idx,
        "Sleep must wait until retracted snapshot restores and drains (ops={ops:?})"
    );

    // 2) Cancellation & shutdown drain of a parked retracted snapshot returns all DRAM & state slots.
    let cfg2 = make_in_memory_engine_config("snap_cancel", SpeculativeConfig::default(), 8, 4);
    let mut eng2 = ServingEngine::new_for_in_memory_test(cfg2).expect("eng2");
    eng2.enable_prefix_caching(1, 0).expect("apc2");
    eng2.enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram2"))
        .expect("enable dram2");
    eng2.enable_snapshot_preemption(vec![0, 1, 2, 3], vec![10, 11])
        .expect("snap2");

    // Pre-populate OK receipts for step 1 retraction (1 KV page + 1 slot-state slot).
    let mut active = Vec::new();
    let mut slot_to_active = vec![usize::MAX; 4];
    let waiting = VecDeque::new();
    let slot_lease = eng2.slot_pool.allocate().expect("slot");
    let page_lease = eng2.kv_pool.allocate(1).expect("page");
    let pid = page_lease.ids()[0];
    eng2.ledger.allocate_private_page(pid, 99).expect("ledger");
    slot_to_active[slot_lease.id() as usize] = 0;
    let now = Instant::now();
    active.push(ActiveSequence {
        request_id: 99,
        slot_lease,
        prefix_lease: None,
        kv_leases: vec![page_lease],
        page_ids: vec![pid],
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
        last_token: 6,
        generated_tokens: vec![6],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 4,
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: Some(now),
        last_token_time: Some(now),
    });
    {
        let mut rslot = eng2.coordinator.result_slot_mut(1).expect("rslot 1");
        let outs = rslot.outputs_mut().expect("outs");
        outs[0] = SeqStepOutput {
            req_slot: 0,
            num_accepted: 3,
            accepted_tokens: [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 3, 0, 0, 0, 0, 0],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        outs[1] = SeqStepOutput {
            req_slot: 1,
            num_accepted: 3,
            accepted_tokens: [
                KV_TRANSFER_STATUS_OK,
                KV_TRANSFER_DIR_SLOT_D2H,
                11,
                0,
                0,
                0,
                0,
                0,
            ],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        let hdr = rslot.header_mut().expect("hdr");
        hdr.num_seq_results = 2;
        hdr.status_code = 0;
        hdr.completed_step_id.store(1, Ordering::Release);
        let st = eng2.coordinator.arena().worker_state(0).expect("st");
        st.ready_step_id.store(1, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
        st.error_code.store(0, Ordering::Release);
        eng2.coordinator.signal_rank_done(0).expect("done");
    }
    let (reserved_dram, reserved_state) = eng2.pop_snapshot_slots_for_test(1, true);
    assert_eq!(reserved_dram, vec![3]);
    assert_eq!(reserved_state, Some(11));
    let snap = eng2
        .try_retract_active_to_snapshot(
            0,
            &mut active,
            &mut slot_to_active,
            reserved_dram,
            reserved_state,
        )
        .expect("retract")
        .expect("snapshot produced");
    eng2.push_retracted_snapshot_for_test(snap);
    // Reconfiguring snapshot preemption or DRAM cache while active retracted snapshots exist must fail.
    assert!(
        eng2.enable_snapshot_preemption(vec![0, 1], vec![10])
            .is_err()
    );
    assert!(
        eng2.enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("d"))
            .is_err()
    );
    assert_eq!(eng2.retracted_snapshot_count(), 1);
    assert_eq!(eng2.retracted_snapshot_request_ids(), vec![99]);
    assert_eq!(eng2.snapshot_pool_counts(), (3, 1));

    let cancel_events = Arc::new(Mutex::new(Vec::new()));
    let cancel_cb = Arc::clone(&cancel_events);
    let mut online = OnlineState {
        next_request_id: 100,
        max_waiting: 16,
        waiting,
        active,
        slot_to_active,
        meta: HashMap::from([(
            99u64,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| {
                    if let LoopEvent::Finished { reason, .. } = ev {
                        cancel_cb.lock().expect("lock").push(reason);
                    }
                }),
                first_token: FirstToken::Observed,
                last_token_time: Some(now),
            },
        )]),
        cancelled: HashSet::from([99u64]),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: Vec::new(),
        published_ahead: None,
        pre_staged: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::new(AtomicU64::new(0)),
        harvest_scratch: Vec::new(),
        queued_tally: QueuedWorkloadTally::default(),
    };
    let metrics = OnlineMetrics::configured();
    assert!(reclaim_cancelled_retracted_snapshots(
        &mut eng2,
        &mut online,
        &metrics
    ));
    assert_eq!(eng2.retracted_snapshot_count(), 0);
    assert_eq!(eng2.snapshot_pool_counts(), (4, 2));
    assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
    assert_eq!(
        cancel_events.lock().expect("lock").as_slice(),
        &[LoopFinishReason::Cancelled]
    );
}

#[test]
fn slot_state_pool_exhaustion_never_silently_degrades_to_kv_only_snapshot() {
    use xe_wire::{
        KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_SLOT_D2H, KV_TRANSFER_STATUS_OK, SeqStepOutput,
    };

    // 1) Recurrent-state engine MUST reject KV-only snapshot preemption (empty slot_state_slots).
    let cfg_rec =
        make_in_memory_engine_config("snap_rec_guard", SpeculativeConfig::default(), 8, 4);
    let mut eng_rec = ServingEngine::new_for_in_memory_test(cfg_rec).expect("eng_rec");
    eng_rec.enable_prefix_caching(1, 4).expect("apc recurrent");
    eng_rec
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram"))
        .expect("enable dram");
    let err_rec = eng_rec
        .enable_snapshot_preemption(vec![0, 1, 2], vec![])
        .expect_err("recurrent model must reject empty slot_state_slots");
    assert!(err_rec.to_string().contains("slot_state_slots"));

    // 2) Exhausting slot_state_slots (only 1 slot) while DRAM KV slots remain MUST fall back to
    //    recompute preemption for victim #2 rather than silently degrading to a KV-only snapshot.
    let cfg = make_in_memory_engine_config("snap_slot_exhaust", SpeculativeConfig::default(), 3, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(8, 0.25).expect("dram"))
        .expect("enable dram");
    engine
        .enable_snapshot_preemption(vec![0, 1, 2, 3, 4, 5], vec![10])
        .expect("enable with 6 dram slots and 1 slot-state slot");

    let mut active = Vec::new();
    let mut slot_to_active = vec![usize::MAX; 4];
    let mut waiting = VecDeque::new();
    let now = Instant::now();
    for req_id in 1usize..=3usize {
        let slot_lease = engine.slot_pool.allocate().expect("slot");
        let page_lease = engine.kv_pool.allocate(1).expect("page");
        let pid = page_lease.ids()[0];
        engine
            .ledger
            .allocate_private_page(pid, req_id as u64)
            .expect("ledger");
        slot_to_active[slot_lease.id() as usize] = active.len();
        active.push(ActiveSequence {
            request_id: req_id,
            slot_lease,
            prefix_lease: None,
            kv_leases: vec![page_lease],
            page_ids: vec![pid],
            prompt_tokens: vec![req_id as i32; 16],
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
            current_seq_len: 16,
            last_token: req_id as i32,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 8,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        });
    }
    // Pre-populate OK receipts for step 1 (victim #1 uses dram slot 5 + state slot 10).
    {
        let mut rslot = engine.coordinator.result_slot_mut(1).expect("rslot 1");
        let outs = rslot.outputs_mut().expect("outs");
        outs[0] = SeqStepOutput {
            req_slot: 0,
            num_accepted: 3,
            accepted_tokens: [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 5, 0, 0, 0, 0, 0],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        outs[1] = SeqStepOutput {
            req_slot: 1,
            num_accepted: 3,
            accepted_tokens: [
                KV_TRANSFER_STATUS_OK,
                KV_TRANSFER_DIR_SLOT_D2H,
                10,
                0,
                0,
                0,
                0,
                0,
            ],
            next_draft_tokens: [0; 8],
            accepted_logprobs_bits: [0; 8],
        };
        let hdr = rslot.header_mut().expect("hdr");
        hdr.num_seq_results = 2;
        hdr.status_code = 0;
        hdr.completed_step_id.store(1, Ordering::Release);
        let st = engine.coordinator.arena().worker_state(0).expect("st");
        st.ready_step_id.store(1, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
        st.error_code.store(0, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("done");
    }

    // All 3 active sequences sit at seq_len=16 (boundary of 1 page) with 0 free KV pages;
    // requesting step_tokens_per_seq=17 forces 2 extra pages per sequence -> preempts 2 victims.
    let preempted = engine
        .reclaim_kv_for_decode_step(&mut active, &mut slot_to_active, &mut waiting, 17, 64)
        .expect("reclaim");
    assert_eq!(preempted, 2);
    // Victim #1 retracted with the sole slot-state slot 10; victim #2 MUST NOT silently degrade
    // to KV-only snapshot despite 5 free dram_kv_slots remaining — it falls back to `waiting`.
    assert_eq!(engine.retracted_snapshot_count(), 1);
    assert_eq!(engine.snapshot_pool_counts(), (5, 0));
    assert_eq!(waiting.len(), 1);
    assert_eq!(active.len(), 1);

    // Direct defense-in-depth guard: try_retract_active_to_snapshot(..., None) returns Ok(None)
    // when snapshot_requires_slot_state is true.
    let rejected = engine
        .try_retract_active_to_snapshot(0, &mut active, &mut slot_to_active, vec![0], None)
        .expect("guard");
    assert!(rejected.is_none());
}

#[test]
fn snapshot_preemption_dram_bounds_reconfig_and_apc_disjoint_interleaving() {
    let cfg =
        make_in_memory_engine_config("snap_dram_disjoint", SpeculativeConfig::default(), 8, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram4"))
        .expect("enable dram");

    // 1) Out-of-bounds (>= 4) and negative slots must be rejected before reserving anything.
    assert!(
        engine
            .enable_snapshot_preemption(vec![0, 4], vec![])
            .is_err()
    );
    assert!(engine.enable_snapshot_preemption(vec![-1], vec![]).is_err());

    // 2) Exclusively reserve [0, 1, 2] out of DramPrefixCache's 4-slot allocator.
    engine
        .enable_snapshot_preemption(vec![0, 1, 2], vec![10])
        .expect("reserve 0..3");
    let dram = engine.dram_cache.as_mut().expect("dram");
    assert_eq!(dram.free_slot_count(), 1);
    assert_eq!(dram.reserved_external_slot_count(), 3);

    // 3) Interleaved APC victim admissions MUST only allocate slot 3 and never alias [0, 1, 2].
    for i in 0..3u8 {
        let mut h = [0u8; 32];
        h[0] = i + 10;
        let op = dram
            .admit_victim_meta(h, 16, false, i as i32)
            .expect("apc uses slot 3");
        assert_eq!(op.dram_slot_id, 3);
    }

    // 4) Trying to expand snapshot reservation into APC-occupied slot 3 must fail atomically.
    assert!(
        engine
            .enable_snapshot_preemption(vec![0, 1, 2, 3], vec![10])
            .is_err()
    );
    assert_eq!(engine.snapshot_pool_counts(), (3, 1));
    assert_eq!(
        engine
            .dram_cache
            .as_ref()
            .expect("dram")
            .reserved_external_slot_count(),
        3
    );

    // 5) Failed enable_dram_kv_cache (invalid loading_area_ratio) MUST preserve the existing
    //    DramPrefixCache and snapshot slot reservations intact.
    let bad_dram_cfg = xe_kv::DramTierConfig {
        num_dram_blocks: 4,
        loading_area_ratio: 0.9,
        ..xe_kv::DramTierConfig::default()
    };
    assert!(engine.enable_dram_kv_cache(bad_dram_cfg).is_err());
    assert_eq!(engine.snapshot_pool_counts(), (3, 1));
    assert_eq!(
        engine
            .dram_cache
            .as_ref()
            .expect("old dram cache preserved")
            .reserved_external_slot_count(),
        3
    );
}

#[test]
fn idle_retracted_snapshot_evicts_apc_to_restore_and_drains_sleep() {
    use std::sync::atomic::AtomicBool;
    use xe_wire::{
        KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_SLOT_H2D, KV_TRANSFER_STATUS_OK,
        SeqStepOutput, StepOpcode,
    };

    // 1) Idle engine (`active.is_empty() && waiting.is_empty()`) with 1 retracted snapshot
    //    needing 2 HBM pages, while only 1 HBM page is free and 3 HBM pages are unpinned
    //    evictable APC pages (`reclaimable_kv_pages() == 4 >= 2`).
    //    `serve_loop` + `restore_ready_retracted_snapshots` MUST evict APC (using only
    //    non-reserved DRAM slot 3 if demoted), restore the snapshot, finish it, and let
    //    a queued `sleep(1)` complete cleanly without livelocking.
    let mut cfg =
        make_in_memory_engine_config("snap_apc_evict", SpeculativeConfig::default(), 4, 4);
    cfg.geometry.max_step_tokens = 64;
    cfg.geometry.max_decoder_rows = 64;
    cfg.max_prefill_chunk = 64;
    let (mut engine, mut worker) =
        ServingEngine::new_for_in_memory_worker_test(cfg).expect("engine");
    engine.enable_prefix_caching(1, 0).expect("apc");
    engine
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram"))
        .expect("enable dram");
    // Reserve DRAM slots [0, 1, 2] exclusively for snapshots, leaving slot 3 for APC demotion.
    engine
        .enable_snapshot_preemption(vec![0, 1, 2], vec![10])
        .expect("enable snap");

    // Populate 3 unpinned evictable APC pages (leaving only 1 free HBM page < 2 needed by snapshot).
    {
        let mut apc_pages = Vec::new();
        for _ in 0..3 {
            let lease = engine.kv_pool.allocate(1).expect("apc page");
            let pid = lease.ids()[0];
            engine.ledger.allocate_private_page(pid, 777).expect("priv");
            engine.ledger.promote_to_shared(pid, 777).expect("shared");
            apc_pages.push(lease);
        }
        let tree = engine.prefix_tree.as_mut().expect("tree");
        let root = tree.match_prefix(&[]);
        let _prefix_lease = tree
            .extend_prefix(root, &[55i32; 48], apc_pages)
            .expect("extend apc");
        // Drop `_prefix_lease` so all 3 APC pages are unpinned and evictable.
    }
    assert_eq!(engine.kv_pool.available(), 1);
    assert_eq!(engine.reclaimable_kv_pages(), 4);

    // Park a retracted snapshot requiring 2 HBM pages (consuming snapshot DRAM slots [1, 2] + state slot 10).
    let (snap_dram, snap_state) = engine.pop_snapshot_slots_for_test(2, true);
    assert_eq!(snap_dram, vec![1, 2]);
    assert_eq!(snap_state, Some(10));
    let now = Instant::now();
    engine.push_retracted_snapshot_for_test(RetractedSequenceSnapshot {
        request_id: 501,
        admission_id: 7,
        prompt_tokens: vec![9; 32],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        generated_tokens: vec![77],
        generated_top2: Vec::new(),
        current_seq_len: 33,
        last_token: 77,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 32,
        target_output_len: 2,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
        first_token_time: Some(now),
        last_token_time: Some(now),
        dram_kv_slots: snap_dram,
        slot_state_dram_slot: snap_state,
    });

    type TransferLog = Arc<Mutex<Vec<(u32, Vec<i32>, Vec<i32>)>>>;
    let xfer_log: TransferLog = Arc::new(Mutex::new(Vec::new()));
    let worker_log = Arc::clone(&xfer_log);
    let saw_h2d = Arc::new(AtomicBool::new(false));
    let worker_h2d = Arc::clone(&saw_h2d);
    let worker_thread = std::thread::spawn(move || {
        let mut expected_step = 1u64;
        loop {
            if worker.arena.is_aborted().unwrap_or(true) {
                break;
            }
            if let Ok(st) = worker.arena.worker_state(0) {
                let now_ns = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(1, |d| d.as_nanos() as u64);
                st.heartbeat_ns.store(now_ns, Ordering::Release);
            }
            if worker.plan_event.wait(Duration::from_millis(50)).is_err() {
                continue;
            }
            let _ = worker.plan_event.read();
            loop {
                let slot_idx = (expected_step & 1) as usize;
                let sid = {
                    let s = worker
                        .arena
                        .plan_slot(&worker.layout, slot_idx)
                        .expect("ro");
                    s.published_step_id().expect("sid")
                };
                if sid < expected_step {
                    break;
                }
                let (opcode, num_seqs, num_sample_rows) = {
                    let s = worker
                        .arena
                        .plan_slot(&worker.layout, slot_idx)
                        .expect("ro");
                    let hdr = s.header().expect("hdr");
                    (
                        hdr.opcode,
                        hdr.num_seqs as usize,
                        hdr.num_sample_rows as usize,
                    )
                };
                let pslot = worker
                    .arena
                    .plan_slot_mut(&worker.layout, slot_idx)
                    .expect("mut");
                let dirs: Vec<i32> = if opcode == StepOpcode::KvTransfer as u32 {
                    pslot.req_slot_ids().expect("dirs")[..num_seqs].to_vec()
                } else {
                    Vec::new()
                };
                let dram_ids: Vec<i32> = if opcode == StepOpcode::KvTransfer as u32 {
                    pslot.positions().expect("dram")[..num_seqs].to_vec()
                } else {
                    Vec::new()
                };
                let sample_slots: Vec<i32> = if opcode == StepOpcode::NormalStep as u32 {
                    let row_indices = pslot.sample_row_indices().expect("sr");
                    let req_slots = pslot.req_slot_ids().expect("rs");
                    (0..num_sample_rows)
                        .map(|i| req_slots[row_indices[i] as usize])
                        .collect()
                } else {
                    Vec::new()
                };
                worker_log
                    .lock()
                    .expect("lock")
                    .push((opcode, dirs.clone(), dram_ids.clone()));

                let mut rslot = worker
                    .arena
                    .result_slot_mut(&worker.layout, slot_idx)
                    .expect("rslot");
                let outs = rslot.outputs_mut().expect("outs");
                let mut n_out = 0u32;
                if opcode == StepOpcode::KvTransfer as u32 {
                    if dirs.contains(&KV_TRANSFER_DIR_H2D) {
                        worker_h2d.store(true, Ordering::Release);
                    }
                    if num_sample_rows != 0 {
                        for i in 0..num_seqs {
                            outs[i] = SeqStepOutput {
                                req_slot: i as u32,
                                num_accepted: 3,
                                accepted_tokens: [
                                    KV_TRANSFER_STATUS_OK,
                                    dirs[i],
                                    dram_ids[i],
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ],
                                next_draft_tokens: [0; 8],
                                accepted_logprobs_bits: [0; 8],
                            };
                        }
                        n_out = num_seqs as u32;
                    }
                } else if opcode == StepOpcode::NormalStep as u32 {
                    for (i, &req_slot) in sample_slots.iter().enumerate() {
                        outs[i] = SeqStepOutput {
                            req_slot: req_slot as u32,
                            num_accepted: 1,
                            accepted_tokens: [88, 0, 0, 0, 0, 0, 0, 0],
                            next_draft_tokens: [0; 8],
                            accepted_logprobs_bits: [0; 8],
                        };
                    }
                    n_out = sample_slots.len() as u32;
                }
                let rhdr = rslot.header_mut().expect("rhdr");
                rhdr.num_seq_results = n_out;
                rhdr.status_code = 0;
                rhdr.completed_step_id.store(sid, Ordering::Release);
                let st = worker.arena.worker_state(0).expect("st");
                st.ready_step_id.store(sid, Ordering::Release);
                st.status_code
                    .store(xe_wire::WORKER_STATUS_READY, Ordering::Release);
                st.error_code.store(0, Ordering::Release);
                worker.done_event.write(1).expect("done");
                expected_step += 1;
                if opcode == StepOpcode::Shutdown as u32 {
                    return;
                }
            }
        }
    });

    let handle = spawn(
        engine,
        OnlineConfig {
            eos_token_ids: Vec::new(),
            max_waiting_requests: 16,
        },
    );
    // Queue `sleep(1)` immediately: it MUST wait for the idle retracted snapshot to evict APC,
    // restore, and complete, and MUST NOT livelock.
    handle
        .sleep(1)
        .expect("sleep drains cleanly after APC eviction + snapshot restore");
    handle.wake(1).expect("wake");
    handle.shutdown();
    assert!(handle.join(Duration::from_secs(5)), "join loop");
    worker_thread.join().expect("join worker");
    assert!(saw_h2d.load(Ordering::Acquire));

    let log = xfer_log.lock().expect("lock");
    // Any APC demotion D2H must ONLY target unreserved DRAM slot 3 (never snapshot slots 0, 1, 2).
    for (op, dirs, drams) in log.iter() {
        if *op == StepOpcode::KvTransfer as u32 && dirs.contains(&KV_TRANSFER_DIR_D2H) {
            for (&d, &slot) in dirs.iter().zip(drams.iter()) {
                if d == KV_TRANSFER_DIR_D2H {
                    assert_eq!(
                        slot, 3,
                        "APC demotion must never overwrite snapshot slots 0..3"
                    );
                }
            }
        }
    }
    let h2d_idx = log
        .iter()
        .position(|(op, dirs, _)| {
            *op == StepOpcode::KvTransfer as u32
                && dirs.contains(&KV_TRANSFER_DIR_H2D)
                && dirs.contains(&KV_TRANSFER_DIR_SLOT_H2D)
        })
        .expect("expected snapshot restore H2D + SLOT_H2D");
    let sleep_idx = log
        .iter()
        .position(|(op, _, _)| *op == StepOpcode::Sleep as u32)
        .expect("expected Sleep");
    assert!(h2d_idx < sleep_idx);

    // 2) Deterministic fallback when `active.is_empty()` and non-evictable pages leave insufficient
    //    HBM even after APC eviction -> falls back to `waiting` recompute with full slot return.
    let cfg_fb = make_in_memory_engine_config("snap_idle_fb", SpeculativeConfig::default(), 4, 4);
    let mut eng_fb = ServingEngine::new_for_in_memory_test(cfg_fb).expect("eng_fb");
    eng_fb.enable_prefix_caching(1, 0).expect("apc");
    eng_fb
        .enable_dram_kv_cache(xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram"))
        .expect("enable dram");
    eng_fb
        .enable_snapshot_preemption(vec![0, 1], vec![10])
        .expect("enable snap");
    let _pinned = eng_fb.kv_pool.allocate(3).expect("pin 3 of 4 pages");
    let (fb_dram, fb_state) = eng_fb.pop_snapshot_slots_for_test(2, true);
    eng_fb.push_retracted_snapshot_for_test(RetractedSequenceSnapshot {
        request_id: 601,
        admission_id: 8,
        prompt_tokens: vec![3; 32],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        generated_tokens: vec![12],
        generated_top2: Vec::new(),
        current_seq_len: 33,
        last_token: 12,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 32,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
        first_token_time: Some(now),
        last_token_time: Some(now),
        dram_kv_slots: fb_dram,
        slot_state_dram_slot: fb_state,
    });
    let mut active_fb = Vec::new();
    let mut slots_fb = vec![usize::MAX; 4];
    let mut waiting_fb = VecDeque::new();
    let restored = eng_fb
        .restore_ready_retracted_snapshots(&mut active_fb, &mut slots_fb, &mut waiting_fb)
        .expect("deterministic fallback");
    assert_eq!(restored, 0);
    assert_eq!(eng_fb.retracted_snapshot_count(), 0);
    assert_eq!(eng_fb.snapshot_pool_counts(), (2, 1));
    assert_eq!(waiting_fb.len(), 1);
    assert_eq!(waiting_fb[0].request_id, 601);
}

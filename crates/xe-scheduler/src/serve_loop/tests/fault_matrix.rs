use super::*;

#[test]
fn fault_matrix_cancel_mid_prefill_leaks_zero_slots_pages_checkpoints_or_ledger() {
    let max_seqs = 4usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 24usize;
    let ckpt_capacity = 4usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, ckpt_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_sink = Arc::clone(&events);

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
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(11),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 1,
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
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );

    // Admit a 96-token prompt mid-prefill (only first 32 tokens / 2 KV pages + 1 checkpoint staged).
    let slot = slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![9; 96],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 32,
        computed_prompt_tokens: 32,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 96,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: vec![(32, ckpt_pool.allocate(1).expect("ckpt"))],
        checkpoint_alloc_stopped: false,
        current_seq_len: 32,
        last_token: 9,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 16,
        reserved_pages: 7,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        None,
        &mut evictions,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("mid-prefill pages");
    assert_eq!(seq.page_ids.len(), 2);
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);

    // Cancel mid-prefill before remaining prompt chunks execute.
    online.cancelled.insert(1);
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("reclaim mid-prefill")
    );
    assert!(online.active.is_empty());
    assert!(online.meta.is_empty());
    assert!(online.pre_staged.is_none());
    assert_eq!(online.slot_to_active[slot_id], usize::MAX);
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(ckpt_pool.available(), ckpt_capacity);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert!(shadow_pt.iter().all(|&c| c == dummy_page));
    ledger.verify_full_conservation().expect("ledger");
    assert_eq!(ledger.counts().free, kv_capacity);
    assert_eq!(ledger.counts().private, 0);
    assert!(matches!(
        events.lock().expect("lock").as_slice(),
        [LoopEvent::Finished {
            request_id: 1,
            reason: LoopFinishReason::Cancelled,
            cached_tokens: 0,
        }]
    ));
}

#[test]
fn fault_matrix_cancel_after_decode_ahead_discards_stale_output_and_isolates_reused_slot() {
    let max_seqs = 1usize; // Force immediate reuse of slot 0.
    let max_pages_per_seq = 4usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 16usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig::default();

    let events_a = Arc::new(Mutex::new(Vec::new()));
    let sink_a = Arc::clone(&events_a);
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
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: Some((77, false)),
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
            sink: Arc::new(move |ev| sink_a.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    let slot_a = slot_pool.allocate().expect("slot a");
    let slot_id = slot_a.id() as usize;
    let mut seq_a = ActiveSequence {
        request_id: 1,
        slot_lease: slot_a,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![10; 8],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 8,
        computed_prompt_tokens: 8,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 8,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 10,
        last_token: 42,
        generated_tokens: vec![42],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: Some((9, 2)),
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 32,
        reserved_pages: 3,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    let mut evictions = 0u64;
    seq_a
        .ensure_kv_pages_with_cache(
            10,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("pages a");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq_a);

    // Cancel seq A while decode-ahead step 77 is in flight.
    online.cancelled.insert(1);
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    assert!(
        !reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("defer reclaim")
    );
    assert_eq!(
        online.draining_finished.get(&1),
        Some(&LoopFinishReason::Cancelled)
    );

    // Stale output arrives from in-flight decode-ahead step 77 for slot 0 -> MUST be discarded!
    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [999, 998, 0, 0, 0, 0, 0, 0],
        accepted_len: 2,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let (acc, emitted) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("discard stale");
    assert_eq!((acc, emitted), (0, 0));
    assert!(
        events_a.lock().expect("lock").is_empty(),
        "stale token must never be emitted to cancelled sequence A"
    );
    assert!(online.active[0].staged_verify.is_none());

    // In-flight step drains -> retire A cleanly.
    online.published_ahead = None;
    assert!(
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire a")
    );
    assert!(online.active.is_empty());
    assert_eq!(slot_pool.available(), 1);
    assert_eq!(kv_pool.available(), kv_capacity);

    // A late/unmapped stale output for slot 0 while idle is also safely ignored.
    let (acc2, emitted2) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("ignore unmapped slot");
    assert_eq!((acc2, emitted2), (0, 0));
    assert!(shadow_pt.iter().all(|&c| c == dummy_page));

    // Immediately reuse slot 0 for Request B and verify complete isolation.
    let events_b = Arc::new(Mutex::new(Vec::new()));
    let sink_b = Arc::clone(&events_b);
    pending.fetch_add(1, Ordering::Relaxed);
    online.meta.insert(
        2,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_b.lock().expect("lock").push(ev)),
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );
    let slot_b = slot_pool.allocate().expect("reuse slot 0");
    assert_eq!(slot_b.id() as usize, slot_id);
    let mut seq_b = ActiveSequence {
        request_id: 2,
        slot_lease: slot_b,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![20; 6],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 6,
        computed_prompt_tokens: 6,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 6,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 7,
        last_token: 20,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 1,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    seq_b
        .ensure_kv_pages_with_cache(
            7,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("pages b");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq_b);

    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [123, 0, 0, 0, 0, 0, 0, 0],
        accepted_len: 1,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (_, emitted_b) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("harvest b");
    assert_eq!(emitted_b, 1);
    assert!(
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire b")
    );
    let b_ev = events_b.lock().expect("lock");
    assert!(matches!(
        b_ev.as_slice(),
        [
            LoopEvent::Token {
                request_id: 2,
                token: 123,
                ..
            },
            LoopEvent::Finished {
                request_id: 2,
                reason: LoopFinishReason::Length,
                ..
            }
        ]
    ));
    assert_eq!(slot_pool.available(), 1);
    assert_eq!(kv_pool.available(), kv_capacity);
    ledger.verify_full_conservation().expect("ledger");
}

#[test]
fn fault_matrix_partial_draft_accept_and_cancel_publishes_only_committed_prefix_to_apc() {
    let max_seqs = 2usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 16usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 4,
        ..SpeculativeConfig::default()
    };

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
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 2,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );

    // 32-token committed prompt (2 full APC pages) + staged verify of 4 drafts at pos=30..35
    // spanning onto a 3rd speculative KV page (`current_seq_len = 35` -> 3 pages).
    let slot = slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: Some(tree.match_prefix(&[])),
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: (100..132).collect(),
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 32,
        computed_prompt_tokens: 0,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 32,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 35,
        last_token: 131,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: vec![501, 502, 503, 504],
        dspark_ctx_valid: true,
        staged_verify: Some((30, 4)),
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 16,
        reserved_pages: 4,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        35,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        Some(&mut tree),
        &mut evictions,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("pages including speculative suffix");
    assert_eq!(seq.page_ids.len(), 3);
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);

    // Promote committed prompt prefix (all 2 complete 16-token prompt pages = 32 tokens;
    // the 3rd speculative suffix page must NOT be published to APC).
    promote_completed_prefixes_in_batch(
        &mut online.active,
        Some(&mut tree),
        false,
        false,
        1,
        max_pages_per_seq,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote committed prefix");
    assert_eq!(tree.cached_kv_pages(), 2);

    // Harvest partial draft accept: accepted_len = 2 (1 target + 1 draft accepted, 3 rejected).
    // `current_seq_len` rewinds from 35 -> 32 (2 pages), freeing the 3rd speculative page!
    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [700, 501, 0, 0, 0, 0, 0, 0],
        accepted_len: 2,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (acc_drafts, emitted) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("partial accept harvest");
    assert_eq!(acc_drafts, 1);
    assert_eq!(emitted, 2);
    assert_eq!(online.active[0].current_seq_len, 32);
    assert_eq!(online.active[0].page_ids.len(), 2);
    assert_eq!(
        metrics.spec_proposed_by_position[0].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_proposed_by_position[3].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_accepted_by_position[0].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_accepted_by_position[1].load(Ordering::Relaxed),
        0
    );

    // Immediately cancel right after partial accept.
    online.cancelled.insert(1);
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("cancel after partial accept")
    );
    assert!(online.active.is_empty());
    // Only the 2 committed prompt prefix pages remain in APC (unpinned & evictable);
    // the 3rd speculative suffix page was rewound and never entered APC.
    assert_eq!(tree.cached_kv_pages(), 2);
    assert_eq!(tree.evictable_kv_pages(), 2);
    assert_eq!(kv_pool.available() + tree.cached_kv_pages(), kv_capacity);
    let mut extended_probe: Vec<i32> = (100..132).collect();
    extended_probe.extend_from_slice(&[700, 501, 502, 503, 504]);
    let (matched_committed, _) = tree.peek_prefix_bounded(&extended_probe, 3);
    assert_eq!(matched_committed, 2);
    // Evicting APC returns every single physical KV page to free in both pool and ledger.
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("evict");
        }
    }
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(slot_pool.available(), max_seqs);
    ledger
        .verify_full_conservation()
        .expect("ledger conservation");
    assert_eq!(ledger.counts().free, kv_capacity);
}

#[test]
fn fault_matrix_rapid_slot_reuse_isolation_across_64_cycles() {
    let max_seqs = 1usize;
    let max_pages_per_seq = 4usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 12usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig::default();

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
        max_waiting: 8,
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

    for cycle in 1..=64u64 {
        let req_events: Arc<Mutex<Vec<LoopEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_ref = Arc::clone(&req_events);
        pending.fetch_add(1, Ordering::Relaxed);
        online.meta.insert(
            cycle,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
                first_token: FirstToken::Waiting,
                last_token_time: None,
            },
        );
        online.queued_tally.add(cycle, false, 12);
        online.queued_tally.discard(cycle);

        let slot = slot_pool.allocate().expect("slot 0");
        assert_eq!(slot.id(), 0);
        // Shadow page table row must be completely clean before every new occupant.
        assert!(shadow_pt.iter().all(|&c| c == dummy_page));

        let mut seq = ActiveSequence {
            request_id: cycle as usize,
            slot_lease: slot,
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![cycle as i32; 12],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 12,
            computed_prompt_tokens: 12,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 12,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 13,
            last_token: cycle as i32,
            generated_tokens: Vec::new(),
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
            first_token_time: None,
            last_token_time: None,
        };
        let mut evictions = 0u64;
        seq.ensure_kv_pages_with_cache(
            13,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("cycle kv");
        online.slot_to_active[0] = 0;
        online.active.push(seq);

        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        let cycle_tok = (1000 + cycle) as i32;
        online.harvest_scratch.clear();
        online.harvest_scratch.push(HarvestedOutput {
            req_slot: 0,
            accepted_tokens: [cycle_tok, 0, 0, 0, 0, 0, 0, 0],
            accepted_len: 1,
            accepted_logprobs_bits: [0; 8],
            next_draft_tokens: [0; 8],
            next_draft_len: 0,
            runner_up_token: -1,
            runner_up_logprob_bits: 0,
        });
        apply_harvested_outputs(
            &mut online,
            &metrics,
            &mut spec,
            &mut page_table,
            Some(&mut ledger),
            Instant::now(),
        )
        .expect("cycle harvest");

        if cycle % 2 == 0 {
            online.cancelled.insert(cycle);
            assert!(
                reclaim_stopped_and_cancelled(
                    &mut page_table,
                    Some(&mut ledger),
                    &mut online,
                    &metrics
                )
                .expect("cycle cancel")
            );
        } else {
            // Emit EOS on second step so odd cycles retire naturally.
            online.harvest_scratch.clear();
            online.harvest_scratch.push(HarvestedOutput {
                req_slot: 0,
                accepted_tokens: [2, 0, 0, 0, 0, 0, 0, 0],
                accepted_len: 1,
                accepted_logprobs_bits: [0; 8],
                next_draft_tokens: [0; 8],
                next_draft_len: 0,
                runner_up_token: -1,
                runner_up_logprob_bits: 0,
            });
            apply_harvested_outputs(
                &mut online,
                &metrics,
                &mut spec,
                &mut page_table,
                Some(&mut ledger),
                Instant::now(),
            )
            .expect("cycle eos harvest");
            assert!(
                retire_completed_sequences(
                    &mut page_table,
                    Some(&mut ledger),
                    &mut online,
                    &metrics
                )
                .expect("cycle retire")
            );
        }

        // Every event received by this cycle's sink MUST carry `request_id == cycle`.
        let recorded = req_events.lock().expect("lock");
        assert!(!recorded.is_empty());
        for ev in recorded.iter() {
            let ev_id = match ev {
                LoopEvent::Token { request_id, .. }
                | LoopEvent::Finished { request_id, .. }
                | LoopEvent::Failed { request_id, .. } => *request_id,
            };
            assert_eq!(ev_id, cycle, "cross-request event leak detected");
        }
        assert_eq!(online.slot_to_active[0], usize::MAX);
        assert_eq!(slot_pool.available(), 1);
        assert_eq!(kv_pool.available(), kv_capacity);
        ledger.verify_full_conservation().expect("cycle ledger");
    }

    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert!(online.queued_tally.is_empty());
    assert_eq!(online.queued_tally.summary(), QueuedWorkload::default());
}

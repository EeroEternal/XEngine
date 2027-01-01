use super::*;

#[test]
fn xe_ledger_wired_alloc_promote_dedup_evict_fence_drain_and_quarantine() {
    let page_block = 16usize;
    let max_pages_per_seq = 8usize;
    let kv_capacity = 8usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("prefix tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; 4 * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let now = Instant::now();

    // Two concurrent cold sequences with identical 30-token prompts (1 full 16-tok node + 14 tail).
    let prompt: Vec<i32> = (0..30).map(|i| 700 + i).collect();
    let mut active = Vec::new();
    for req_id in [1usize, 2usize] {
        let mut seq = admit_request_into_sequence(
            PendingRequest {
                request_id: req_id,
                prompt_tokens: prompt.clone(),
                cache_key_tokens: None,
                cache_scope: xe_kv::CacheScope::default(),
                multimodal: None,
                target_output_len: 16,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: now,
                submit_time: now,
            },
            slot_pool.allocate().expect("slot"),
            4,
            max_pages_per_seq,
            Some(&mut tree),
            false,
            &mut queries,
            &mut hits,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("admit");
        seq.prefilled_tokens = 30;
        seq.current_seq_len = 30;
        seq.ensure_kv_pages_with_cache(
            30,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc 2 pages");
        active.push(seq);
    }
    ledger.verify_full_conservation().expect("after alloc");
    let c1 = ledger.counts();
    assert_eq!((c1.free, c1.private, c1.shared), (4, 4, 0));

    // Bind seq 1's suffix page to an in-flight GPU step fence, then rewind it while fenced:
    // XeLedger must hold it in `Draining` until `mark_gpu_done` + `finish_slot` completes!
    let tok0 = ledger.acquire_slot().expect("acquire slot 0");
    let fenced_pid = active[0].page_ids[1];
    ledger
        .bind_private_to_fence(fenced_pid, 1, tok0)
        .expect("bind fence");
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block,
        max_pages_per_seq,
        dummy_page,
    );
    rewind_rejected_suffix_pages(&mut active[0], 16, Some(&mut ledger), &mut page_table)
        .expect("rewind fenced suffix");
    ledger.verify_full_conservation().expect("while draining");
    let c_drain = ledger.counts();
    assert_eq!(c_drain.draining, 1);
    assert_eq!(c_drain.free, 4);
    ledger.mark_gpu_done(tok0).expect("mark gpu done");
    let drained = ledger.finish_slot(tok0).expect("finish slot");
    assert_eq!(drained.len(), 1);
    ledger.verify_full_conservation().expect("after drain");
    let c_post_drain = ledger.counts();
    assert_eq!((c_post_drain.free, c_post_drain.draining), (5, 0));

    // Re-allocate seq 1's tail page and promote completed 16-tok prefix across both sequences:
    // canonical node 0 becomes Shared (1 page), duplicate node 0 from seq 2 returns to Free!
    active[0]
        .ensure_kv_pages_with_cache(
            30,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("realloc tail");
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        false,
        false,
        1,
        max_pages_per_seq,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote + dedup");
    ledger.verify_full_conservation().expect("after promote");
    let c_prom = ledger.counts();
    assert_eq!((c_prom.free, c_prom.private, c_prom.shared), (5, 2, 1));

    // Simulate a worker fault while seq 1's private tail page is in flight on slot 1:
    // `quarantine_inflight_pages` must quarantine it cleanly without breaking conservation.
    let tok1 = ledger.acquire_slot().expect("acquire slot 1");
    let tail_pid = active[0].kv_leases[0].ids()[0];
    ledger
        .bind_private_to_fence(tail_pid, 1, tok1)
        .expect("bind tail");
    let quarantined = ledger.quarantine_inflight_pages(xe_kv::QuarantineReason::HardwareFault);
    assert_eq!(quarantined, 1);
    ledger.verify_full_conservation().expect("after quarantine");
    let c_fault = ledger.counts();
    assert_eq!(c_fault.quarantined, 1);

    // Cancel remaining private page of seq 2 and evict shared APC page -> zero leaked private/shared.
    let seq2_tail = active[1].kv_leases[0].ids()[0];
    ledger
        .cancel_private_page(seq2_tail, 2)
        .expect("cancel seq2 tail");
    active.clear();
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("evict shared");
        }
    }
    ledger.verify_full_conservation().expect("final");
    let c_final = ledger.counts();
    assert_eq!(
        (
            c_final.free,
            c_final.private,
            c_final.shared,
            c_final.draining,
            c_final.quarantined
        ),
        (7, 0, 0, 0, 1)
    );
}

#[test]
fn xe_scheduler_emit_ledger_verification_traces() {
    use xe_kv::{KvPageState, QuarantineReason, XeLedger};

    let page_block_tokens = 16usize;
    let max_pages_per_seq = 8usize;
    let kv_cap = 8usize;

    // Trace 1: Real xe-scheduler admission + KV page allocation + double-buffer overlap +
    // mid-step cancellation -> Draining -> finish_slot -> Free (no premature reuse).
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_cap);
    let mut shadow_pt = vec![-1i32; 4 * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let mut t1 = XeLedger::new(kv_cap, 2, false)
        .expect("ledger")
        .with_tracing("sched_cancel_inflight_draining");

    let req1 = PendingRequest {
        request_id: 101,
        prompt_tokens: (0..32).collect(),
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let mut seq1 = admit_request_into_sequence(
        req1,
        slot_pool.allocate().expect("slot"),
        2,
        max_pages_per_seq,
        None,
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty_pt_slots,
    )
    .expect("admit req1");
    t1.validate_restore_slot(seq1.restore_checkpoint_id)
        .expect("restore_slot=-1 valid with APC off");
    seq1.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        None,
        &mut evictions,
        None,
        &mut shadow_pt,
        &mut dirty_pt_slots,
    )
    .expect("alloc 2 pages");
    let slot0 = t1.acquire_slot().expect("slot0");
    let req1_pages = seq1.page_ids.clone();
    assert_eq!(req1_pages.len(), 2);
    for &pid in &req1_pages {
        t1.allocate_private_page(pid, seq1.request_id as u64)
            .expect("register scheduler page");
        t1.bind_private_to_fence(pid, seq1.request_id as u64, slot0)
            .expect("bind page to slot0");
    }
    // Cancel seq1 while slot0 is in-flight -> pages MUST drain, not free immediately.
    for &pid in &req1_pages {
        let st = t1
            .cancel_private_page(pid, seq1.request_id as u64)
            .expect("cancel inflight");
        assert_eq!(st, KvPageState::Draining { fence: slot0 });
    }
    let slot1 = t1.acquire_slot().expect("overlap slot1");
    t1.mark_gpu_done(slot0).expect("slot0 gpu done");
    let drained = t1.finish_slot(slot0).expect("finish slot0");
    assert_eq!(drained.len(), req1_pages.len());
    drop(seq1);
    assert_eq!(kv_pool.available(), kv_cap);
    t1.mark_gpu_done(slot1).expect("slot1 gpu done");
    t1.finish_slot(slot1).expect("finish slot1");

    // Trace 2: Real xe-scheduler PrefixTree promotion (`promote_completed_prefixes_in_batch`) +
    // second request prefix reuse (`admit_request_into_sequence`) + eviction after release.
    let kv_pool2 = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_cap);
    let mut prefix_tree = PrefixTree::new(page_block_tokens as u32).expect("prefix_tree");
    let mut shadow_pt2 = vec![-1i32; 4 * max_pages_per_seq];
    let mut dirty2 = EMPTY_DIRTY_PT_SLOTS;
    let mut t2 = XeLedger::new(kv_cap, 2, true)
        .expect("ledger")
        .with_tracing("sched_apc_shared_promote_and_evict");

    let shared_prompt: Vec<i32> = (100..132).collect();
    let req2 = PendingRequest {
        request_id: 201,
        prompt_tokens: shared_prompt.clone(),
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let mut seq2 = admit_request_into_sequence(
        req2,
        slot_pool.allocate().expect("slot"),
        3,
        max_pages_per_seq,
        Some(&mut prefix_tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("admit req2");
    t2.validate_restore_slot(seq2.restore_checkpoint_id)
        .expect("restore_slot valid");
    seq2.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool2,
        Some(&mut prefix_tree),
        &mut evictions,
        None,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("alloc req2 pages");
    let req2_pages = seq2.page_ids.clone();
    for &pid in &req2_pages {
        t2.allocate_private_page(pid, seq2.request_id as u64)
            .expect("alloc page in ledger");
    }
    // Simulate completed prefill step on slot0, then promote completed prefix nodes.
    let s2_tok = t2.acquire_slot().expect("s2_tok");
    for &pid in &req2_pages {
        t2.bind_private_to_fence(pid, seq2.request_id as u64, s2_tok)
            .expect("bind");
    }
    t2.mark_gpu_done(s2_tok).expect("gpu done");
    t2.finish_slot(s2_tok).expect("finish");
    seq2.prefilled_tokens = 32;
    let mut active2 = vec![seq2];
    promote_completed_prefixes_in_batch(
        &mut active2,
        Some(&mut prefix_tree),
        false,
        false,
        1,
        max_pages_per_seq,
        None,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("promote completed prefix");
    for &pid in &req2_pages {
        t2.promote_to_shared(pid, 201).expect("promote to shared");
    }
    // Admit second request sharing the first 16 tokens -> hits real PrefixTree!
    let mut prompt3 = shared_prompt[..16].to_vec();
    prompt3.extend(200..216);
    let req3 = PendingRequest {
        request_id: 202,
        prompt_tokens: prompt3,
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let seq3 = admit_request_into_sequence(
        req3,
        slot_pool.allocate().expect("slot"),
        3,
        max_pages_per_seq,
        Some(&mut prefix_tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("admit req3");
    assert_eq!(seq3.cached_prefix_tokens, 16);
    let reused_pages = seq3.page_ids.clone();
    assert_eq!(reused_pages.len(), 1);
    t2.acquire_shared_reader(reused_pages[0])
        .expect("pin shared reader");
    t2.release_shared_reader(reused_pages[0])
        .expect("release shared reader");
    drop(seq3);
    active2.clear();
    // Evict unpinned prefix leaves via real allocate_kv_pages_with_eviction -> release shared refs.
    let evicted = prefix_tree.evict_lru(req2_pages.len());
    assert_eq!(evicted, req2_pages.len());
    for &pid in &req2_pages {
        t2.release_shared_ref(pid).expect("reclaim evicted shared");
    }
    assert_eq!(t2.counts().free, kv_cap);
    assert_eq!(kv_pool2.available(), kv_cap);

    // Trace 3: Real scheduler step timeout -> Quarantine permanently fences page.
    let mut t3 = XeLedger::new(kv_cap, 2, true)
        .expect("ledger")
        .with_tracing("sched_timeout_quarantine_fence");
    let q_tok = t3.acquire_slot().expect("q_tok");
    let q_pid = t3.allocate_private(301, 1).expect("q_pid")[0];
    t3.bind_private_to_fence(q_pid, 301, q_tok).expect("bind");
    t3.quarantine_page(q_pid, QuarantineReason::TimeoutUnverified)
        .expect("quarantine");
    t3.mark_gpu_done(q_tok).expect("done");
    t3.finish_slot(q_tok).expect("finish");
    assert_eq!(
        t3.page_state(q_pid).expect("state"),
        KvPageState::Quarantined {
            reason: QuarantineReason::TimeoutUnverified
        }
    );

    for ev in t1
        .trace_events()
        .iter()
        .chain(t2.trace_events().iter())
        .chain(t3.trace_events().iter())
    {
        println!("{}", ev.to_prefixed_json());
    }
}

#[test]
fn chunk_share_cap_respects_floor_alignment_and_cumulative_allowance() {
    // Normal chunk 8192, initial uncached 65536 (10% allowance = 6554), waiting short = 2048.
    let cap1 = compute_chunk_share_cap(8192, 65_536, 0, 2048, 0.5, 0.1, 4);
    assert_eq!(cap1, 6144);
    assert_eq!(cap1 % 4, 0);

    // Waiting short = 8000 exceeds 50% share floor -> chunk retains at least 4096.
    let cap2 = compute_chunk_share_cap(8192, 65_536, 0, 8000, 0.5, 0.1, 4);
    assert_eq!(cap2, 4096);

    // Near allowance exhaustion (already ceded 6000 of 6554 -> 554 left) -> cedes at most 554 (aligned).
    let cap3 = compute_chunk_share_cap(8192, 65_536, 6000, 4096, 0.5, 0.1, 4);
    assert!((8192 - 554..=8192).contains(&cap3));
    assert_eq!(cap3 % 4, 0);

    // Allowance exhausted -> reclaims full pass!
    let cap4 = compute_chunk_share_cap(8192, 65_536, 6554, 4096, 0.5, 0.1, 4);
    assert_eq!(cap4, 8192);

    // Disabled chunk sharing (ratio=0.0) -> always full pass.
    assert_eq!(
        compute_chunk_share_cap(8192, 65_536, 0, 2048, 0.0, 0.1, 4),
        8192
    );
}

#[test]
fn pbt_prefill_chunk_range_aligned_conservation_and_shrink() {
    fn check(
        prompt_len: usize,
        token_budget: usize,
        max_prefill_chunk: usize,
        align: usize,
    ) -> std::result::Result<(), String> {
        let mut cursor = 0usize;
        let mut steps = 0usize;
        let effective_cap = token_budget.min(max_prefill_chunk);
        while cursor < prompt_len {
            let range = prefill_chunk_range_aligned(
                prompt_len,
                cursor,
                token_budget,
                max_prefill_chunk,
                align,
            );
            if effective_cap == 0 {
                if range.is_some() {
                    return Err("zero budget/cap returned Some".to_owned());
                }
                return Ok(());
            }
            // When remaining > effective_cap and effective_cap < align, aligned_end may equal cursor (None).
            let Some((start, end)) = range else {
                if prompt_len - cursor <= effective_cap {
                    return Err(format!(
                        "final chunk (rem={}) unexpectedly returned None",
                        prompt_len - cursor
                    ));
                }
                if align <= 1 || effective_cap >= align {
                    return Err(format!(
                        "returned None despite align={align} <= effective_cap={effective_cap}"
                    ));
                }
                return Ok(());
            };
            if start != cursor || end <= start || end > prompt_len {
                return Err(format!(
                    "invalid range ({start},{end}) at cursor={cursor}, prompt_len={prompt_len}"
                ));
            }
            if end - start > effective_cap {
                return Err(format!(
                    "chunk {} exceeds effective_cap={effective_cap}",
                    end - start
                ));
            }
            if end < prompt_len && align > 1 && end % align != 0 {
                return Err(format!(
                    "non-final chunk end={end} not aligned to align={align}"
                ));
            }
            cursor = end;
            steps += 1;
            if steps > prompt_len + 1 {
                return Err("non-terminating chunk loop".to_owned());
            }
        }
        if prefill_chunk_range_aligned(
            prompt_len,
            prompt_len,
            token_budget,
            max_prefill_chunk,
            align,
        )
        .is_some()
        {
            return Err("completed prompt must return None".to_owned());
        }
        Ok(())
    }

    let mut seed: u64 = 0xC0DE_5EED_0001;
    let aligns = [1usize, 2, 4, 8, 16];
    for trial in 0..300usize {
        seed = splitmix64(seed);
        let prompt_len = (seed as usize) % 2049;
        seed = splitmix64(seed);
        let token_budget = (seed as usize) % 513;
        seed = splitmix64(seed);
        let max_prefill_chunk = (seed as usize) % 513;
        seed = splitmix64(seed);
        let align = aligns[(seed as usize) % aligns.len()];

        if let Err(err) = check(prompt_len, token_budget, max_prefill_chunk, align) {
            // Monotonic shrink on failure for minimal counterexample diagnostics.
            let (mut pl, mut tb, mut mc) = (prompt_len, token_budget, max_prefill_chunk);
            for _ in 0..32 {
                if pl > 1 && check(pl / 2, tb, mc, align).is_err() {
                    pl /= 2;
                } else if tb > 1 && check(pl, tb / 2, mc, align).is_err() {
                    tb /= 2;
                } else if mc > 1 && check(pl, tb, mc / 2, align).is_err() {
                    mc /= 2;
                } else {
                    break;
                }
            }
            panic!(
                "PBT trial {trial} failed: {err}; shrunk=(prompt_len={pl}, budget={tb}, max_chunk={mc}, align={align})"
            );
        }
    }
}

#[test]
fn pbt_select_graph_bucket_and_ced_rows_with_shrink() {
    use crate::compute_ced_decoder_rows;

    let max_b = *DECODE_GRAPH_BUCKETS.last().expect("non-empty buckets");
    let mut seed: u64 = 0xB0C4_E757_0002;
    for _ in 0..300usize {
        seed = splitmix64(seed);
        let rows = (seed as u32) % (max_b + 32);
        let b = select_graph_bucket(rows, &DECODE_GRAPH_BUCKETS);
        if rows == 0 || rows > max_b {
            assert_eq!(b, 0, "rows={rows} outside 1..={max_b} must map to eager 0");
        } else {
            assert!(b >= rows, "bucket {b} < rows {rows}");
            assert!(
                DECODE_GRAPH_BUCKETS.contains(&b),
                "bucket {b} not in DECODE_GRAPH_BUCKETS"
            );
            // Minimality: no strictly smaller bucket covers `rows`.
            for &cand in &DECODE_GRAPH_BUCKETS {
                if cand < b {
                    assert!(cand < rows, "smaller bucket {cand} already covered {rows}");
                }
            }
            // Idempotence: selecting on the chosen bucket returns the same bucket.
            assert_eq!(select_graph_bucket(b, &DECODE_GRAPH_BUCKETS), b);
            // Monotonicity on rows + 1 when still within max_b.
            if rows < max_b {
                assert!(select_graph_bucket(rows + 1, &DECODE_GRAPH_BUCKETS) >= b);
            }
        }

        // CED decoder row narrowing contract.
        seed = splitmix64(seed);
        let sched_toks = 1 + ((seed as u32) % 4096);
        let tail = 1 + (((seed >> 16) as u32) % 256);
        assert_eq!(compute_ced_decoder_rows(sched_toks, true, false, tail), 1);
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, true, true, tail),
            sched_toks.min(tail)
        );
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, false, false, tail),
            sched_toks
        );
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, false, true, tail),
            sched_toks
        );
    }
}

#[test]
fn pbt_request_kv_page_demand_and_effective_prefill_cap_monotonicity() {
    let mut seed: u64 = 0xD3AD_BEEF_0003;
    for _ in 0..300usize {
        seed = splitmix64(seed);
        let prompt_len = 1 + ((seed as usize) % 4096);
        seed = splitmix64(seed);
        let target_out = 1 + ((seed as usize) % 512);
        let block_tok = [16usize, 64, 128][(seed as usize >> 16) % 3];

        let d0 = request_kv_page_demand(prompt_len, target_out, block_tok);
        let d_more_prompt = request_kv_page_demand(prompt_len + 1, target_out, block_tok);
        let d_more_out = request_kv_page_demand(prompt_len, target_out + 1, block_tok);
        assert!(d_more_prompt >= d0);
        assert!(d_more_out >= d0);
        assert_eq!(
            request_kv_page_demand(prompt_len, 1, block_tok),
            prompt_len.div_ceil(block_tok)
        );

        let dec_cnt = (seed as usize >> 24) % 4;
        let pend_pref = (seed as usize >> 28) % 4;
        let max_chunk = [512usize, 1024, 2048, 4096][(seed as usize >> 32) % 4];
        let max_step = [2048usize, 4096, 8192][(seed as usize >> 36) % 3];
        let eff = effective_prefill_chunk_cap(dec_cnt, pend_pref, max_chunk, max_step);
        assert!(eff >= max_chunk);
        if dec_cnt > 0 || pend_pref > 1 || max_chunk < 2048 {
            assert_eq!(eff, max_chunk);
        } else {
            assert_eq!(eff, max_chunk.max(max_step));
        }
    }
}

#[test]
fn multimodal_salted_apc_keys_prevent_cross_image_prefix_collision() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    let prompt_tokens = vec![10, 11, 248056, 248056, 248056, 248056, 12, 13, 14];
    let keys_img_a = vec![10, 11, -101, -102, -103, -104, 12, 13, 14];
    let keys_img_b = vec![10, 11, -201, -202, -203, -204, 12, 13, 14];

    let req_a = PendingRequest {
        request_id: 1,
        prompt_tokens: prompt_tokens.clone(),
        cache_key_tokens: Some(keys_img_a.clone()),
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        target_output_len: 1,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert_eq!(req_a.apc_key_tokens(), keys_img_a.as_slice());

    let p0 = pool.allocate(1).expect("p0");
    let p1 = pool.allocate(1).expect("p1");
    let empty_lease = tree.match_prefix(&[]);
    let _lease = tree
        .extend_prefix(empty_lease, &keys_img_a[..8], vec![p0, p1])
        .expect("extend prefix");

    // Identical image keys hit all 8 cached prefix tokens (2 pages of 4).
    assert_eq!(tree.peek_prefix_bounded(&keys_img_a, 8), (2, 0));
    assert_eq!(tree.match_prefix(&keys_img_a).matched_tokens(), 8);
    // Different image with identical placeholder token_ids MUST NOT match the cached image pages!
    assert_eq!(tree.peek_prefix_bounded(&keys_img_b, 8), (0, 0));
    assert_eq!(tree.match_prefix(&keys_img_b).matched_tokens(), 0);
}

#[test]
fn speculative_config_batch_bypass_and_dspark_ctx_guard() {
    let dspark_adaptive = SpeculativeConfig {
        method: SpeculativeMethod::Dspark,
        num_speculative_tokens: 5,
        max_spec_batch_size: 12,
        allow_stochastic_verify: true,
        ..SpeculativeConfig::default()
    };
    assert!(!dspark_adaptive.is_batch_bypassed(1));
    assert!(!dspark_adaptive.is_batch_bypassed(12));
    assert!(dspark_adaptive.is_batch_bypassed(13));
    assert!(dspark_adaptive.is_batch_bypassed(32));

    let unlimited = SpeculativeConfig {
        method: SpeculativeMethod::Dspark,
        num_speculative_tokens: 5,
        max_spec_batch_size: 0,
        ..SpeculativeConfig::default()
    };
    assert!(!unlimited.is_batch_bypassed(128));

    let slot_pool = SlotPool::new(2);
    let now = Instant::now();
    let mut seq = ActiveSequence {
        request_id: 7,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: vec![0],
        prompt_tokens: vec![1, 2, 3, 4],
        cache_key_tokens: None,
        cache_scope: xe_kv::CacheScope::default(),
        multimodal: None,
        prefilled_tokens: 4,
        computed_prompt_tokens: 4,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 4,
        last_token: 4,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            seed: 42,
            ..SamplingParams::default()
        },
        constraint: None,
        target_output_len: 16,
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };

    // Lossless stochastic DSpark accepts drafts when no penalties/constraints are active.
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert_eq!(seq.pending_draft_tokens, vec![11, 12, 13, 14, 15]);

    // Presence/frequency penalties suppress speculative draft submission.
    seq.sampling.presence_penalty = 0.5;
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert!(seq.pending_draft_tokens.is_empty());

    // Once DSpark context KV is invalidated by a bypassed high-concurrency step,
    // drafts stay suppressed so stale context KV is never attended.
    seq.sampling.presence_penalty = 0.0;
    seq.dspark_ctx_valid = false;
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert!(seq.pending_draft_tokens.is_empty());
}

#[test]
fn slot_pool_dp_filter_balances_and_routes_to_fitting_dp_group() {
    let pool = SlotPool::new(8);
    assert_eq!(pool.available_by_dp(2), [4, 4, 0, 0]);

    // Default unconstrained allocation alternates DP0 (even) and DP1 (odd).
    let s0 = pool.allocate_with_dp_filter(2, |_| true).expect("s0");
    let s1 = pool.allocate_with_dp_filter(2, |_| true).expect("s1");
    assert_eq!(s0.id() % 2, 0);
    assert_eq!(s1.id() % 2, 1);

    // When DP0's per-step token budget is full (`allow_dp(0) == false`), allocation
    // skips remaining free even slots and assigns an odd DP1 slot instead of stalling.
    let s2 = pool
        .allocate_with_dp_filter(2, |d| d == 1)
        .expect("s2 on dp1");
    assert_eq!(s2.id() % 2, 1);
    assert_eq!(pool.available_by_dp(2), [3, 2, 0, 0]);
    drop((s0, s1, s2));
    assert_eq!(pool.available_by_dp(2), [4, 4, 0, 0]);
}

#[test]
fn dirty_pt_slots_coalesces_column_ranges_and_syncs_only_dirty_slice() {
    let mut dst0 = vec![-1i32; 4 * 8];
    let mut dst1 = vec![-1i32; 4 * 8];
    let mut shadow_pt = vec![99i32; 4 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;

    // Row 1 updates column 5, then columns [3..5) -> coalesced range [3, 6).
    shadow_pt[8 + 5] = 50;
    mark_dirty_pt_range(&mut dirty, 1, 5, 6);
    shadow_pt[8 + 3] = 30;
    shadow_pt[8 + 4] = 40;
    mark_dirty_pt_range(&mut dirty, 1, 3, 5);
    assert_eq!(dirty.range(0, 1), Some((3, 6)));
    assert_eq!(dirty.range(1, 1), Some((3, 6)));

    // Syncing step 0 copies ONLY columns [3..6) of row 1 into slot 0, leaving untouched
    // sentinel columns (-1) and slot 1 pending.
    sync_dirty_page_table_slice(&mut dst0, 0, 8, &shadow_pt, &mut dirty);
    assert_eq!(&dst0[8..16], &[-1, -1, -1, 30, 40, 50, -1, -1]);
    assert!(!dirty.is_dirty(0, 1));
    assert_eq!(dirty.range(1, 1), Some((3, 6)));

    // Syncing step 1 copies the pending range into slot 1 and clears it completely.
    sync_dirty_page_table_slice(&mut dst1, 1, 8, &shadow_pt, &mut dirty);
    assert_eq!(&dst1[8..16], &[-1, -1, -1, 30, 40, 50, -1, -1]);
    assert_eq!(dirty, EMPTY_DIRTY_PT_SLOTS);
}

#[test]
fn bind_step_pages_fenced_deduplicates_shared_prefix_leaves_while_keeping_pages_pinned() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(16).expect("tree");
    let mut ledger = XeLedger::new(16, 2, true).expect("ledger");

    // Populate 3 shared prefix nodes (3 physical pages) and promote them in ledger.
    let prefix_tokens: Vec<i32> = (0..48).collect();
    let shared_leases: Vec<BlockLease> = (0..3)
        .map(|_| {
            let l = kv_pool.allocate(1).expect("page");
            ledger
                .sync_allocate_private(1, l.ids())
                .expect("alloc private");
            ledger.promote_to_shared(l.ids()[0], 1).expect("promote");
            l
        })
        .collect();
    let seed_lease = tree
        .extend_prefix(tree.match_prefix(&[]), &prefix_tokens, shared_leases)
        .expect("seed prefix");
    let shared_ids = seed_lease.block_ids().to_vec();
    drop(seed_lease);

    // Admit 3 concurrent sequences matching the exact same shared prefix leaf plus 1 private page each.
    let mut active = Vec::new();
    let now = Instant::now();
    for i in 0..3usize {
        let req_id = 10 + i;
        let p_lease = tree.match_prefix(&prefix_tokens);
        assert_eq!(p_lease.block_ids(), shared_ids.as_slice());
        assert!(!p_lease.has_retained_blocks());
        let priv_lease = kv_pool.allocate(1).expect("private page");
        ledger
            .sync_allocate_private(req_id as u64, priv_lease.ids())
            .expect("sync private");
        let mut page_ids = shared_ids.clone();
        page_ids.extend_from_slice(priv_lease.ids());
        active.push(ActiveSequence {
            request_id: req_id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: Some(p_lease),
            kv_leases: vec![priv_lease],
            page_ids,
            prompt_tokens: prefix_tokens.clone(),
            cache_key_tokens: None,
            cache_scope: xe_kv::CacheScope::default(),
            multimodal: None,
            prefilled_tokens: 48,
            computed_prompt_tokens: 48,
            cached_prefix_tokens: 48,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 49,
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
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        });
    }

    let mut admissions = vec![-1; slot_pool.capacity() + 1];
    active.reverse();
    stage_slot_admissions(&mut admissions, &active);
    for seq in &active {
        assert_eq!(
            admissions[seq.slot_lease.id() as usize],
            seq.slot_lease.admission_id()
        );
    }
    assert_eq!(admissions[slot_pool.capacity()], 0);
    active.reverse();

    let token = ledger.acquire_slot().expect("slot fence");
    let mut shared_readers = Vec::new();
    let mut seen_leaves = Vec::new();
    bind_step_pages_fenced(
        &mut ledger,
        &active,
        token,
        &mut shared_readers,
        &mut seen_leaves,
    )
    .expect("bind fenced step");

    // Deduplication records each shared page exactly once for the step (3, not 3 * 3 = 9),
    // while every shared page is protected by `inflight_readers == 1` and every private page is fenced.
    assert_eq!(shared_readers, shared_ids);
    for &pid in &shared_ids {
        assert_eq!(
            ledger.page_state(pid).expect("state"),
            xe_kv::KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 1,
            }
        );
    }
    for seq in &active {
        let priv_pid = seq.kv_leases[0].ids()[0];
        assert_eq!(
            ledger.page_state(priv_pid).expect("priv state"),
            xe_kv::KvPageState::Private {
                owner_req: seq.request_id as u64,
                inflight_fence: Some(token),
            }
        );
    }

    // Releasing the step restores `inflight_readers == 0` and clears all private fences.
    ledger
        .release_shared_readers_batch(&shared_readers)
        .expect("release shared");
    ledger.mark_gpu_done(token).expect("gpu done");
    let drained = ledger.finish_slot(token).expect("finish");
    assert!(drained.is_empty());
    for &pid in &shared_ids {
        assert_eq!(
            ledger.page_state(pid).expect("state"),
            xe_kv::KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 0,
            }
        );
    }
    ledger.verify_full_conservation().expect("conservation");
}

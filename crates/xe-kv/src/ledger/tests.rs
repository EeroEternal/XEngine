use super::*;

#[test]
fn xe_ledger_async_cancel_drains_until_slot_fence_retires() {
    let mut ledger = XeLedger::new(4, 2, true).expect("valid ledger");
    let slot0 = ledger.acquire_slot().expect("slot 0");
    assert_eq!(
        slot0,
        SlotToken {
            slot: 0,
            generation: 1
        }
    );

    let pages = ledger.allocate_private(101, 2).expect("alloc 2");
    ledger
        .bind_private_to_fence(pages[0], 101, slot0)
        .expect("bind page 0");
    ledger
        .bind_private_to_fence(pages[1], 101, slot0)
        .expect("bind page 1");

    // Cancel req 101 mid-flight: pages MUST enter Draining, NOT Free!
    let st0 = ledger
        .cancel_private_page(pages[0], 101)
        .expect("cancel page 0");
    let st1 = ledger
        .cancel_private_page(pages[1], 101)
        .expect("cancel page 1");
    assert_eq!(st0, KvPageState::Draining { fence: slot0 });
    assert_eq!(st1, KvPageState::Draining { fence: slot0 });
    assert_eq!(ledger.counts().free, 2);
    assert_eq!(ledger.counts().draining, 2);

    // Another request can only allocate the 2 genuinely Free pages, NEVER the Draining ones.
    let req2_pages = ledger.allocate_private(202, 2).expect("alloc remaining 2");
    assert!(!req2_pages.contains(&pages[0]));
    assert!(!req2_pages.contains(&pages[1]));
    assert!(ledger.allocate_private(303, 1).is_err());

    // Retire slot 0 fence -> Draining pages atomically drain back to Free.
    ledger.mark_gpu_done(slot0).expect("gpu done");
    let drained = ledger.finish_slot(slot0).expect("finish slot");
    assert_eq!(drained, pages);
    assert_eq!(ledger.counts().free, 2);
    assert_eq!(ledger.counts().draining, 0);
}

#[test]
fn xe_ledger_double_buffer_war_and_stale_generation_fail_closed() {
    let mut ledger = XeLedger::new(2, 2, true).expect("valid ledger");
    let s0 = ledger.acquire_slot().expect("s0");
    let s1 = ledger.acquire_slot().expect("s1");
    assert_eq!(s0.slot, 0);
    assert_eq!(s1.slot, 1);

    // Third acquire while both slots busy MUST fail with SlotWarHazard.
    let err = ledger.acquire_slot().expect_err("must reject WAR");
    assert_eq!(
        err,
        LedgerViolation::SlotWarHazard {
            slot: 0,
            active_generation: 1
        }
    );

    // Stale generation on mark_gpu_done / finish_slot MUST fail closed.
    let stale = SlotToken {
        slot: 0,
        generation: 99,
    };
    assert!(matches!(
        ledger.mark_gpu_done(stale),
        Err(LedgerViolation::StaleSlotGeneration { .. })
    ));
    ledger.mark_gpu_done(s0).expect("gpu done s0");
    let drained = ledger.finish_slot(s0).expect("finish s0");
    assert!(drained.is_empty());

    // Next acquisition on slot 0 increments generation to 2.
    let s0_next = ledger.acquire_slot().expect("s0 gen2");
    assert_eq!(
        s0_next,
        SlotToken {
            slot: 0,
            generation: 2
        }
    );
}

#[test]
fn xe_ledger_quarantine_and_restore_slot_sentinel_guards() {
    let mut ledger_no_apc = XeLedger::new(3, 2, false).expect("valid ledger");
    assert_eq!(ledger_no_apc.validate_restore_slot(-1), Ok(None));
    assert_eq!(
        ledger_no_apc.validate_restore_slot(0),
        Err(LedgerViolation::ZeroInitRestoreSentinelCollision { raw_slot: 0 })
    );

    let p = ledger_no_apc.allocate_private(1, 1).expect("alloc")[0];
    ledger_no_apc
        .quarantine_page(p, QuarantineReason::TimeoutUnverified)
        .expect("quarantine");
    assert_eq!(ledger_no_apc.counts().quarantined, 1);
    assert_eq!(ledger_no_apc.counts().free, 2);
    // Double quarantine fails closed; page never re-enters Free.
    assert!(
        ledger_no_apc
            .quarantine_page(p, QuarantineReason::HardwareFault)
            .is_err()
    );
}

#[test]
fn xe_ledger_emit_verification_traces() {
    // Trace 1: Async ping-pong overlap + mid-flight cancel -> draining -> finish -> reuse
    let mut t1 = XeLedger::new(4, 2, true)
        .expect("t1")
        .with_tracing("async_cancel_drain");
    let _ = t1.validate_restore_slot(-1).expect("sentinel ok");
    let _ = t1.validate_restore_slot(0).expect("apc restore ok");
    let s0 = t1.acquire_slot().expect("s0");
    let p = t1.allocate_private(1, 2).expect("alloc");
    t1.bind_private_to_fence(p[0], 1, s0).expect("bind0");
    t1.bind_private_to_fence(p[1], 1, s0).expect("bind1");
    let _ = t1.cancel_private_page(p[0], 1).expect("cancel0");
    let _ = t1.cancel_private_page(p[1], 1).expect("cancel1");
    let p2 = t1.allocate_private(2, 1).expect("alloc req2");
    t1.promote_to_shared(p2[0], 2).expect("promote");
    t1.acquire_shared_reader(p2[0]).expect("reader+");
    t1.mark_gpu_done(s0).expect("gpu done");
    let _ = t1.finish_slot(s0).expect("finish");
    t1.release_shared_reader(p2[0]).expect("reader-");
    t1.release_shared_ref(p2[0]).expect("ref-");

    // Trace 2: Timeout quarantine + APC-off zero-init sentinel guard
    let mut t2 = XeLedger::new(4, 2, false)
        .expect("t2")
        .with_tracing("quarantine_and_sentinel");
    let _ = t2.validate_restore_slot(-1).expect("apc off sentinel -1");
    assert!(t2.validate_restore_slot(0).is_err());
    let qp = t2.allocate_private(10, 1).expect("alloc")[0];
    t2.quarantine_page(qp, QuarantineReason::TimeoutUnverified)
        .expect("quarantine");

    // Trace 3: Deterministic 80-step multi-request interleaved stress trace
    let mut t3 = XeLedger::new(6, 2, true)
        .expect("t3")
        .with_tracing("interleaved_stress");
    let mut rng_state: u64 = 0x2026_1201_CAFE_BABEu64;
    let mut next_u64 = || {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };
    let mut active_slots: Vec<SlotToken> = Vec::new();
    let mut gpu_done_slots: Vec<SlotToken> = Vec::new();
    let mut owned: Vec<(i32, u64)> = Vec::new();
    let mut shared: Vec<i32> = Vec::new();
    let mut next_req = 100u64;

    for _ in 0..80 {
        let pick = next_u64() % 7;
        match pick {
            0 => {
                if let Ok(tok) = t3.acquire_slot() {
                    active_slots.push(tok);
                }
            }
            1 => {
                if let Some(tok) = active_slots.first().copied() {
                    if t3.mark_gpu_done(tok).is_ok() {
                        active_slots.remove(0);
                        gpu_done_slots.push(tok);
                    }
                }
            }
            2 => {
                if let Some(tok) = gpu_done_slots.first().copied() {
                    if t3.finish_slot(tok).is_ok() {
                        gpu_done_slots.remove(0);
                    }
                }
            }
            3 => {
                next_req += 1;
                if let Ok(ps) = t3.allocate_private(next_req, 1) {
                    let pid = ps[0];
                    if let Some(&tok) = active_slots.first() {
                        let _ = t3.bind_private_to_fence(pid, next_req, tok);
                    }
                    owned.push((pid, next_req));
                }
            }
            4 => {
                if let Some((pid, req)) = owned.pop() {
                    let _ = t3.cancel_private_page(pid, req);
                }
            }
            5 => {
                if let Some((pid, req)) = owned.pop() {
                    if t3.promote_to_shared(pid, req).is_ok() {
                        shared.push(pid);
                    } else {
                        owned.push((pid, req));
                    }
                }
            }
            _ => {
                if let Some(pid) = shared.pop() {
                    let _ = t3.release_shared_ref(pid);
                }
            }
        }
    }
    // Drain remaining slots so stress trace concludes cleanly.
    for tok in active_slots {
        let _ = t3.mark_gpu_done(tok);
        gpu_done_slots.push(tok);
    }
    for tok in gpu_done_slots {
        let _ = t3.finish_slot(tok);
    }

    for ev in t1
        .trace_events()
        .iter()
        .chain(t2.trace_events().iter())
        .chain(t3.trace_events().iter())
    {
        println!("{}", ev.to_prefixed_json());
    }
}

#[derive(Debug, Clone, Copy)]
enum LedgerOp {
    AcquireSlot,
    MarkGpuDone,
    FinishSlot,
    AllocPrivate,
    BindFence,
    CancelPrivate,
    PromoteShared,
    AcquireReader,
    ReleaseReader,
    ReleaseSharedRef,
    Quarantine,
    CheckRestoreSentinel(i32),
}

fn run_ledger_ops(
    capacity: usize,
    num_slots: usize,
    apc: bool,
    ops: &[LedgerOp],
) -> Result<(), String> {
    let mut ledger =
        XeLedger::new(capacity, num_slots, apc).map_err(|e| format!("init failed: {e}"))?;
    let mut inflight: Vec<SlotToken> = Vec::new();
    let mut gpu_done: Vec<SlotToken> = Vec::new();
    let mut owned: Vec<(i32, u64)> = Vec::new();
    let mut shared: Vec<i32> = Vec::new();
    let mut readers: Vec<i32> = Vec::new();
    let mut quarantined_set: Vec<i32> = Vec::new();
    let mut next_req: u64 = 1;

    for (step_idx, &op) in ops.iter().enumerate() {
        match op {
            LedgerOp::AcquireSlot => {
                if let Ok(tok) = ledger.acquire_slot() {
                    inflight.push(tok);
                }
            }
            LedgerOp::MarkGpuDone => {
                if !inflight.is_empty() {
                    let tok = inflight.remove(0);
                    ledger
                        .mark_gpu_done(tok)
                        .map_err(|e| format!("step {step_idx} mark_gpu_done: {e}"))?;
                    gpu_done.push(tok);
                }
            }
            LedgerOp::FinishSlot => {
                if !gpu_done.is_empty() {
                    let tok = gpu_done.remove(0);
                    ledger
                        .finish_slot(tok)
                        .map_err(|e| format!("step {step_idx} finish_slot: {e}"))?;
                }
            }
            LedgerOp::AllocPrivate => {
                next_req += 1;
                if let Ok(pids) = ledger.allocate_private(next_req, 1) {
                    let pid = pids[0];
                    if quarantined_set.contains(&pid) {
                        return Err(format!(
                            "step {step_idx}: quarantined page {pid} was reallocated!"
                        ));
                    }
                    owned.push((pid, next_req));
                }
            }
            LedgerOp::BindFence => {
                if let (Some(&(pid, req)), Some(&tok)) = (owned.last(), inflight.last()) {
                    let _ = ledger.bind_private_to_fence(pid, req, tok);
                }
            }
            LedgerOp::CancelPrivate => {
                if let Some((pid, req)) = owned.pop() {
                    let was_bound = matches!(
                        ledger.page_state(pid),
                        Ok(KvPageState::Private {
                            inflight_fence: Some(_),
                            ..
                        })
                    );
                    if let Ok(next_st) = ledger.cancel_private_page(pid, req) {
                        if was_bound && matches!(next_st, KvPageState::Free) {
                            return Err(format!(
                                "step {step_idx}: in-flight page {pid} freed prematurely!"
                            ));
                        }
                    }
                }
            }
            LedgerOp::PromoteShared => {
                if let Some((pid, req)) = owned.pop() {
                    if ledger.promote_to_shared(pid, req).is_ok() {
                        shared.push(pid);
                    } else {
                        owned.push((pid, req));
                    }
                }
            }
            LedgerOp::AcquireReader => {
                if let Some(&pid) = shared.last() {
                    if ledger.acquire_shared_reader(pid).is_ok() {
                        readers.push(pid);
                    }
                }
            }
            LedgerOp::ReleaseReader => {
                if let Some(pid) = readers.pop() {
                    let _ = ledger.release_shared_reader(pid);
                }
            }
            LedgerOp::ReleaseSharedRef => {
                if let Some(pid) = shared.pop() {
                    let _ = ledger.release_shared_ref(pid);
                }
            }
            LedgerOp::Quarantine => {
                if let Some((pid, _)) = owned.pop() {
                    if ledger
                        .quarantine_page(pid, QuarantineReason::TimeoutUnverified)
                        .is_ok()
                    {
                        quarantined_set.push(pid);
                    }
                }
            }
            LedgerOp::CheckRestoreSentinel(raw) => {
                let res = ledger.validate_restore_slot(raw);
                if !apc && raw >= 0 && res.is_ok() {
                    return Err(format!(
                        "step {step_idx}: non-negative restore slot {raw} accepted with apc=false"
                    ));
                }
                if raw < -1 && res.is_ok() {
                    return Err(format!(
                        "step {step_idx}: invalid negative restore slot {raw} accepted"
                    ));
                }
            }
        }
        ledger
            .assert_conservation()
            .map_err(|e| format!("step {step_idx} conservation: {e}"))?;
        if ledger.inflight_slots() > ledger.num_slots() {
            return Err(format!(
                "step {step_idx}: inflight_slots {} > num_slots {}",
                ledger.inflight_slots(),
                ledger.num_slots()
            ));
        }
    }
    Ok(())
}

fn shrink_failing_ops(
    capacity: usize,
    num_slots: usize,
    apc: bool,
    ops: &[LedgerOp],
) -> Vec<LedgerOp> {
    let mut best = ops.to_vec();
    let mut improved = true;
    while improved && best.len() > 1 {
        improved = false;
        for i in 0..best.len() {
            let mut candidate = best.clone();
            candidate.remove(i);
            if run_ledger_ops(capacity, num_slots, apc, &candidate).is_err() {
                best = candidate;
                improved = true;
                break;
            }
        }
    }
    best
}

#[test]
fn pbt_xe_ledger_random_interleaving_with_shrink() {
    let mut rng: u64 = 0x5A57_E91E_D6E2_0001;
    let next_u64 = |s: &mut u64| -> u64 {
        *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    for trial in 0..200usize {
        let cap = 3 + (next_u64(&mut rng) as usize % 10);
        let slots = 1 + (next_u64(&mut rng) as usize % 3);
        let apc = (next_u64(&mut rng) & 1) == 1;
        let len = 10 + (next_u64(&mut rng) as usize % 35);
        let mut ops = Vec::with_capacity(len);
        for _ in 0..len {
            let tag = next_u64(&mut rng) % 12;
            let op = match tag {
                0 => LedgerOp::AcquireSlot,
                1 => LedgerOp::MarkGpuDone,
                2 => LedgerOp::FinishSlot,
                3 => LedgerOp::AllocPrivate,
                4 => LedgerOp::BindFence,
                5 => LedgerOp::CancelPrivate,
                6 => LedgerOp::PromoteShared,
                7 => LedgerOp::AcquireReader,
                8 => LedgerOp::ReleaseReader,
                9 => LedgerOp::ReleaseSharedRef,
                10 => LedgerOp::Quarantine,
                _ => {
                    let raw = match next_u64(&mut rng) % 4 {
                        0 => -1,
                        1 => 0,
                        2 => 3,
                        _ => -2,
                    };
                    LedgerOp::CheckRestoreSentinel(raw)
                }
            };
            ops.push(op);
        }
        if let Err(err) = run_ledger_ops(cap, slots, apc, &ops) {
            let shrunk = shrink_failing_ops(cap, slots, apc, &ops);
            panic!(
                "PBT trial {trial} failed (cap={cap}, slots={slots}, apc={apc}): {err}; \
                 shrunk sequence ({} -> {} ops): {:?}",
                ops.len(),
                shrunk.len(),
                shrunk
            );
        }
    }
}

#[test]
fn allocate_private_page_rejects_non_free_pages() {
    let mut ledger = XeLedger::new(4, 2, true).expect("ledger");
    let tok = ledger.acquire_slot().expect("slot");
    ledger.allocate_private_page(2, 10).expect("alloc page 2");
    assert_eq!(ledger.counts().free, 3);
    assert_eq!(ledger.counts().private, 1);
    // Double-allocating page 2 fails closed.
    assert!(matches!(
        ledger.allocate_private_page(2, 11),
        Err(LedgerViolation::IllegalPageTransition { page_id: 2, .. })
    ));
    // Draining page cannot be externally reallocated until finish_slot.
    ledger.bind_private_to_fence(2, 10, tok).expect("bind");
    ledger.cancel_private_page(2, 10).expect("cancel");
    assert!(matches!(
        ledger.allocate_private_page(2, 12),
        Err(LedgerViolation::IllegalPageTransition {
            page_id: 2,
            from: "draining",
            ..
        })
    ));
    ledger.mark_gpu_done(tok).expect("done");
    ledger.finish_slot(tok).expect("finish");
    ledger
        .allocate_private_page(2, 12)
        .expect("realloc after finish_slot");
}

#[test]
fn sync_allocate_private_and_cancel_never_leaks_free_queue() {
    let cap = 8usize;
    let mut ledger = XeLedger::new(cap, 2, true).expect("ledger");
    for round in 0..2_000u64 {
        let req_id = round + 1;
        let pid = (round % cap as u64) as i32;
        ledger
            .sync_allocate_private(req_id, &[pid])
            .expect("sync alloc");
        if round % 3 == 0 {
            let tok = ledger.acquire_slot().expect("slot");
            ledger
                .bind_private_to_fence(pid, req_id, tok)
                .expect("bind");
            ledger.cancel_private_page(pid, req_id).expect("cancel");
            ledger.mark_gpu_done(tok).expect("done");
            ledger.finish_slot(tok).expect("finish");
        } else {
            ledger.cancel_private_page(pid, req_id).expect("cancel");
        }
        assert!(
            ledger.free_queue_len() <= cap,
            "free_queue leaked to {} > capacity {} at round {round}",
            ledger.free_queue_len(),
            cap
        );
    }
    // Interleaved internal `allocate_private` still works cleanly after thousands of external cycles.
    let pages = ledger.allocate_private(99_999, cap).expect("alloc all");
    assert_eq!(pages.len(), cap);
    assert_eq!(ledger.free_queue_len(), 0);
    for pid in pages {
        ledger.cancel_private_page(pid, 99_999).expect("cancel");
    }
    assert_eq!(ledger.free_queue_len(), cap);
    ledger.verify_full_conservation().expect("conservation");
}

#[test]
fn batch_fence_and_shared_reader_ops_match_per_page_semantics_and_traces() {
    let mut ledger = XeLedger::new(8, 2, true)
        .expect("ledger")
        .with_tracing("batch_parity");
    let priv_pages = ledger.allocate_private(7, 3).expect("alloc priv");
    let shared_pages = ledger.allocate_private(8, 3).expect("alloc shared");
    for &pid in &shared_pages {
        ledger.promote_to_shared(pid, 8).expect("promote");
    }
    let tok = ledger.acquire_slot().expect("slot");
    ledger
        .bind_private_to_fence_batch(&priv_pages, 7, tok)
        .expect("bind batch");
    ledger
        .acquire_shared_readers_batch(&shared_pages)
        .expect("acquire batch");
    for &pid in &priv_pages {
        assert_eq!(
            ledger.page_state(pid).expect("priv state"),
            KvPageState::Private {
                owner_req: 7,
                inflight_fence: Some(tok),
            }
        );
    }
    for &pid in &shared_pages {
        assert_eq!(
            ledger.page_state(pid).expect("shared state"),
            KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 1,
            }
        );
    }
    // Dropping the shared cache ref while in-flight keeps the page Shared until release_batch.
    ledger
        .release_shared_ref(shared_pages[0])
        .expect("drop ref while reading");
    assert_eq!(
        ledger.page_state(shared_pages[0]).expect("still shared"),
        KvPageState::Shared {
            ref_count: 0,
            inflight_readers: 1,
        }
    );
    ledger
        .release_shared_readers_batch(&shared_pages)
        .expect("release batch");
    assert_eq!(
        ledger.page_state(shared_pages[0]).expect("reclaimed"),
        KvPageState::Free
    );
    for &pid in &shared_pages[1..] {
        assert_eq!(
            ledger.page_state(pid).expect("idle shared"),
            KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 0,
            }
        );
    }
    ledger.mark_gpu_done(tok).expect("done");
    ledger.finish_slot(tok).expect("finish");
    ledger.verify_full_conservation().expect("conservation");

    let bind_traces = ledger
        .trace_events()
        .iter()
        .filter(|e| e.action == "bind_fence")
        .count();
    let acq_traces = ledger
        .trace_events()
        .iter()
        .filter(|e| e.action == "acquire_shared_reader")
        .count();
    let rel_traces = ledger
        .trace_events()
        .iter()
        .filter(|e| e.action == "release_shared_reader")
        .count();
    assert_eq!(bind_traces, 3);
    assert_eq!(acq_traces, 3);
    assert_eq!(rel_traces, 3);

    // Error paths still fail closed with exact violations.
    assert!(matches!(
        ledger.acquire_shared_readers_batch(&[priv_pages[0]]),
        Err(LedgerViolation::IllegalPageTransition {
            from: "private",
            action: "acquire_shared_reader",
            ..
        })
    ));
    let tok2 = ledger.acquire_slot().expect("slot2");
    assert!(matches!(
        ledger.bind_private_to_fence_batch(&priv_pages, 999, tok2),
        Err(LedgerViolation::OwnerMismatch {
            expected_req: 7,
            got_req: 999,
            ..
        })
    ));
}

#[test]
fn batch_ops_are_atomic_on_mid_batch_and_duplicate_failures() {
    let mut ledger = XeLedger::new(8, 2, true)
        .expect("ledger")
        .with_tracing("batch_atomic");
    let priv_a = ledger.allocate_private(10, 1).expect("priv_a")[0];
    let priv_b = ledger.allocate_private(20, 1).expect("priv_b")[0];
    let shared_a = ledger.allocate_private(30, 1).expect("shared_a")[0];
    let shared_b = ledger.allocate_private(30, 1).expect("shared_b")[0];
    ledger.promote_to_shared(shared_a, 30).expect("promote a");
    ledger.promote_to_shared(shared_b, 30).expect("promote b");

    // 1) acquire_shared_readers_batch mid-batch failure leaves shared_a at inflight_readers=0.
    let traces_before = ledger.trace_events().len();
    assert!(matches!(
        ledger.acquire_shared_readers_batch(&[shared_a, priv_a]),
        Err(LedgerViolation::IllegalPageTransition {
            page_id,
            from: "private",
            action: "acquire_shared_reader",
        }) if page_id == priv_a
    ));
    assert_eq!(
        ledger.page_state(shared_a).expect("shared_a"),
        KvPageState::Shared {
            ref_count: 1,
            inflight_readers: 0,
        }
    );
    assert_eq!(ledger.trace_events().len(), traces_before);

    // 2) bind_private_to_fence_batch mid-batch failure leaves priv_a unfenced and slot unbound.
    let tok = ledger.acquire_slot().expect("slot");
    let traces_before = ledger.trace_events().len();
    assert!(matches!(
        ledger.bind_private_to_fence_batch(&[priv_a, priv_b], 10, tok),
        Err(LedgerViolation::OwnerMismatch {
            page_id,
            expected_req: 20,
            got_req: 10,
        }) if page_id == priv_b
    ));
    assert_eq!(
        ledger.page_state(priv_a).expect("priv_a"),
        KvPageState::Private {
            owner_req: 10,
            inflight_fence: None,
        }
    );
    assert!(ledger.slot_bound_pages[usize::from(tok.slot)].is_empty());
    assert_eq!(ledger.trace_events().len(), traces_before);

    // 3) release_shared_readers_batch mid-batch failure leaves shared_a untouched.
    ledger
        .acquire_shared_readers_batch(&[shared_a])
        .expect("acquire shared_a");
    let traces_before = ledger.trace_events().len();
    assert!(matches!(
        ledger.release_shared_readers_batch(&[shared_a, shared_b]),
        Err(LedgerViolation::IllegalPageTransition {
            page_id,
            from: "shared",
            action: "release_shared_reader",
        }) if page_id == shared_b
    ));
    assert_eq!(
        ledger.page_state(shared_a).expect("shared_a still reading"),
        KvPageState::Shared {
            ref_count: 1,
            inflight_readers: 1,
        }
    );
    assert_eq!(ledger.trace_events().len(), traces_before);

    // 4) release_shared_readers_batch duplicate over-release (including ref_count==0 reclaim)
    // rolls back page state, counts, free_queue, and emits zero trace events.
    ledger
        .release_shared_ref(shared_a)
        .expect("drop ref while inflight");
    let free_len_before = ledger.free_queue_len();
    let counts_before = ledger.counts();
    let traces_before = ledger.trace_events().len();
    assert!(matches!(
        ledger.release_shared_readers_batch(&[shared_a, shared_a]),
        Err(LedgerViolation::IllegalPageTransition {
            page_id,
            from: "free",
            action: "release_shared_reader",
        }) if page_id == shared_a
    ));
    assert_eq!(
        ledger.page_state(shared_a).expect("shared_a rolled back"),
        KvPageState::Shared {
            ref_count: 0,
            inflight_readers: 1,
        }
    );
    assert_eq!(ledger.free_queue_len(), free_len_before);
    assert_eq!(ledger.counts(), counts_before);
    assert_eq!(ledger.trace_events().len(), traces_before);

    // Releasing once now reclaims cleanly to Free.
    ledger
        .release_shared_readers_batch(&[shared_a])
        .expect("release shared_a cleanly");
    assert_eq!(
        ledger.page_state(shared_a).expect("shared_a freed"),
        KvPageState::Free
    );
    ledger.verify_full_conservation().expect("conservation");
}

#[test]
fn release_shared_readers_batch_preserves_free_queue_under_sync_allocate_private() {
    let cap = 8usize;
    let mut ledger = XeLedger::new(cap, 2, true)
        .expect("ledger")
        .with_tracing("sync_alloc_dup_release");
    // Production BlockPool path: `sync_allocate_private` leaves `in_free_queue[pid] == true`.
    let p0 = 2i32;
    let p1 = 5i32;
    ledger
        .sync_allocate_private(100, &[p0, p1])
        .expect("sync alloc");
    ledger.promote_to_shared(p0, 100).expect("promote p0");
    ledger.promote_to_shared(p1, 100).expect("promote p1");
    ledger
        .acquire_shared_readers_batch(&[p0, p1])
        .expect("acquire readers");
    // Drop cache refs while readers are in flight so a valid release transitions to Free.
    ledger.release_shared_ref(p0).expect("drop ref p0");
    ledger.release_shared_ref(p1).expect("drop ref p1");

    let queue_before = ledger.free_queue.clone();
    let in_queue_before = ledger.in_free_queue.clone();
    let counts_before = ledger.counts();
    let traces_before = ledger.trace_events().len();

    // Duplicate over-release `[p0, p1, p0]` must reject up front without touching `free_queue`.
    assert!(matches!(
        ledger.release_shared_readers_batch(&[p0, p1, p0]),
        Err(LedgerViolation::IllegalPageTransition {
            page_id,
            from: "free",
            action: "release_shared_reader",
        }) if page_id == p0
    ));
    assert_eq!(ledger.free_queue, queue_before);
    assert_eq!(ledger.in_free_queue, in_queue_before);
    assert_eq!(ledger.counts(), counts_before);
    assert_eq!(ledger.trace_events().len(), traces_before);
    assert_eq!(
        ledger.page_state(p0).expect("p0 unchanged"),
        KvPageState::Shared {
            ref_count: 0,
            inflight_readers: 1,
        }
    );
    assert_eq!(
        ledger.page_state(p1).expect("p1 unchanged"),
        KvPageState::Shared {
            ref_count: 0,
            inflight_readers: 1,
        }
    );

    // Legitimate multi-release works cleanly when readers >= occurrences.
    ledger.acquire_shared_reader(p0).expect("second reader p0");
    ledger
        .release_shared_readers_batch(&[p0, p1, p0])
        .expect("valid release with 2 readers on p0 and 1 on p1");
    assert_eq!(ledger.page_state(p0).expect("p0 free"), KvPageState::Free);
    assert_eq!(ledger.page_state(p1).expect("p1 free"), KvPageState::Free);

    // Exhausting all `cap` pages via `allocate_private` proves zero free_queue corruption.
    let all = ledger.allocate_private(200, cap).expect("allocate all cap");
    assert_eq!(all.len(), cap);
    assert_eq!(ledger.free_queue_len(), 0);
    ledger.verify_full_conservation().expect("conservation");
}

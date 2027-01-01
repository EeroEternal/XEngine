// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Persistent online `ServeLoop` (Slice Z2 of the Nebula integration plan).
//!
//! This module is a child module of `serving`, reusing the exact `ActiveSequence`,
//! whole-request KV reservation, `stage_*`, and SHM harvest machinery of
//! [`ServingEngine`] while keeping the offline benchmark/parity paths untouched.
//!
//! Threading model:
//!
//! ```text
//!   HTTP handler ──submit()──► ServeLoopHandle ──channel──► ServeLoop thread
//!        │                         │                          │  (owns engine)
//!        └──── EventSink ◄── LoopEvent (token / finished) ◄────┘
//! ```
//!
//! Cancellation and caller stop-string completion are evaluated strictly at step
//! boundaries (after the in-flight GPU step converges), preserving `SlotLease` and
//! `BlockLease` RAII invariants and clearing any pre-staged next-step plan whenever
//! active batch membership changes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::*;

#[path = "serve_loop/metrics.rs"]
mod metrics;
#[path = "serve_loop/mock.rs"]
mod mock;

use self::metrics::*;
pub use self::metrics::{
    EngineActivitySnapshot, EngineActivityState, EngineState, LoopFinishReason,
    MAX_SPEC_POSITION_DEPTH, OnlineMetrics, QueuedWorkload, QueuedWorkloadTally, RequestShape,
    StepLogprob, StepRooflineSample, StepTopLogprob, StepWorkload, TPOT_BUCKET_BOUNDS_SECS,
    TTFT_BUCKET_BOUNDS_SECS, compute_step_logprob, population_variance_u128,
};
pub use self::mock::{MockScript, spawn_mock};

#[path = "serve_loop/handle.rs"]
mod handle;
#[path = "serve_loop/helpers.rs"]
mod helpers;
use self::handle::*;
pub use self::handle::{
    EventSink, LoopEvent, OnlineConfig, PrefixCacheResetOutcome, ServeLoopHandle, SubmitError,
    SubmitRequest,
};
use self::helpers::*;

/// Spawn the persistent online loop around an already-launched [`ServingEngine`].
pub fn spawn(engine: ServingEngine, config: OnlineConfig) -> ServeLoopHandle {
    let state = Arc::new(AtomicU8::new(EngineState::Ready as u8));
    spawn_with_state(engine, config, state)
}

/// Spawn the persistent online loop sharing `state` directly with the HTTP probe state.
pub fn spawn_with_state(
    engine: ServingEngine,
    config: OnlineConfig,
    state: Arc<AtomicU8>,
) -> ServeLoopHandle {
    let geometry = engine.coordinator.config().geometry;
    let max_seqs = geometry.max_seqs as usize;
    let max_waiting = config.max_waiting_requests.max(1);
    let kv_capacity = engine
        .kv_pool
        .capacity()
        .saturating_sub(engine.loading_area_pages());
    let cmd_capacity = (max_seqs + max_waiting).saturating_mul(2).max(32);
    let (tx, rx) = std::sync::mpsc::sync_channel::<LoopCommand>(cmd_capacity);
    let mut metrics = OnlineMetrics::configured();
    metrics.restore = Arc::clone(&engine.restore_metrics);
    let metrics = Arc::new(metrics);
    let pending = Arc::new(AtomicU64::new(0));
    let handle = ServeLoopHandle {
        tx: Arc::new(Mutex::new(tx)),
        state: Arc::clone(&state),
        metrics: Arc::clone(&metrics),
        thread: Arc::new(Mutex::new(None)),
        pending: Arc::clone(&pending),
        max_in_flight_total: (max_seqs + max_waiting) as u64,
        page_block_tokens: geometry.page_block_tokens.max(1) as usize,
        max_pages_per_seq: geometry.max_pages_per_seq.max(1) as usize,
        kv_capacity,
        multi_tenant_isolation: engine.multi_tenant_isolation(),
    };
    let loop_state = Arc::clone(&state);
    let loop_metrics = Arc::clone(&metrics);
    let thread = std::thread::Builder::new()
        .name("xengine-serve-loop".to_owned())
        .spawn(move || run_loop(engine, config, rx, loop_state, loop_metrics, pending))
        .expect("spawn serve loop thread");
    if let Ok(mut guard) = handle.thread.lock() {
        *guard = Some(thread);
    }
    handle
}

fn run_loop(
    mut engine: ServingEngine,
    config: OnlineConfig,
    rx: std::sync::mpsc::Receiver<LoopCommand>,
    state: Arc<AtomicU8>,
    metrics: Arc<OnlineMetrics>,
    pending: Arc<AtomicU64>,
) {
    let max_seqs = engine.coordinator.config().geometry.max_seqs as usize;
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: config.eos_token_ids,
        next_request_id: 1,
        max_waiting: config.max_waiting_requests.max(1),
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending,
        harvest_scratch: Vec::with_capacity(max_seqs),
    };
    update_gauges(&engine, &online, &metrics);
    let single_dp_gap = std::env::var("XENGINE_IDLE_BURST_GAP_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_micros)
        .unwrap_or(engine.idle_burst_gap);
    let first_gap = std::env::var("XENGINE_IDLE_FIRST_GAP_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_micros)
        .unwrap_or(if engine.idle_first_gap.is_zero() {
            single_dp_gap
        } else {
            engine.idle_first_gap
        })
        .min(single_dp_gap);
    let adaptive = engine.adaptive_idle_bursts && engine.attention_dp_width() == 1;
    let mut bursts = BurstHistory::default();
    let idle = Duration::from_millis(2);
    let mut draining = EngineState::from_u8(state.load(Ordering::Acquire)) == EngineState::Draining;
    let mut shutting_down = false;
    let mut fault: Option<String> = None;
    let mut pending_hot_reloads: VecDeque<PendingHotReload> = VecDeque::new();
    let mut pending_prefix_resets: VecDeque<
        SyncSender<std::result::Result<PrefixCacheResetOutcome, String>>,
    > = VecDeque::new();
    let mut pending_ep_updates: VecDeque<PendingEpReplicaUpdate> = VecDeque::new();
    let mut pending_power_ops: VecDeque<PendingPowerOp> = VecDeque::new();
    let mut sleeping = EngineState::from_u8(state.load(Ordering::Acquire)) == EngineState::Sleeping;
    let mut held_waiting: VecDeque<PendingRequest> = VecDeque::new();
    let mut prefetched_cmd: Option<LoopCommand> = None;

    loop {
        loop {
            let next_cmd = if let Some(cmd) = prefetched_cmd.take() {
                Ok(cmd)
            } else {
                match rx.try_recv() {
                    Ok(cmd) => Ok(cmd),
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        let can_coalesce = !draining
                            && !shutting_down
                            && !sleeping
                            && online.published_ahead.is_none()
                            && online.pre_staged.is_none()
                            && engine.retracted_snapshot_count() == 0
                            && pending_hot_reloads.is_empty()
                            && pending_prefix_resets.is_empty()
                            && pending_ep_updates.is_empty()
                            && pending_power_ops.is_empty();
                        let rem = if can_coalesce {
                            let cfg = engine.coordinator.config();
                            let chunk_cap = cfg.max_prefill_chunk.max(1);
                            let step_cap = (cfg.geometry.max_step_tokens as usize).max(1);
                            let burst_tree = adaptive_idle_burst_tree(
                                engine.prefix_tree.as_ref(),
                                adaptive,
                                single_dp_gap,
                                online.active.is_empty(),
                                &bursts,
                                online.waiting.front(),
                            );
                            let short_burst = burst_tree.is_some_and(|tree| {
                                online.waiting.front().is_some_and(|req| {
                                    bursts.should_wait(req, tree, chunk_cap, step_cap)
                                })
                            });
                            let queued_prefill_tokens = idle_prefill_estimate(
                                &online.waiting,
                                chunk_cap,
                                step_cap,
                                burst_tree.filter(|_| short_burst),
                            );
                            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                                short_burst,
                                single_dp_gap: if adaptive && !short_burst {
                                    Duration::ZERO
                                } else {
                                    single_dp_gap
                                },
                                first_gap,
                                attention_dp_width: engine.attention_dp_width(),
                                max_prefill_coalesce_wait_ms: engine.max_prefill_coalesce_wait_ms,
                                max_seqs,
                                max_waiting: online.max_waiting,
                                queued_prefill_tokens,
                                max_step_tokens: step_cap,
                                active_empty: online.active.is_empty(),
                                waiting_len: online.waiting.len(),
                                front_elapsed: online
                                    .waiting
                                    .front()
                                    .map(|req| req.submit_time.elapsed()),
                                last_elapsed: online
                                    .waiting
                                    .back()
                                    .map(|req| req.submit_time.elapsed()),
                            })
                        } else {
                            None
                        };
                        match rem {
                            Some(wait_dur) => match rx.recv_timeout(wait_dur) {
                                Ok(cmd) => Ok(cmd),
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                    Err(std::sync::mpsc::TryRecvError::Empty)
                                }
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                    Err(std::sync::mpsc::TryRecvError::Disconnected)
                                }
                            },
                            None => Err(std::sync::mpsc::TryRecvError::Empty),
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(std::sync::mpsc::TryRecvError::Disconnected)
                    }
                }
            };
            match next_cmd {
                Ok(LoopCommand::Submit(request, reply)) => {
                    let request = *request;
                    let cur_state = EngineState::from_u8(state.load(Ordering::Acquire));
                    let sleep_pending = pending_power_ops
                        .iter()
                        .any(|op| matches!(op.kind, PowerOpKind::Sleep(_)));
                    let result = if draining
                        || shutting_down
                        || sleeping
                        || sleep_pending
                        || cur_state != EngineState::Ready
                    {
                        let unavailable = if cur_state == EngineState::Faulted {
                            EngineState::Faulted
                        } else if draining || shutting_down || cur_state == EngineState::Draining {
                            EngineState::Draining
                        } else if sleeping || sleep_pending {
                            EngineState::Sleeping
                        } else {
                            cur_state
                        };
                        Err(SubmitError::Unavailable(unavailable))
                    } else if engine.multi_tenant_isolation() && request.cache_scope.is_default() {
                        Err(SubmitError::InvalidDemand(
                            "multi-tenant mode requires a non-default cache scope".to_owned(),
                        ))
                    } else if online.waiting.len() >= online.max_waiting {
                        metrics.rejected_overloaded.fetch_add(1, Ordering::Relaxed);
                        Err(SubmitError::Overloaded)
                    } else {
                        let was_idle = online.active.is_empty()
                            && online.waiting.is_empty()
                            && engine.retracted_snapshot_count() == 0;
                        let request_id = online.next_request_id;
                        online.next_request_id += 1;
                        let now = Instant::now();
                        online.meta.insert(
                            request_id,
                            OnlineSequenceMeta {
                                sink: request.sink,
                                first_token: FirstToken::Waiting,
                                last_token_time: None,
                            },
                        );
                        engine.register_kv_pull_hint(
                            request_id as usize,
                            request.kv_pull_hint_tokens,
                        );
                        let prompt_len = request.prompt_tokens.len();
                        online.waiting.push_back(PendingRequest {
                            request_id: request_id as usize,
                            prompt_tokens: request.prompt_tokens,
                            cache_key_tokens: request.cache_key_tokens,
                            cache_scope: request.cache_scope,
                            multimodal: request.multimodal,
                            target_output_len: request.max_new_tokens.max(1),
                            sampling: request.sampling,
                            constraint: request.constraint,
                            permit_time: now,
                            submit_time: now,
                        });
                        if adaptive {
                            let apc_hit = engine.prefix_tree.as_ref().is_some_and(|tree| {
                                online.waiting.back().is_some_and(|req| {
                                    req.multimodal.is_none()
                                        && req.uncached_prompt_tokens(tree)
                                            < req.prompt_tokens.len()
                                })
                            });
                            bursts.observe_submit(was_idle, apc_hit);
                        }
                        online.queued_tally.add(request_id, false, prompt_len);
                        Ok(request_id)
                    };
                    reply.send(result);
                }
                Ok(LoopCommand::Cancel(request_id)) => {
                    online.cancelled.insert(request_id);
                }
                Ok(LoopCommand::CompleteStop(request_id)) => {
                    online.completed_stops.insert(request_id);
                }
                Ok(LoopCommand::Drain) => {
                    draining = true;
                    transition_to_draining(&state);
                    metrics.transition_activity(EngineActivityState::Draining);
                }
                Ok(LoopCommand::HotReload {
                    manifest_path,
                    flush_prefix_cache,
                    reply,
                }) => {
                    let sleep_pending = pending_power_ops
                        .iter()
                        .any(|op| matches!(op.kind, PowerOpKind::Sleep(_)));
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else if sleeping || sleep_pending {
                        let _ = reply.send(Err("engine is sleeping or entering sleep".to_owned()));
                    } else {
                        pending_hot_reloads.push_back(PendingHotReload {
                            manifest_path,
                            flush_prefix_cache,
                            reply,
                        });
                        while let Some(req) = online.waiting.pop_front() {
                            held_waiting.push_back(req);
                        }
                    }
                }
                Ok(LoopCommand::ResetPrefixCache { reply }) => {
                    let sleep_pending = pending_power_ops
                        .iter()
                        .any(|op| matches!(op.kind, PowerOpKind::Sleep(_)));
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else if sleeping || sleep_pending {
                        let _ = reply.send(Err("engine is sleeping or entering sleep".to_owned()));
                    } else {
                        pending_prefix_resets.push_back(reply);
                    }
                }
                Ok(LoopCommand::UpdateEpReplicas {
                    active_extra_replicas,
                    participating_nodes,
                    reply,
                }) => {
                    let sleep_pending = pending_power_ops
                        .iter()
                        .any(|op| matches!(op.kind, PowerOpKind::Sleep(_)));
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else if sleeping || sleep_pending {
                        let _ = reply.send(Err("engine is sleeping or entering sleep".to_owned()));
                    } else {
                        pending_ep_updates.push_back(PendingEpReplicaUpdate {
                            active_extra_replicas,
                            participating_nodes,
                            reply,
                        });
                    }
                }
                Ok(LoopCommand::Sleep { level, reply }) => {
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else if sleeping && pending_power_ops.is_empty() {
                        let _ = reply.send(Ok(()));
                    } else {
                        pending_power_ops.push_back(PendingPowerOp {
                            kind: PowerOpKind::Sleep(level),
                            reply,
                        });
                    }
                }
                Ok(LoopCommand::Wake { level, reply }) => {
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else if !sleeping && pending_power_ops.is_empty() {
                        let _ = reply.send(Ok(()));
                    } else {
                        pending_power_ops.push_back(PendingPowerOp {
                            kind: PowerOpKind::Wake(level),
                            reply,
                        });
                    }
                }
                Ok(LoopCommand::Shutdown) => {
                    draining = true;
                    shutting_down = true;
                    transition_to_draining(&state);
                    metrics.transition_activity(EngineActivityState::Draining);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    draining = true;
                    shutting_down = true;
                    break;
                }
            }
        }

        if draining && !shutting_down {
            while let Some(item) = pending_power_ops.pop_front() {
                let _ = item
                    .reply
                    .send(Err("engine is draining or shutting down".to_owned()));
            }
        }

        if shutting_down {
            while let Some(item) = pending_hot_reloads.pop_front() {
                let _ = item.reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(reply) = pending_prefix_resets.pop_front() {
                let _ = reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(item) = pending_ep_updates.pop_front() {
                let _ = item.reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(item) = pending_power_ops.pop_front() {
                let _ = item.reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(req) = held_waiting.pop_front() {
                online.waiting.push_back(req);
            }
            // Drain deadline reached or process exiting: cancel all remaining queued/active/retracted work.
            for req in &online.waiting {
                online.cancelled.insert(req.request_id as u64);
            }
            for seq in &online.active {
                online.cancelled.insert(seq.request_id as u64);
            }
            for req_id in engine.retracted_snapshot_request_ids() {
                online.cancelled.insert(req_id);
            }
        }

        let retracted_changed =
            reclaim_cancelled_retracted_snapshots(&mut engine, &mut online, &metrics);
        let geometry = engine.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let dummy_page = dummy_page_value(&engine);
        let mut page_table = ShadowPageTableHandle::new(
            &mut engine.shadow_page_table,
            &mut engine.dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        match reclaim_stopped_and_cancelled(
            &mut page_table,
            Some(&mut engine.ledger),
            &mut online,
            &metrics,
        ) {
            Ok(changed) if changed || retracted_changed => {
                update_gauges(&engine, &online, &metrics)
            }
            Ok(_) => {}
            Err(err) => {
                fault = Some(err.to_string());
                break;
            }
        }

        if shutting_down
            && online.published_ahead.is_none()
            && online.active.is_empty()
            && online.waiting.is_empty()
            && engine.retracted_snapshot_count() == 0
        {
            break;
        }

        if !pending_prefix_resets.is_empty() && online.published_ahead.is_none() {
            online.pre_staged = None;
            while let Some(reply) = pending_prefix_resets.pop_front() {
                if sleeping {
                    let _ = reply.send(Err("engine is sleeping".to_owned()));
                } else if !online.active.is_empty() || engine.retracted_snapshot_count() > 0 {
                    let _ = reply.send(Ok(PrefixCacheResetOutcome {
                        success: false,
                        evicted_pages: 0,
                    }));
                } else {
                    match engine.flush_prefix_cache() {
                        Ok(outcome) => {
                            let _ = reply.send(Ok(outcome));
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let _ = reply.send(Err(msg.clone()));
                            fault = Some(msg);
                            break;
                        }
                    }
                }
            }
            if fault.is_some() {
                while let Some(reply) = pending_prefix_resets.pop_front() {
                    let _ = reply.send(Err("engine faulted during prefix cache reset".to_owned()));
                }
                break;
            }
            update_gauges(&engine, &online, &metrics);
            continue;
        }

        online.ep_update_pending = !pending_ep_updates.is_empty();
        if !pending_ep_updates.is_empty() && online.published_ahead.is_none() {
            online.pre_staged = None;
            while let Some(item) = pending_ep_updates.pop_front() {
                match engine.execute_update_ep_replicas(
                    item.active_extra_replicas,
                    item.participating_nodes,
                ) {
                    Ok(()) => {
                        let _ = item.reply.send(Ok(()));
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        let _ = item.reply.send(Err(msg.clone()));
                        if engine.coordinator.check_workers_healthy().is_err() {
                            fault = Some(msg);
                            break;
                        }
                    }
                }
            }
            online.ep_update_pending = !pending_ep_updates.is_empty();
            if fault.is_some() {
                while let Some(item) = pending_ep_updates.pop_front() {
                    let _ = item
                        .reply
                        .send(Err("engine faulted during EP replica update".to_owned()));
                }
                break;
            }
            update_gauges(&engine, &online, &metrics);
            continue;
        }

        if !pending_hot_reloads.is_empty() {
            while let Some(req) = online.waiting.pop_front() {
                held_waiting.push_back(req);
            }
            if online.published_ahead.is_none()
                && online.active.is_empty()
                && engine.retracted_snapshot_count() == 0
            {
                online.pre_staged = None;
                while let Some(item) = pending_hot_reloads.pop_front() {
                    if sleeping {
                        let _ = item.reply.send(Err("engine is sleeping".to_owned()));
                        continue;
                    }
                    match engine
                        .execute_reload_forward(&item.manifest_path, item.flush_prefix_cache)
                    {
                        Ok(()) => {
                            let _ = item.reply.send(Ok(()));
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let _ = item.reply.send(Err(msg.clone()));
                            if engine.coordinator.check_workers_healthy().is_err() {
                                fault = Some(msg);
                                break;
                            }
                        }
                    }
                }
                while let Some(req) = held_waiting.pop_back() {
                    online.waiting.push_front(req);
                }
                if fault.is_some() {
                    while let Some(item) = pending_hot_reloads.pop_front() {
                        let _ = item
                            .reply
                            .send(Err("engine faulted during hot reload".to_owned()));
                    }
                    break;
                }
                update_gauges(&engine, &online, &metrics);
                continue;
            }
        }

        if !pending_power_ops.is_empty()
            && online.published_ahead.is_none()
            && online.active.is_empty()
            && online.waiting.is_empty()
            && engine.retracted_snapshot_count() == 0
        {
            online.pre_staged = None;
            while let Some(item) = pending_power_ops.pop_front() {
                let cur_state = EngineState::from_u8(state.load(Ordering::Acquire));
                if draining
                    || shutting_down
                    || matches!(cur_state, EngineState::Draining | EngineState::Faulted)
                {
                    let _ = item
                        .reply
                        .send(Err("engine is draining or shutting down".to_owned()));
                    continue;
                }
                match item.kind {
                    PowerOpKind::Sleep(level) => {
                        if level != 1 {
                            let _ = item.reply.send(Err(format!(
                                "unsupported sleep level {level}: only level 1 is supported"
                            )));
                            continue;
                        }
                        if sleeping {
                            let _ = item.reply.send(Ok(()));
                            continue;
                        }
                        match engine.execute_sleep(level) {
                            Ok(()) => {
                                sleeping = true;
                                let _ = transition_ready_to_sleeping(&state);
                                let _ = item.reply.send(Ok(()));
                            }
                            Err(err) => {
                                // Any failure once a level-1 sleep control step is published
                                // (including a live-worker wait_all timeout after signal_abort)
                                // leaves per-rank VMM mappings indeterminate and must fault.
                                let msg = err.to_string();
                                engine.poisoned = true;
                                state.store(EngineState::Faulted as u8, Ordering::Release);
                                let _ = item.reply.send(Err(msg.clone()));
                                fault = Some(msg);
                                break;
                            }
                        }
                    }
                    PowerOpKind::Wake(level) => {
                        if level != 1 {
                            let _ = item.reply.send(Err(format!(
                                "unsupported wake level {level}: only level 1 is supported"
                            )));
                            continue;
                        }
                        if !sleeping {
                            let _ = item.reply.send(Ok(()));
                            continue;
                        }
                        match engine.execute_wake(level) {
                            Ok(()) => {
                                sleeping = false;
                                let _ = transition_sleeping_to_ready(&state);
                                let _ = item.reply.send(Ok(()));
                            }
                            Err(err) => {
                                // Any failure once a level-1 wake control step is published
                                // leaves per-rank VMM mappings indeterminate and must fault.
                                let msg = err.to_string();
                                engine.poisoned = true;
                                state.store(EngineState::Faulted as u8, Ordering::Release);
                                let _ = item.reply.send(Err(msg.clone()));
                                fault = Some(msg);
                                break;
                            }
                        }
                    }
                }
            }
            if fault.is_some() {
                while let Some(item) = pending_power_ops.pop_front() {
                    let _ = item
                        .reply
                        .send(Err("engine faulted during sleep/wake transition".to_owned()));
                }
                break;
            }
            update_gauges(&engine, &online, &metrics);
            continue;
        }

        if sleeping
            || (online.published_ahead.is_none()
                && online.active.is_empty()
                && online.waiting.is_empty()
                && engine.retracted_snapshot_count() == 0)
        {
            metrics.transition_activity(if draining {
                EngineActivityState::Draining
            } else {
                EngineActivityState::Idle
            });
            if let Err(err) = engine.coordinator.check_workers_healthy() {
                fault = Some(err.to_string());
                break;
            }
            update_gauges(&engine, &online, &metrics);
            match rx.recv_timeout(idle) {
                Ok(cmd) => {
                    prefetched_cmd = Some(cmd);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    draining = true;
                    shutting_down = true;
                }
            }
            continue;
        }

        metrics.transition_activity(if draining {
            EngineActivityState::Draining
        } else {
            EngineActivityState::Executing
        });
        match online_step(&mut engine, &mut online, &metrics) {
            Ok(true) => {
                update_gauges(&engine, &online, &metrics);
            }
            Ok(false) => {
                metrics.transition_activity(if draining {
                    EngineActivityState::Draining
                } else {
                    EngineActivityState::Idle
                });
                if let Err(err) = engine.coordinator.check_workers_healthy() {
                    fault = Some(err.to_string());
                    break;
                }
                update_gauges(&engine, &online, &metrics);
                std::thread::sleep(idle);
            }
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        }
    }

    if let Some(message) = fault {
        eprintln!("xengine_serve engine faulted: {message}");
        engine.poisoned = true;
        state.store(EngineState::Faulted as u8, Ordering::Release);
        engine.clear_retracted_snapshots();
        let geom = engine.coordinator.config().geometry;
        let dummy_page = dummy_page_value(&engine);
        let mut page_table = ShadowPageTableHandle::new(
            &mut engine.shadow_page_table,
            &mut engine.dirty_pt_slots,
            geom.page_block_tokens as usize,
            geom.max_pages_per_seq as usize,
            dummy_page,
        );
        fail_all(
            &mut page_table,
            Some(&mut engine.ledger),
            &mut online,
            &metrics,
            &message,
        );
        update_gauges(&engine, &online, &metrics);
        online.metrics_waiting_zero(&metrics);
        // Skip graceful shutdown on fault: `Drop` signals SHM abort and reaps workers immediately.
        drop(engine);
        return;
    }

    update_gauges(&engine, &online, &metrics);
    online.metrics_waiting_zero(&metrics);
    if engine.shutdown().is_err() {
        state.store(EngineState::Faulted as u8, Ordering::Release);
    } else if state.load(Ordering::Acquire) != EngineState::Faulted as u8 {
        state.store(EngineState::Draining as u8, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "serve_loop/tests/mod.rs"]
mod tests;

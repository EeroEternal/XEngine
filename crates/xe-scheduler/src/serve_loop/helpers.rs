use super::*;

impl OnlineState {
    pub(super) fn metrics_waiting_zero(&self, metrics: &OnlineMetrics) {
        metrics.waiting.store(0, Ordering::Relaxed);
        metrics.running.store(0, Ordering::Relaxed);
        metrics.update_queued_workload(QueuedWorkload::default());
    }
}

pub(super) fn emit(online: &OnlineState, event: LoopEvent) {
    let request_id = match &event {
        LoopEvent::Token { request_id, .. }
        | LoopEvent::Finished { request_id, .. }
        | LoopEvent::Failed { request_id, .. } => *request_id,
    };
    if let Some(meta) = online.meta.get(&request_id) {
        let terminal = matches!(event, LoopEvent::Finished { .. } | LoopEvent::Failed { .. });
        (meta.sink)(event);
        if terminal {
            online.pending.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

pub(super) fn fail_all(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
    message: &str,
) {
    for request_id in online.meta.keys().copied().collect::<Vec<_>>() {
        emit(
            online,
            LoopEvent::Failed {
                request_id,
                message: message.to_owned(),
            },
        );
        metrics.failed.fetch_add(1, Ordering::Relaxed);
    }
    online.pre_staged = None;
    online.published_ahead = None;
    online.draining_finished.clear();
    online.harvest_scratch.clear();
    online.cancelled.clear();
    online.completed_stops.clear();
    online.meta.clear();
    while !online.active.is_empty() {
        let idx = online.active.len() - 1;
        let finished = online.active.swap_remove(idx);
        let slot_id = finished.slot_lease.id() as usize;
        if slot_id < online.slot_to_active.len() {
            online.slot_to_active[slot_id] = usize::MAX;
        }
        page_table.clear_row(slot_id);
        if let Some(l) = ledger.as_deref_mut() {
            let req_id = finished.request_id as u64;
            for lease in &finished.kv_leases {
                for &pid in lease.ids() {
                    let _ = l.cancel_private_page(pid, req_id);
                }
            }
            if let Some(pl) = finished.prefix_lease.as_ref() {
                for pid in pl.retained_block_ids() {
                    let _ = l.cancel_private_page(pid, req_id);
                }
            }
        }
        drop(finished);
    }
    online.waiting.clear();
    online.queued_tally.clear();
}

pub(super) fn rewind_post_eos_pages(
    seq: &mut ActiveSequence,
    ledger: Option<&mut xe_kv::XeLedger>,
    page_table: &mut ShadowPageTableHandle<'_>,
) -> Result<()> {
    if seq.prefilled_tokens < seq.prompt_tokens.len() {
        return Ok(());
    }
    let committed_len = seq.prefilled_tokens + seq.generated_tokens.len().saturating_sub(1);
    if seq.current_seq_len > committed_len {
        seq.current_seq_len = committed_len;
        rewind_rejected_suffix_pages(seq, committed_len, ledger, page_table)?;
    }
    Ok(())
}

pub(super) fn retire_active_at(
    index: usize,
    active: &mut Vec<ActiveSequence>,
    slot_to_active: &mut [usize],
    page_table: &mut ShadowPageTableHandle<'_>,
    ledger: Option<&mut xe_kv::XeLedger>,
) -> Result<()> {
    let finished = active.swap_remove(index);
    let slot_id = finished.slot_lease.id() as usize;
    slot_to_active[slot_id] = usize::MAX;
    page_table.clear_row(slot_id);
    if index < active.len() {
        let moved_slot = active[index].slot_lease.id() as usize;
        slot_to_active[moved_slot] = index;
    }
    if let Some(l) = ledger {
        let req_id = finished.request_id as u64;
        for lease in &finished.kv_leases {
            for &pid in lease.ids() {
                l.cancel_private_page(pid, req_id).map_err(ledger_err)?;
            }
        }
        if let Some(pl) = finished.prefix_lease.as_ref() {
            for pid in pl.retained_block_ids() {
                l.cancel_private_page(pid, req_id).map_err(ledger_err)?;
            }
        }
    }
    drop(finished);
    Ok(())
}

/// Reclaim cancelled or stop-string-completed sequences parked in host-DRAM snapshots.
/// Retracted snapshots are not in-flight on GPU, so releasing them and returning their
/// DRAM/slot-state slots is always safe immediately.
pub(super) fn reclaim_cancelled_retracted_snapshots(
    engine: &mut ServingEngine,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> bool {
    let removed = engine.cancel_retracted_snapshots(&online.cancelled, &online.completed_stops);
    if removed.is_empty() {
        return false;
    }
    for (id, is_stop, cached_tokens) in removed {
        online.cancelled.remove(&id);
        online.completed_stops.remove(&id);
        online.queued_tally.discard(id);
        let reason = if is_stop {
            metrics.finished.fetch_add(1, Ordering::Relaxed);
            LoopFinishReason::StopToken
        } else {
            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            LoopFinishReason::Cancelled
        };
        emit(
            online,
            LoopEvent::Finished {
                request_id: id,
                reason,
                cached_tokens,
            },
        );
        online.meta.remove(&id);
    }
    true
}

/// Reclaim cancelled or stop-string-completed sequences at a step boundary.
/// When `online.published_ahead` is in flight on the GPUs, active-sequence reclamation is
/// deferred into `online.draining_finished` until the in-flight step(s) drain.
pub(super) fn reclaim_stopped_and_cancelled(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    if online.cancelled.is_empty()
        && online.completed_stops.is_empty()
        && (online.published_ahead.is_some() || online.draining_finished.is_empty())
    {
        return Ok(false);
    }
    let mut changed = false;
    let mut active_changed = false;

    let concurrency = online.active.len();
    let mut index = 0;
    while index < online.waiting.len() {
        let id = online.waiting[index].request_id as u64;
        let is_stop = online.completed_stops.contains(&id);
        let is_cancel = online.cancelled.contains(&id);
        if is_stop || is_cancel {
            online.waiting.remove(index);
            online.queued_tally.discard(id);
            let reason = if is_stop {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::StopToken
            } else {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::Cancelled
            };
            emit(
                online,
                LoopEvent::Finished {
                    request_id: id,
                    reason,
                    cached_tokens: 0,
                },
            );
            online.meta.remove(&id);
            changed = true;
        } else {
            index += 1;
        }
    }

    if online.published_ahead.is_some() {
        for seq in &online.active {
            let id = seq.request_id as u64;
            if online.completed_stops.contains(&id) {
                online
                    .draining_finished
                    .entry(id)
                    .or_insert(LoopFinishReason::StopToken);
            } else if online.cancelled.contains(&id) {
                online
                    .draining_finished
                    .entry(id)
                    .or_insert(LoopFinishReason::Cancelled);
            }
        }
        online.pre_staged = None;
        online.cancelled.clear();
        online.completed_stops.clear();
        return Ok(changed);
    }

    let mut index = 0;
    while index < online.active.len() {
        let id = online.active[index].request_id as u64;
        let is_stop = online.completed_stops.contains(&id);
        let is_cancel = online.cancelled.contains(&id);
        let drained = online.draining_finished.remove(&id);
        if is_stop || is_cancel || drained.is_some() {
            let cached_tokens = online.active[index].cached_prefix_tokens;
            rewind_post_eos_pages(&mut online.active[index], ledger.as_deref_mut(), page_table)?;
            let shape = metrics.sample(&online.active[index], concurrency);
            retire_active_at(
                index,
                &mut online.active,
                &mut online.slot_to_active,
                page_table,
                ledger.as_deref_mut(),
            )?;
            let reason = if let Some(prev) = drained {
                if prev == LoopFinishReason::Cancelled {
                    metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                } else {
                    metrics.finished.fetch_add(1, Ordering::Relaxed);
                }
                prev
            } else if is_stop {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::StopToken
            } else {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::Cancelled
            };
            emit(
                online,
                LoopEvent::Finished {
                    request_id: id,
                    reason,
                    cached_tokens,
                },
            );
            metrics.record_shape(shape, reason);
            online.meta.remove(&id);
            changed = true;
            active_changed = true;
        } else {
            index += 1;
        }
    }

    if active_changed {
        online.pre_staged = None;
    }
    online.cancelled.clear();
    online.completed_stops.clear();
    Ok(changed)
}

/// Retire active sequences that reached `target_output_len`, emitted an EOS token, or finished
/// draining an overlapped decode burst.
/// Returns `true` if any active sequence retired (invalidating any `pre_staged` step).
pub(super) fn retire_completed_sequences(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    if online.published_ahead.is_some() {
        for seq in &online.active {
            let request_id = seq.request_id as u64;
            let prefill_done = seq.prefilled_tokens == seq.prompt_tokens.len();
            let generated = seq.generated_tokens.len();
            let eos = !seq.sampling.ignore_eos
                && prefill_done
                && generated > 0
                && online.eos_tokens.contains(&(seq.last_token as u32));
            if generated >= seq.target_output_len || eos {
                let reason = if eos {
                    LoopFinishReason::StopToken
                } else {
                    LoopFinishReason::Length
                };
                online.draining_finished.entry(request_id).or_insert(reason);
            }
        }
        return Ok(false);
    }

    let mut any_retired = false;
    let concurrency = online.active.len();
    let mut index = 0;
    while index < online.active.len() {
        let (request_id, prefill_done, generated, target, last_token, ignore_eos, cached_tokens) = {
            let seq = &online.active[index];
            (
                seq.request_id as u64,
                seq.prefilled_tokens == seq.prompt_tokens.len(),
                seq.generated_tokens.len(),
                seq.target_output_len,
                seq.last_token,
                seq.sampling.ignore_eos,
                seq.cached_prefix_tokens,
            )
        };
        let drained = online.draining_finished.remove(&request_id);
        let eos = !ignore_eos
            && prefill_done
            && generated > 0
            && online.eos_tokens.contains(&(last_token as u32));
        if drained.is_some() || generated >= target || eos {
            rewind_post_eos_pages(&mut online.active[index], ledger.as_deref_mut(), page_table)?;
            let shape = metrics.sample(&online.active[index], concurrency);
            retire_active_at(
                index,
                &mut online.active,
                &mut online.slot_to_active,
                page_table,
                ledger.as_deref_mut(),
            )?;
            let reason = drained.unwrap_or(if eos {
                LoopFinishReason::StopToken
            } else {
                LoopFinishReason::Length
            });
            emit(
                online,
                LoopEvent::Finished {
                    request_id,
                    reason,
                    cached_tokens,
                },
            );
            metrics.record_shape(shape, reason);
            online.meta.remove(&request_id);
            if reason == LoopFinishReason::Cancelled {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
            }
            any_retired = true;
        } else {
            index += 1;
        }
    }
    if any_retired {
        online.pre_staged = None;
    }
    Ok(any_retired)
}

/// Execute at most one GPU step (`Ok(false)` when no sequence is currently runnable).
pub(super) fn online_step(
    engine: &mut ServingEngine,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    let geometry = engine.coordinator.config().geometry;
    let max_seqs = geometry.max_seqs as usize;
    let max_step_tokens = geometry.max_step_tokens as usize;
    let max_prefill_chunk = engine.coordinator.config().max_prefill_chunk;
    let page_block_tokens = geometry.page_block_tokens as usize;
    let max_pages_per_seq = geometry.max_pages_per_seq as usize;

    let step_now = Instant::now();
    let waiting_admissible = engine.front_request_admissible(
        &online.active,
        &online.waiting,
        max_seqs,
        page_block_tokens,
        step_now,
    );

    let has_retracted_snapshots = engine.retracted_snapshot_count() > 0;
    if online.published_ahead.is_none()
        && online.active.is_empty()
        && !waiting_admissible
        && !has_retracted_snapshots
    {
        online.pre_staged = None;
        return Ok(false);
    }

    // Discard pre-staged pure-decode plan if a newly arrived request or retracted snapshot is ready.
    if waiting_admissible || has_retracted_snapshots {
        online.pre_staged = None;
    }

    let mut ahead_promise = None;
    let step_id = if let Some((ahead_sid, promise)) = online.published_ahead.take() {
        ahead_promise = Some(promise);
        online.consecutive_prefills = 0;
        ahead_sid
    } else if let Some(next_sid) = online.pre_staged.take() {
        engine.step_cursor = next_sid;
        {
            let mut plan = engine.coordinator.plan_slot_mut(next_sid)?;
            for (index, seq) in online.active.iter_mut().enumerate() {
                let (token, lookback) = seq.revise_overlapped_decode();
                plan.token_ids_mut()?[index] = token;
                plan.engram_prev_window_mut()?[index * 3..index * 3 + 3].copy_from_slice(&lookback);
            }
        }
        online.consecutive_prefills = 0;
        next_sid
    } else {
        engine.prepare_dram_tier_for_step(
            &online.active,
            &online.waiting,
            max_seqs,
            page_block_tokens,
            step_now,
        )?;
        let eff_spec_k = engine
            .speculative
            .draft_width_with_context(online.active.len(), || {
                let mut kv = 0u64;
                let mut mixed = false;
                for seq in &online.active {
                    if seq.prefilled_tokens == seq.prompt_tokens.len() {
                        kv = kv.saturating_add(seq.current_seq_len as u64);
                    } else {
                        mixed = true;
                    }
                }
                (kv, mixed)
            });
        let step_tokens_per_seq = 1 + 2 * eff_spec_k;
        if engine.retracted_snapshot_count() > 0 {
            let waiting_before_restore = online.waiting.len();
            let _ = engine.restore_ready_retracted_snapshots(
                &mut online.active,
                &mut online.slot_to_active,
                &mut online.waiting,
            )?;
            let fallback_requeued = online.waiting.len().saturating_sub(waiting_before_restore);
            for req in online.waiting.iter().take(fallback_requeued) {
                online
                    .queued_tally
                    .add(req.request_id as u64, true, req.prompt_tokens.len());
            }
        }
        let waiting_before_preempt = online.waiting.len();
        let preempted = engine.reclaim_kv_for_decode_step(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            step_tokens_per_seq,
            max_step_tokens,
        )?;
        if preempted > 0 {
            let requeued = online.waiting.len().saturating_sub(waiting_before_preempt);
            metrics.preemptions.fetch_add(preempted, Ordering::Relaxed);
            for req in online.waiting.iter().take(requeued) {
                online
                    .queued_tally
                    .add(req.request_id as u64, true, req.prompt_tokens.len());
            }
        }
        let active_before_mm = online.active.len();
        engine.prepare_admissible_multimodal_requests(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            max_seqs,
            page_block_tokens,
            max_pages_per_seq,
            step_now,
        )?;
        online.mark_admissions(active_before_mm, step_now);
        let waiting_admissible = engine.front_request_admissible(
            &online.active,
            &online.waiting,
            max_seqs,
            page_block_tokens,
            step_now,
        );
        if online.active.is_empty() && !waiting_admissible {
            return Ok(false);
        }
        engine.step_cursor += 1;
        let sid = engine.step_cursor;
        let mut decode_active_count = 0usize;
        let mut decode_active_kv = 0u64;
        for seq in &online.active {
            if seq.prefilled_tokens == seq.prompt_tokens.len() {
                decode_active_count += 1;
                decode_active_kv = decode_active_kv.saturating_add(seq.current_seq_len as u64);
            }
        }
        let has_partial_prefill = decode_active_count != online.active.len();
        let use_spec_mixed = engine.max_mixed_step_tokens.is_some_and(|mixed_cap| {
            should_use_spec_mixed_step(
                SpecMixedStepGate {
                    spec_enabled: engine.speculative.enabled(),
                    spec_mixed_prefill: engine.spec_mixed_prefill,
                    num_spec_tokens: engine.speculative.effective_num_tokens_for_step(
                        decode_active_count,
                        decode_active_kv,
                        true,
                    ),
                    decode_active_count,
                    total_active_count: online.active.len(),
                    has_partial_prefill,
                    max_seqs,
                    mixed_cap,
                    max_prefill_coalesce_wait_ms: engine.max_prefill_coalesce_wait_ms,
                },
                &online.waiting,
            )
        });
        if (!engine.speculative.enabled() || use_spec_mixed)
            && let Some(mixed_cap) = engine.max_mixed_step_tokens
        {
            let can_attempt_mixed = has_partial_prefill || waiting_admissible;
            if can_attempt_mixed {
                let active_before_stage = online.active.len();
                let outcome = engine.stage_mixed_step(
                    sid,
                    mixed_cap,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )?;
                if use_spec_mixed {
                    record_spec_mixed_plan(metrics, &outcome);
                }
                match outcome {
                    MixedStepOutcome::MixedOrPrefill { .. } => {
                        online.mark_admissions(active_before_stage, step_now);
                        online.consecutive_prefills += 1;
                    }
                    MixedStepOutcome::PureDecodeFallback => {
                        // `stage_mixed_step` already staged the pure-decode plan and advanced
                        // `seq.current_seq_len`; never call `stage_decode_step` a second time.
                        online.consecutive_prefills = 0;
                    }
                }
            } else {
                engine.stage_decode_step(
                    sid,
                    &mut online.active,
                    page_block_tokens,
                    max_pages_per_seq,
                    true,
                )?;
                online.consecutive_prefills = 0;
            }
        } else {
            let run_prefill = (has_partial_prefill || waiting_admissible)
                && should_schedule_prefill(
                    decode_active_count,
                    online.active.len(),
                    has_partial_prefill,
                    max_seqs,
                    max_step_tokens,
                    max_prefill_chunk,
                    &online.waiting,
                    online.consecutive_prefills,
                    engine.prefill_policy.max_consecutive_prefills,
                    engine.max_prefill_coalesce_wait_ms,
                );
            if run_prefill {
                let active_before_stage = online.active.len();
                engine.stage_prefill_step(
                    sid,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )?;
                online.mark_admissions(active_before_stage, step_now);
                online.consecutive_prefills += 1;
            } else {
                let spec_width = 1 + engine.speculative.num_speculative_tokens;
                let max_ctx = engine
                    .coordinator
                    .config()
                    .launch
                    .max_model_len
                    .unwrap_or(max_pages_per_seq * page_block_tokens);
                let mid = online.active.len().div_ceil(2);
                let can_enter_pp_1f1b = engine.pp_decode_pipeline
                    && !has_partial_prefill
                    && !waiting_admissible
                    && online.draining_finished.is_empty()
                    && online.cancelled.is_empty()
                    && online.completed_stops.is_empty()
                    && pp_1f1b_cohorts_eligible(&online.active, mid, max_ctx, spec_width);
                if can_enter_pp_1f1b {
                    engine.stage_decode_step(
                        sid,
                        &mut online.active[..mid],
                        page_block_tokens,
                        max_pages_per_seq,
                        true,
                    )?;
                    online.pp_1f1b_split = Some((mid, true));
                } else {
                    engine.stage_decode_step(
                        sid,
                        &mut online.active,
                        page_block_tokens,
                        max_pages_per_seq,
                        true,
                    )?;
                }
                online.consecutive_prefills = 0;
            }
        }
        sid
    };

    let post_admit_waiting_admissible = engine.front_request_admissible(
        &online.active,
        &online.waiting,
        max_seqs,
        page_block_tokens,
        Instant::now(),
    );
    let has_prefix_cache = engine.has_prefix_cache();
    let stop_overlap = !online.draining_finished.is_empty()
        || !online.cancelled.is_empty()
        || !online.completed_stops.is_empty()
        || online.ep_update_pending;

    if let Some((mid, next_is_b)) = online.pp_1f1b_split {
        let spec_width = 1 + engine.speculative.num_speculative_tokens;
        let max_ctx = engine
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                engine.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                engine.publish_step_fenced(step_id, &online.active)?;
                online.steps += 1;
                true
            }
        };
        if publish_next {
            let next_sid = engine.step_cursor + 1;
            engine.step_cursor = next_sid;
            let cohort_slice = if next_is_b {
                &mut online.active[mid..]
            } else {
                &mut online.active[..mid]
            };
            engine.stage_decode_step(
                next_sid,
                cohort_slice,
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            let next_promise = !stop_overlap
                && !post_admit_waiting_admissible
                && decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                    <= engine.reclaimable_kv_pages()
                && pp_1f1b_cohorts_eligible(&online.active, mid, max_ctx, spec_width);
            if next_promise {
                engine.or_plan_flags(next_sid, STEP_FLAG_NEXT_PREPUBLISHED)?;
            }
            engine.publish_step_fenced(next_sid, &online.active)?;
            online.steps += 1;
            online.published_ahead = Some((next_sid, next_promise));
            online.pp_1f1b_split = Some((mid, !next_is_b));
        } else {
            online.pp_1f1b_split = None;
        }
    } else {
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                let overlap_kv_fits =
                    decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                        <= engine.reclaimable_kv_pages();
                let has_pending_drafts = online
                    .active
                    .iter()
                    .any(|seq| !seq.pending_draft_tokens.is_empty());
                let spec_active_for_overlap = engine.speculative.enabled()
                    && !engine.speculative.is_batch_bypassed(online.active.len())
                    && (engine.speculative.method != SpeculativeMethod::Ngram
                        || has_pending_drafts);
                let promise = engine.device_token_overlap
                    && !spec_active_for_overlap
                    && !stop_overlap
                    && overlap_kv_fits
                    && engine.plan_flags(step_id)? & STEP_FLAG_DECODE_ONLY != 0
                    && decode_continues_for_all(
                        &online.active,
                        post_admit_waiting_admissible,
                        0,
                        has_prefix_cache,
                    );
                if promise {
                    engine.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                }
                engine.publish_step_fenced(step_id, &online.active)?;
                online.steps += 1;
                promise
            }
        };

        if publish_next {
            let has_pending_drafts_next = online
                .active
                .iter()
                .any(|seq| !seq.pending_draft_tokens.is_empty());
            if engine.speculative.method == SpeculativeMethod::Ngram && has_pending_drafts_next {
                for seq in &mut online.active {
                    seq.pending_draft_tokens.clear();
                }
            }
            let next_sid = engine.step_cursor + 1;
            engine.step_cursor = next_sid;
            engine.stage_decode_step(
                next_sid,
                &mut online.active,
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            let next_overlap_kv_fits =
                decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                    <= engine.reclaimable_kv_pages();
            let spec_active_for_next = engine.speculative.enabled()
                && !engine.speculative.is_batch_bypassed(online.active.len())
                && (engine.speculative.method != SpeculativeMethod::Ngram
                    || has_pending_drafts_next);
            let next_promise = !spec_active_for_next
                && !stop_overlap
                && next_overlap_kv_fits
                && decode_continues_for_all(
                    &online.active,
                    post_admit_waiting_admissible,
                    1,
                    has_prefix_cache,
                );
            let mut flags = STEP_FLAG_DEVICE_TOKENS;
            if next_promise {
                flags |= STEP_FLAG_NEXT_PREPUBLISHED;
            }
            engine.or_plan_flags(next_sid, flags)?;
            engine.publish_step_fenced(next_sid, &online.active)?;
            online.steps += 1;
            online.published_ahead = Some((next_sid, next_promise));
        } else if ahead_promise.is_none()
            && !engine.device_token_overlap
            && (!engine.speculative.enabled()
                || engine.speculative.is_batch_bypassed(online.active.len()))
            && !stop_overlap
            && decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                <= engine.reclaimable_kv_pages()
            && decode_continues_for_all(
                &online.active,
                post_admit_waiting_admissible,
                0,
                has_prefix_cache,
            )
        {
            let next_sid = engine.step_cursor + 1;
            engine.stage_decode_step(
                next_sid,
                &mut online.active,
                page_block_tokens,
                max_pages_per_seq,
                false,
            )?;
            online.pre_staged = Some(next_sid);
        }
    }

    engine.wait_step_completed_fenced(step_id)?;
    let now = Instant::now();
    let step_wall_us = now.duration_since(step_now).as_micros() as u64;
    let cur_l2_restored = engine
        .dram_tier_stats()
        .map_or(0, |s| s.dram_hits_tokens)
        .saturating_add(engine.shared_l2_stats().map_or(0, |s| s.pull_hits_tokens));
    let restored_tokens = cur_l2_restored
        .saturating_sub(online.prev_l2_restored_tokens)
        .min(u32::MAX as u64) as u32;
    online.prev_l2_restored_tokens = cur_l2_restored;
    let (plan_scheduled_rows, plan_graph_rows) = engine.plan_row_counts(step_id).unwrap_or((0, 0));
    let mut step_workload = build_step_workload(
        &online.active,
        restored_tokens,
        plan_scheduled_rows,
        plan_graph_rows,
        step_wall_us,
        xe_kv::now_unix_ms(),
    );

    engine.harvested_outputs_into(step_id, &mut online.harvest_scratch)?;

    engine.promote_completed_prefixes(&mut online.active, max_pages_per_seq)?;

    let dummy_page = dummy_page_value(engine);
    let mut page_table = ShadowPageTableHandle::new(
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (accepted_tokens, emitted_tokens) = apply_harvested_outputs(
        online,
        metrics,
        &mut engine.speculative,
        &mut page_table,
        Some(&mut engine.ledger),
        now,
    )?;
    step_workload.accepted_tokens = accepted_tokens;
    step_workload.emitted_tokens = emitted_tokens;
    if step_workload.prefill_requests > 0 || step_workload.decode_requests > 0 {
        metrics.record_step_workload(step_workload);
    }

    let _ = retire_completed_sequences(&mut page_table, Some(&mut engine.ledger), online, metrics)?;
    Ok(true)
}

/// Summarize scheduled prefill, decode, and mixed workload for one completed GPU step
/// before `promote_completed_prefixes` advances `computed_prompt_tokens`.
pub(super) fn build_step_workload(
    active: &[ActiveSequence],
    restored_tokens: u32,
    plan_scheduled_rows: u32,
    plan_graph_rows: u32,
    step_wall_us: u64,
    ts_ms: u64,
) -> StepWorkload {
    let mut prefill_requests = 0u32;
    let mut prefill_uncached_tokens = 0u32;
    let mut prefill_cached_tokens = 0u32;
    let mut prefill_2x_sum = 0u128;
    let mut prefill_2x_sq_sum = 0u128;

    let mut decode_requests = 0u32;
    let mut decode_kv_tokens = 0u64;
    let mut decode_kv_sum = 0u128;
    let mut decode_kv_sq_sum = 0u128;
    let mut draft_tokens = 0u32;
    let mut verified_tokens = 0u32;

    for seq in active {
        if seq.computed_prompt_tokens < seq.prefilled_tokens {
            let delta = seq
                .prefilled_tokens
                .saturating_sub(seq.computed_prompt_tokens);
            let kv_before = seq.computed_prompt_tokens;
            prefill_requests = prefill_requests.saturating_add(1);
            prefill_uncached_tokens = prefill_uncached_tokens.saturating_add(delta as u32);
            prefill_cached_tokens = prefill_cached_tokens.saturating_add(kv_before as u32);
            // Twice the mean prefill context (`2 * kv_before + delta`), matching vLLM's
            // `iteration_workload.py` exact half-token variance convention.
            let doubled = (kv_before as u128)
                .saturating_mul(2)
                .saturating_add(delta as u128);
            prefill_2x_sum = prefill_2x_sum.saturating_add(doubled);
            prefill_2x_sq_sum = prefill_2x_sq_sum.saturating_add(doubled.saturating_mul(doubled));
        } else if seq.prefilled_tokens == seq.prompt_tokens.len() {
            decode_requests = decode_requests.saturating_add(1);
            let (kv_before, drafts, verified) = match seq.staged_verify {
                Some((start_pos, num_drafts)) => (start_pos, num_drafts, 1 + num_drafts),
                None => (seq.current_seq_len.saturating_sub(1), 0, 1),
            };
            decode_kv_tokens = decode_kv_tokens.saturating_add(kv_before as u64);
            let kv_u128 = kv_before as u128;
            decode_kv_sum = decode_kv_sum.saturating_add(kv_u128);
            decode_kv_sq_sum = decode_kv_sq_sum.saturating_add(kv_u128.saturating_mul(kv_u128));
            draft_tokens = draft_tokens.saturating_add(drafts as u32);
            verified_tokens = verified_tokens.saturating_add(verified as u32);
        }
    }

    let is_mixed = prefill_requests > 0 && decode_requests > 0;
    let computed_rows = prefill_uncached_tokens.saturating_add(verified_tokens);
    let scheduled_rows = if plan_scheduled_rows > 0 {
        plan_scheduled_rows
    } else {
        computed_rows
    };
    StepWorkload {
        ts_ms,
        prefill_requests,
        prefill_uncached_tokens,
        prefill_cached_tokens,
        prefill_restored_tokens: restored_tokens,
        decode_requests,
        decode_kv_tokens,
        var_decode_kv_tokens: population_variance_u128(
            decode_requests as usize,
            decode_kv_sum,
            decode_kv_sq_sum,
        ),
        var_prefill_length: population_variance_u128(
            prefill_requests as usize,
            prefill_2x_sum,
            prefill_2x_sq_sum,
        ) / 4.0,
        draft_tokens,
        verified_tokens,
        accepted_tokens: 0,
        emitted_tokens: 0,
        scheduled_rows,
        graph_rows: plan_graph_rows,
        step_wall_us,
        is_mixed,
    }
}

/// Apply harvested worker outputs to active sequences, discarding stale outputs for
/// cancelled/stopped/draining/unmapped slots, rewinding rejected speculative suffix pages,
/// and recording per-position speculative acceptance metrics.
///
/// Returns `(accepted_draft_tokens, emitted_tokens)`.
pub(super) fn apply_harvested_outputs(
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
    speculative: &mut SpeculativeConfig,
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    now: Instant,
) -> Result<(u32, u32)> {
    let mut total_accepted_drafts = 0u32;
    let mut total_emitted = 0u32;
    let harvested_len = online.harvest_scratch.len();
    for out_idx in 0..harvested_len {
        let output = online.harvest_scratch[out_idx];
        let idx = *online
            .slot_to_active
            .get(output.req_slot as usize)
            .unwrap_or(&usize::MAX);
        if idx >= online.active.len() {
            continue;
        }
        let seq_req_id = online.active[idx].request_id as u64;
        if online.draining_finished.contains_key(&seq_req_id)
            || online.cancelled.contains(&seq_req_id)
            || online.completed_stops.contains(&seq_req_id)
        {
            online.active[idx].staged_verify = None;
            continue;
        }
        let seq = &mut online.active[idx];
        let cached_tokens = seq.cached_prefix_tokens;
        let staged = seq.staged_verify.take();
        let accept_cap = output.accepted_len.min(
            seq.target_output_len
                .saturating_sub(seq.generated_tokens.len()),
        );
        let generated_before = seq.generated_tokens.len();
        let mut token_events: [Option<(u64, i32, Option<StepLogprob>)>; 8] = Default::default();
        let mut token_events_len = 0usize;
        for (accepted_idx, &token) in output.accepted_slice()[..accept_cap].iter().enumerate() {
            let request_id = {
                let req_id_u64 = seq.request_id as u64;
                if let Some(meta) = online.meta.get_mut(&req_id_u64) {
                    if !matches!(meta.first_token, FirstToken::Observed) {
                        let (ttft_us, _) =
                            first_token_latency_us(seq.permit_time, seq.submit_time, now);
                        metrics.observe_ttft_us(ttft_us);
                        meta.first_token.observe(metrics, seq.permit_time, now);
                        seq.first_token_time = Some(now);
                    } else {
                        let prev = meta.last_token_time.unwrap_or(now);
                        let itl_us = now.duration_since(prev).as_micros() as u64;
                        metrics.observe_tpot_us(itl_us);
                    }
                    meta.last_token_time = Some(now);
                }
                seq.last_token_time = Some(now);
                seq.last_token = token;
                seq.generated_tokens.push(token);
                if let Some(constraint) = seq.constraint.as_mut() {
                    constraint.advance(token as u32);
                }
                req_id_u64
            };
            let logprob = if seq.sampling.logprobs {
                let token_logit_bits = output
                    .accepted_logprobs_slice()
                    .get(accepted_idx)
                    .copied()
                    .unwrap_or(0);
                Some(compute_step_logprob(
                    token,
                    token_logit_bits,
                    output.runner_up_token,
                    output.runner_up_logprob_bits,
                    seq.sampling.top_logprobs,
                ))
            } else {
                None
            };
            token_events[token_events_len] = Some((request_id, token, logprob));
            token_events_len += 1;
            if !seq.sampling.ignore_eos && online.eos_tokens.contains(&(token as u32)) {
                break;
            }
        }
        let effective_accepted = seq.generated_tokens.len() - generated_before;
        total_emitted = total_emitted.saturating_add(effective_accepted as u32);
        if let Some((start_pos, num_drafts)) = staged {
            seq.current_seq_len = start_pos + effective_accepted;
            rewind_rejected_suffix_pages(
                seq,
                seq.current_seq_len,
                ledger.as_deref_mut(),
                page_table,
            )?;
            if num_drafts > 0 {
                let accepted_drafts = effective_accepted.saturating_sub(1);
                total_accepted_drafts =
                    total_accepted_drafts.saturating_add(accepted_drafts as u32);
                metrics
                    .spec_decode_num_drafts
                    .fetch_add(1, Ordering::Relaxed);
                metrics
                    .spec_decode_num_draft_tokens
                    .fetch_add(num_drafts as u64, Ordering::Relaxed);
                metrics
                    .spec_decode_num_accepted_tokens
                    .fetch_add(accepted_drafts as u64, Ordering::Relaxed);
                metrics.record_spec_position_outcomes(num_drafts, accepted_drafts);
                speculative.observe_acceptance(num_drafts, accepted_drafts);
            }
        }
        seq.refresh_draft_tokens(output.next_draft_slice(), speculative);
        for event_slot in token_events.iter_mut().take(token_events_len) {
            if let Some((request_id, token, logprob)) = event_slot.take() {
                emit(
                    online,
                    LoopEvent::Token {
                        request_id,
                        token: token as u32,
                        logprob,
                        cached_tokens,
                    },
                );
            }
        }
    }
    Ok((total_accepted_drafts, total_emitted))
}

pub(super) fn pp_1f1b_cohorts_eligible(
    active: &[ActiveSequence],
    mid: usize,
    max_ctx: usize,
    width: usize,
) -> bool {
    if active.len() < 4 || mid == 0 || mid >= active.len() {
        return false;
    }
    let safe_margin = width.saturating_mul(2).max(2);
    if !active.iter().all(|seq| {
        seq.prefilled_tokens == seq.prompt_tokens.len()
            && seq.current_seq_len + safe_margin < max_ctx
    }) {
        return false;
    }
    let cohort_has_work = |slice: &[ActiveSequence]| {
        slice
            .iter()
            .any(|seq| seq.generated_tokens.len() + width < seq.target_output_len)
    };
    cohort_has_work(&active[..mid]) && cohort_has_work(&active[mid..])
}

pub(super) fn dummy_page_value(engine: &ServingEngine) -> i32 {
    engine.coordinator.config().launch.num_kv_pages as i32
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SpecMixedStepGate {
    pub(super) spec_enabled: bool,
    pub(super) spec_mixed_prefill: bool,
    pub(super) num_spec_tokens: usize,
    pub(super) decode_active_count: usize,
    pub(super) total_active_count: usize,
    pub(super) has_partial_prefill: bool,
    pub(super) max_seqs: usize,
    pub(super) mixed_cap: usize,
    pub(super) max_prefill_coalesce_wait_ms: u64,
}

pub(super) fn record_spec_mixed_plan(metrics: &OnlineMetrics, outcome: &MixedStepOutcome) {
    let counter = match outcome {
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: true, ..
        } => &metrics.spec_mixed_staged,
        MixedStepOutcome::PureDecodeFallback => &metrics.spec_mixed_decode_fallback,
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: false, ..
        } => return,
    };
    counter.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn should_use_spec_mixed_step(
    gate: SpecMixedStepGate,
    waiting: &VecDeque<PendingRequest>,
) -> bool {
    if !gate.spec_enabled
        || !gate.spec_mixed_prefill
        || gate.decode_active_count == 0
        || gate.has_partial_prefill
    {
        return false;
    }
    let free_slots = gate.max_seqs.saturating_sub(gate.total_active_count);
    let admissible_waiting = waiting.len().min(free_slots);
    if admissible_waiting == 0 || admissible_waiting > 4 {
        return false;
    }
    let Some(front) = waiting.front() else {
        return false;
    };
    if front.multimodal.is_some() {
        return false;
    }
    let dec_tokens = gate
        .decode_active_count
        .saturating_mul(1 + gate.num_spec_tokens);
    let prefill_room = gate.mixed_cap.saturating_sub(dec_tokens);
    if front.prompt_tokens.len() > prefill_room {
        return false;
    }
    waiting.len() >= 2
        || waiting.len() >= free_slots
        || front.permit_time.elapsed().as_millis() >= u128::from(gate.max_prefill_coalesce_wait_ms)
}

pub(super) const IDLE_MULTI_DP_SINGLE_PROBE_US: u64 = 2_500;
pub(super) const IDLE_MULTI_DP_INTER_ARRIVAL_GAP_US: u64 = 1_200;
pub(super) const IDLE_MULTI_DP_SMALL_BURST_CAP_US: u64 = 5_500;
pub(super) const IDLE_MULTI_DP_MEDIUM_BURST_CAP_US: u64 = 10_500;
pub(super) const IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS: usize = 32;
pub(super) const IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS: usize = 512;

#[derive(Default)]
pub(super) struct BurstHistory {
    pub(super) previous: usize,
    pub(super) current: usize,
    pub(super) current_apc_hit: bool,
    pub(super) consecutive_single_apc: usize,
    pub(super) last_multi_burst: bool,
}

impl BurstHistory {
    pub(super) fn observe_submit(&mut self, idle: bool, apc_hit: bool) {
        if idle {
            if self.current > 1 {
                self.consecutive_single_apc = 0;
                self.last_multi_burst = true;
            } else if self.current == 1 {
                if self.current_apc_hit {
                    self.consecutive_single_apc = self.consecutive_single_apc.saturating_add(1);
                    if self.consecutive_single_apc >= 2 {
                        self.last_multi_burst = false;
                    }
                } else {
                    // An isolated cold/uncached request (e.g. cold prewarm) starts a fresh
                    // prefix regime, so probe the very next APC-hitting wave once.
                    self.consecutive_single_apc = 0;
                    self.last_multi_burst = false;
                }
            }
            self.previous = self.current;
            self.current = 0;
            self.current_apc_hit = false;
        }
        self.current = self.current.saturating_add(1);
        self.current_apc_hit |= apc_hit;
    }

    pub(super) fn expect_overlap(&self) -> bool {
        self.previous > 1 || self.current > 1
    }

    pub(super) fn should_probe_apc_burst(&self) -> bool {
        self.expect_overlap()
            || self.consecutive_single_apc == 0
            || (self.last_multi_burst && self.consecutive_single_apc == 1)
    }

    pub(super) fn should_wait(
        &self,
        req: &PendingRequest,
        tree: &PrefixTree,
        chunk_cap: usize,
        step_cap: usize,
    ) -> bool {
        if req.multimodal.is_some() {
            return false;
        }
        let suffix = req.uncached_prompt_tokens(tree);
        if suffix < req.prompt_tokens.len() {
            // A cached tail can exceed the cold bypass threshold by a partial KV page.
            // Extend the idle window only if the observed burst fits one prefill step.
            let width = self
                .previous
                .max(self.current)
                .clamp(2, IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS);
            return suffix < IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
                || (suffix <= chunk_cap && suffix <= step_cap / width);
        }
        suffix < IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
            && self.previous <= IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS
    }
}

pub(super) fn adaptive_idle_burst_tree<'a>(
    prefix_tree: Option<&'a PrefixTree>,
    adaptive: bool,
    single_dp_gap: Duration,
    active_empty: bool,
    bursts: &BurstHistory,
    front: Option<&PendingRequest>,
) -> Option<&'a PrefixTree> {
    prefix_tree.filter(|tree| {
        adaptive
            && !single_dp_gap.is_zero()
            && active_empty
            && (bursts.expect_overlap()
                || (bursts.should_probe_apc_burst()
                    && front.is_some_and(|req| {
                        req.multimodal.is_none()
                            && req.uncached_prompt_tokens(tree) < req.prompt_tokens.len()
                    })))
    })
}

// Only refine the idle timer's estimate when raw lengths would end the wait.
// Admission independently accounts for actual KV availability and step capacity.
pub(super) fn idle_prefill_estimate(
    waiting: &VecDeque<PendingRequest>,
    chunk_cap: usize,
    step_cap: usize,
    tree: Option<&PrefixTree>,
) -> usize {
    let raw: usize = waiting
        .iter()
        .map(|req| req.prompt_tokens.len().clamp(1, chunk_cap))
        .sum();
    let Some(tree) = tree.filter(|_| raw >= step_cap) else {
        return raw;
    };
    let mut total = 0usize;
    for req in waiting {
        let tokens = if req.multimodal.is_some() {
            req.prompt_tokens.len()
        } else {
            req.uncached_prompt_tokens(tree)
        };
        total = total.saturating_add(tokens.clamp(1, chunk_cap));
        if total >= step_cap {
            break;
        }
    }
    total
}

#[derive(Debug, Clone, Copy)]
pub(super) struct IdleBurstCoalesceState {
    pub(super) short_burst: bool,
    pub(super) single_dp_gap: Duration,
    pub(super) first_gap: Duration,
    pub(super) attention_dp_width: usize,
    pub(super) max_prefill_coalesce_wait_ms: u64,
    pub(super) max_seqs: usize,
    pub(super) max_waiting: usize,
    pub(super) queued_prefill_tokens: usize,
    pub(super) max_step_tokens: usize,
    pub(super) active_empty: bool,
    pub(super) waiting_len: usize,
    pub(super) front_elapsed: Option<Duration>,
    pub(super) last_elapsed: Option<Duration>,
}

pub(super) fn idle_burst_coalesce_remaining(s: IdleBurstCoalesceState) -> Option<Duration> {
    let immediate_seqs = IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS.max(s.attention_dp_width * 8);
    if s.attention_dp_width == 0
        || s.max_prefill_coalesce_wait_ms == 0
        || !s.active_empty
        || s.waiting_len == 0
        || s.waiting_len >= immediate_seqs
        || s.waiting_len >= s.max_waiting
        || s.waiting_len >= s.max_seqs
        || s.queued_prefill_tokens >= s.max_step_tokens
    {
        return None;
    }
    let elapsed = s.front_elapsed?;
    let max_cfg = Duration::from_millis(s.max_prefill_coalesce_wait_ms);
    if s.attention_dp_width == 1 {
        if !s.short_burst
            && s.waiting_len == 1
            && s.queued_prefill_tokens >= IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
        {
            return None;
        }
        let budget = max_cfg.checked_sub(elapsed)?;
        let silence = s.last_elapsed.unwrap_or(elapsed);
        let window = if s.waiting_len == 1 {
            s.first_gap.min(s.single_dp_gap)
        } else {
            s.single_dp_gap
        };
        return window
            .checked_sub(silence)
            .map(|gap| gap.min(budget))
            .filter(|d| !d.is_zero());
    }
    let min_probe = Duration::from_micros(IDLE_MULTI_DP_SINGLE_PROBE_US).min(max_cfg);
    if s.waiting_len == 1 {
        return min_probe.checked_sub(elapsed).filter(|d| !d.is_zero());
    }
    let raw_cap_us = if s.waiting_len >= 12 {
        IDLE_MULTI_DP_MEDIUM_BURST_CAP_US
    } else {
        IDLE_MULTI_DP_SMALL_BURST_CAP_US
    };
    let burst_cap = Duration::from_micros(raw_cap_us).min(max_cfg);
    let rem_cap = burst_cap.checked_sub(elapsed).filter(|d| !d.is_zero())?;
    let rem_probe = min_probe.checked_sub(elapsed).unwrap_or(Duration::ZERO);
    let gap_cap = Duration::from_micros(IDLE_MULTI_DP_INTER_ARRIVAL_GAP_US).min(max_cfg);
    let last_el = s.last_elapsed.unwrap_or(elapsed);
    let rem_gap = gap_cap.checked_sub(last_el).unwrap_or(Duration::ZERO);
    let target_wait = rem_probe.max(rem_gap).min(rem_cap);
    if target_wait.is_zero() {
        None
    } else {
        Some(target_wait)
    }
}

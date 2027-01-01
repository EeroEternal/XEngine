use super::*;

impl ServingEngine {
    /// Generate exact greedy completions for `prompts` (`target_output_len` new tokens each).
    pub fn generate_greedy(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_len: usize,
    ) -> Result<Vec<Vec<i32>>> {
        if target_output_len == 0 {
            return Ok(vec![Vec::new(); prompts.len()]);
        }
        self.generate_greedy_with_lengths(prompts, &vec![target_output_len; prompts.len()])
    }

    /// Generate exact greedy completions with an explicit output length for every prompt.
    pub fn generate_greedy_with_lengths(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
    ) -> Result<Vec<Vec<i32>>> {
        self.generate_greedy_internal(prompts, target_output_lengths, false)
            .map(|(tokens, _)| tokens)
    }

    /// Generate exact greedy completions along with per-step global Top-2 logit diagnostics.
    pub fn generate_greedy_with_top2(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
    ) -> Result<GreedyTop2Batch> {
        self.generate_greedy_internal(prompts, target_output_lengths, true)
    }

    pub(super) fn generate_greedy_internal(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
        record_top2: bool,
    ) -> Result<GreedyTop2Batch> {
        if prompts.len() != target_output_lengths.len() {
            return Err(EngineError::Protocol(format!(
                "prompt count {} differs from output length count {}",
                prompts.len(),
                target_output_lengths.len()
            )));
        }
        if target_output_lengths.contains(&0) {
            return Err(EngineError::Protocol(
                "greedy output lengths must be positive".to_owned(),
            ));
        }
        let mut completed = vec![Vec::new(); prompts.len()];
        let mut completed_top2 = if record_top2 {
            vec![Vec::new(); prompts.len()]
        } else {
            Vec::new()
        };
        if prompts.is_empty() {
            return Ok((completed, completed_top2));
        }
        self.last_generation_schedule = GenerationScheduleStats::default();
        let now = Instant::now();
        let mut waiting: VecDeque<PendingRequest> = prompts
            .iter()
            .zip(target_output_lengths)
            .enumerate()
            .map(|(idx, (prompt, &target_output_len))| PendingRequest {
                request_id: idx,
                prompt_tokens: prompt.clone(),
                cache_key_tokens: None,
                cache_scope: xe_kv::CacheScope::default(),
                multimodal: None,
                target_output_len,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: now,
                submit_time: now,
            })
            .collect();
        let mut raw_prompts = VecDeque::new();
        let mut ttfts = Vec::new();
        let mut submit_ttfts = Vec::new();
        let mut tpots = Vec::new();
        let mut itls = Vec::new();
        let mut steps = 0u64;
        let mut overlapped = 0u64;

        self.drive_requests(
            prompts.len(),
            &mut waiting,
            &mut raw_prompts,
            &mut completed,
            if record_top2 {
                Some(&mut completed_top2)
            } else {
                None
            },
            DriveMetricsOut {
                ttfts_us: &mut ttfts,
                submit_ttfts_us: &mut submit_ttfts,
                tpots_us: &mut tpots,
                itls_us: &mut itls,
                steps_out: &mut steps,
                overlapped_out: &mut overlapped,
            },
        )?;
        Ok((completed, completed_top2))
    }

    /// Execute one continuous-batching benchmark tier with default seed `BENCHMARK_RANDOM_SEED`.
    pub fn run_benchmark_tier(&mut self, spec: &BenchmarkTierSpec) -> Result<BenchmarkTierResult> {
        self.run_benchmark_tier_with_seed(spec, BENCHMARK_RANDOM_SEED)
    }

    /// Execute one continuous-batching benchmark tier with semaphore `spec.concurrency` and explicit `seed`.
    pub fn run_benchmark_tier_with_seed(
        &mut self,
        spec: &BenchmarkTierSpec,
        seed: u64,
    ) -> Result<BenchmarkTierResult> {
        if spec.concurrency == 0
            || spec.num_prompts == 0
            || spec.input_len == 0
            || spec.output_len == 0
        {
            return Err(EngineError::Protocol(
                "benchmark tier dimensions must all be positive".to_owned(),
            ));
        }
        let all_prompts =
            build_deterministic_random_prompts_seeded(spec.num_prompts, spec.input_len, seed);
        let initial_admit = spec.concurrency.min(spec.num_prompts);

        let mut completed = vec![Vec::new(); spec.num_prompts];
        let mut ttfts_us = Vec::with_capacity(spec.num_prompts);
        let mut submit_ttfts_us = Vec::with_capacity(spec.num_prompts);
        let mut tpots_us = Vec::with_capacity(spec.num_prompts);
        let mut itls_us = Vec::with_capacity(spec.num_prompts * spec.output_len);
        let mut steps = 0u64;
        let mut overlapped_decode_steps = 0u64;

        let wall_start = Instant::now();
        let mut waiting_permitted: VecDeque<PendingRequest> =
            VecDeque::with_capacity(spec.concurrency);
        let mut unpermitted_pool = VecDeque::with_capacity(spec.num_prompts - initial_admit);

        for (req_id, prompt) in all_prompts.into_iter().enumerate() {
            if req_id < initial_admit {
                waiting_permitted.push_back(PendingRequest {
                    request_id: req_id,
                    prompt_tokens: prompt,
                    cache_key_tokens: None,
                    cache_scope: xe_kv::CacheScope::default(),
                    multimodal: None,
                    target_output_len: spec.output_len,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    permit_time: wall_start,
                    submit_time: wall_start,
                });
            } else {
                unpermitted_pool.push_back((req_id, prompt, spec.output_len, wall_start));
            }
        }

        self.drive_requests(
            spec.concurrency,
            &mut waiting_permitted,
            &mut unpermitted_pool,
            &mut completed,
            None,
            DriveMetricsOut {
                ttfts_us: &mut ttfts_us,
                submit_ttfts_us: &mut submit_ttfts_us,
                tpots_us: &mut tpots_us,
                itls_us: &mut itls_us,
                steps_out: &mut steps,
                overlapped_out: &mut overlapped_decode_steps,
            },
        )?;
        let wall_elapsed = wall_start.elapsed();
        let wall_secs = wall_elapsed.as_secs_f64();
        let total_out_tokens = (spec.num_prompts * spec.output_len) as f64;
        let total_all_tokens = (spec.num_prompts * (spec.input_len + spec.output_len)) as f64;

        Ok(BenchmarkTierResult {
            label: spec.label.clone(),
            repeat: 0,
            seed,
            concurrency: spec.concurrency,
            num_prompts: spec.num_prompts,
            input_len: spec.input_len,
            output_len: spec.output_len,
            steps,
            overlapped_decode_steps,
            wall_time_ms: wall_secs * 1000.0,
            output_throughput_tok_s: total_out_tokens / wall_secs,
            total_throughput_tok_s: total_all_tokens / wall_secs,
            mean_ttft_ms: mean_us_as_ms(&ttfts_us),
            median_ttft_ms: percentile_us_as_ms(&ttfts_us, 50),
            p99_ttft_ms: percentile_us_as_ms(&ttfts_us, 99),
            mean_submit_ttft_ms: mean_us_as_ms(&submit_ttfts_us),
            median_submit_ttft_ms: percentile_us_as_ms(&submit_ttfts_us, 50),
            p99_submit_ttft_ms: percentile_us_as_ms(&submit_ttfts_us, 99),
            mean_tpot_ms: mean_us_as_ms(&tpots_us),
            median_tpot_ms: percentile_us_as_ms(&tpots_us, 50),
            p99_tpot_ms: percentile_us_as_ms(&tpots_us, 99),
            mean_itl_ms: mean_us_as_ms(&itls_us),
            median_itl_ms: percentile_us_as_ms(&itls_us, 50),
            p99_itl_ms: percentile_us_as_ms(&itls_us, 99),
        })
    }

    pub(super) fn drive_requests(
        &mut self,
        concurrency_cap: usize,
        waiting_permitted: &mut VecDeque<PendingRequest>,
        unpermitted_pool: &mut VecDeque<(usize, Vec<i32>, usize, Instant)>,
        completed: &mut [Vec<i32>],
        mut completed_top2: Option<&mut [Vec<StepTop2Logits>]>,
        metrics_out: DriveMetricsOut<'_>,
    ) -> Result<()> {
        let DriveMetricsOut {
            ttfts_us,
            submit_ttfts_us,
            tpots_us,
            itls_us,
            steps_out,
            overlapped_out,
        } = metrics_out;
        if self.poisoned {
            return Err(EngineError::Protocol(
                "serving engine is poisoned after a failed in-flight step".to_owned(),
            ));
        }
        if self.multi_tenant_isolation
            && (waiting_permitted
                .iter()
                .any(|req| req.cache_scope.is_default())
                || !unpermitted_pool.is_empty())
        {
            return Err(EngineError::Protocol(
                "multi-tenant mode requires a non-default cache scope".to_owned(),
            ));
        }
        let geometry = self.coordinator.config().geometry;
        let max_seqs = geometry.max_seqs as usize;
        let max_step_tokens = geometry.max_step_tokens as usize;
        let max_prefill_chunk = self.coordinator.config().max_prefill_chunk;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        self.validate_request_kv_demand(
            waiting_permitted
                .iter()
                .map(|req| (req.prompt_tokens.len(), req.target_output_len))
                .chain(
                    unpermitted_pool
                        .iter()
                        .map(|(_, prompt, target_out, _)| (prompt.len(), *target_out)),
                ),
            page_block_tokens,
            max_pages_per_seq,
        )?;
        self.poisoned = true;

        let mut active: Vec<ActiveSequence> = Vec::with_capacity(max_seqs.min(concurrency_cap));
        let mut slot_to_active: Vec<usize> = vec![usize::MAX; max_seqs];
        let mut consecutive_prefills = 0usize;
        let mut prestaged_step_id: Option<u64> = None;
        // A decode step published before its predecessor's result was read, and whether its
        // plan promised that the step after it is also published ahead.
        let mut published_ahead: Option<(u64, bool)> = None;
        let mut pp_1f1b_split: Option<(usize, bool)> = None;
        let max_ctx = self
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);

        while !active.is_empty() || !waiting_permitted.is_empty() || !unpermitted_pool.is_empty() {
            let mut ahead_promise = None;
            let step_id = if let Some((ahead_step, promise)) = published_ahead.take() {
                *overlapped_out += 1;
                ahead_promise = Some(promise);
                ahead_step
            } else if let Some(ready_step) = prestaged_step_id.take() {
                *overlapped_out += 1;
                ready_step
            } else {
                let step_now = Instant::now();
                self.prepare_dram_tier_for_step(
                    &active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    step_now,
                )?;
                let spec_active_for_step =
                    self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
                let step_tokens_per_seq = if spec_active_for_step {
                    1 + 2 * self.speculative.effective_num_tokens(active.len())
                } else {
                    1
                };
                if !self.retracted_snapshots.is_empty() {
                    let _ = self.restore_ready_retracted_snapshots(
                        &mut active,
                        &mut slot_to_active,
                        waiting_permitted,
                    )?;
                }
                let _ = self.reclaim_kv_for_decode_step(
                    &mut active,
                    &mut slot_to_active,
                    waiting_permitted,
                    step_tokens_per_seq,
                    max_step_tokens,
                )?;
                self.prepare_admissible_multimodal_requests(
                    &mut active,
                    &mut slot_to_active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    max_pages_per_seq,
                    step_now,
                )?;
                let waiting_admissible = self.front_request_admissible(
                    &active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    step_now,
                );
                self.step_cursor += 1;
                let sid = self.step_cursor;
                let decode_active_count = active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .count();
                let has_partial_prefill = decode_active_count != active.len();
                if !self.speculative.enabled()
                    && let Some(mixed_cap) = self.max_mixed_step_tokens
                {
                    let can_attempt_mixed = has_partial_prefill || waiting_admissible;
                    if can_attempt_mixed {
                        match self.stage_mixed_step(
                            sid,
                            mixed_cap,
                            &mut active,
                            &mut slot_to_active,
                            waiting_permitted,
                            step_now,
                        )? {
                            MixedStepOutcome::MixedOrPrefill {
                                had_decodes,
                                had_chunk,
                            } => {
                                self.last_generation_schedule.prefill_steps += 1;
                                if had_chunk {
                                    self.last_generation_schedule.chunked_prefill_steps += 1;
                                }
                                if had_decodes && (has_partial_prefill || had_chunk) {
                                    self.last_generation_schedule
                                        .decode_steps_with_partial_prefill += 1;
                                }
                                self.last_generation_schedule.max_active_sequences = self
                                    .last_generation_schedule
                                    .max_active_sequences
                                    .max(active.len());
                                consecutive_prefills += 1;
                            }
                            MixedStepOutcome::PureDecodeFallback => {
                                self.last_generation_schedule.decode_steps += 1;
                                if has_partial_prefill {
                                    self.last_generation_schedule
                                        .decode_steps_with_partial_prefill += 1;
                                }
                                consecutive_prefills = 0;
                            }
                        }
                    } else {
                        self.stage_decode_or_pp_1f1b(
                            sid,
                            &mut active,
                            &mut pp_1f1b_split,
                            max_ctx,
                            has_partial_prefill,
                            waiting_admissible,
                        )?;
                        self.last_generation_schedule.decode_steps += 1;
                        consecutive_prefills = 0;
                    }
                } else {
                    let run_prefill = (has_partial_prefill || waiting_admissible)
                        && should_schedule_prefill(
                            decode_active_count,
                            active.len(),
                            has_partial_prefill,
                            max_seqs,
                            max_step_tokens,
                            max_prefill_chunk,
                            waiting_permitted,
                            consecutive_prefills,
                            self.prefill_policy.max_consecutive_prefills,
                            self.max_prefill_coalesce_wait_ms,
                        );
                    if run_prefill {
                        let continued_chunk = active.iter().any(|seq| {
                            seq.prefilled_tokens > seq.cached_prefix_tokens
                                && seq.prefilled_tokens < seq.prompt_tokens.len()
                        });
                        self.stage_prefill_step(
                            sid,
                            &mut active,
                            &mut slot_to_active,
                            waiting_permitted,
                            step_now,
                        )?;
                        self.last_generation_schedule.prefill_steps += 1;
                        if continued_chunk
                            || active
                                .iter()
                                .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len())
                        {
                            self.last_generation_schedule.chunked_prefill_steps += 1;
                        }
                        self.last_generation_schedule.max_active_sequences = self
                            .last_generation_schedule
                            .max_active_sequences
                            .max(active.len());
                        consecutive_prefills += 1;
                    } else {
                        self.stage_decode_or_pp_1f1b(
                            sid,
                            &mut active,
                            &mut pp_1f1b_split,
                            max_ctx,
                            has_partial_prefill,
                            waiting_admissible,
                        )?;
                        self.last_generation_schedule.decode_steps += 1;
                        if has_partial_prefill {
                            self.last_generation_schedule
                                .decode_steps_with_partial_prefill += 1;
                        }
                        consecutive_prefills = 0;
                    }
                }
                sid
            };
            let waiting_admissible = self.front_request_admissible(
                &active,
                waiting_permitted,
                max_seqs,
                page_block_tokens,
                Instant::now(),
            );

            let has_prefix_cache = self.has_prefix_cache();
            let was_pp_1f1b = pp_1f1b_split.is_some();
            let publish_next = if let Some((mid, next_is_b)) = pp_1f1b_split {
                self.advance_pp_1f1b_decode(
                    step_id,
                    ahead_promise,
                    (mid, next_is_b),
                    (max_ctx, waiting_admissible),
                    &mut active,
                    Pp1f1bDecodeState {
                        steps_out,
                        published_ahead: &mut published_ahead,
                        pp_1f1b_split: &mut pp_1f1b_split,
                    },
                )?;
                false
            } else {
                match ahead_promise {
                    Some(promise) => promise,
                    None => {
                        let overlap_kv_fits =
                            decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                                <= self.reclaimable_kv_pages();
                        let spec_active_for_overlap = self.speculative.enabled()
                            && !self.speculative.is_batch_bypassed(active.len());
                        let promise = self.device_token_overlap
                            && !spec_active_for_overlap
                            && overlap_kv_fits
                            && self.plan_flags(step_id)? & STEP_FLAG_DECODE_ONLY != 0
                            && decode_continues_for_all(
                                &active,
                                waiting_admissible,
                                0,
                                has_prefix_cache,
                            );
                        if promise {
                            self.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                        }
                        self.publish_step_fenced(step_id, &active)?;
                        *steps_out += 1;
                        promise
                    }
                }
            };

            // Device-token overlap: while the GPUs run `step_id`, publish the next decode step
            // from known sequence lengths. Workers take its input tokens from the tokens they
            // sampled on the GPU, so the GPUs never wait for this loop to read `step_id`'s result.
            if publish_next {
                let next_sid = self.step_cursor + 1;
                self.step_cursor = next_sid;
                self.last_generation_schedule.decode_steps += 1;
                self.stage_decode_step(
                    next_sid,
                    &mut active,
                    page_block_tokens,
                    max_pages_per_seq,
                    true,
                )?;
                let next_overlap_kv_fits =
                    decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                        <= self.reclaimable_kv_pages();
                let spec_active_for_next =
                    self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
                let promise = !spec_active_for_next
                    && next_overlap_kv_fits
                    && decode_continues_for_all(&active, waiting_admissible, 1, has_prefix_cache);
                let mut flags = STEP_FLAG_DEVICE_TOKENS;
                if promise {
                    flags |= STEP_FLAG_NEXT_PREPUBLISHED;
                }
                self.or_plan_flags(next_sid, flags)?;
                self.publish_step_fenced(next_sid, &active)?;
                *steps_out += 1;
                published_ahead = Some((next_sid, promise));
            }

            // `in_flight_depth = 1` overlap: if no prefills are waiting and every active
            // sequence still needs >= 2 tokens (so none retires after `step_id`), pre-allocate
            // pages and pre-write `plan_slot(step_id + 1)` while the 8 GPUs execute `step_id`.
            let will_enter_1f1b = self.pp_decode_pipeline
                && !self.speculative.enabled()
                && !waiting_admissible
                && pp_1f1b_cohorts_ready(
                    &active,
                    active.len().div_ceil(2),
                    max_ctx,
                    has_prefix_cache,
                );
            let spec_active_for_overlap =
                self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
            let can_overlap_next = !publish_next
                && !was_pp_1f1b
                && ahead_promise.is_none()
                && !will_enter_1f1b
                && !spec_active_for_overlap
                && decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                    <= self.reclaimable_kv_pages()
                && decode_continues_for_all(&active, waiting_admissible, 0, has_prefix_cache);

            if can_overlap_next {
                let next_sid = self.step_cursor + 1;
                self.last_generation_schedule.decode_steps += 1;
                self.stage_decode_step(
                    next_sid,
                    &mut active,
                    page_block_tokens,
                    max_pages_per_seq,
                    false,
                )?;
                prestaged_step_id = Some(next_sid);
            }

            self.wait_step_completed_fenced(step_id)?;
            let now = Instant::now();

            let emitted = self.harvested_outputs(step_id)?;

            self.promote_completed_prefixes(&mut active, max_pages_per_seq)?;

            let collect_top2 = completed_top2.is_some();
            for output in emitted {
                let idx = *slot_to_active
                    .get(output.req_slot as usize)
                    .unwrap_or(&usize::MAX);
                if idx >= active.len() {
                    continue;
                }
                let seq = &mut active[idx];
                let accept_cap = output.accepted_len.min(
                    seq.target_output_len
                        .saturating_sub(seq.generated_tokens.len()),
                );
                if let Some((start_pos, _)) = seq.staged_verify.take() {
                    seq.current_seq_len = start_pos + accept_cap;
                    let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
                    let mut page_table = ShadowPageTableHandle::new(
                        &mut self.shadow_page_table,
                        &mut self.dirty_pt_slots,
                        page_block_tokens,
                        max_pages_per_seq,
                        dummy_page,
                    );
                    rewind_rejected_suffix_pages(
                        seq,
                        seq.current_seq_len,
                        Some(&mut self.ledger),
                        &mut page_table,
                    )?;
                }
                for (accepted_idx, &tok) in output.accepted_slice()[..accept_cap].iter().enumerate()
                {
                    if let Some(prev_t) = seq.last_token_time {
                        let itl = now.duration_since(prev_t).as_micros() as u64;
                        itls_us.push(itl);
                    } else {
                        let (ttft, submit_ttft) =
                            first_token_latency_us(seq.permit_time, seq.submit_time, now);
                        ttfts_us.push(ttft);
                        submit_ttfts_us.push(submit_ttft);
                        seq.first_token_time = Some(now);
                    }
                    seq.last_token_time = Some(now);
                    seq.last_token = tok;
                    seq.generated_tokens.push(tok);
                    if let Some(constraint) = seq.constraint.as_mut() {
                        constraint.advance(tok as u32);
                    }
                    if collect_top2 {
                        let top1_logit = f32::from_bits(
                            output
                                .accepted_logprobs_slice()
                                .get(accepted_idx)
                                .copied()
                                .unwrap_or(0),
                        );
                        let top2_logit = f32::from_bits(output.runner_up_logprob_bits);
                        seq.generated_top2.push(StepTop2Logits {
                            top1_token: tok,
                            top1_logit,
                            top2_token: output.runner_up_token,
                            top2_logit,
                            top1_minus_top2_margin: top1_logit - top2_logit,
                        });
                    }
                }
                seq.refresh_draft_tokens(output.next_draft_slice(), &self.speculative);
            }

            // `decode_continues_for_all` guaranteed that no sequence retires after `step_id`.
            if published_ahead.is_some() {
                consecutive_prefills = 0;
                continue;
            }

            if let Some(next_sid) = prestaged_step_id {
                self.step_cursor = next_sid;
                {
                    let mut plan = self.coordinator.plan_slot_mut(next_sid)?;
                    for (i, seq) in active.iter_mut().enumerate() {
                        // The in-flight step's token is now in `generated_tokens`.
                        // Recompute the 3-token window the pre-stage froze too early.
                        let (token, lookback) = seq.revise_overlapped_decode();
                        plan.token_ids_mut()?[i] = token;
                        plan.engram_prev_window_mut()?[i * 3..i * 3 + 3].copy_from_slice(&lookback);
                    }
                }
                consecutive_prefills = 0;
                continue;
            }

            // Retire completed requests (RAII drops `SlotLease` and `Vec<BlockLease>` automatically)
            let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].generated_tokens.len() >= active[idx].target_output_len {
                    let mut finished = active.swap_remove(idx);
                    let freed_slot = finished.slot_lease.id() as usize;
                    slot_to_active[freed_slot] = usize::MAX;
                    let row_start = freed_slot * max_pages_per_seq;
                    self.shadow_page_table[row_start..row_start + max_pages_per_seq]
                        .fill(dummy_page);
                    mark_dirty_pt_range(&mut self.dirty_pt_slots, freed_slot, 0, max_pages_per_seq);
                    if idx < active.len() {
                        let moved_slot = active[idx].slot_lease.id() as usize;
                        slot_to_active[moved_slot] = idx;
                    }

                    if finished.generated_tokens.len() > 1
                        && let (Some(first_t), Some(last_t)) =
                            (finished.first_token_time, finished.last_token_time)
                    {
                        let span_us = last_t.duration_since(first_t).as_micros() as u64;
                        let denom = (finished.generated_tokens.len() - 1) as u64;
                        tpots_us.push(span_us / denom);
                    }
                    completed[finished.request_id] = std::mem::take(&mut finished.generated_tokens);
                    if let Some(top2_out) = completed_top2.as_deref_mut() {
                        top2_out[finished.request_id] =
                            std::mem::take(&mut finished.generated_top2);
                    }
                    for lease in &finished.kv_leases {
                        for &pid in lease.ids() {
                            self.ledger
                                .cancel_private_page(pid, finished.request_id as u64)
                                .map_err(ledger_err)?;
                        }
                    }
                    if let Some(pl) = finished.prefix_lease.as_ref() {
                        for pid in pl.retained_block_ids() {
                            self.ledger
                                .cancel_private_page(pid, finished.request_id as u64)
                                .map_err(ledger_err)?;
                        }
                    }
                    drop(finished);

                    // Release concurrency permit immediately to next waiting request
                    if let Some((req_id, prompt, target_out, submit_time)) =
                        unpermitted_pool.pop_front()
                    {
                        waiting_permitted.push_back(PendingRequest {
                            request_id: req_id,
                            prompt_tokens: prompt,
                            cache_key_tokens: None,
                            cache_scope: xe_kv::CacheScope::default(),
                            multimodal: None,
                            target_output_len: target_out,
                            sampling: SamplingParams::default(),
                            constraint: None,
                            permit_time: now,
                            submit_time,
                        });
                    }
                } else {
                    idx += 1;
                }
            }
        }
        self.poisoned = false;
        Ok(())
    }

    pub fn shutdown(mut self) -> Result<()> {
        if self.poisoned {
            return Err(EngineError::Protocol(
                "cannot gracefully shut down engine after failed in-flight step; cluster aborted"
                    .to_owned(),
            ));
        }
        self.step_cursor += 1;
        let stop_step = self.step_cursor;
        self.coordinator.shutdown_and_wait(stop_step)
    }

    pub fn shutdown_with_stats(mut self) -> Result<(u32, u32)> {
        if self.poisoned {
            return Err(EngineError::Protocol(
                "cannot gracefully shut down engine after failed in-flight step; cluster aborted"
                    .to_owned(),
            ));
        }
        self.step_cursor += 1;
        let stop_step = self.step_cursor;
        self.coordinator.shutdown_and_wait_with_stats(stop_step)
    }
}

/// SplitMix64 bit-mixing hash used for deterministic prompt generation and sampling seeds.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Generate `num_prompts` deterministic pseudo-random token sequences in `[256, 65536)`
/// using the default [`BENCHMARK_RANDOM_SEED`].
pub fn build_deterministic_random_prompts(num_prompts: usize, input_len: usize) -> Vec<Vec<i32>> {
    build_deterministic_random_prompts_seeded(num_prompts, input_len, BENCHMARK_RANDOM_SEED)
}

/// Generate `num_prompts` deterministic pseudo-random token sequences in `[256, 65536)`
/// parameterized by `seed` so each `(round, tier)` receives fresh uncached prompts.
pub fn build_deterministic_random_prompts_seeded(
    num_prompts: usize,
    input_len: usize,
    seed: u64,
) -> Vec<Vec<i32>> {
    let mut prompts = Vec::with_capacity(num_prompts);
    let mut state: u64 = splitmix64(seed);
    for p in 0..num_prompts {
        let mut row = Vec::with_capacity(input_len);
        let prompt_mix = splitmix64(
            seed.wrapping_add(
                (p as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9),
            ),
        );
        state = state.rotate_left(17) ^ prompt_mix;
        for _ in 0..input_len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let tok = 256 + ((state >> 32) as i32).rem_euclid(65_000);
            row.push(tok);
        }
        prompts.push(row);
    }
    prompts
}

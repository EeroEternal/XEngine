use super::*;

/// Per-step greedy Top-2 logit diagnostics gathered across all TP ranks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTop2Logits {
    pub top1_token: i32,
    pub top1_logit: f32,
    pub top2_token: i32,
    pub top2_logit: f32,
    pub top1_minus_top2_margin: f32,
}

/// Generated token IDs paired with per-step Top-2 logit diagnostics for a batch of prompts.
pub type GreedyTop2Batch = (Vec<Vec<i32>>, Vec<Vec<StepTop2Logits>>);

#[derive(Debug, Clone, Copy)]
pub(crate) struct HarvestedOutput {
    pub(crate) req_slot: u32,
    pub(crate) accepted_tokens: [i32; 8],
    pub(crate) accepted_len: usize,
    pub(crate) accepted_logprobs_bits: [u32; 8],
    pub(crate) next_draft_tokens: [i32; 8],
    pub(crate) next_draft_len: usize,
    pub(crate) runner_up_token: i32,
    pub(crate) runner_up_logprob_bits: u32,
}

impl HarvestedOutput {
    #[inline]
    pub(crate) fn accepted_slice(&self) -> &[i32] {
        &self.accepted_tokens[..self.accepted_len]
    }

    #[inline]
    pub(crate) fn accepted_logprobs_slice(&self) -> &[u32] {
        &self.accepted_logprobs_bits[..self.accepted_len]
    }

    #[inline]
    pub(crate) fn next_draft_slice(&self) -> &[i32] {
        &self.next_draft_tokens[..self.next_draft_len]
    }
}

/// Per-request sampling configuration forwarded to GPU workers via SHM v5.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = zero-overhead greedy argmax fast path when penalties are 0).
    pub temperature: f32,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K truncation (`0` or `-1` = disabled; `>= 1` = keep top-k tokens).
    pub top_k: i32,
    /// Deterministic base PRNG seed for per-step SplitMix64 sampling.
    pub seed: u64,
    /// OpenAI presence penalty in `[-2.0, 2.0]` (`0.0` = disabled).
    pub presence_penalty: f32,
    /// OpenAI frequency penalty in `[-2.0, 2.0]` (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Continue generating past EOS tokens until `max_tokens` or caller stop strings.
    pub ignore_eos: bool,
    /// Whether to return log probabilities for output tokens.
    pub logprobs: bool,
    /// Number of top log probabilities to return per token (0..=5).
    pub top_logprobs: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ignore_eos: false,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_stochastic(self) -> bool {
        self.temperature > 0.0
    }

    #[inline]
    pub fn has_penalty(self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    #[inline]
    pub fn needs_sampler(self) -> bool {
        self.is_stochastic() || self.has_penalty()
    }

    // A verify result cannot carry a separate runner-up for every accepted token.
    pub(crate) fn permits_verify(self, config: &SpeculativeConfig, constrained: bool) -> bool {
        !constrained
            && !self.has_penalty()
            && (!self.logprobs || self.top_logprobs < 2)
            && (!self.is_stochastic() || config.allow_stochastic_verify)
    }

    /// Deterministic per-step 64-bit RNG seed for generation index `step_idx` (`0, 1, 2, ...`).
    #[inline]
    pub fn step_seed(self, step_idx: u64) -> u64 {
        splitmix64(
            self.seed
                .wrapping_add(step_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        )
    }
}

/// Per-request token constraint state machine (e.g., OpenAI `response_format` JSON / JSON Schema).
///
/// Implementations live in `xe-tokenizer` (or caller crates) so `xe-scheduler` stays decoupled
/// from tokenizer and grammar internals while still enforcing exact per-step vocabulary masking.
pub trait TokenConstraint: Send {
    /// Fill `bitmask` (length [`LOGIT_MASK_WORDS`], bit `t` = 1 means token `t` is allowed).
    /// Returns `true` if a mask was written for this step, or `false` if this step is currently
    /// unconstrained (for example, while inside `<think>...</think>` reasoning).
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool;

    /// Advance the constraint state after `token_id` was sampled by the worker.
    fn advance(&mut self, token_id: u32);
}

pub(crate) struct PendingRequest {
    pub(crate) request_id: usize,
    pub(crate) prompt_tokens: Vec<i32>,
    /// Optional APC prefix-cache key tokens (salted with negative IDs on multimodal spans).
    pub(crate) cache_key_tokens: Option<Vec<i32>>,
    /// Domain-separated KV cache isolation scope.
    pub(crate) cache_scope: xe_kv::CacheScope,
    /// Optional RAII-managed staged multimodal payload for vision-enabled models.
    pub(crate) multimodal: Option<MultimodalRequestPayload>,
    pub(crate) target_output_len: usize,
    pub(crate) sampling: SamplingParams,
    pub(crate) constraint: Option<Box<dyn TokenConstraint>>,
    pub(crate) permit_time: Instant,
    pub(crate) submit_time: Instant,
}

impl PendingRequest {
    #[inline]
    pub(crate) fn apc_key_tokens(&self) -> &[i32] {
        self.cache_key_tokens
            .as_deref()
            .unwrap_or(&self.prompt_tokens)
    }

    pub(crate) fn uncached_prompt_tokens(&self, tree: &PrefixTree) -> usize {
        let block = tree.block_tokens() as usize;
        let key = self.apc_key_tokens();
        // Leave the final prompt token for sampling, as in request admission.
        let (matched, _) = tree.peek_prefix_bounded_scoped(
            self.cache_scope,
            key,
            key.len().saturating_sub(1) / block,
        );
        self.prompt_tokens.len().saturating_sub(matched * block)
    }
}

pub(crate) struct ActiveSequence {
    pub(crate) request_id: usize,
    pub(crate) slot_lease: SlotLease,
    /// Pinned prefix nodes reused or promoted into `PrefixTree` (`0..cached_pages`).
    pub(crate) prefix_lease: Option<PrefixLease>,
    /// Exclusively owned single-page `BlockLease`s for `cached_pages..page_ids.len()`.
    pub(crate) kv_leases: Vec<BlockLease>,
    pub(crate) page_ids: Vec<i32>,
    pub(crate) prompt_tokens: Vec<i32>,
    /// Optional APC prefix-cache key tokens (salted with negative IDs on multimodal spans).
    pub(crate) cache_key_tokens: Option<Vec<i32>>,
    /// Domain-separated KV cache isolation scope.
    pub(crate) cache_scope: xe_kv::CacheScope,
    /// Active staged multimodal payload retained until prompt prefill completes.
    pub(crate) multimodal: Option<MultimodalRequestPayload>,
    pub(crate) prefilled_tokens: usize,
    /// Prompt tokens whose GPU prefill step has completed (`<= prefilled_tokens`).
    pub(crate) computed_prompt_tokens: usize,
    /// Prefix tokens satisfied from `PrefixTree` at admission (`< prompt_tokens.len()`).
    pub(crate) cached_prefix_tokens: usize,
    /// Initial uncached prompt tokens at admission (`prompt_tokens.len() - cached_prefix_tokens`).
    pub(crate) initial_uncached_prompt_tokens: usize,
    /// Cumulative prefill tokens ceded to waiting whole-fit prompts under chunk sharing.
    pub(crate) chunk_share_ceded_tokens: usize,
    /// Hybrid recurrent checkpoint slot ID to restore on the first prefill chunk (`-1` = none).
    pub(crate) restore_checkpoint_id: i32,
    /// Pending `(end_tokens, recurrent_slot_lease)` checkpoints staged for the in-flight prefill.
    pub(crate) pending_checkpoints: Vec<(usize, BlockLease)>,
    /// Stops further checkpoint slot allocation for this sequence once a boundary misses.
    pub(crate) checkpoint_alloc_stopped: bool,
    pub(crate) current_seq_len: usize,
    pub(crate) last_token: i32,
    pub(crate) generated_tokens: Vec<i32>,
    pub(crate) generated_top2: Vec<StepTop2Logits>,
    pub(crate) pending_draft_tokens: Vec<i32>,
    pub(crate) ngram_index: Option<Box<LongCtxNgramIndex>>,
    /// True while contiguous DSpark context KV has been populated for every token of this sequence.
    /// Set to `false` if any prefill/decode step runs without DSpark (`is_dspark_verify == 0`),
    /// preventing stale context-KV re-entry when concurrency later drops below `max_spec_batch_size`.
    pub(crate) dspark_ctx_valid: bool,
    pub(crate) staged_verify: Option<(usize, usize)>,
    pub(crate) target_output_len: usize,
    pub(crate) sampling: SamplingParams,
    pub(crate) constraint: Option<Box<dyn TokenConstraint>>,
    /// KV pages promised at admission for the whole request; only part may be allocated yet.
    pub(crate) reserved_pages: usize,
    pub(crate) permit_time: Instant,
    pub(crate) submit_time: Instant,
    pub(crate) first_token_time: Option<Instant>,
    pub(crate) last_token_time: Option<Instant>,
}

pub(crate) fn stage_slot_admissions(ids: &mut [i64], active: &[ActiveSequence]) {
    ids.fill(0);
    for seq in active {
        ids[seq.slot_lease.id() as usize] = seq.slot_lease.admission_id();
    }
}

impl ActiveSequence {
    #[inline]
    pub(crate) fn apc_key_tokens(&self) -> &[i32] {
        self.cache_key_tokens
            .as_deref()
            .unwrap_or(&self.prompt_tokens)
    }

    #[cfg(test)]
    pub(crate) fn ensure_kv_pages(
        &mut self,
        target_seq_len: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        kv_pool: &BlockPool,
        shadow_page_table: &mut [i32],
        dirty_pt_slots: &mut DirtyPtSlots,
    ) -> Result<()> {
        let mut ignored_evictions = 0u64;
        self.ensure_kv_pages_with_cache(
            target_seq_len,
            page_block_tokens,
            max_pages_per_seq,
            kv_pool,
            None,
            &mut ignored_evictions,
            None,
            shadow_page_table,
            dirty_pt_slots,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evolith#60 AN-5a: bundle context handle"
    )]
    pub(crate) fn ensure_kv_pages_with_cache(
        &mut self,
        target_seq_len: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        kv_pool: &BlockPool,
        prefix_tree: Option<&mut PrefixTree>,
        evictions_pages: &mut u64,
        ledger: Option<&mut XeLedger>,
        shadow_page_table: &mut [i32],
        dirty_pt_slots: &mut DirtyPtSlots,
    ) -> Result<()> {
        let needed_pages = target_seq_len.div_ceil(page_block_tokens);
        if needed_pages > max_pages_per_seq {
            return Err(EngineError::Protocol(format!(
                "sequence length {target_seq_len} exceeds max_pages_per_seq {max_pages_per_seq}"
            )));
        }
        if needed_pages > self.page_ids.len() {
            let delta = needed_pages - self.page_ids.len();
            let lease = allocate_kv_pages_with_eviction(
                delta,
                self.request_id as u64,
                kv_pool,
                prefix_tree,
                evictions_pages,
                ledger,
            )?
            .ok_or_else(|| {
                EngineError::Protocol(format!(
                    "KV BlockPool exhausted allocating {delta} pages (free={})",
                    kv_pool.available()
                ))
            })?;
            let slot_id = self.slot_lease.id() as usize;
            let slot_row_base = slot_id * max_pages_per_seq;
            let start_col = self.page_ids.len();
            for &pid in lease.ids() {
                let page_col = self.page_ids.len();
                self.page_ids.push(pid);
                shadow_page_table[slot_row_base + page_col] = pid;
            }
            mark_dirty_pt_range(dirty_pt_slots, slot_id, start_col, self.page_ids.len());
            if lease.len() == 1 {
                self.kv_leases.push(lease);
            } else {
                self.kv_leases.extend(lease.split_individual());
            }
        }
        Ok(())
    }

    /// Chronological 3-token accepted history immediately preceding `start_pos`,
    /// padded with `-1` (`DEAD_ID`) before sequence start (`pos < 0`).
    pub(crate) fn lookback_window(&self, start_pos: usize) -> [i32; 3] {
        let prompt_len = self.prompt_tokens.len();
        [3usize, 2, 1].map(|back| {
            let Some(idx) = start_pos.checked_sub(back) else {
                return -1;
            };
            if idx < prompt_len {
                self.prompt_tokens[idx]
            } else {
                self.generated_tokens
                    .get(idx - prompt_len)
                    .copied()
                    .unwrap_or(-1)
            }
        })
    }

    /// Token id and Engram window for a decode step that was planned while the
    /// previous step was still in flight.
    ///
    /// `stage_decode_step(..., commit_tokens_immediately = false)` freezes
    /// positions from `current_seq_len` before `generated_tokens` contains the
    /// token that step produced. Call this only after that token has been
    /// appended, and while `current_seq_len` is still the staged position.
    pub(crate) fn revise_overlapped_decode(&mut self) -> (i32, [i32; 3]) {
        let token = self.last_token;
        let lookback = self.lookback_window(self.current_seq_len);
        self.current_seq_len += 1;
        (token, lookback)
    }

    pub(crate) fn refresh_draft_tokens(
        &mut self,
        neural_drafts: &[i32],
        config: &SpeculativeConfig,
    ) {
        self.pending_draft_tokens.clear();
        if !self
            .sampling
            .permits_verify(config, self.constraint.is_some())
        {
            return;
        }
        if config.method == SpeculativeMethod::Dspark && !self.dspark_ctx_valid {
            return;
        }
        match config.method {
            SpeculativeMethod::None => {}
            SpeculativeMethod::Mtp | SpeculativeMethod::Dspark | SpeculativeMethod::Dfly2 => {
                // `-1` marks unused padding slots; `-2` is the device-resident draft
                // sentinel (worker resolves the actual draft token IDs directly on
                // device in the next verify step, overlapping draft execution with
                // host scheduling and SSE token delivery).
                self.pending_draft_tokens.extend(
                    neural_drafts
                        .iter()
                        .copied()
                        .filter(|&token| token >= 0 || token == -2)
                        .take(config.num_speculative_tokens),
                );
            }
            SpeculativeMethod::Ngram => {
                self.pending_draft_tokens = ngram_draft_tokens_fast(
                    &mut self.ngram_index,
                    &self.prompt_tokens,
                    &self.generated_tokens,
                    config,
                );
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerationScheduleStats {
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub chunked_prefill_steps: u64,
    pub decode_steps_with_partial_prefill: u64,
    pub max_active_sequences: usize,
}

/// Output metric accumulators bundled for [`ServingEngine::drive_requests`].
pub(crate) struct DriveMetricsOut<'a> {
    pub(crate) ttfts_us: &'a mut Vec<u64>,
    pub(crate) submit_ttfts_us: &'a mut Vec<u64>,
    pub(crate) tpots_us: &'a mut Vec<u64>,
    pub(crate) itls_us: &'a mut Vec<u64>,
    pub(crate) steps_out: &'a mut u64,
    pub(crate) overlapped_out: &'a mut u64,
}

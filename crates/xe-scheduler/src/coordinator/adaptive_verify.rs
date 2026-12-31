use super::*;

/// Configuration for online N-2 asynchronous adaptive speculative verification feedback.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineAdaptiveVerifyConfig {
    /// Minimum step lag before harvested verify feedback updates the live acceptance EMA.
    /// Defaults to `2` so step `N` never blocks on step `N-1` (still in flight under overlap).
    pub feedback_lag_steps: u64,
    /// Minimum step interval between draft-width transitions to prevent bucket oscillation.
    pub min_steps_between_changes: u64,
    /// Relative expected-TPS improvement required to change away from the current draft width.
    pub hysteresis_ratio: f64,
    /// When bypassed at `K = 0`, probe `K = 1` every `bypass_probe_interval_steps` steps
    /// (`0` disables periodic recovery probing).
    pub bypass_probe_interval_steps: u64,
    /// Hard cap on queued pending feedback records to keep memory strictly bounded.
    pub max_pending_records: usize,
}

impl Default for OnlineAdaptiveVerifyConfig {
    fn default() -> Self {
        Self {
            feedback_lag_steps: 2,
            min_steps_between_changes: 4,
            hysteresis_ratio: 0.03,
            bypass_probe_interval_steps: 32,
            max_pending_records: 64,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DelayedVerifyObservation {
    pub(super) step_id: u64,
    pub(super) proposed_drafts: usize,
    pub(super) accepted_drafts: usize,
}

/// Zero-sync N-2 asynchronous feedback controller driving [`AdaptiveDraftPolicy`] online.
///
/// Harvested verify outcomes from step `S` enter a bounded FIFO queue and are applied to
/// `policy.observe_acceptance(...)` only once `current_step_id >= S + feedback_lag_steps`
/// (default `N - 2`). Draft-width updates apply cooldown + relative-TPS hysteresis and
/// periodic bypass recovery probing so speculation adapts smoothly without pipeline stalls.
#[derive(Debug, Clone)]
pub struct OnlineAdaptiveVerifyController {
    pub(super) config: OnlineAdaptiveVerifyConfig,
    pub(super) pending: std::collections::VecDeque<DelayedVerifyObservation>,
    pub(super) current_k: Option<usize>,
    pub(super) last_change_step: u64,
    pub(super) last_probe_step: u64,
    pub(super) applied_observations: u64,
}

impl OnlineAdaptiveVerifyController {
    pub fn new(config: OnlineAdaptiveVerifyConfig) -> Self {
        Self {
            config,
            pending: std::collections::VecDeque::with_capacity(config.max_pending_records.max(4)),
            current_k: None,
            last_change_step: 0,
            last_probe_step: 0,
            applied_observations: 0,
        }
    }

    pub fn config(&self) -> OnlineAdaptiveVerifyConfig {
        self.config
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn applied_observations(&self) -> u64 {
        self.applied_observations
    }

    pub fn current_width(&self) -> Option<usize> {
        self.current_k
    }

    /// Record a harvested speculative verify outcome for `step_id` without syncing or
    /// mutating `policy` immediately; it becomes eligible at `step_id + feedback_lag_steps`.
    pub fn enqueue_harvest(
        &mut self,
        step_id: u64,
        proposed_drafts: usize,
        accepted_drafts: usize,
    ) {
        if proposed_drafts == 0 {
            return;
        }
        let cap = self.config.max_pending_records.max(1);
        while self.pending.len() >= cap {
            self.pending.pop_front();
        }
        self.pending.push_back(DelayedVerifyObservation {
            step_id,
            proposed_drafts,
            accepted_drafts: accepted_drafts.min(proposed_drafts),
        });
    }

    /// Drain and apply all harvested observations eligible at `current_step_id` (`<= N - lag`).
    pub fn apply_due_feedback(
        &mut self,
        current_step_id: u64,
        policy: &mut AdaptiveDraftPolicy,
    ) -> usize {
        let lag = self.config.feedback_lag_steps;
        let mut applied = 0usize;
        while let Some(front) = self.pending.front() {
            if front.step_id.saturating_add(lag) > current_step_id {
                break;
            }
            let obs = self.pending.pop_front().expect("checked front");
            policy.observe_acceptance(obs.proposed_drafts, obs.accepted_drafts);
            applied += 1;
            self.applied_observations = self.applied_observations.saturating_add(1);
        }
        applied
    }

    /// Select live draft width `K in 0..=max_k` for `current_step_id` after applying due N-2
    /// feedback, reusing [`AdaptiveDraftPolicy::select_draft_width_for_step`] (table hits,
    /// table-only miss -> 0, disabled/advisory/shadow guards, and `max_decode_kv_tokens`)
    /// while applying cooldown, hysteresis, and bypass recovery probing only when allowed.
    pub fn select_width_for_step(
        &mut self,
        current_step_id: u64,
        num_seqs: usize,
        decode_kv_tokens: u64,
        max_k: usize,
        is_mixed_step: bool,
        policy: &mut AdaptiveDraftPolicy,
    ) -> usize {
        if !policy.enabled || policy.advisory_only || policy.shadow_only {
            return if num_seqs == 0 { 0 } else { max_k };
        }
        self.apply_due_feedback(current_step_id, policy);
        if num_seqs == 0 || max_k == 0 {
            return 0;
        }
        if is_mixed_step && !policy.allow_mixed_step_adaptive {
            return max_k;
        }
        let policy_cap = if policy.max_draft_tokens > 0 {
            max_k.min(policy.max_draft_tokens)
        } else {
            max_k
        };
        let capped_max_k = policy_cap.min(policy.acceptance_by_pos.len());
        if capped_max_k == 0 {
            return 0;
        }

        let kv_hard_bypass =
            policy.max_decode_kv_tokens > 0 && decode_kv_tokens > policy.max_decode_kv_tokens;
        let table_hit = policy.lookup_table_draft_width(num_seqs, decode_kv_tokens);
        let table_only_miss =
            table_hit.is_none() && !policy.table.is_empty() && policy.verify_dense_curve.is_empty();
        let hard_constrained = kv_hard_bypass || table_hit.is_some() || table_only_miss;

        let candidate_k =
            policy.select_draft_width_for_step(num_seqs, decode_kv_tokens, max_k, is_mixed_step);

        // Hard constraints (max KV cap, explicit policy table entry, or table-only miss -> 0)
        // always take effect immediately and are never overridden by cooldown or bypass probing.
        if hard_constrained {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            return candidate_k;
        }

        let Some(prev_k) = self.current_k.map(|k| k.min(capped_max_k)) else {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            return candidate_k;
        };

        if prev_k == 0
            && candidate_k == 0
            && self.config.bypass_probe_interval_steps > 0
            && current_step_id.saturating_sub(self.last_probe_step.max(self.last_change_step))
                >= self.config.bypass_probe_interval_steps
        {
            self.last_probe_step = current_step_id;
            return 1.min(capped_max_k);
        }

        if candidate_k == prev_k {
            return prev_k;
        }

        if current_step_id.saturating_sub(self.last_change_step)
            < self.config.min_steps_between_changes
        {
            return prev_k;
        }

        let prev_tps =
            policy.expected_tps_for_width(num_seqs, decode_kv_tokens, prev_k, capped_max_k);
        let cand_tps =
            policy.expected_tps_for_width(num_seqs, decode_kv_tokens, candidate_k, capped_max_k);
        let margin = self.config.hysteresis_ratio.max(0.0);
        if cand_tps > prev_tps * (1.0 + margin) {
            self.current_k = Some(candidate_k);
            self.last_change_step = current_step_id;
            candidate_k
        } else {
            prev_k
        }
    }
}

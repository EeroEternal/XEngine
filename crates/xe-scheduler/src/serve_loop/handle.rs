use super::*;

/// Event pushed to the HTTP layer by the loop thread. Sinks must be non-blocking.
#[derive(Debug, Clone)]
pub enum LoopEvent {
    Token {
        request_id: u64,
        token: u32,
        logprob: Option<StepLogprob>,
        cached_tokens: usize,
    },
    Finished {
        request_id: u64,
        reason: LoopFinishReason,
        cached_tokens: usize,
    },
    Failed {
        request_id: u64,
        message: String,
    },
}

/// Non-blocking event sink created by the HTTP layer.
pub type EventSink = Arc<dyn Fn(LoopEvent) + Send + Sync>;

/// A request submitted to the loop.
pub struct SubmitRequest {
    pub prompt_tokens: Vec<i32>,
    /// Optional salted APC prefix-cache keys (used for multimodal spans; `None` uses `prompt_tokens`).
    pub cache_key_tokens: Option<Vec<i32>>,
    /// Domain-separated KV cache isolation scope (tenant/model/adapter/layout/TP binding).
    pub cache_scope: xe_kv::CacheScope,
    /// Optional RAII-managed staged multimodal payload for vision-enabled checkpoints.
    pub multimodal: Option<MultimodalRequestPayload>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub constraint: Option<Box<dyn TokenConstraint>>,
    /// Optional cross-node Shared L2 pull hint tokens parsed from `x-nebula-kv-pull-hint`.
    pub kv_pull_hint_tokens: usize,
    pub sink: EventSink,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// Bounded waiting queue full or total in-flight request cap reached.
    Overloaded,
    /// Request exceeds configured KV page geometry and could never be admitted.
    InvalidDemand(String),
    /// Instance is starting / draining / faulted / shut down.
    Unavailable(EngineState),
}

pub(super) enum FirstToken {
    Waiting,
    Scheduled(Instant),
    Observed,
}

impl FirstToken {
    pub(super) fn schedule(&mut self, step_start: Instant) {
        if matches!(self, Self::Waiting) {
            *self = Self::Scheduled(step_start);
        }
    }

    pub(super) fn observe(&mut self, metrics: &OnlineMetrics, permit: Instant, now: Instant) {
        if let Self::Scheduled(start) = *self
            && permit <= start
            && start <= now
        {
            let wait = start.duration_since(permit).as_micros() as u64;
            let total = now.duration_since(permit).as_micros() as u64;
            metrics
                .first_schedule_wait_us
                .fetch_add(wait, Ordering::Relaxed);
            metrics
                .schedule_to_first_token_us
                .fetch_add(total - wait, Ordering::Relaxed);
            metrics.first_token_splits.fetch_add(1, Ordering::Relaxed);
        }
        *self = Self::Observed;
    }
}

impl OnlineState {
    pub(super) fn mark_admissions(&mut self, previous_len: usize, step_start: Instant) {
        for seq in &self.active[previous_len..] {
            let id = seq.request_id as u64;
            self.queued_tally.discard(id);
            if let Some(meta) = self.meta.get_mut(&id) {
                meta.first_token.schedule(step_start);
            }
        }
    }
}

pub(super) struct OnlineSequenceMeta {
    pub(super) sink: EventSink,
    pub(super) first_token: FirstToken,
    pub(super) last_token_time: Option<Instant>,
}

pub(super) struct OnlineState {
    pub(super) waiting: VecDeque<PendingRequest>,
    pub(super) queued_tally: QueuedWorkloadTally,
    pub(super) active: Vec<ActiveSequence>,
    pub(super) slot_to_active: Vec<usize>,
    pub(super) meta: HashMap<u64, OnlineSequenceMeta>,
    pub(super) cancelled: HashSet<u64>,
    pub(super) completed_stops: HashSet<u64>,
    pub(super) draining_finished: HashMap<u64, LoopFinishReason>,
    pub(super) eos_tokens: Vec<u32>,
    pub(super) next_request_id: u64,
    pub(super) max_waiting: usize,
    pub(super) pre_staged: Option<u64>,
    pub(super) published_ahead: Option<(u64, bool)>,
    pub(super) pp_1f1b_split: Option<(usize, bool)>,
    pub(super) consecutive_prefills: usize,
    pub(super) steps: u64,
    pub(super) prev_l2_restored_tokens: u64,
    pub(super) ep_update_pending: bool,
    pub(super) pending: Arc<AtomicU64>,
    pub(super) harvest_scratch: Vec<HarvestedOutput>,
}

pub(super) struct PendingHotReload {
    pub(super) manifest_path: String,
    pub(super) flush_prefix_cache: bool,
    pub(super) reply: SyncSender<std::result::Result<(), String>>,
}

pub(super) struct PendingEpReplicaUpdate {
    pub(super) active_extra_replicas: u32,
    pub(super) participating_nodes: u32,
    pub(super) reply: SyncSender<std::result::Result<(), String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PowerOpKind {
    Sleep(u32),
    Wake(u32),
}

pub(super) struct PendingPowerOp {
    pub(super) kind: PowerOpKind,
    pub(super) reply: SyncSender<std::result::Result<(), String>>,
}

pub(super) type SubmitReplyCallback = Box<dyn FnOnce(std::result::Result<u64, SubmitError>) + Send>;

pub(super) struct SubmitReplySlot {
    pub(super) callback: Option<SubmitReplyCallback>,
    pub(super) pending: Arc<AtomicU64>,
    pub(super) state: Arc<AtomicU8>,
}

impl SubmitReplySlot {
    pub(super) fn new(
        callback: SubmitReplyCallback,
        pending: Arc<AtomicU64>,
        state: Arc<AtomicU8>,
    ) -> Self {
        Self {
            callback: Some(callback),
            pending,
            state,
        }
    }

    pub(super) fn send(mut self, result: std::result::Result<u64, SubmitError>) {
        if result.is_err() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(cb) = self.callback.take() {
            cb(result);
        }
    }
}

impl Drop for SubmitReplySlot {
    fn drop(&mut self) {
        if let Some(cb) = self.callback.take() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
            let cur = EngineState::from_u8(self.state.load(Ordering::Acquire));
            cb(Err(SubmitError::Unavailable(cur)));
        }
    }
}

/// Outcome of an explicit prefix-cache reset request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheResetOutcome {
    /// `true` when no active/retracted sequences held KV blocks and all cached pages were flushed.
    pub success: bool,
    /// Number of physical KV pages evicted during this reset.
    pub evicted_pages: usize,
}

pub(super) enum LoopCommand {
    Submit(Box<SubmitRequest>, SubmitReplySlot),
    Cancel(u64),
    CompleteStop(u64),
    Drain,
    HotReload {
        manifest_path: String,
        flush_prefix_cache: bool,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    ResetPrefixCache {
        reply: SyncSender<std::result::Result<PrefixCacheResetOutcome, String>>,
    },
    UpdateEpReplicas {
        active_extra_replicas: u32,
        participating_nodes: u32,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Sleep {
        level: u32,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Wake {
        level: u32,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Shutdown,
}

/// Atomically transition `Ready` or `Sleeping` into `Draining` via a CAS loop so a
/// concurrent `Ready <-> Sleeping` transition cannot make `drain()` / `shutdown()`
/// miss the state update.
pub(super) fn transition_to_draining(state: &AtomicU8) {
    let mut cur = state.load(Ordering::Acquire);
    while matches!(
        EngineState::from_u8(cur),
        EngineState::Ready | EngineState::Sleeping
    ) {
        match state.compare_exchange_weak(
            cur,
            EngineState::Draining as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(observed) => cur = observed,
        }
    }
}

/// Conditional `Ready -> Sleeping` transition that preserves concurrent `Draining` / `Faulted`.
pub(super) fn transition_ready_to_sleeping(state: &AtomicU8) -> bool {
    state
        .compare_exchange(
            EngineState::Ready as u8,
            EngineState::Sleeping as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
}

/// Conditional `Sleeping -> Ready` transition that preserves concurrent `Draining` / `Faulted`.
pub(super) fn transition_sleeping_to_ready(state: &AtomicU8) -> bool {
    state
        .compare_exchange(
            EngineState::Sleeping as u8,
            EngineState::Ready as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_ok()
}

/// Handle cloned into the HTTP layer.
#[derive(Clone)]
pub struct ServeLoopHandle {
    pub(super) tx: Arc<Mutex<SyncSender<LoopCommand>>>,
    pub(super) state: Arc<AtomicU8>,
    pub(super) metrics: Arc<OnlineMetrics>,
    pub(super) thread: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
    pub(super) pending: Arc<AtomicU64>,
    pub(super) max_in_flight_total: u64,
    pub(super) page_block_tokens: usize,
    pub(super) max_pages_per_seq: usize,
    pub(super) kv_capacity: usize,
    pub(super) multi_tenant_isolation: bool,
}

impl ServeLoopHandle {
    pub fn state(&self) -> EngineState {
        EngineState::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn state_arc(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.state)
    }

    pub fn set_state(&self, state: EngineState) {
        self.state.store(state as u8, Ordering::Release);
    }

    pub fn metrics(&self) -> Arc<OnlineMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Non-blocking submission delivering the loop-assigned request id (or typed admission error)
    /// to `reply` as soon as the serve-loop thread drains its command queue.
    ///
    /// Async HTTP handlers must use this entry point paired with an async oneshot channel so Tokio
    /// worker threads never block behind an in-flight GPU/NPU step.
    pub fn submit_with_reply<F>(
        &self,
        request: SubmitRequest,
        reply: F,
    ) -> std::result::Result<(), SubmitError>
    where
        F: FnOnce(std::result::Result<u64, SubmitError>) + Send + 'static,
    {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(SubmitError::Unavailable(cur_state));
        }
        if self.multi_tenant_isolation && request.cache_scope.is_default() {
            return Err(SubmitError::InvalidDemand(
                "multi-tenant mode requires a non-default cache scope".to_owned(),
            ));
        }
        let target_output_len = request.max_new_tokens.max(1);
        if let Err(err) = validate_request_kv_demand_with_limits(
            std::iter::once((request.prompt_tokens.len(), target_output_len)),
            self.page_block_tokens,
            self.max_pages_per_seq,
            self.kv_capacity,
        ) {
            return Err(SubmitError::InvalidDemand(err.to_string()));
        }

        // Contract §4.2: bounded waiting queue + active slots exhaustion returns 429, never 5xx.
        let in_flight = self.pending.fetch_add(1, Ordering::Relaxed);
        if in_flight >= self.max_in_flight_total {
            self.pending.fetch_sub(1, Ordering::Relaxed);
            self.metrics
                .rejected_overloaded
                .fetch_add(1, Ordering::Relaxed);
            return Err(SubmitError::Overloaded);
        }
        let slot = SubmitReplySlot::new(
            Box::new(reply),
            Arc::clone(&self.pending),
            Arc::clone(&self.state),
        );
        let guard = match self.tx.lock() {
            Ok(g) => g,
            Err(_) => return Err(SubmitError::Unavailable(self.state())),
        };
        match guard.try_send(LoopCommand::Submit(Box::new(request), slot)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_cmd)) => {
                self.metrics
                    .rejected_overloaded
                    .fetch_add(1, Ordering::Relaxed);
                Err(SubmitError::Overloaded)
            }
            Err(TrySendError::Disconnected(_cmd)) => Err(SubmitError::Unavailable(self.state())),
        }
    }

    /// Submit a request synchronously. For non-async callers and unit tests; async HTTP endpoints
    /// use [`Self::submit_with_reply`] so Tokio worker threads never block during active steps.
    pub fn submit(&self, request: SubmitRequest) -> std::result::Result<u64, SubmitError> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.submit_with_reply(request, move |res| {
            let _ = reply_tx.send(res);
        })?;
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err(SubmitError::Unavailable(self.state())))
    }

    /// Cancel an in-flight or queued request due to client disconnect / timeout / backpressure.
    pub fn cancel(&self, request_id: u64) {
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Cancel(request_id));
        }
    }

    /// Reclaim an active sequence that matched a caller-supplied `stop` string (`outcome="finished"`).
    pub fn complete_stop(&self, request_id: u64) {
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::CompleteStop(request_id));
        }
    }

    /// Enter `Draining`: reject new admissions while keeping workers, `/health == 200`,
    /// and `/metrics` alive until [`Self::shutdown`] is invoked on process termination.
    pub fn drain(&self) {
        transition_to_draining(&self.state);
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Drain);
        }
    }

    /// Suspend worker memory mappings once in-flight sequences drain, entering [`EngineState::Sleeping`].
    pub fn sleep(&self, level: u32) -> std::result::Result<(), String> {
        if level != 1 {
            return Err(format!(
                "unsupported sleep level {level}: only level 1 is supported"
            ));
        }
        let cur_state = self.state();
        if !matches!(cur_state, EngineState::Ready | EngineState::Sleeping) {
            return Err(format!("engine is not ready for sleep ({cur_state:?})"));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::Sleep {
                    level,
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue sleep: {err}"))?;
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err("serve loop exited before completing sleep".to_owned()))
    }

    /// Rebind worker memory mappings and return from [`EngineState::Sleeping`] to [`EngineState::Ready`].
    pub fn wake(&self, level: u32) -> std::result::Result<(), String> {
        if level != 1 {
            return Err(format!(
                "unsupported wake level {level}: only level 1 is supported"
            ));
        }
        let cur_state = self.state();
        if !matches!(cur_state, EngineState::Ready | EngineState::Sleeping) {
            return Err(format!("engine is not ready for wake ({cur_state:?})"));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::Wake {
                    level,
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue wake: {err}"))?;
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err("serve loop exited before completing wake".to_owned()))
    }

    /// Execute a weight-resident worker hot-reload manifest across all ranks once active
    /// in-flight sequences have drained cleanly at a step boundary.
    pub fn hot_reload(
        &self,
        manifest_path: String,
        flush_prefix_cache: bool,
    ) -> std::result::Result<(), String> {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(format!(
                "engine is not ready for hot reload ({cur_state:?})"
            ));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::HotReload {
                    manifest_path,
                    flush_prefix_cache,
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue hot reload: {err}"))?;
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err("serve loop exited before completing hot reload".to_owned()))
    }

    /// Flush all unreferenced APC prefix-cache pages once no step is in flight.
    /// Returns `PrefixCacheResetOutcome { success: false, evicted_pages: 0 }` while active or
    /// retracted sequences still hold KV blocks so callers can retry safely.
    pub fn reset_prefix_cache(&self) -> std::result::Result<PrefixCacheResetOutcome, String> {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(format!(
                "engine is not ready to reset prefix cache ({cur_state:?})"
            ));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::ResetPrefixCache { reply: reply_tx })
                .map_err(|err| format!("failed to enqueue prefix cache reset: {err}"))?;
        }
        reply_rx.recv().unwrap_or_else(|_| {
            Err("serve loop exited before completing prefix cache reset".to_owned())
        })
    }

    /// Update active Node-Scoped EP dispatch LUT replicas across all workers in-place at the next
    /// step boundary without draining active sequences or migrating weights.
    pub fn update_ep_active_extra_replicas(
        &self,
        active_extra_replicas: u32,
        participating_nodes: u32,
    ) -> std::result::Result<(), String> {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(format!(
                "engine is not ready for EP replica update ({cur_state:?})"
            ));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::UpdateEpReplicas {
                    active_extra_replicas,
                    participating_nodes: participating_nodes.max(1),
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue EP replica update: {err}"))?;
        }
        reply_rx.recv().unwrap_or_else(|_| {
            Err("serve loop exited before completing EP replica update".to_owned())
        })
    }

    /// Stop the loop thread (cancelling any remaining requests) and tear down the engine.
    pub fn shutdown(&self) {
        transition_to_draining(&self.state);
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Shutdown);
        }
    }

    pub fn is_running(&self) -> bool {
        self.thread
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    /// Wait for the loop thread to finish (call after [`Self::shutdown`]).
    pub fn join(&self, timeout: Duration) -> bool {
        let handle = self.thread.lock().ok().and_then(|mut guard| guard.take());
        let Some(handle) = handle else {
            return true;
        };
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if handle.is_finished() {
                let _ = handle.join();
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }
}

/// Configuration for the online loop (EOS ids + bounded queue size).
#[derive(Debug, Clone)]
pub struct OnlineConfig {
    pub eos_token_ids: Vec<u32>,
    pub max_waiting_requests: usize,
}

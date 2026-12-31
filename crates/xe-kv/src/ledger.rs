// Copyright (c) 2026 xengine Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Locked VS-1 safety ledger (`XeLedger`) for physical KV pages, double-buffer
//! `(slot, generation)` fences, and zero-init SHM restore-slot sentinels.
//!
//! Closes the `DelayedAccess ∧ LocalPolicy` impossibility trap before enabling
//! asynchronous ping-pong overlap (T2-1) or asynchronous DRAM KV transfers (T2-4):
//! cancelling a request whose physical KV pages are still referenced by an
//! in-flight GPU/DMA step transitions those pages into `KvPageState::Draining`
//! bound to the active `SlotToken`, rather than returning them immediately to
//! `Free`. Pages re-enter `Free` strictly after `finish_slot(token)` proves the
//! asynchronous step has retired.

use std::collections::VecDeque;
use std::fmt;

/// Generation-stamped double-buffer slot fence `(slot, generation)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotToken {
    pub slot: u8,
    pub generation: u64,
}

/// Lifecycle state of a single double-buffer ring slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free { last_generation: u64 },
    InflightGpu { generation: u64 },
    AwaitFinish { generation: u64 },
}

/// Reason a physical KV page was permanently quarantined rather than freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarantineReason {
    TimeoutUnverified,
    HardwareFault,
    ProtocolAbort,
}

impl QuarantineReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TimeoutUnverified => "timeout_unverified",
            Self::HardwareFault => "hardware_fault",
            Self::ProtocolAbort => "protocol_abort",
        }
    }
}

/// 5-state physical KV page ownership & isolation state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPageState {
    /// Available for fresh allocation; zero owners, zero readers, zero in-flight fences.
    Free,
    /// Exclusively owned by `owner_req`; if `inflight_fence` is `Some`, an async
    /// GPU/DMA step is currently writing/reading this page.
    Private {
        owner_req: u64,
        inflight_fence: Option<SlotToken>,
    },
    /// Promoted to Automatic Prefix Cache; immutable and shared across readers.
    Shared {
        ref_count: u32,
        inflight_readers: u32,
    },
    /// Request cancelled/evicted while `fence` was still in-flight; MUST NOT be
    /// reallocated until `finish_slot(fence)` completes.
    Draining { fence: SlotToken },
    /// Permanently fenced off on unverified timeout or fault; never returns to `Free`.
    Quarantined { reason: QuarantineReason },
}

/// Fatal production-grade precondition or invariant violation in [`XeLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerViolation {
    InvalidConfig {
        detail: String,
    },
    PageOutOfBounds {
        page_id: i32,
        capacity: usize,
    },
    IllegalPageTransition {
        page_id: i32,
        from: &'static str,
        action: &'static str,
    },
    OwnerMismatch {
        page_id: i32,
        expected_req: u64,
        got_req: u64,
    },
    PrematureFreeWhileInflight {
        page_id: i32,
        fence: SlotToken,
    },
    SlotWarHazard {
        slot: u8,
        active_generation: u64,
    },
    StaleSlotGeneration {
        slot: u8,
        expected_generation: u64,
        got_generation: u64,
    },
    ZeroInitRestoreSentinelCollision {
        raw_slot: i32,
    },
    ConservationBroken {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for LedgerViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { detail } => write!(f, "LedgerViolation::InvalidConfig({detail})"),
            Self::PageOutOfBounds { page_id, capacity } => {
                write!(
                    f,
                    "LedgerViolation::PageOutOfBounds(page_id={page_id}, capacity={capacity})"
                )
            }
            Self::IllegalPageTransition {
                page_id,
                from,
                action,
            } => write!(
                f,
                "LedgerViolation::IllegalPageTransition(page_id={page_id}, from={from}, action={action})"
            ),
            Self::OwnerMismatch {
                page_id,
                expected_req,
                got_req,
            } => write!(
                f,
                "LedgerViolation::OwnerMismatch(page_id={page_id}, expected_req={expected_req}, got_req={got_req})"
            ),
            Self::PrematureFreeWhileInflight { page_id, fence } => write!(
                f,
                "LedgerViolation::PrematureFreeWhileInflight(page_id={page_id}, slot={}, gen={})",
                fence.slot, fence.generation
            ),
            Self::SlotWarHazard {
                slot,
                active_generation,
            } => write!(
                f,
                "LedgerViolation::SlotWarHazard(slot={slot}, active_gen={active_generation})"
            ),
            Self::StaleSlotGeneration {
                slot,
                expected_generation,
                got_generation,
            } => write!(
                f,
                "LedgerViolation::StaleSlotGeneration(slot={slot}, expected_gen={expected_generation}, got_gen={got_generation})"
            ),
            Self::ZeroInitRestoreSentinelCollision { raw_slot } => write!(
                f,
                "LedgerViolation::ZeroInitRestoreSentinelCollision(raw_slot={raw_slot})"
            ),
            Self::ConservationBroken { expected, actual } => write!(
                f,
                "LedgerViolation::ConservationBroken(expected={expected}, actual={actual})"
            ),
        }
    }
}

impl std::error::Error for LedgerViolation {}

/// Snapshot counts across the 5 physical KV page states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedgerCounts {
    pub free: usize,
    pub private: usize,
    pub shared: usize,
    pub draining: usize,
    pub quarantined: usize,
    pub capacity: usize,
}

/// Structured trace record emitted by [`XeLedger`] for external trace validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerTraceEvent {
    pub trace_id: String,
    pub seq: u64,
    pub action: String,
    pub page_id: Option<i32>,
    pub req_id: Option<u64>,
    pub slot: Option<u8>,
    pub generation: Option<u64>,
    pub apc_enabled: bool,
    pub raw_restore_slot: i32,
    pub inflight_slots: usize,
    pub num_slots: usize,
    pub counts: LedgerCounts,
}

impl LedgerTraceEvent {
    /// Serialize as a single-line JSON record prefixed with `XE_LEDGER_TRACE_JSON:`.
    pub fn to_prefixed_json(&self) -> String {
        let opt_i32 = |v: Option<i32>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        let opt_u64 = |v: Option<u64>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        let opt_u8 = |v: Option<u8>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        format!(
            "XE_LEDGER_TRACE_JSON:{{\"trace_id\":\"{}\",\"seq\":{},\"action\":\"{}\",\"page_id\":{},\"req_id\":{},\"slot\":{},\"generation\":{},\"apc_enabled\":{},\"raw_restore_slot\":{},\"inflight_slots\":{},\"num_slots\":{},\"free\":{},\"private\":{},\"shared\":{},\"draining\":{},\"quarantined\":{},\"capacity\":{}}}",
            self.trace_id,
            self.seq,
            self.action,
            opt_i32(self.page_id),
            opt_u64(self.req_id),
            opt_u8(self.slot),
            opt_u64(self.generation),
            if self.apc_enabled { "true" } else { "false" },
            self.raw_restore_slot,
            self.inflight_slots,
            self.num_slots,
            self.counts.free,
            self.counts.private,
            self.counts.shared,
            self.counts.draining,
            self.counts.quarantined,
            self.counts.capacity,
        )
    }
}

/// Authoritative VS-1 safety ledger unifying physical KV page states, double-buffer
/// `(slot, generation)` fences, and zero-init SHM restore-slot sentinel validation.
#[derive(Debug, Clone)]
pub struct XeLedger {
    pages: Vec<KvPageState>,
    free_queue: VecDeque<i32>,
    in_free_queue: Vec<bool>,
    scratch_release_counts: Vec<u32>,
    counts: LedgerCounts,
    slots: Vec<SlotState>,
    slot_bound_pages: Vec<Vec<i32>>,
    next_slot_cursor: usize,
    apc_enabled: bool,
    last_restore_slot: i32,
    trace_id: Option<String>,
    trace_seq: u64,
    traces: Vec<LedgerTraceEvent>,
}

impl XeLedger {
    /// Construct a new locked [`XeLedger`] with `capacity` physical KV pages and
    /// `num_slots` double-buffer slots (`num_slots >= 1`, `<= 16`).
    pub fn new(
        capacity: usize,
        num_slots: usize,
        apc_enabled: bool,
    ) -> Result<Self, LedgerViolation> {
        if num_slots == 0 || num_slots > 16 {
            return Err(LedgerViolation::InvalidConfig {
                detail: format!("num_slots must be in 1..=16, got {num_slots}"),
            });
        }
        let pages = vec![KvPageState::Free; capacity];
        let free_queue: VecDeque<i32> = (0..capacity as i32).collect();
        let in_free_queue = vec![true; capacity];
        let scratch_release_counts = vec![0u32; capacity];
        let slots = vec![SlotState::Free { last_generation: 0 }; num_slots];
        let slot_bound_pages = vec![Vec::new(); num_slots];
        let counts = LedgerCounts {
            free: capacity,
            private: 0,
            shared: 0,
            draining: 0,
            quarantined: 0,
            capacity,
        };
        Ok(Self {
            pages,
            free_queue,
            in_free_queue,
            scratch_release_counts,
            counts,
            slots,
            slot_bound_pages,
            next_slot_cursor: 0,
            apc_enabled,
            last_restore_slot: -1,
            trace_id: None,
            trace_seq: 0,
            traces: Vec::new(),
        })
    }

    /// Enable structured trace recording under `trace_id`.
    pub fn with_tracing(mut self, trace_id: impl Into<String>) -> Self {
        self.trace_id = Some(trace_id.into());
        self
    }

    /// Update APC mode (e.g. when `ServingEngine::enable_prefix_caching` runs after launch).
    pub fn set_apc_enabled(&mut self, apc_enabled: bool) {
        self.apc_enabled = apc_enabled;
    }

    pub fn capacity(&self) -> usize {
        self.pages.len()
    }

    pub fn free_queue_len(&self) -> usize {
        self.free_queue.len()
    }

    #[inline]
    fn push_free_queue(&mut self, page_id: i32, idx: usize) {
        if !self.in_free_queue[idx] {
            self.in_free_queue[idx] = true;
            self.free_queue.push_back(page_id);
        }
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn apc_enabled(&self) -> bool {
        self.apc_enabled
    }

    pub fn trace_events(&self) -> &[LedgerTraceEvent] {
        &self.traces
    }

    pub fn inflight_slots(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s, SlotState::Free { .. }))
            .count()
    }

    pub fn slot_state(&self, slot: u8) -> Result<SlotState, LedgerViolation> {
        self.slots
            .get(usize::from(slot))
            .copied()
            .ok_or(LedgerViolation::InvalidConfig {
                detail: format!("slot {slot} out of range (num_slots={})", self.slots.len()),
            })
    }

    pub fn page_state(&self, page_id: i32) -> Result<KvPageState, LedgerViolation> {
        let idx = self.page_index(page_id)?;
        Ok(self.pages[idx])
    }

    /// O(1) snapshot across all 5 physical KV page states.
    pub fn counts(&self) -> LedgerCounts {
        self.counts
    }

    fn set_page_state(&mut self, idx: usize, next: KvPageState) {
        match self.pages[idx] {
            KvPageState::Free => self.counts.free -= 1,
            KvPageState::Private { .. } => self.counts.private -= 1,
            KvPageState::Shared { .. } => self.counts.shared -= 1,
            KvPageState::Draining { .. } => self.counts.draining -= 1,
            KvPageState::Quarantined { .. } => self.counts.quarantined -= 1,
        }
        match next {
            KvPageState::Free => self.counts.free += 1,
            KvPageState::Private { .. } => self.counts.private += 1,
            KvPageState::Shared { .. } => self.counts.shared += 1,
            KvPageState::Draining { .. } => self.counts.draining += 1,
            KvPageState::Quarantined { .. } => self.counts.quarantined += 1,
        }
        self.pages[idx] = next;
    }

    /// Production-grade O(1) conservation invariant check executed after every mutation.
    pub fn assert_conservation(&self) -> Result<(), LedgerViolation> {
        let c = self.counts;
        let sum = c.free + c.private + c.shared + c.draining + c.quarantined;
        if sum != c.capacity {
            return Err(LedgerViolation::ConservationBroken {
                expected: c.capacity,
                actual: sum,
            });
        }
        Ok(())
    }

    /// Full O(capacity) scan verifying tracked counts match every physical page entry.
    pub fn verify_full_conservation(&self) -> Result<(), LedgerViolation> {
        let mut free = 0usize;
        let mut private = 0usize;
        let mut shared = 0usize;
        let mut draining = 0usize;
        let mut quarantined = 0usize;
        for state in &self.pages {
            match state {
                KvPageState::Free => free += 1,
                KvPageState::Private { .. } => private += 1,
                KvPageState::Shared { .. } => shared += 1,
                KvPageState::Draining { .. } => draining += 1,
                KvPageState::Quarantined { .. } => quarantined += 1,
            }
        }
        let actual = free + private + shared + draining + quarantined;
        if actual != self.pages.len()
            || free != self.counts.free
            || private != self.counts.private
            || shared != self.counts.shared
            || draining != self.counts.draining
            || quarantined != self.counts.quarantined
        {
            return Err(LedgerViolation::ConservationBroken {
                expected: self.pages.len(),
                actual,
            });
        }
        Ok(())
    }

    /// Acquire the next double-buffer slot in ring order, returning a monotonic
    /// `(slot, generation)` fence token. Fails with `SlotWarHazard` if the slot
    /// is still busy (`InflightGpu` or `AwaitFinish`).
    pub fn acquire_slot(&mut self) -> Result<SlotToken, LedgerViolation> {
        let slot_idx = self.next_slot_cursor % self.slots.len();
        let token = match self.slots[slot_idx] {
            SlotState::Free { last_generation } => SlotToken {
                slot: slot_idx as u8,
                generation: last_generation + 1,
            },
            SlotState::InflightGpu { generation } | SlotState::AwaitFinish { generation } => {
                return Err(LedgerViolation::SlotWarHazard {
                    slot: slot_idx as u8,
                    active_generation: generation,
                });
            }
        };
        self.slots[slot_idx] = SlotState::InflightGpu {
            generation: token.generation,
        };
        self.next_slot_cursor = self.next_slot_cursor.wrapping_add(1);
        self.assert_conservation()?;
        self.record_event("acquire_slot", None, None, Some(token));
        Ok(token)
    }

    /// Transition an `InflightGpu` slot fence to `AwaitFinish`.
    pub fn mark_gpu_done(&mut self, token: SlotToken) -> Result<(), LedgerViolation> {
        let idx = usize::from(token.slot);
        let cur = *self.slots.get(idx).ok_or(LedgerViolation::InvalidConfig {
            detail: format!("slot {} out of range", token.slot),
        })?;
        match cur {
            SlotState::InflightGpu { generation } if generation == token.generation => {
                self.slots[idx] = SlotState::AwaitFinish { generation };
            }
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: token.slot,
                    expected_generation: generation,
                    got_generation: token.generation,
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("gpu_done", None, None, Some(token));
        Ok(())
    }

    /// Retire an `AwaitFinish` slot back to `Free`, clearing fences on live
    /// `Private` pages bound to `token` and draining all `Draining { fence }`
    /// pages bound to `token` back to `Free`.
    pub fn finish_slot(&mut self, token: SlotToken) -> Result<Vec<i32>, LedgerViolation> {
        let idx = usize::from(token.slot);
        let cur = *self.slots.get(idx).ok_or(LedgerViolation::InvalidConfig {
            detail: format!("slot {} out of range", token.slot),
        })?;
        match cur {
            SlotState::AwaitFinish { generation } if generation == token.generation => {
                self.slots[idx] = SlotState::Free {
                    last_generation: generation,
                };
            }
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: token.slot,
                    expected_generation: generation,
                    got_generation: token.generation,
                });
            }
        }

        let bound_len = self.slot_bound_pages[idx].len();
        let mut drained_pages = Vec::new();
        for i in 0..bound_len {
            let pid = self.slot_bound_pages[idx][i];
            let pid_usize = self.page_index(pid)?;
            match self.pages[pid_usize] {
                KvPageState::Private {
                    owner_req,
                    inflight_fence: Some(f),
                } if f == token => {
                    self.pages[pid_usize] = KvPageState::Private {
                        owner_req,
                        inflight_fence: None,
                    };
                }
                KvPageState::Draining { fence } if fence == token => {
                    self.set_page_state(pid_usize, KvPageState::Free);
                    self.push_free_queue(pid, pid_usize);
                    drained_pages.push(pid);
                }
                _ => {}
            }
        }
        self.slot_bound_pages[idx].clear();
        self.assert_conservation()?;
        self.record_event("finish_slot", None, None, Some(token));
        for &pid in &drained_pages {
            self.record_event("drained_to_free", Some(pid), None, Some(token));
        }
        Ok(drained_pages)
    }

    /// Allocate `count` physical KV pages exclusively to `req_id` (`Free -> Private`).
    pub fn allocate_private(
        &mut self,
        req_id: u64,
        count: usize,
    ) -> Result<Vec<i32>, LedgerViolation> {
        if self.counts.free < count {
            return Err(LedgerViolation::IllegalPageTransition {
                page_id: -1,
                from: "pool_exhausted",
                action: "allocate_private",
            });
        }
        let mut allocated = Vec::with_capacity(count);
        while allocated.len() < count {
            let pid = self
                .free_queue
                .pop_front()
                .ok_or(LedgerViolation::ConservationBroken {
                    expected: count,
                    actual: allocated.len(),
                })?;
            let idx = self.page_index(pid)?;
            self.in_free_queue[idx] = false;
            if !matches!(self.pages[idx], KvPageState::Free) {
                continue;
            }
            self.set_page_state(
                idx,
                KvPageState::Private {
                    owner_req: req_id,
                    inflight_fence: None,
                },
            );
            allocated.push(pid);
            self.record_event("allocate_private", Some(pid), Some(req_id), None);
        }
        self.assert_conservation()?;
        Ok(allocated)
    }

    /// Synchronize specific physical page IDs allocated by an external `BlockPool`
    /// (`Free -> Private { owner_req }`). Fails closed if any page is not `Free`.
    pub fn sync_allocate_private(
        &mut self,
        req_id: u64,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        for &pid in page_ids {
            let idx = self.page_index(pid)?;
            if !matches!(self.pages[idx], KvPageState::Free) {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id: pid,
                    from: Self::state_label(self.pages[idx]),
                    action: "sync_allocate_private",
                });
            }
            self.set_page_state(
                idx,
                KvPageState::Private {
                    owner_req: req_id,
                    inflight_fence: None,
                },
            );
            self.record_event("allocate_private", Some(pid), Some(req_id), None);
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Register a single physical `page_id` allocated by an external `BlockPool`
    /// (`Free -> Private { owner_req, inflight_fence: None }`). Fails closed if
    /// `page_id` is not currently `Free`.
    pub fn allocate_private_page(
        &mut self,
        page_id: i32,
        req_id: u64,
    ) -> Result<(), LedgerViolation> {
        self.sync_allocate_private(req_id, &[page_id])
    }

    /// Bind an owned `Private` page to an active `InflightGpu` slot fence.
    pub fn bind_private_to_fence(
        &mut self,
        page_id: i32,
        req_id: u64,
        fence: SlotToken,
    ) -> Result<(), LedgerViolation> {
        self.bind_private_to_fence_batch(&[page_id], req_id, fence)
    }

    /// Atomically bind a slice of owned `Private` pages to an active `InflightGpu` slot fence.
    ///
    /// Validates the slot fence and every page before mutating any state or recording trace
    /// events, so mid-batch failures leave the ledger completely unchanged.
    pub fn bind_private_to_fence_batch(
        &mut self,
        page_ids: &[i32],
        req_id: u64,
        fence: SlotToken,
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        match self.slot_state(fence.slot)? {
            SlotState::InflightGpu { generation } if generation == fence.generation => {}
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: fence.slot,
                    expected_generation: generation,
                    got_generation: fence.generation,
                });
            }
        }
        // Pass 1: validate every page before applying any mutation.
        for &page_id in page_ids {
            let idx = self.page_index(page_id)?;
            match self.pages[idx] {
                KvPageState::Private { owner_req, .. } if owner_req == req_id => {}
                KvPageState::Private { owner_req, .. } => {
                    return Err(LedgerViolation::OwnerMismatch {
                        page_id,
                        expected_req: owner_req,
                        got_req: req_id,
                    });
                }
                other => {
                    return Err(LedgerViolation::IllegalPageTransition {
                        page_id,
                        from: Self::state_label(other),
                        action: "bind_private_to_fence",
                    });
                }
            }
        }
        // Pass 2: infallible commit (Private -> Private keeps owner_req invariant even for duplicates).
        let slot_idx = usize::from(fence.slot);
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            self.pages[idx] = KvPageState::Private {
                owner_req: req_id,
                inflight_fence: Some(fence),
            };
            self.slot_bound_pages[slot_idx].push(page_id);
            if tracing {
                self.record_event("bind_fence", Some(page_id), Some(req_id), Some(fence));
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Promote a quiescent `Private` page (no active write fence) to `Shared` APC state.
    pub fn promote_to_shared(&mut self, page_id: i32, req_id: u64) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Private {
                owner_req,
                inflight_fence: None,
            } if owner_req == req_id => {
                self.set_page_state(
                    idx,
                    KvPageState::Shared {
                        ref_count: 1,
                        inflight_readers: 0,
                    },
                );
            }
            KvPageState::Private {
                owner_req,
                inflight_fence: Some(fence),
            } if owner_req == req_id => {
                return Err(LedgerViolation::PrematureFreeWhileInflight { page_id, fence });
            }
            KvPageState::Private { owner_req, .. } => {
                return Err(LedgerViolation::OwnerMismatch {
                    page_id,
                    expected_req: owner_req,
                    got_req: req_id,
                });
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "promote_to_shared",
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("promote_shared", Some(page_id), Some(req_id), None);
        Ok(())
    }

    /// Increment shared reader count on a `Shared` APC page.
    pub fn acquire_shared_reader(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        self.acquire_shared_readers_batch(&[page_id])
    }

    /// Atomically increment shared reader counts across a slice of `Shared` APC pages.
    ///
    /// Validates every page before mutating any state or recording trace events, so mid-batch
    /// failures never leak `inflight_readers` on earlier pages.
    pub fn acquire_shared_readers_batch(
        &mut self,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        // Pass 1: validate every page before applying any mutation.
        for &page_id in page_ids {
            let idx = self.page_index(page_id)?;
            if !matches!(self.pages[idx], KvPageState::Shared { .. }) {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(self.pages[idx]),
                    action: "acquire_shared_reader",
                });
            }
        }
        // Pass 2: infallible commit (Shared -> Shared stays valid even for duplicates).
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            if let KvPageState::Shared {
                ref_count,
                inflight_readers,
            } = self.pages[idx]
            {
                self.pages[idx] = KvPageState::Shared {
                    ref_count,
                    inflight_readers: inflight_readers + 1,
                };
            }
            if tracing {
                self.record_event("acquire_shared_reader", Some(page_id), None, None);
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Decrement shared reader count on a `Shared` APC page.
    pub fn release_shared_reader(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        self.release_shared_readers_batch(&[page_id])
    }

    /// Atomically decrement shared reader counts across a slice of `Shared` APC pages,
    /// reclaiming any unreferenced page (`ref_count == 0 && inflight_readers == 0`) to `Free`.
    ///
    /// Pre-validates every page's cumulative release count against `inflight_readers` before
    /// mutating any state, so invalid batches (including duplicate over-releases under
    /// `sync_allocate_private`) fail closed with zero state, `free_queue`, or trace mutation.
    pub fn release_shared_readers_batch(
        &mut self,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        // Pass 1: validate every page and its cumulative release count before any mutation.
        let mut validation_err: Option<LedgerViolation> = None;
        let mut checked = 0usize;
        for &page_id in page_ids {
            let idx = match self.page_index(page_id) {
                Ok(idx) => idx,
                Err(err) => {
                    validation_err = Some(err);
                    break;
                }
            };
            match self.pages[idx] {
                KvPageState::Shared {
                    ref_count,
                    inflight_readers,
                } => {
                    let seen = self.scratch_release_counts[idx];
                    if seen >= inflight_readers {
                        let from = if seen > 0 && ref_count == 0 {
                            "free"
                        } else {
                            "shared"
                        };
                        validation_err = Some(LedgerViolation::IllegalPageTransition {
                            page_id,
                            from,
                            action: "release_shared_reader",
                        });
                        break;
                    }
                    self.scratch_release_counts[idx] = seen + 1;
                    checked += 1;
                }
                other => {
                    validation_err = Some(LedgerViolation::IllegalPageTransition {
                        page_id,
                        from: Self::state_label(other),
                        action: "release_shared_reader",
                    });
                    break;
                }
            }
        }
        for &page_id in &page_ids[..checked] {
            self.scratch_release_counts[page_id as usize] = 0;
        }
        if let Some(err) = validation_err {
            return Err(err);
        }

        // Pass 2: infallible commit (cumulative count <= inflight_readers for every page).
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            if let KvPageState::Shared {
                ref_count,
                inflight_readers,
            } = self.pages[idx]
            {
                let next_readers = inflight_readers - 1;
                if ref_count == 0 && next_readers == 0 {
                    self.set_page_state(idx, KvPageState::Free);
                    self.push_free_queue(page_id, idx);
                } else {
                    self.pages[idx] = KvPageState::Shared {
                        ref_count,
                        inflight_readers: next_readers,
                    };
                }
            }
            if tracing {
                self.record_event("release_shared_reader", Some(page_id), None, None);
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Drop one cache reference to a `Shared` APC page; reclaims to `Free` only when
    /// both `ref_count == 0` and `inflight_readers == 0`.
    pub fn release_shared_ref(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Shared {
                ref_count,
                inflight_readers,
            } if ref_count > 0 => {
                let next_ref = ref_count - 1;
                if next_ref == 0 && inflight_readers == 0 {
                    self.set_page_state(idx, KvPageState::Free);
                    self.push_free_queue(page_id, idx);
                } else {
                    self.set_page_state(
                        idx,
                        KvPageState::Shared {
                            ref_count: next_ref,
                            inflight_readers,
                        },
                    );
                }
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "release_shared_ref",
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("release_shared_ref", Some(page_id), None, None);
        Ok(())
    }

    /// Release/cancel a `Private` page owned by `req_id`.
    ///
    /// VS-1 safety guarantee:
    /// - If `inflight_fence` is `None`, the page is quiescent and returns to `Free`.
    /// - If `inflight_fence` is `Some(fence)`, the page transitions to
    ///   `KvPageState::Draining { fence }` and CANNOT be reallocated until
    ///   `finish_slot(fence)` retires the asynchronous GPU/DMA step.
    pub fn cancel_private_page(
        &mut self,
        page_id: i32,
        req_id: u64,
    ) -> Result<KvPageState, LedgerViolation> {
        let idx = self.page_index(page_id)?;
        let (next_state, action_name, fence_opt) = match self.pages[idx] {
            KvPageState::Private {
                owner_req,
                inflight_fence: None,
            } if owner_req == req_id => {
                self.set_page_state(idx, KvPageState::Free);
                self.push_free_queue(page_id, idx);
                (KvPageState::Free, "cancel_quiescent", None)
            }
            KvPageState::Private {
                owner_req,
                inflight_fence: Some(fence),
            } if owner_req == req_id => {
                let st = KvPageState::Draining { fence };
                self.set_page_state(idx, st);
                (st, "cancel_inflight", Some(fence))
            }
            KvPageState::Private { owner_req, .. } => {
                return Err(LedgerViolation::OwnerMismatch {
                    page_id,
                    expected_req: owner_req,
                    got_req: req_id,
                });
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "cancel_private_page",
                });
            }
        };
        self.assert_conservation()?;
        self.record_event(action_name, Some(page_id), Some(req_id), fence_opt);
        Ok(next_state)
    }

    /// Permanently quarantine a page on unverified timeout or hardware fault.
    /// Quarantined pages never silently re-enter `Free`.
    pub fn quarantine_page(
        &mut self,
        page_id: i32,
        reason: QuarantineReason,
    ) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Free => {
                self.free_queue.retain(|&id| id != page_id);
            }
            KvPageState::Quarantined { .. } => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: "quarantined",
                    action: "quarantine_page",
                });
            }
            KvPageState::Private { .. }
            | KvPageState::Shared { .. }
            | KvPageState::Draining { .. } => {}
        }
        self.set_page_state(idx, KvPageState::Quarantined { reason });
        self.assert_conservation()?;
        self.record_event("quarantine_page", Some(page_id), None, None);
        Ok(())
    }

    /// Quarantine every page currently bound to an active GPU/DMA fence (used on
    /// unverified step timeout or worker fault). Returns the number of pages quarantined.
    pub fn quarantine_inflight_pages(&mut self, reason: QuarantineReason) -> usize {
        let to_quarantine: Vec<i32> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(idx, st)| {
                matches!(
                    st,
                    KvPageState::Private {
                        inflight_fence: Some(_),
                        ..
                    } | KvPageState::Draining { .. }
                )
                .then_some(idx as i32)
            })
            .collect();
        let mut quarantined = 0usize;
        for pid in to_quarantine {
            if self.quarantine_page(pid, reason).is_ok() {
                quarantined += 1;
            }
        }
        quarantined
    }

    /// Stateless SHM `restore_slot_id` sentinel check (`restore_slot == -1` required
    /// whenever APC is disabled; negative values below `-1` are always rejected).
    pub fn check_restore_slot(
        raw_restore_slot: i32,
        apc_enabled: bool,
    ) -> Result<Option<u32>, LedgerViolation> {
        if raw_restore_slot == -1 {
            return Ok(None);
        }
        if raw_restore_slot < -1 || !apc_enabled {
            return Err(LedgerViolation::ZeroInitRestoreSentinelCollision {
                raw_slot: raw_restore_slot,
            });
        }
        Ok(Some(raw_restore_slot as u32))
    }

    /// Validate SHM `restore_slot_id` against the zero-init sentinel invariant
    /// (`restore_slot == -1` required whenever APC is disabled).
    pub fn validate_restore_slot(
        &mut self,
        raw_restore_slot: i32,
    ) -> Result<Option<u32>, LedgerViolation> {
        let parsed = Self::check_restore_slot(raw_restore_slot, self.apc_enabled)?;
        self.last_restore_slot = raw_restore_slot;
        self.record_event("restore_slot_guard", None, None, None);
        Ok(parsed)
    }

    fn page_index(&self, page_id: i32) -> Result<usize, LedgerViolation> {
        if page_id < 0 || (page_id as usize) >= self.pages.len() {
            return Err(LedgerViolation::PageOutOfBounds {
                page_id,
                capacity: self.pages.len(),
            });
        }
        Ok(page_id as usize)
    }

    fn state_label(state: KvPageState) -> &'static str {
        match state {
            KvPageState::Free => "free",
            KvPageState::Private { .. } => "private",
            KvPageState::Shared { .. } => "shared",
            KvPageState::Draining { .. } => "draining",
            KvPageState::Quarantined { .. } => "quarantined",
        }
    }

    fn record_event(
        &mut self,
        action: &str,
        page_id: Option<i32>,
        req_id: Option<u64>,
        fence: Option<SlotToken>,
    ) {
        let Some(ref trace_id) = self.trace_id else {
            return;
        };
        let ev = LedgerTraceEvent {
            trace_id: trace_id.clone(),
            seq: self.trace_seq,
            action: action.to_string(),
            page_id,
            req_id,
            slot: fence.map(|f| f.slot),
            generation: fence.map(|f| f.generation),
            apc_enabled: self.apc_enabled,
            raw_restore_slot: self.last_restore_slot,
            inflight_slots: self.inflight_slots(),
            num_slots: self.slots.len(),
            counts: self.counts(),
        };
        self.trace_seq += 1;
        self.traces.push(ev);
    }
}

#[cfg(test)]
mod tests;

# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Independent composite stateful incremental consistency suite for XEngine (P0).

Scope note:
  `_PagedKvPool` and `CompositeIncrementalExecutor` are in-test reference
  implementations that exercise XEngine's packed varlen StepBatch ABI
  (`token_ids`, `positions`, `query_start_loc`, `req_slot_ids`, `sample_rows`)
  and production `xengine_worker.spec_decode` verification (`verify_batch` /
  `verify_greedy` / `seq_results`). The pure-NumPy full/incremental paths share
  math helpers, while `test_optional_pytorch_cache_free_module_parity` provides
  an independent pure-PyTorch `nn.Module` oracle when `torch` is installed.

One deterministic composite model combines six distinct state classes simultaneously:
  1. `conv_window`     : depthwise causal Conv1d (kernel K=4, rolling window K-1=3)
  2. `kv_history`      : paged GQA causal attention with RoPE (`page_size=4`)
  3. `carry_scan`      : associative prefix cumsum carry
  4. `linear_summary`  : additive outer-product linear attention `tril(Q K^T) V`
                         vs recurrent `S_t = S_{t-1} + k_t^T v_t`
  5. `gated_delta_net` : GatedDeltaNet (data-dependent decay `alpha_t`, step `beta_t`,
                         L2-normalized keys, non-invertible delta update)
  6. `invariant_cond`  : step-invariant encoder cross-attention K/V hoisted on prefill
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random

import numpy as np
import pytest

from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch, verify_greedy


@dataclass(frozen=True)
class LogitsParityReport:
    """Position-by-position parity verdict with exact first-divergence localization."""

    passed: bool
    max_abs_diff: float
    first_mismatch_pos: int | None
    first_mismatch_max_abs: float
    first_argmax_mismatch_pos: int | None
    per_pos_max_abs: tuple[float, ...]


def compare_logits_against_oracle(
    actual: np.ndarray,
    oracle: np.ndarray,
    *,
    atol: float = 1e-10,
    rtol: float = 1e-10,
    check_argmax: bool = True,
) -> LogitsParityReport:
    """Compare `[T, V]` incremental logits against cache-free full-forward oracle."""
    if not (math.isfinite(atol) and atol >= 0.0):
        raise ValueError(f"atol must be finite and >= 0, got {atol!r}")
    if not (math.isfinite(rtol) and rtol >= 0.0):
        raise ValueError(f"rtol must be finite and >= 0, got {rtol!r}")

    act = np.asarray(actual, dtype=np.float64)
    ref = np.asarray(oracle, dtype=np.float64)
    if act.shape != ref.shape or act.ndim != 2:
        raise ValueError(
            f"Expected matching 2D [T, V] logits, got actual={act.shape}, oracle={ref.shape}"
        )
    if act.shape[0] == 0 or act.shape[1] == 0:
        raise ValueError(
            f"Logits comparison requires non-empty [T, V] with T > 0 and V > 0, got {act.shape}"
        )

    both_finite = np.isfinite(act) & np.isfinite(ref)
    safe_act = np.where(both_finite, act, 0.0)
    safe_ref = np.where(both_finite, ref, 0.0)
    finite_diff = np.abs(safe_act - safe_ref)
    tol = atol + rtol * np.abs(safe_ref)
    elem_mismatch = (~both_finite) | (finite_diff > tol)

    per_pos_list: list[float] = []
    first_pos: int | None = None
    first_pos_diff = 0.0
    for pos in range(act.shape[0]):
        row_finite = bool(np.all(both_finite[pos]))
        row_max = float(finite_diff[pos].max()) if row_finite else math.inf
        per_pos_list.append(row_max)
        if first_pos is None and bool(np.any(elem_mismatch[pos])):
            first_pos = pos
            first_pos_diff = row_max

    per_pos_max = tuple(per_pos_list)
    overall_max = max(per_pos_max)

    first_argmax: int | None = None
    if check_argmax:
        for pos in range(act.shape[0]):
            if not bool(np.all(both_finite[pos])):
                first_argmax = pos
                break
            if int(np.argmax(act[pos])) != int(np.argmax(ref[pos])):
                first_argmax = pos
                break

    passed = first_pos is None and (not check_argmax or first_argmax is None)
    return LogitsParityReport(
        passed=passed,
        max_abs_diff=overall_max,
        first_mismatch_pos=first_pos,
        first_mismatch_max_abs=first_pos_diff,
        first_argmax_mismatch_pos=first_argmax,
        per_pos_max_abs=per_pos_max,
    )


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv_rms * weight


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _apply_rope(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """Apply standard half-rotated RoPE to `[T, H, D]` using absolute integer `positions`."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:] = x0 * sin + x1 * cos
    return out


_DEFAULT_DTYPE: np.dtype[np.floating] = np.dtype(np.float64)


class CompositeReferenceModel:
    """Deterministic small model combining Conv + PagedGQA + Cumsum + LinearAttn + GDN + CrossAttn."""

    def __init__(
        self,
        *,
        seed: int = 20261228,
        vocab_size: int = 48,
        d_model: int = 16,
        enc_dim: int = 16,
        conv_kernel: int = 4,
        n_q_heads: int = 4,
        n_kv_heads: int = 2,
        gdn_heads: int = 2,
        gdn_dim: int = 8,
        lin_heads: int = 2,
        lin_dim: int = 8,
        dtype: np.dtype[np.floating] = _DEFAULT_DTYPE,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.enc_dim = enc_dim
        self.conv_kernel = conv_kernel
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        self.gdn_heads = gdn_heads
        self.gdn_dim = gdn_dim
        self.lin_heads = lin_heads
        self.lin_dim = lin_dim
        self.dtype = dtype

        def _w(*shape: int, scale: float = 0.25) -> np.ndarray:
            return (rng.standard_normal(shape) * scale).astype(dtype)

        self.embed = _w(vocab_size, d_model, scale=0.4)

        # 1) Causal Conv1d branch (depthwise kernel K + SiLU gate)
        self.conv_in_w = _w(d_model, d_model)
        self.conv_gate_w = _w(d_model, d_model)
        self.conv_dw = _w(d_model, conv_kernel, scale=0.3)
        self.conv_b = _w(d_model, scale=0.05)
        self.conv_out_w = _w(d_model, d_model)

        # 2) GQA self-attention branch (with RoPE)
        self.attn_norm_w = (1.0 + _w(d_model, scale=0.05)).astype(dtype)
        self.wq = _w(d_model, n_q_heads * self.head_dim)
        self.wk = _w(d_model, n_kv_heads * self.head_dim)
        self.wv = _w(d_model, n_kv_heads * self.head_dim)
        self.wo = _w(n_q_heads * self.head_dim, d_model)

        # 3) Associative cumsum carry branch
        self.carry_in_w = _w(d_model, d_model, scale=0.1)
        self.carry_out_w = _w(d_model, d_model, scale=0.15)

        # 4) Additive linear attention branch: tril(Q_L K_L^T) V_L
        self.lin_q_w = _w(d_model, lin_heads * lin_dim, scale=0.2)
        self.lin_k_w = _w(d_model, lin_heads * lin_dim, scale=0.2)
        self.lin_v_w = _w(d_model, lin_heads * lin_dim, scale=0.2)
        self.lin_o_w = _w(lin_heads * lin_dim, d_model, scale=0.2)

        # 5) GatedDeltaNet branch (distinct from additive linear summary!)
        self.gdn_q_w = _w(d_model, gdn_heads * gdn_dim, scale=0.2)
        self.gdn_k_w = _w(d_model, gdn_heads * gdn_dim, scale=0.2)
        self.gdn_v_w = _w(d_model, gdn_heads * gdn_dim, scale=0.2)
        self.gdn_alpha_w = _w(d_model, gdn_heads, scale=0.3)
        self.gdn_alpha_b = np.full((gdn_heads,), 1.2, dtype=dtype)
        self.gdn_beta_w = _w(d_model, gdn_heads, scale=0.3)
        self.gdn_beta_b = np.full((gdn_heads,), -0.5, dtype=dtype)
        self.gdn_o_w = _w(gdn_heads * gdn_dim, d_model, scale=0.2)

        # 6) Step-invariant cross-attention branch over enc_out
        self.cross_q_w = _w(d_model, n_q_heads * self.head_dim)
        self.cross_k_w = _w(enc_dim, n_kv_heads * self.head_dim)
        self.cross_v_w = _w(enc_dim, n_kv_heads * self.head_dim)
        self.cross_o_w = _w(n_q_heads * self.head_dim, d_model)

        self.final_norm_w = (1.0 + _w(d_model, scale=0.05)).astype(dtype)
        self.lm_head = _w(d_model, vocab_size, scale=0.35)

    def full_forward_cache_free(
        self,
        token_ids: np.ndarray,
        enc_out: np.ndarray,
    ) -> np.ndarray:
        """Stateless full-sequence forward pass producing `[T, vocab_size]` logits."""
        toks = np.asarray(token_ids, dtype=np.int64)
        enc = np.asarray(enc_out, dtype=self.dtype)
        t_len = toks.shape[0]
        positions = np.arange(t_len, dtype=np.int64)
        x = self.embed[toks].astype(self.dtype, copy=True)

        # 1) Causal Conv1d over entire sequence (left-padded with K-1 zeros)
        u_conv = (x @ self.conv_in_w) * _silu(x @ self.conv_gate_w)
        pad = np.zeros((self.conv_kernel - 1, self.d_model), dtype=self.dtype)
        padded = np.concatenate([pad, u_conv], axis=0)
        conv_y = np.zeros((t_len, self.d_model), dtype=self.dtype)
        for offset in range(self.conv_kernel):
            conv_y += padded[offset : offset + t_len] * self.conv_dw[:, offset]
        conv_y += self.conv_b
        x = x + conv_y @ self.conv_out_w

        # 2) Full causal GQA self-attention with RoPE
        h_attn = _rmsnorm(x, self.attn_norm_w)
        q = _apply_rope(
            (h_attn @ self.wq).reshape(t_len, self.n_q_heads, self.head_dim), positions
        )
        k = _apply_rope(
            (h_attn @ self.wk).reshape(t_len, self.n_kv_heads, self.head_dim), positions
        )
        v = (h_attn @ self.wv).reshape(t_len, self.n_kv_heads, self.head_dim)
        rep = self.n_q_heads // self.n_kv_heads
        k_exp = np.repeat(k, rep, axis=1)
        v_exp = np.repeat(v, rep, axis=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = np.einsum("thd,shd->hts", q, k_exp) * scale
        causal_mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
        scores = np.where(causal_mask[None, :, :], -1e30, scores)
        probs = _softmax(scores, axis=-1)
        attn_y = np.einsum("hts,shd->thd", probs, v_exp).reshape(t_len, self.d_model)
        x = x + attn_y @ self.wo

        # 3) Associative cumsum carry (normalized by tanh to keep bounded magnitudes)
        carry_raw = np.cumsum(x @ self.carry_in_w, axis=0)
        x = x + np.tanh(carry_raw) @ self.carry_out_w

        # 4) Additive linear attention via exact lower-triangular matrix formula tril(Q K^T) V
        lq = (x @ self.lin_q_w).reshape(t_len, self.lin_heads, self.lin_dim)
        lk = _silu((x @ self.lin_k_w).reshape(t_len, self.lin_heads, self.lin_dim))
        lv = (x @ self.lin_v_w).reshape(t_len, self.lin_heads, self.lin_dim)
        lin_scores = np.tril(np.einsum("thd,shd->hts", lq, lk))
        lin_y = np.einsum("hts,shd->thd", lin_scores, lv).reshape(
            t_len, self.lin_heads * self.lin_dim
        )
        x = x + lin_y @ self.lin_o_w

        # 5) GatedDeltaNet: data-dependent decay alpha_t and delta update beta_t
        gq = (x @ self.gdn_q_w).reshape(t_len, self.gdn_heads, self.gdn_dim)
        gk_raw = (x @ self.gdn_k_w).reshape(t_len, self.gdn_heads, self.gdn_dim)
        gk = gk_raw / (np.linalg.norm(gk_raw, axis=-1, keepdims=True) + 1e-6)
        gv = (x @ self.gdn_v_w).reshape(t_len, self.gdn_heads, self.gdn_dim)
        alpha = _sigmoid(x @ self.gdn_alpha_w + self.gdn_alpha_b)
        beta = _sigmoid(x @ self.gdn_beta_w + self.gdn_beta_b)

        gdn_state = np.zeros((self.gdn_heads, self.gdn_dim, self.gdn_dim), dtype=self.dtype)
        gdn_out = np.zeros((t_len, self.gdn_heads, self.gdn_dim), dtype=self.dtype)
        for t in range(t_len):
            for h in range(self.gdn_heads):
                decayed = alpha[t, h] * gdn_state[h]
                pred_v = decayed @ gk[t, h]
                delta = gv[t, h] - pred_v
                gdn_state[h] = decayed + beta[t, h] * np.outer(delta, gk[t, h])
                gdn_out[t, h] = gdn_state[h] @ gq[t, h]
        x = x + gdn_out.reshape(t_len, self.gdn_heads * self.gdn_dim) @ self.gdn_o_w

        # 6) Step-invariant cross-attention over enc_out
        cq = (x @ self.cross_q_w).reshape(t_len, self.n_q_heads, self.head_dim)
        ck = (enc @ self.cross_k_w).reshape(enc.shape[0], self.n_kv_heads, self.head_dim)
        cv = (enc @ self.cross_v_w).reshape(enc.shape[0], self.n_kv_heads, self.head_dim)
        ck_exp = np.repeat(ck, rep, axis=1)
        cv_exp = np.repeat(cv, rep, axis=1)
        c_scores = np.einsum("thd,shd->hts", cq, ck_exp) * scale
        c_probs = _softmax(c_scores, axis=-1)
        cross_y = np.einsum("hts,shd->thd", c_probs, cv_exp).reshape(t_len, self.d_model)
        x = x + cross_y @ self.cross_o_w

        h_final = _rmsnorm(x, self.final_norm_w)
        return (h_final @ self.lm_head).astype(self.dtype, copy=False)


class _PagedKvPool:
    """Reference physical KV page pool with explicit refcounting and copy-on-write."""

    def __init__(
        self,
        *,
        num_pages: int,
        page_size: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: np.dtype[np.floating],
    ) -> None:
        self.num_pages = num_pages
        self.page_size = page_size
        self.k_pages = np.zeros((num_pages, page_size, n_kv_heads, head_dim), dtype=dtype)
        self.v_pages = np.zeros((num_pages, page_size, n_kv_heads, head_dim), dtype=dtype)
        self.refcounts = [0] * num_pages
        self.free_pages = list(range(num_pages - 1, -1, -1))

    @property
    def num_free_pages(self) -> int:
        return len(self.free_pages)

    def alloc_page(self) -> int:
        if not self.free_pages:
            raise RuntimeError("Out of KV pages in _PagedKvPool")
        pid = self.free_pages.pop()
        self.refcounts[pid] = 1
        self.k_pages[pid].fill(0.0)
        self.v_pages[pid].fill(0.0)
        return pid

    def retain_page(self, pid: int) -> None:
        if self.refcounts[pid] <= 0:
            raise RuntimeError(f"Attempted to retain freed page {pid}")
        self.refcounts[pid] += 1

    def release_page(self, pid: int) -> None:
        if self.refcounts[pid] <= 0:
            raise RuntimeError(f"Double-free on KV page {pid}")
        self.refcounts[pid] -= 1
        if self.refcounts[pid] == 0:
            self.free_pages.append(pid)

    def clone_page(self, src_pid: int) -> int:
        dst_pid = self.alloc_page()
        self.k_pages[dst_pid] = self.k_pages[src_pid].copy()
        self.v_pages[dst_pid] = self.v_pages[src_pid].copy()
        return dst_pid


@dataclass
class _RecurrentSnapshot:
    conv_window: np.ndarray
    carry: np.ndarray
    linear_summary: np.ndarray
    gdn_state: np.ndarray

    def clone(self) -> _RecurrentSnapshot:
        return _RecurrentSnapshot(
            conv_window=self.conv_window.copy(),
            carry=self.carry.copy(),
            linear_summary=self.linear_summary.copy(),
            gdn_state=self.gdn_state.copy(),
        )


def _cond_digest(enc_out: np.ndarray, dtype: np.dtype[np.floating]) -> bytes:
    """Stable content digest binding APC entries to their encoder conditioning tensor."""
    arr = np.ascontiguousarray(np.asarray(enc_out, dtype=dtype))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.dtype.str.encode("ascii"))
    h.update(arr.tobytes())
    return h.digest()


@dataclass
class _SlotState:
    seq_len: int
    page_ids: list[int]
    recurrent: _RecurrentSnapshot
    enc_k: np.ndarray | None
    enc_v: np.ndarray | None
    cond_digest: bytes = b""
    active: bool = False


@dataclass
class _ApcEntry:
    prefix_len: int
    page_ids: tuple[int, ...]
    recurrent: _RecurrentSnapshot
    enc_k: np.ndarray
    enc_v: np.ndarray
    cond_digest: bytes


class CompositeIncrementalExecutor:
    """Packed varlen incremental executor speaking XEngine's StepBatch & spec_decode ABI."""

    def __init__(
        self,
        model: CompositeReferenceModel,
        *,
        max_slots: int = 16,
        num_kv_pages: int = 128,
        page_size: int = 4,
        # Fault-injection knobs for negative self-testing of the parity oracle.
        bug_skip_gdn_rollback: bool = False,
        bug_skip_conv_rollback: bool = False,
        bug_skip_carry_rollback: bool = False,
        bug_skip_linear_summary_rollback: bool = False,
        bug_skip_slot_reset: bool = False,
        bug_disable_apc_cow: bool = False,
        bug_disable_kv_cow_only: bool = False,
    ) -> None:
        self.model = model
        self.max_slots = max_slots
        self.page_size = page_size
        self.kv_pool = _PagedKvPool(
            num_pages=num_kv_pages,
            page_size=page_size,
            n_kv_heads=model.n_kv_heads,
            head_dim=model.head_dim,
            dtype=model.dtype,
        )
        self.bug_skip_gdn_rollback = bug_skip_gdn_rollback
        self.bug_skip_conv_rollback = bug_skip_conv_rollback
        self.bug_skip_carry_rollback = bug_skip_carry_rollback
        self.bug_skip_linear_summary_rollback = bug_skip_linear_summary_rollback
        self.bug_skip_slot_reset = bug_skip_slot_reset
        self.bug_disable_apc_cow = bug_disable_apc_cow
        self.bug_disable_kv_cow_only = bug_disable_kv_cow_only

        self._slots: dict[int, _SlotState] = {
            slot: self._make_empty_slot() for slot in range(max_slots)
        }
        self._apc: dict[tuple[bytes, tuple[int, ...]], _ApcEntry] = {}

    def _make_zero_recurrent(self) -> _RecurrentSnapshot:
        m = self.model
        return _RecurrentSnapshot(
            conv_window=np.zeros((m.conv_kernel - 1, m.d_model), dtype=m.dtype),
            carry=np.zeros((m.d_model,), dtype=m.dtype),
            linear_summary=np.zeros((m.lin_heads, m.lin_dim, m.lin_dim), dtype=m.dtype),
            gdn_state=np.zeros((m.gdn_heads, m.gdn_dim, m.gdn_dim), dtype=m.dtype),
        )

    def _make_empty_slot(self) -> _SlotState:
        return _SlotState(
            seq_len=0,
            page_ids=[],
            recurrent=self._make_zero_recurrent(),
            enc_k=None,
            enc_v=None,
            active=False,
        )

    def init_slot(self, req_slot: int, enc_out: np.ndarray) -> None:
        """Allocate/reset a cold request slot and hoist step-invariant cross-attention K/V once."""
        st = self._slots[req_slot]
        if st.active:
            raise ValueError(f"req_slot {req_slot} is already active")
        for pid in st.page_ids:
            self.kv_pool.release_page(pid)
        st.page_ids = []
        st.seq_len = 0
        if not self.bug_skip_slot_reset:
            st.recurrent = self._make_zero_recurrent()
        enc = np.asarray(enc_out, dtype=self.model.dtype)
        st.enc_k = (enc @ self.model.cross_k_w).reshape(
            enc.shape[0], self.model.n_kv_heads, self.model.head_dim
        )
        st.enc_v = (enc @ self.model.cross_v_w).reshape(
            enc.shape[0], self.model.n_kv_heads, self.model.head_dim
        )
        st.cond_digest = _cond_digest(enc, self.model.dtype)
        st.active = True

    def free_slot(self, req_slot: int) -> None:
        """Finish a request and release its KV pages back to the pool."""
        st = self._slots[req_slot]
        if not st.active:
            raise ValueError(f"req_slot {req_slot} is not active")
        for pid in st.page_ids:
            self.kv_pool.release_page(pid)
        st.page_ids = []
        st.seq_len = 0
        st.cond_digest = b""
        st.active = False

    def save_apc_prefix(self, req_slot: int, prefix_tokens: tuple[int, ...]) -> None:
        """Snapshot KV pages + recurrent states + invariant K/V keyed by `(cond_digest, prefix_tokens)`."""
        st = self._slots[req_slot]
        if not st.active or st.enc_k is None or st.enc_v is None:
            raise ValueError(f"Cannot save APC from inactive slot {req_slot}")
        full_key = (st.cond_digest, prefix_tokens)
        if full_key in self._apc:
            self._release_apc_entry(self._apc.pop(full_key))
        retained_pages = tuple(st.page_ids)
        for pid in retained_pages:
            self.kv_pool.retain_page(pid)
        self._apc[full_key] = _ApcEntry(
            prefix_len=st.seq_len,
            page_ids=retained_pages,
            recurrent=st.recurrent.clone(),
            enc_k=st.enc_k.copy(),
            enc_v=st.enc_v.copy(),
            cond_digest=st.cond_digest,
        )

    def has_apc_prefix(self, prefix_tokens: tuple[int, ...], enc_out: np.ndarray) -> bool:
        """Return True iff APC holds an entry matching both `prefix_tokens` and `enc_out`."""
        return (_cond_digest(enc_out, self.model.dtype), prefix_tokens) in self._apc

    def restore_apc_prefix(
        self, req_slot: int, prefix_tokens: tuple[int, ...], enc_out: np.ndarray
    ) -> int:
        """Restore a cached APC prefix matching `(enc_out, prefix_tokens)` with COW-safe KV sharing."""
        st = self._slots[req_slot]
        if st.active:
            raise ValueError(f"req_slot {req_slot} is already active")
        cond_id = _cond_digest(enc_out, self.model.dtype)
        entry = self._apc[(cond_id, prefix_tokens)]
        for pid in st.page_ids:
            self.kv_pool.release_page(pid)
        restored_pages = list(entry.page_ids)
        for pid in restored_pages:
            self.kv_pool.retain_page(pid)
        st.page_ids = restored_pages
        st.seq_len = entry.prefix_len
        st.recurrent = entry.recurrent if self.bug_disable_apc_cow else entry.recurrent.clone()
        st.enc_k = entry.enc_k if self.bug_disable_apc_cow else entry.enc_k.copy()
        st.enc_v = entry.enc_v if self.bug_disable_apc_cow else entry.enc_v.copy()
        st.cond_digest = entry.cond_digest
        st.active = True
        return entry.prefix_len

    def _release_apc_entry(self, entry: _ApcEntry) -> None:
        for pid in entry.page_ids:
            self.kv_pool.release_page(pid)

    def clear_apc(self) -> None:
        for entry in self._apc.values():
            self._release_apc_entry(entry)
        self._apc.clear()

    def _write_kv_at_pos(self, st: _SlotState, pos: int, k_row: np.ndarray, v_row: np.ndarray) -> None:
        page_idx = pos // self.page_size
        page_off = pos % self.page_size
        while len(st.page_ids) <= page_idx:
            st.page_ids.append(self.kv_pool.alloc_page())
        pid = st.page_ids[page_idx]
        # Copy-on-write whenever writing into a page shared with APC or another request.
        if (
            not self.bug_disable_apc_cow
            and not self.bug_disable_kv_cow_only
            and self.kv_pool.refcounts[pid] > 1
        ):
            new_pid = self.kv_pool.clone_page(pid)
            self.kv_pool.release_page(pid)
            st.page_ids[page_idx] = new_pid
            pid = new_pid
        self.kv_pool.k_pages[pid, page_off] = k_row
        self.kv_pool.v_pages[pid, page_off] = v_row

    def _gather_kv_prefix(self, st: _SlotState, length: int) -> tuple[np.ndarray, np.ndarray]:
        m = self.model
        k_out = np.empty((length, m.n_kv_heads, m.head_dim), dtype=m.dtype)
        v_out = np.empty((length, m.n_kv_heads, m.head_dim), dtype=m.dtype)
        filled = 0
        for pid in st.page_ids:
            take = min(self.page_size, length - filled)
            if take <= 0:
                break
            k_out[filled : filled + take] = self.kv_pool.k_pages[pid, :take]
            v_out[filled : filled + take] = self.kv_pool.v_pages[pid, :take]
            filled += take
        assert filled == length
        return k_out, v_out

    def _truncate_kv_pages(self, st: _SlotState, target_len: int) -> None:
        needed_pages = (target_len + self.page_size - 1) // self.page_size
        while len(st.page_ids) > needed_pages:
            pid = st.page_ids.pop()
            self.kv_pool.release_page(pid)
        st.seq_len = target_len

    def _step_single_token(
        self,
        st: _SlotState,
        token_id: int,
        pos: int,
    ) -> np.ndarray:
        """Advance one active slot by a single token at `pos`, returning `[vocab_size]` logits."""
        m = self.model
        if pos != st.seq_len:
            raise ValueError(f"Position mismatch: expected pos={st.seq_len}, got {pos}")
        assert st.enc_k is not None and st.enc_v is not None

        x = m.embed[token_id].astype(m.dtype, copy=True)

        # 1) Rolling conv_window update
        u_conv = (x @ m.conv_in_w) * _silu(x @ m.conv_gate_w)
        win_full = np.concatenate([st.recurrent.conv_window, u_conv[None, :]], axis=0)
        conv_y = np.sum(win_full * m.conv_dw.T, axis=0) + m.conv_b
        st.recurrent.conv_window[:] = win_full[1:]
        x = x + conv_y @ m.conv_out_w

        # 2) Paged GQA attention with RoPE
        h_attn = _rmsnorm(x[None, :], m.attn_norm_w)[0]
        pos_arr = np.array([pos], dtype=np.int64)
        q = _apply_rope((h_attn @ m.wq).reshape(1, m.n_q_heads, m.head_dim), pos_arr)[0]
        k = _apply_rope((h_attn @ m.wk).reshape(1, m.n_kv_heads, m.head_dim), pos_arr)[0]
        v = (h_attn @ m.wv).reshape(m.n_kv_heads, m.head_dim)
        self._write_kv_at_pos(st, pos, k, v)
        st.seq_len = pos + 1

        k_hist, v_hist = self._gather_kv_prefix(st, st.seq_len)
        rep = m.n_q_heads // m.n_kv_heads
        k_exp = np.repeat(k_hist, rep, axis=1)
        v_exp = np.repeat(v_hist, rep, axis=1)
        scale = 1.0 / math.sqrt(m.head_dim)
        scores = np.einsum("hd,shd->hs", q, k_exp) * scale
        probs = _softmax(scores, axis=-1)
        attn_y = np.einsum("hs,shd->hd", probs, v_exp).reshape(m.d_model)
        x = x + attn_y @ m.wo

        # 3) Associative cumsum carry
        st.recurrent.carry[:] = st.recurrent.carry + (x @ m.carry_in_w)
        x = x + np.tanh(st.recurrent.carry) @ m.carry_out_w

        # 4) Additive linear attention summary: S_t = S_{t-1} + k_t^T v_t
        lq = (x @ m.lin_q_w).reshape(m.lin_heads, m.lin_dim)
        lk = _silu((x @ m.lin_k_w).reshape(m.lin_heads, m.lin_dim))
        lv = (x @ m.lin_v_w).reshape(m.lin_heads, m.lin_dim)
        lin_y = np.empty((m.lin_heads, m.lin_dim), dtype=m.dtype)
        for h in range(m.lin_heads):
            st.recurrent.linear_summary[h] += np.outer(lk[h], lv[h])
            lin_y[h] = lq[h] @ st.recurrent.linear_summary[h]
        x = x + lin_y.reshape(m.lin_heads * m.lin_dim) @ m.lin_o_w

        # 5) GatedDeltaNet recurrent update (separate from additive summary!)
        gq = (x @ m.gdn_q_w).reshape(m.gdn_heads, m.gdn_dim)
        gk_raw = (x @ m.gdn_k_w).reshape(m.gdn_heads, m.gdn_dim)
        gk = gk_raw / (np.linalg.norm(gk_raw, axis=-1, keepdims=True) + 1e-6)
        gv = (x @ m.gdn_v_w).reshape(m.gdn_heads, m.gdn_dim)
        alpha = _sigmoid(x @ m.gdn_alpha_w + m.gdn_alpha_b)
        beta = _sigmoid(x @ m.gdn_beta_w + m.gdn_beta_b)
        gdn_y = np.empty((m.gdn_heads, m.gdn_dim), dtype=m.dtype)
        for h in range(m.gdn_heads):
            decayed = alpha[h] * st.recurrent.gdn_state[h]
            pred_v = decayed @ gk[h]
            delta = gv[h] - pred_v
            st.recurrent.gdn_state[h] = decayed + beta[h] * np.outer(delta, gk[h])
            gdn_y[h] = st.recurrent.gdn_state[h] @ gq[h]
        x = x + gdn_y.reshape(m.gdn_heads * m.gdn_dim) @ m.gdn_o_w

        # 6) Step-invariant cross-attention (read-only against hoisted enc_k / enc_v)
        cq = (x @ m.cross_q_w).reshape(m.n_q_heads, m.head_dim)
        ck_exp = np.repeat(st.enc_k, rep, axis=1)
        cv_exp = np.repeat(st.enc_v, rep, axis=1)
        c_scores = np.einsum("hd,shd->hs", cq, ck_exp) * scale
        c_probs = _softmax(c_scores, axis=-1)
        cross_y = np.einsum("hs,shd->hd", c_probs, cv_exp).reshape(m.d_model)
        x = x + cross_y @ m.cross_o_w

        h_final = _rmsnorm(x[None, :], m.final_norm_w)[0]
        return (h_final @ m.lm_head).astype(m.dtype, copy=False)

    def _validate_varlen_step(
        self,
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        query_start_loc: np.ndarray,
        req_slot_ids: np.ndarray,
        sample_rows: np.ndarray,
    ) -> list[tuple[int, int, int]]:
        """Pre-validate all step geometry, slots, positions, sample_rows, and KV page budget."""
        if token_ids.ndim != 1 or positions.ndim != 1 or req_slot_ids.ndim != 1:
            raise ValueError("token_ids, positions, and req_slot_ids must be 1D arrays")
        if query_start_loc.ndim != 1 or sample_rows.ndim != 1:
            raise ValueError("query_start_loc and sample_rows must be 1D arrays")

        num_rows = int(token_ids.shape[0])
        if int(positions.shape[0]) != num_rows or int(req_slot_ids.shape[0]) != num_rows:
            raise ValueError(
                f"Row count mismatch: token_ids={num_rows}, positions={positions.shape[0]}, "
                f"req_slot_ids={req_slot_ids.shape[0]}"
            )
        if int(query_start_loc.shape[0]) < 1:
            raise ValueError("query_start_loc must be non-empty")
        if int(query_start_loc[0]) != 0 or int(query_start_loc[-1]) != num_rows:
            raise ValueError(
                f"query_start_loc endpoints must be [0, ..., {num_rows}], "
                f"got [{int(query_start_loc[0])}, ..., {int(query_start_loc[-1])}]"
            )

        seen_samples: set[int] = set()
        for raw_row in sample_rows.tolist():
            row = int(raw_row)
            if row < 0 or row >= num_rows:
                raise IndexError(f"sample_rows index {row} out of bounds for num_rows={num_rows}")
            if row in seen_samples:
                raise ValueError(f"Duplicate row {row} in sample_rows")
            seen_samples.add(row)

        cow_enabled = not self.bug_disable_apc_cow and not self.bug_disable_kv_cow_only
        sim_refcounts: dict[int, int] = {}
        pages_needed = 0
        seen_slots: set[int] = set()
        spans: list[tuple[int, int, int]] = []

        for seq_idx in range(int(query_start_loc.shape[0]) - 1):
            begin = int(query_start_loc[seq_idx])
            end = int(query_start_loc[seq_idx + 1])
            if end <= begin:
                raise ValueError(
                    f"query_start_loc must be strictly increasing, got span [{begin}, {end})"
                )
            slot = int(req_slot_ids[begin])
            if slot not in self._slots:
                raise ValueError(f"Unknown req_slot {slot}")
            if slot in seen_slots:
                raise ValueError(f"Duplicate req_slot {slot} in single StepBatch")
            seen_slots.add(slot)

            st = self._slots[slot]
            if not st.active:
                raise ValueError(f"Step references inactive req_slot {slot}")
            if st.enc_k is None or st.enc_v is None:
                raise ValueError(f"Active req_slot {slot} is missing invariant encoder K/V")

            expected_pos = st.seq_len
            for row in range(begin, end):
                if int(req_slot_ids[row]) != slot:
                    raise ValueError(f"Mixed req_slot_ids inside sequence span [{begin}, {end})")
                tok = int(token_ids[row])
                if tok < 0 or tok >= self.model.vocab_size:
                    raise ValueError(f"token_id {tok} out of range [0, {self.model.vocab_size})")
                pos = int(positions[row])
                if pos != expected_pos:
                    raise ValueError(f"Position mismatch: expected pos={expected_pos}, got {pos}")
                expected_pos += 1

            # Estimate exact KV page budget including COW clone of a shared partial tail page.
            width = end - begin
            if cow_enabled and (st.seq_len % self.page_size) != 0:
                tail_page_idx = st.seq_len // self.page_size
                if tail_page_idx < len(st.page_ids):
                    tail_pid = st.page_ids[tail_page_idx]
                    rc = sim_refcounts.get(tail_pid, self.kv_pool.refcounts[tail_pid])
                    if rc > 1:
                        pages_needed += 1
                        sim_refcounts[tail_pid] = rc - 1

            final_pages = (st.seq_len + width + self.page_size - 1) // self.page_size
            pages_needed += max(0, final_pages - len(st.page_ids))
            spans.append((begin, end, slot))

        if pages_needed > self.kv_pool.num_free_pages:
            raise RuntimeError(
                f"Out of KV pages in _PagedKvPool: need {pages_needed}, "
                f"free={self.kv_pool.num_free_pages}"
            )
        return spans

    def execute_varlen_step(
        self,
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        query_start_loc: np.ndarray,
        req_slot_ids: np.ndarray,
        sample_rows: np.ndarray,
        enable_spec_rollback: bool = False,
    ) -> tuple[np.ndarray, list[VerifiedSequence]]:
        """Execute a packed varlen StepBatch atomically with optional speculative rollback.

        All input shapes, slot bindings, positions, sample_rows, and KV page budgets (including
        COW) are validated before mutating any state; unexpected errors restore touched slots and
        KV page refcounts cleanly so a failed step never leaves partial state corruption.
        """
        spans = self._validate_varlen_step(
            token_ids=token_ids,
            positions=positions,
            query_start_loc=query_start_loc,
            req_slot_ids=req_slot_ids,
            sample_rows=sample_rows,
        )
        num_rows = int(token_ids.shape[0])
        all_logits = np.empty((num_rows, self.model.vocab_size), dtype=self.model.dtype)

        # Save transactional rollback state for touched slots before any mutation.
        saved_slots: dict[int, tuple[int, list[int], _RecurrentSnapshot]] = {}
        saved_k_pages = self.kv_pool.k_pages.copy()
        saved_v_pages = self.kv_pool.v_pages.copy()
        saved_refcounts = list(self.kv_pool.refcounts)
        saved_free_pages = list(self.kv_pool.free_pages)
        for _begin, _end, slot in spans:
            st = self._slots[slot]
            saved_slots[slot] = (st.seq_len, list(st.page_ids), st.recurrent.clone())

        try:
            # Capture per-row post-token recurrent checkpoints when speculative rollback is enabled
            # so partial acceptance rolls back cleanly to the exact last accepted input position.
            per_seq_checkpoints: dict[int, tuple[int, list[_RecurrentSnapshot]]] = {}

            for begin, end, slot in spans:
                st = self._slots[slot]
                base_len = st.seq_len
                ckpts: list[_RecurrentSnapshot] = []
                for row in range(begin, end):
                    all_logits[row] = self._step_single_token(
                        st, int(token_ids[row]), int(positions[row])
                    )
                    if enable_spec_rollback:
                        ckpts.append(st.recurrent.clone())
                if enable_spec_rollback:
                    per_seq_checkpoints[slot] = (base_len, ckpts)

            if sample_rows.size == 0:
                return all_logits, []

            sampled_logits = all_logits[sample_rows]
            predictions = np.argmax(sampled_logits, axis=1).astype(np.int32)
            logprob_bits = np.zeros(predictions.shape[0], dtype=np.int32)
            verified = verify_batch(
                predictions=predictions,
                logprob_bits=logprob_bits,
                token_ids=token_ids.astype(np.int32),
                sample_rows=sample_rows.astype(np.int32),
                query_start_loc=query_start_loc.astype(np.int32),
                req_slot_ids=req_slot_ids.astype(np.int32),
            )

            if enable_spec_rollback:
                for item in verified:
                    slot = item.req_slot
                    width = len(item.rows)
                    accepted_count = len(item.accepted_tokens)
                    # `accepted_count` inputs were valid (anchor + accepted_count - 1 matched drafts).
                    if accepted_count < width:
                        base_len, ckpts = per_seq_checkpoints[slot]
                        st = self._slots[slot]
                        target_len = base_len + accepted_count
                        self._truncate_kv_pages(st, target_len)
                        restored = ckpts[accepted_count - 1].clone()
                        if self.bug_skip_gdn_rollback:
                            restored.gdn_state = st.recurrent.gdn_state.copy()
                        if self.bug_skip_conv_rollback:
                            restored.conv_window = st.recurrent.conv_window.copy()
                        if self.bug_skip_carry_rollback:
                            restored.carry = st.recurrent.carry.copy()
                        if self.bug_skip_linear_summary_rollback:
                            restored.linear_summary = st.recurrent.linear_summary.copy()
                        st.recurrent = restored

            return all_logits, verified
        except Exception:
            for slot, (orig_len, orig_pages, orig_rec) in saved_slots.items():
                st = self._slots[slot]
                st.seq_len = orig_len
                st.page_ids = orig_pages
                st.recurrent = orig_rec
            self.kv_pool.k_pages[:] = saved_k_pages
            self.kv_pool.v_pages[:] = saved_v_pages
            self.kv_pool.refcounts = saved_refcounts
            self.kv_pool.free_pages = saved_free_pages
            raise


def _run_single_sequence_schedule(
    model: CompositeReferenceModel,
    tokens: np.ndarray,
    enc_out: np.ndarray,
    chunk_sizes: list[int],
    *,
    page_size: int = 4,
) -> np.ndarray:
    assert sum(chunk_sizes) == tokens.shape[0]
    executor = CompositeIncrementalExecutor(model, page_size=page_size)
    executor.init_slot(0, enc_out)
    collected: list[np.ndarray] = []
    pos = 0
    for width in chunk_sizes:
        chunk_toks = tokens[pos : pos + width]
        chunk_pos = np.arange(pos, pos + width, dtype=np.int64)
        logits, _ = executor.execute_varlen_step(
            token_ids=chunk_toks,
            positions=chunk_pos,
            query_start_loc=np.array([0, width], dtype=np.int32),
            req_slot_ids=np.zeros(width, dtype=np.int32),
            sample_rows=np.array([width - 1], dtype=np.int32),
        )
        collected.append(logits)
        pos += width
    executor.free_slot(0)
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages
    return np.concatenate(collected, axis=0)


def test_chunk_schedule_invariance_against_cache_free_oracle() -> None:
    model = CompositeReferenceModel(seed=101)
    rng = np.random.default_rng(102)
    tokens = rng.integers(0, model.vocab_size, size=(27,), dtype=np.int64)
    enc_out = rng.standard_normal((9, model.enc_dim)) * 0.3

    oracle = model.full_forward_cache_free(tokens, enc_out)

    schedules: list[list[int]] = [
        [27],
        [1] * 27,
        [7, 5, 3, 1, 1, 1, 4, 2, 1, 1, 1],
        [3, 1, 4, 5, 2, 12],
    ]
    py_rng = random.Random(20261228)
    for _ in range(16):
        rem = 27
        sched: list[int] = []
        while rem > 0:
            step = py_rng.randint(1, min(rem, 9))
            sched.append(step)
            rem -= step
        schedules.append(sched)

    for sched in schedules:
        got = _run_single_sequence_schedule(model, tokens, enc_out, sched)
        rep = compare_logits_against_oracle(got, oracle)
        assert rep.passed, f"Chunk schedule {sched} diverged: {rep}"


@pytest.mark.parametrize("prefix_len", [8, 10])
def test_cold_start_vs_apc_prefix_hit_and_cow_isolation(prefix_len: int) -> None:
    """Verify both page-aligned (8) and partial-page (10) APC saves/restores with COW."""
    model = CompositeReferenceModel(seed=201)
    rng = np.random.default_rng(202 + prefix_len)
    enc_out = rng.standard_normal((7, model.enc_dim)) * 0.3
    prefix = rng.integers(0, model.vocab_size, size=(prefix_len,), dtype=np.int64)
    suffix_a = rng.integers(0, model.vocab_size, size=(11,), dtype=np.int64)
    suffix_b = rng.integers(0, model.vocab_size, size=(9,), dtype=np.int64)

    full_a = np.concatenate([prefix, suffix_a])
    full_b = np.concatenate([prefix, suffix_b])
    oracle_a = model.full_forward_cache_free(full_a, enc_out)
    oracle_b = model.full_forward_cache_free(full_b, enc_out)

    executor = CompositeIncrementalExecutor(model, page_size=4)
    # 1) Cold prefill shared prefix in two uneven chunks, then save APC checkpoint.
    executor.init_slot(1, enc_out)
    split = prefix_len // 2
    p0, _ = executor.execute_varlen_step(
        token_ids=prefix[:split],
        positions=np.arange(0, split, dtype=np.int64),
        query_start_loc=np.array([0, split], dtype=np.int32),
        req_slot_ids=np.full(split, 1, dtype=np.int32),
        sample_rows=np.array([], dtype=np.int32),
    )
    p1, _ = executor.execute_varlen_step(
        token_ids=prefix[split:],
        positions=np.arange(split, prefix_len, dtype=np.int64),
        query_start_loc=np.array([0, prefix_len - split], dtype=np.int32),
        req_slot_ids=np.full(prefix_len - split, 1, dtype=np.int32),
        sample_rows=np.array([prefix_len - split - 1], dtype=np.int32),
    )
    prefix_logits = np.concatenate([p0, p1], axis=0)
    assert compare_logits_against_oracle(prefix_logits, oracle_a[:prefix_len]).passed

    apc_key = tuple(int(t) for t in prefix.tolist())
    executor.save_apc_prefix(1, apc_key)
    executor.free_slot(1)

    # 2) Restore Req A into slot 4, run suffix_a (must COW tail page without touching APC!).
    assert executor.restore_apc_prefix(4, apc_key, enc_out) == prefix_len
    logits_a_chunks = [prefix_logits]
    pos = prefix_len
    for width in (3, 1, 4, 1, 2):
        sub = full_a[pos : pos + width]
        l_chunk, _ = executor.execute_varlen_step(
            token_ids=sub,
            positions=np.arange(pos, pos + width, dtype=np.int64),
            query_start_loc=np.array([0, width], dtype=np.int32),
            req_slot_ids=np.full(width, 4, dtype=np.int32),
            sample_rows=np.array([width - 1], dtype=np.int32),
        )
        logits_a_chunks.append(l_chunk)
        pos += width
    rep_a = compare_logits_against_oracle(np.concatenate(logits_a_chunks, axis=0), oracle_a)
    assert rep_a.passed, f"APC Req A diverged: {rep_a}"

    # 3) Restore Req B from the SAME APC key into slot 2 while Req A is still live,
    #    and run cold Req C on full_b in slot 5 concurrently; both must match oracle_b.
    assert executor.restore_apc_prefix(2, apc_key, enc_out) == prefix_len
    executor.init_slot(5, enc_out)
    cold_b_prefix, _ = executor.execute_varlen_step(
        token_ids=prefix,
        positions=np.arange(0, prefix_len, dtype=np.int64),
        query_start_loc=np.array([0, prefix_len], dtype=np.int32),
        req_slot_ids=np.full(prefix_len, 5, dtype=np.int32),
        sample_rows=np.array([prefix_len - 1], dtype=np.int32),
    )

    logits_b_apc = [prefix_logits]
    logits_b_cold = [cold_b_prefix]
    for off in range(suffix_b.shape[0]):
        p = prefix_len + off
        tok = int(suffix_b[off])
        step_logits, _ = executor.execute_varlen_step(
            token_ids=np.array([tok, tok], dtype=np.int64),
            positions=np.array([p, p], dtype=np.int64),
            query_start_loc=np.array([0, 1, 2], dtype=np.int32),
            req_slot_ids=np.array([2, 5], dtype=np.int32),
            sample_rows=np.array([0, 1], dtype=np.int32),
        )
        logits_b_apc.append(step_logits[0:1])
        logits_b_cold.append(step_logits[1:2])

    full_b_apc = np.concatenate(logits_b_apc, axis=0)
    full_b_cold = np.concatenate(logits_b_cold, axis=0)
    assert compare_logits_against_oracle(full_b_apc, oracle_b).passed
    assert compare_logits_against_oracle(full_b_cold, oracle_b).passed
    assert compare_logits_against_oracle(full_b_apc, full_b_cold).passed

    for s in (4, 2, 5):
        executor.free_slot(s)
    executor.clear_apc()
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages


def test_apc_restore_batch_reordering_and_slot_reuse() -> None:
    """Restore multiple APC prefixes, permute batch order every step, and reuse freed slots."""
    model = CompositeReferenceModel(seed=301)
    rng = np.random.default_rng(302)
    enc_a = rng.standard_normal((6, model.enc_dim)) * 0.3
    enc_b = rng.standard_normal((8, model.enc_dim)) * 0.3

    pref_a = rng.integers(0, model.vocab_size, size=(6,), dtype=np.int64)
    pref_b = rng.integers(0, model.vocab_size, size=(9,), dtype=np.int64)

    seqs = [
        ("r0", np.concatenate([pref_a, rng.integers(0, model.vocab_size, size=(8,))]), enc_a, tuple(pref_a.tolist())),
        ("r1", np.concatenate([pref_a, rng.integers(0, model.vocab_size, size=(10,))]), enc_a, tuple(pref_a.tolist())),
        ("r2", np.concatenate([pref_b, rng.integers(0, model.vocab_size, size=(7,))]), enc_b, tuple(pref_b.tolist())),
        ("r3", rng.integers(0, model.vocab_size, size=(11,)), enc_b, None),
    ]
    oracles = {name: model.full_forward_cache_free(toks, enc) for name, toks, enc, _ in seqs}

    executor = CompositeIncrementalExecutor(model, page_size=4)
    # Populate two distinct APC prefixes.
    for slot_id, pref, enc in ((0, pref_a, enc_a), (1, pref_b, enc_b)):
        executor.init_slot(slot_id, enc)
        executor.execute_varlen_step(
            token_ids=pref,
            positions=np.arange(0, pref.shape[0], dtype=np.int64),
            query_start_loc=np.array([0, pref.shape[0]], dtype=np.int32),
            req_slot_ids=np.full(pref.shape[0], slot_id, dtype=np.int32),
            sample_rows=np.array([pref.shape[0] - 1], dtype=np.int32),
        )
        executor.save_apc_prefix(slot_id, tuple(int(t) for t in pref.tolist()))
        executor.free_slot(slot_id)

    # Restore into non-contiguous slots (including reusing slots 0 and 1!).
    slot_map = {"r0": 7, "r1": 0, "r2": 11, "r3": 1}
    cursors: dict[str, int] = {}
    outputs: dict[str, list[np.ndarray]] = {name: [] for name, _, _, _ in seqs}
    tok_map = {name: toks for name, toks, _, _ in seqs}

    for name, _toks, enc, apc_key in seqs:
        slot = slot_map[name]
        if apc_key is not None:
            cursors[name] = executor.restore_apc_prefix(slot, apc_key, enc)
        else:
            executor.init_slot(slot, enc)
            cursors[name] = 0

    py_rng = random.Random(303)
    active_names = [name for name, _, _, _ in seqs]
    while active_names:
        py_rng.shuffle(active_names)
        toks_batch: list[int] = []
        pos_batch: list[int] = []
        qsl = [0]
        slots_batch: list[int] = []
        sample_rows: list[int] = []
        step_slices: list[tuple[str, int, int]] = []

        for name in active_names:
            rem = tok_map[name].shape[0] - cursors[name]
            width = min(rem, py_rng.choice([1, 1, 2, 3]))
            start_row = qsl[-1]
            c = cursors[name]
            toks_batch.extend(int(t) for t in tok_map[name][c : c + width])
            pos_batch.extend(range(c, c + width))
            slots_batch.extend([slot_map[name]] * width)
            qsl.append(start_row + width)
            sample_rows.append(start_row + width - 1)
            step_slices.append((name, start_row, start_row + width))
            cursors[name] += width

        step_logits, _ = executor.execute_varlen_step(
            token_ids=np.array(toks_batch, dtype=np.int64),
            positions=np.array(pos_batch, dtype=np.int64),
            query_start_loc=np.array(qsl, dtype=np.int32),
            req_slot_ids=np.array(slots_batch, dtype=np.int32),
            sample_rows=np.array(sample_rows, dtype=np.int32),
        )
        for name, b, e in step_slices:
            outputs[name].append(step_logits[b:e])

        next_active: list[str] = []
        for name in active_names:
            if cursors[name] >= tok_map[name].shape[0]:
                executor.free_slot(slot_map[name])
            else:
                next_active.append(name)
        active_names = next_active

    # Reuse a previously freed slot (slot 7) for a brand-new cold sequence.
    reuse_toks = rng.integers(0, model.vocab_size, size=(12,), dtype=np.int64)
    executor.init_slot(7, enc_a)
    reuse_logits, _ = executor.execute_varlen_step(
        token_ids=reuse_toks,
        positions=np.arange(0, 12, dtype=np.int64),
        query_start_loc=np.array([0, 12], dtype=np.int32),
        req_slot_ids=np.full(12, 7, dtype=np.int32),
        sample_rows=np.array([11], dtype=np.int32),
    )
    executor.free_slot(7)
    assert compare_logits_against_oracle(
        reuse_logits, model.full_forward_cache_free(reuse_toks, enc_a)
    ).passed

    for name, _toks, _enc, apc_key in seqs:
        start_pos = len(apc_key) if apc_key is not None else 0
        got_suffix = np.concatenate(outputs[name], axis=0)
        rep = compare_logits_against_oracle(got_suffix, oracles[name][start_pos:])
        assert rep.passed, f"Reordered batch req {name} diverged: {rep}"

    executor.clear_apc()
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages


@pytest.mark.parametrize("rng_seed", [402, 405])
def test_mixed_prefill_decode_and_partial_chunk_varlen_batch(rng_seed: int) -> None:
    """Single packed StepBatch mixing partial prefill, final prefill, decode, and verify."""
    model = CompositeReferenceModel(seed=401)
    rng = np.random.default_rng(rng_seed)
    enc = rng.standard_normal((5, model.enc_dim)) * 0.3

    toks_partial = rng.integers(0, model.vocab_size, size=(11,), dtype=np.int64)
    toks_final_pf = rng.integers(0, model.vocab_size, size=(6,), dtype=np.int64)
    toks_decode = rng.integers(0, model.vocab_size, size=(8,), dtype=np.int64)
    toks_verify = rng.integers(0, model.vocab_size, size=(10,), dtype=np.int64)

    oracle_partial = model.full_forward_cache_free(toks_partial, enc)
    oracle_final_pf = model.full_forward_cache_free(toks_final_pf, enc)
    oracle_decode = model.full_forward_cache_free(toks_decode, enc)
    oracle_verify = model.full_forward_cache_free(toks_verify, enc)

    executor = CompositeIncrementalExecutor(model, page_size=4)
    for slot in (2, 4, 6, 8):
        executor.init_slot(slot, enc)

    # Pre-warm decode slot (6) to pos=5 and verify slot (8) to pos=4.
    dec_pf, _ = executor.execute_varlen_step(
        token_ids=toks_decode[:5],
        positions=np.arange(0, 5, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.full(5, 6, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    ver_pf, _ = executor.execute_varlen_step(
        token_ids=toks_verify[:4],
        positions=np.arange(0, 4, dtype=np.int64),
        query_start_loc=np.array([0, 4], dtype=np.int32),
        req_slot_ids=np.full(4, 8, dtype=np.int32),
        sample_rows=np.array([3], dtype=np.int32),
    )

    # Construct a mixed varlen StepBatch:
    # - Slot 2 (rows 0..4): partial prefill chunk (NOT in sample_rows -> omitted by verify_batch)
    # - Slot 4 (rows 4..10): complete prefill (only row 9 in sample_rows)
    # - Slot 6 (row 10..11): 1-token decode at pos=5 (row 10 in sample_rows)
    # - Slot 8 (rows 11..15): 4-token speculative verify at pos=4..7 (1st draft matches, 2nd rejects)
    anchor_tok = int(toks_verify[4])
    match_draft = int(np.argmax(oracle_verify[4]))
    # Compute the true post-match prediction conditioned on `toks_verify[:5] + [match_draft]`!
    oracle_after_match = model.full_forward_cache_free(
        np.concatenate([toks_verify[:5], np.array([match_draft], dtype=np.int64)]), enc
    )
    expected_second_tok = int(np.argmax(oracle_after_match[-1]))
    wrong_draft = (expected_second_tok + 1) % model.vocab_size
    tail_draft = (wrong_draft + 1) % model.vocab_size

    mixed_toks = np.concatenate(
        [
            toks_partial[:4],
            toks_final_pf,
            toks_decode[5:6],
            np.array([anchor_tok, match_draft, wrong_draft, tail_draft], dtype=np.int64),
        ]
    )
    mixed_pos = np.concatenate(
        [
            np.arange(0, 4, dtype=np.int64),
            np.arange(0, 6, dtype=np.int64),
            np.array([5], dtype=np.int64),
            np.arange(4, 8, dtype=np.int64),
        ]
    )
    mixed_qsl = np.array([0, 4, 10, 11, 15], dtype=np.int32)
    mixed_slots = np.array([2] * 4 + [4] * 6 + [6] + [8] * 4, dtype=np.int32)
    mixed_sample_rows = np.array([9, 10, 11, 12, 13, 14], dtype=np.int32)

    mixed_logits, verified = executor.execute_varlen_step(
        token_ids=mixed_toks,
        positions=mixed_pos,
        query_start_loc=mixed_qsl,
        req_slot_ids=mixed_slots,
        sample_rows=mixed_sample_rows,
        enable_spec_rollback=True,
    )

    # Partial prefill (slot 2) is omitted from verified; slots 4, 6, 8 are verified.
    assert [v.req_slot for v in verified] == [4, 6, 8]
    # Verify slot 8 accepted exact oracle tokens `[match_draft, expected_second_tok]`.
    assert verified[2].accepted_tokens == [match_draft, expected_second_tok]
    assert executor._slots[8].seq_len == 6  # rolled back from 8 to 4 + 2 = 6!

    results = seq_results(verified, {8: [1, 2]})
    assert [r.req_slot for r in results] == [4, 6, 8]

    # Finish slot 2 remaining chunk and slot 6 remaining decode tokens, then compare vs oracle.
    part_tail, _ = executor.execute_varlen_step(
        token_ids=toks_partial[4:],
        positions=np.arange(4, 11, dtype=np.int64),
        query_start_loc=np.array([0, 7], dtype=np.int32),
        req_slot_ids=np.full(7, 2, dtype=np.int32),
        sample_rows=np.array([6], dtype=np.int32),
    )
    dec_tail, _ = executor.execute_varlen_step(
        token_ids=toks_decode[6:],
        positions=np.arange(6, 8, dtype=np.int64),
        query_start_loc=np.array([0, 2], dtype=np.int32),
        req_slot_ids=np.full(2, 6, dtype=np.int32),
        sample_rows=np.array([1], dtype=np.int32),
    )

    assert compare_logits_against_oracle(
        np.concatenate([mixed_logits[0:4], part_tail], axis=0), oracle_partial
    ).passed
    assert compare_logits_against_oracle(mixed_logits[4:10], oracle_final_pf).passed
    assert compare_logits_against_oracle(
        np.concatenate([dec_pf, mixed_logits[10:11], dec_tail], axis=0), oracle_decode
    ).passed

    # Continue slot 8 after rollback with its true accepted prefix [toks_verify[:5], match_draft] + tail.
    post_rb_seq = np.concatenate(
        [toks_verify[:5], np.array([match_draft], dtype=np.int64), toks_verify[6:]]
    )
    oracle_post_rb = model.full_forward_cache_free(post_rb_seq, enc)
    ver_tail, _ = executor.execute_varlen_step(
        token_ids=toks_verify[6:],
        positions=np.arange(6, 10, dtype=np.int64),
        query_start_loc=np.array([0, 4], dtype=np.int32),
        req_slot_ids=np.full(4, 8, dtype=np.int32),
        sample_rows=np.array([3], dtype=np.int32),
    )
    committed_ver_logits = np.concatenate([ver_pf, mixed_logits[11:13], ver_tail], axis=0)
    rep_ver = compare_logits_against_oracle(committed_ver_logits, oracle_post_rb)
    assert rep_ver.passed, f"Post-rollback verify sequence diverged: {rep_ver}"

    for slot in (2, 4, 6, 8):
        executor.free_slot(slot)
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages


@pytest.mark.parametrize("expected_accepts", [1, 2, 4])
def test_speculative_verify_rollback_all_reject_partial_accept_full_accept(
    expected_accepts: int,
) -> None:
    """Verify exact rollback across KV pages + Conv + Cumsum + LinearSummary + GDN + Invariant."""
    model = CompositeReferenceModel(seed=501 + expected_accepts)
    rng = np.random.default_rng(510 + expected_accepts)
    enc = rng.standard_normal((8, model.enc_dim)) * 0.3

    # Prefix length 6 + verify width 4 spans pages [0, 1, 2] (`page_size=4`), so rollback
    # from len=10 back to len=7 or len=8 MUST reclaim physical page 2!
    prompt = rng.integers(0, model.vocab_size, size=(6,), dtype=np.int64)
    tail_after = rng.integers(0, model.vocab_size, size=(10,), dtype=np.int64)

    # Pre-compute true greedy continuation from prompt (4 predictions incl. bonus token!).
    seq_builder = list(prompt.tolist())
    anchor_tok = int(rng.integers(0, model.vocab_size))
    seq_builder.append(anchor_tok)
    true_preds: list[int] = []
    for _ in range(4):
        ref_logits = model.full_forward_cache_free(np.array(seq_builder, dtype=np.int64), enc)
        nxt = int(np.argmax(ref_logits[-1]))
        true_preds.append(nxt)
        seq_builder.append(nxt)

    # Build width-4 verify input `[anchor_tok, d1, d2, d3]` matching exactly `expected_accepts - 1` drafts.
    verify_inputs = [anchor_tok]
    for i in range(3):
        if i < expected_accepts - 1:
            verify_inputs.append(true_preds[i])
        else:
            verify_inputs.append((true_preds[i] + 1) % model.vocab_size)

    executor = CompositeIncrementalExecutor(model, page_size=4)
    executor.init_slot(3, enc)
    pf_logits, _ = executor.execute_varlen_step(
        token_ids=prompt,
        positions=np.arange(0, 6, dtype=np.int64),
        query_start_loc=np.array([0, 6], dtype=np.int32),
        req_slot_ids=np.full(6, 3, dtype=np.int32),
        sample_rows=np.array([5], dtype=np.int32),
    )

    ver_logits, verified = executor.execute_varlen_step(
        token_ids=np.array(verify_inputs, dtype=np.int64),
        positions=np.arange(6, 10, dtype=np.int64),
        query_start_loc=np.array([0, 4], dtype=np.int32),
        req_slot_ids=np.full(4, 3, dtype=np.int32),
        sample_rows=np.array([0, 1, 2, 3], dtype=np.int32),
        enable_spec_rollback=True,
    )
    assert len(verified) == 1
    # Directly assert the exact full target token sequence (including correction or bonus token)
    # computed independently by the cache-free oracle.
    expected_target_tokens = true_preds[:expected_accepts]
    assert verified[0].accepted_tokens == expected_target_tokens
    assert verified[0].accepted_tokens == verify_greedy(
        np.argmax(ver_logits, axis=1).tolist(), verify_inputs
    )

    committed_len = 6 + expected_accepts
    assert executor._slots[3].seq_len == committed_len
    expected_pages = (committed_len + executor.page_size - 1) // executor.page_size
    assert len(executor._slots[3].page_ids) == expected_pages
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages - expected_pages

    # Continue decoding 10 more tokens one-by-one after rollback.
    cont_logits: list[np.ndarray] = []
    pos = committed_len
    for tok in tail_after:
        step_l, _ = executor.execute_varlen_step(
            token_ids=np.array([int(tok)], dtype=np.int64),
            positions=np.array([pos], dtype=np.int64),
            query_start_loc=np.array([0, 1], dtype=np.int32),
            req_slot_ids=np.array([3], dtype=np.int32),
            sample_rows=np.array([0], dtype=np.int32),
        )
        cont_logits.append(step_l)
        pos += 1

    committed_tokens = np.concatenate(
        [
            prompt,
            np.array(verify_inputs[:expected_accepts], dtype=np.int64),
            tail_after,
        ]
    )
    oracle = model.full_forward_cache_free(committed_tokens, enc)
    got = np.concatenate([pf_logits, ver_logits[:expected_accepts], *cont_logits], axis=0)
    rep = compare_logits_against_oracle(got, oracle)
    assert rep.passed, f"Rollback (accepts={expected_accepts}) diverged: {rep}"

    executor.free_slot(3)
    assert executor.kv_pool.num_free_pages == executor.kv_pool.num_pages


def test_first_divergence_oracle_catches_injected_state_bugs() -> None:
    """Negative self-tests proving the oracle pinpoints exact first-divergence positions."""
    model = CompositeReferenceModel(seed=601)
    rng = np.random.default_rng(602)
    enc = rng.standard_normal((6, model.enc_dim)) * 0.3
    prompt = rng.integers(0, model.vocab_size, size=(5,), dtype=np.int64)
    tail = rng.integers(0, model.vocab_size, size=(5,), dtype=np.int64)

    # 1..4) Missing rollback on ANY recurrent state after rejected drafts diverges right at pos=6.
    for bug_kw in (
        {"bug_skip_gdn_rollback": True},
        {"bug_skip_conv_rollback": True},
        {"bug_skip_carry_rollback": True},
        {"bug_skip_linear_summary_rollback": True},
    ):
        ex = CompositeIncrementalExecutor(model, page_size=4, **bug_kw)
        ex.init_slot(0, enc)
        pf_l, _ = ex.execute_varlen_step(
            token_ids=prompt,
            positions=np.arange(0, 5, dtype=np.int64),
            query_start_loc=np.array([0, 5], dtype=np.int32),
            req_slot_ids=np.zeros(5, dtype=np.int32),
            sample_rows=np.array([4], dtype=np.int32),
        )
        anchor = int(rng.integers(0, model.vocab_size))
        ref_pred = int(
            np.argmax(
                model.full_forward_cache_free(
                    np.concatenate([prompt, np.array([anchor], dtype=np.int64)]), enc
                )[-1]
            )
        )
        bad_draft = (ref_pred + 1) % model.vocab_size
        ver_l, ver = ex.execute_varlen_step(
            token_ids=np.array([anchor, bad_draft, bad_draft], dtype=np.int64),
            positions=np.arange(5, 8, dtype=np.int64),
            query_start_loc=np.array([0, 3], dtype=np.int32),
            req_slot_ids=np.zeros(3, dtype=np.int32),
            sample_rows=np.array([0, 1, 2], dtype=np.int32),
            enable_spec_rollback=True,
        )
        assert len(ver[0].accepted_tokens) == 1
        tail_l, _ = ex.execute_varlen_step(
            token_ids=tail,
            positions=np.arange(6, 11, dtype=np.int64),
            query_start_loc=np.array([0, 5], dtype=np.int32),
            req_slot_ids=np.zeros(5, dtype=np.int32),
            sample_rows=np.array([4], dtype=np.int32),
        )
        committed = np.concatenate([prompt, np.array([anchor], dtype=np.int64), tail])
        oracle = model.full_forward_cache_free(committed, enc)
        rep = compare_logits_against_oracle(
            np.concatenate([pf_l, ver_l[:1], tail_l], axis=0), oracle
        )
        assert not rep.passed
        assert rep.first_mismatch_pos == 6, f"Expected first divergence at pos 6 for {bug_kw}, got {rep}"

    # 3) Missing slot zero-reset on slot reuse diverges immediately at pos=0.
    ex_dirty = CompositeIncrementalExecutor(model, bug_skip_slot_reset=True)
    ex_dirty.init_slot(0, enc)
    ex_dirty.execute_varlen_step(
        token_ids=prompt,
        positions=np.arange(0, 5, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.zeros(5, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    ex_dirty.free_slot(0)
    ex_dirty.init_slot(0, enc)
    dirty_l, _ = ex_dirty.execute_varlen_step(
        token_ids=tail,
        positions=np.arange(0, 5, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.zeros(5, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    rep_dirty = compare_logits_against_oracle(dirty_l, model.full_forward_cache_free(tail, enc))
    assert not rep_dirty.passed
    assert rep_dirty.first_mismatch_pos == 0

    # 4) Disabling APC COW corrupts the second request right at pos=prefix_len.
    ex_nocow = CompositeIncrementalExecutor(model, page_size=4, bug_disable_apc_cow=True)
    ex_nocow.init_slot(0, enc)
    pref_l, _ = ex_nocow.execute_varlen_step(
        token_ids=prompt,
        positions=np.arange(0, 5, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.zeros(5, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    key = tuple(int(t) for t in prompt.tolist())
    ex_nocow.save_apc_prefix(0, key)
    ex_nocow.free_slot(0)

    ex_nocow.restore_apc_prefix(1, key, enc)
    ex_nocow.execute_varlen_step(
        token_ids=tail,
        positions=np.arange(5, 10, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.ones(5, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    ex_nocow.restore_apc_prefix(2, key, enc)
    suf_l, _ = ex_nocow.execute_varlen_step(
        token_ids=tail,
        positions=np.arange(5, 10, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.full(5, 2, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    rep_nocow = compare_logits_against_oracle(
        np.concatenate([pref_l, suf_l], axis=0),
        model.full_forward_cache_free(np.concatenate([prompt, tail]), enc),
    )
    assert not rep_nocow.passed
    assert rep_nocow.first_mismatch_pos == 5


    # 6) Disabling KV-page COW ONLY (recurrent states cloned cleanly): Req 1 and Req 2 both
    #    restore from partial-page APC prefix_len=5 (sharing tail page 1, slots 5..7). Req 1
    #    writes suffix_a at pos 5..7, Req 2 overwrites pos 5..7 with distinct suffix_b, then
    #    Req 1 decodes pos 8 and immediately diverges at first_mismatch_pos == 8.
    other_tail = (tail + 1) % model.vocab_size
    ex_nokvcow = CompositeIncrementalExecutor(model, page_size=4, bug_disable_kv_cow_only=True)
    ex_nokvcow.init_slot(0, enc)
    pf_kv, _ = ex_nokvcow.execute_varlen_step(
        token_ids=prompt,
        positions=np.arange(0, 5, dtype=np.int64),
        query_start_loc=np.array([0, 5], dtype=np.int32),
        req_slot_ids=np.zeros(5, dtype=np.int32),
        sample_rows=np.array([4], dtype=np.int32),
    )
    ex_nokvcow.save_apc_prefix(0, key)
    ex_nokvcow.free_slot(0)

    ex_nokvcow.restore_apc_prefix(1, key, enc)
    r1_mid, _ = ex_nokvcow.execute_varlen_step(
        token_ids=tail[:3],
        positions=np.arange(5, 8, dtype=np.int64),
        query_start_loc=np.array([0, 3], dtype=np.int32),
        req_slot_ids=np.ones(3, dtype=np.int32),
        sample_rows=np.array([2], dtype=np.int32),
    )
    ex_nokvcow.restore_apc_prefix(2, key, enc)
    ex_nokvcow.execute_varlen_step(
        token_ids=other_tail[:3],
        positions=np.arange(5, 8, dtype=np.int64),
        query_start_loc=np.array([0, 3], dtype=np.int32),
        req_slot_ids=np.full(3, 2, dtype=np.int32),
        sample_rows=np.array([2], dtype=np.int32),
    )
    r1_end, _ = ex_nokvcow.execute_varlen_step(
        token_ids=tail[3:],
        positions=np.arange(8, 10, dtype=np.int64),
        query_start_loc=np.array([0, 2], dtype=np.int32),
        req_slot_ids=np.ones(2, dtype=np.int32),
        sample_rows=np.array([1], dtype=np.int32),
    )
    rep_nokvcow = compare_logits_against_oracle(
        np.concatenate([pf_kv, r1_mid, r1_end], axis=0),
        model.full_forward_cache_free(np.concatenate([prompt, tail]), enc),
    )
    assert not rep_nokvcow.passed
    assert rep_nokvcow.first_mismatch_pos == 8


def test_fp32_precision_matches_fp64_oracle_within_tolerance() -> None:
    model_f64 = CompositeReferenceModel(seed=701, dtype=np.dtype(np.float64))
    model_f32 = CompositeReferenceModel(seed=701, dtype=np.dtype(np.float32))
    rng = np.random.default_rng(702)
    tokens = rng.integers(0, model_f64.vocab_size, size=(19,), dtype=np.int64)
    enc = rng.standard_normal((6, model_f64.enc_dim)) * 0.3

    oracle_f64 = model_f64.full_forward_cache_free(tokens, enc)
    got_f32 = _run_single_sequence_schedule(
        model_f32, tokens, enc.astype(np.float32), [5, 3, 1, 1, 4, 2, 1, 1, 1]
    )
    rep = compare_logits_against_oracle(got_f32, oracle_f64, atol=1e-4, rtol=1e-4)
    assert rep.passed, f"FP32 incremental execution drifted vs FP64 oracle: {rep}"


def test_optional_pytorch_cache_free_module_parity() -> None:
    """When PyTorch is installed (GPU/NPU container), cross-check against a pure nn.Module."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    model = CompositeReferenceModel(seed=801, dtype=np.dtype(np.float64))
    rng = np.random.default_rng(802)
    tokens = rng.integers(0, model.vocab_size, size=(15,), dtype=np.int64)
    enc = rng.standard_normal((5, model.enc_dim)) * 0.3

    def _t(arr: np.ndarray):
        return torch.from_numpy(arr.copy())

    with torch.no_grad():
        tok_t = torch.from_numpy(tokens.copy())
        enc_t = _t(enc)
        t_len = tok_t.shape[0]
        pos_t = torch.arange(t_len, dtype=torch.float64)
        x = _t(model.embed)[tok_t]

        # 1) Causal Conv1d
        u = (x @ _t(model.conv_in_w)) * F.silu(x @ _t(model.conv_gate_w))
        u_padded = F.pad(u.T.unsqueeze(0), (model.conv_kernel - 1, 0))
        conv_y = F.conv1d(
            u_padded,
            _t(model.conv_dw).unsqueeze(1),
            _t(model.conv_b),
            groups=model.d_model,
        )[0].T
        x = x + conv_y @ _t(model.conv_out_w)

        # 2) Causal GQA with RoPE via SDPA
        h = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * _t(model.attn_norm_w)
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, model.head_dim, 2, dtype=torch.float64) / model.head_dim)
        )
        ang = pos_t[:, None] * inv_freq[None, :]
        cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]

        def _rope(z):
            half = z.shape[-1] // 2
            return torch.cat(
                [z[..., :half] * cos - z[..., half:] * sin, z[..., :half] * sin + z[..., half:] * cos],
                dim=-1,
            )

        q = _rope((h @ _t(model.wq)).view(t_len, model.n_q_heads, model.head_dim))
        k = _rope((h @ _t(model.wk)).view(t_len, model.n_kv_heads, model.head_dim))
        v = (h @ _t(model.wv)).view(t_len, model.n_kv_heads, model.head_dim)
        rep = model.n_q_heads // model.n_kv_heads
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0),
            v.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )[0].transpose(0, 1).reshape(t_len, model.d_model)
        x = x + attn @ _t(model.wo)

        # 3) Cumsum carry
        x = x + torch.tanh(torch.cumsum(x @ _t(model.carry_in_w), dim=0)) @ _t(model.carry_out_w)

        # 4) Additive linear attention
        lq = (x @ _t(model.lin_q_w)).view(t_len, model.lin_heads, model.lin_dim).transpose(0, 1)
        lk = F.silu(x @ _t(model.lin_k_w)).view(t_len, model.lin_heads, model.lin_dim).transpose(0, 1)
        lv = (x @ _t(model.lin_v_w)).view(t_len, model.lin_heads, model.lin_dim).transpose(0, 1)
        lin_y = (torch.tril(lq @ lk.transpose(-1, -2)) @ lv).transpose(0, 1).reshape(t_len, -1)
        x = x + lin_y @ _t(model.lin_o_w)

        # 5) GatedDeltaNet
        gq = (x @ _t(model.gdn_q_w)).view(t_len, model.gdn_heads, model.gdn_dim)
        gk_r = (x @ _t(model.gdn_k_w)).view(t_len, model.gdn_heads, model.gdn_dim)
        gk = gk_r / (gk_r.norm(dim=-1, keepdim=True) + 1e-6)
        gv = (x @ _t(model.gdn_v_w)).view(t_len, model.gdn_heads, model.gdn_dim)
        alpha = torch.sigmoid(x @ _t(model.gdn_alpha_w) + _t(model.gdn_alpha_b))
        beta = torch.sigmoid(x @ _t(model.gdn_beta_w) + _t(model.gdn_beta_b))
        s = torch.zeros((model.gdn_heads, model.gdn_dim, model.gdn_dim), dtype=torch.float64)
        gdn_out = torch.zeros((t_len, model.gdn_heads, model.gdn_dim), dtype=torch.float64)
        for t in range(t_len):
            for hi in range(model.gdn_heads):
                dec = alpha[t, hi] * s[hi]
                delta = gv[t, hi] - (dec @ gk[t, hi])
                s[hi] = dec + beta[t, hi] * torch.outer(delta, gk[t, hi])
                gdn_out[t, hi] = s[hi] @ gq[t, hi]
        x = x + gdn_out.reshape(t_len, -1) @ _t(model.gdn_o_w)

        # 6) Cross-attention
        cq = (x @ _t(model.cross_q_w)).view(t_len, model.n_q_heads, model.head_dim)
        ck = (enc_t @ _t(model.cross_k_w)).view(enc.shape[0], model.n_kv_heads, model.head_dim)
        cv = (enc_t @ _t(model.cross_v_w)).view(enc.shape[0], model.n_kv_heads, model.head_dim)
        cross = F.scaled_dot_product_attention(
            cq.transpose(0, 1).unsqueeze(0),
            ck.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0),
            cv.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )[0].transpose(0, 1).reshape(t_len, model.d_model)
        x = x + cross @ _t(model.cross_o_w)

        h_f = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * _t(model.final_norm_w)
        torch_logits = (h_f @ _t(model.lm_head)).numpy()

    inc_logits = _run_single_sequence_schedule(model, tokens, enc, [4, 3, 1, 2, 1, 4])
    rep = compare_logits_against_oracle(inc_logits, torch_logits, atol=1e-10, rtol=1e-10)
    assert rep.passed, f"Incremental executor diverged vs pure PyTorch cache-free forward: {rep}"


def test_compare_logits_rejects_nonfinite_empty_and_invalid_tolerances() -> None:
    """Finding #1 regression: NaN/Inf must never pass; empty & invalid tolerances fail closed."""
    nan = float("nan")
    inf = float("inf")

    for actual_rows, oracle_rows in (
        ([[nan, 0.0]], [[1.0, 0.0]]),
        ([[inf, 0.0]], [[inf, 0.0]]),
        ([[1.0, 0.0]], [[inf, 0.0]]),
        ([[1.0, 0.0]], [[nan, 0.0]]),
        ([[-inf, 0.0]], [[-inf, 0.0]]),
    ):
        for check_argmax in (True, False):
            rep = compare_logits_against_oracle(
                np.array(actual_rows), np.array(oracle_rows), check_argmax=check_argmax
            )
            assert not rep.passed, f"Non-finite pair must fail: {actual_rows} vs {oracle_rows}"
            assert rep.first_mismatch_pos == 0
            assert math.isinf(rep.max_abs_diff)
            assert math.isinf(rep.first_mismatch_max_abs)
            if check_argmax:
                assert rep.first_argmax_mismatch_pos == 0
            else:
                assert rep.first_argmax_mismatch_pos is None

    # Multi-row finite prefix followed by NaN on row 2 pinpoints pos=2.
    rep_row2 = compare_logits_against_oracle(
        np.array([[1.0, 2.0], [3.0, 4.0], [nan, 5.0]]),
        np.array([[1.0, 2.0], [3.0, 4.0], [0.0, 5.0]]),
    )
    assert not rep_row2.passed
    assert rep_row2.first_mismatch_pos == 2
    assert rep_row2.first_argmax_mismatch_pos == 2
    assert rep_row2.per_pos_max_abs[0] == 0.0
    assert math.isinf(rep_row2.per_pos_max_abs[2])

    # check_argmax=False permits argmax flip within numeric tolerance on near-tie finite logits.
    a_tie = np.array([[1.0, 1.0 + 1e-6]])
    b_tie = np.array([[1.0 + 1e-6, 1.0]])
    rep_strict = compare_logits_against_oracle(a_tie, b_tie, atol=1e-4, rtol=0.0, check_argmax=True)
    assert not rep_strict.passed
    assert rep_strict.first_mismatch_pos is None
    assert rep_strict.first_argmax_mismatch_pos == 0
    rep_no_argmax = compare_logits_against_oracle(
        a_tie, b_tie, atol=1e-4, rtol=0.0, check_argmax=False
    )
    assert rep_no_argmax.passed

    # Empty sequences and invalid tolerances fail closed with ValueError.
    with pytest.raises(ValueError, match="non-empty"):
        compare_logits_against_oracle(np.zeros((0, 4)), np.zeros((0, 4)))
    with pytest.raises(ValueError, match="non-empty"):
        compare_logits_against_oracle(np.zeros((2, 0)), np.zeros((2, 0)))
    for bad_kw in (
        {"atol": -1e-6},
        {"rtol": -1e-6},
        {"atol": nan},
        {"rtol": inf},
    ):
        with pytest.raises(ValueError, match="finite and >= 0"):
            compare_logits_against_oracle(np.ones((1, 2)), np.ones((1, 2)), **bad_kw)


def test_execute_varlen_step_is_atomic_on_oom_position_and_sample_row_errors() -> None:
    """Finding #2 regression: failed steps leave slot states, KV pages, and refcounts intact."""
    model = CompositeReferenceModel(seed=901)
    rng = np.random.default_rng(902)
    enc = rng.standard_normal((5, model.enc_dim)) * 0.3
    toks = rng.integers(0, model.vocab_size, size=(6,), dtype=np.int64)
    oracle = model.full_forward_cache_free(toks, enc)

    def _snapshot_executor(ex: CompositeIncrementalExecutor, slot: int) -> tuple[object, ...]:
        st = ex._slots[slot]
        return (
            st.seq_len,
            list(st.page_ids),
            st.recurrent.conv_window.copy(),
            st.recurrent.carry.copy(),
            st.recurrent.linear_summary.copy(),
            st.recurrent.gdn_state.copy(),
            list(ex.kv_pool.refcounts),
            ex.kv_pool.num_free_pages,
        )

    def _assert_snapshot_equal(before: tuple[object, ...], after: tuple[object, ...]) -> None:
        assert before[0] == after[0]
        assert before[1] == after[1]
        for idx in (2, 3, 4, 5):
            assert np.array_equal(before[idx], after[idx])
        assert before[6] == after[6]
        assert before[7] == after[7]

    # 2a. Out of KV pages on pos=4 (num_kv_pages=2: slot 1 holds 1 page, slot 0 fills 1 page)
    #     must NOT mutate conv_window/carry/linear_summary/gdn_state; freeing slot 1 and retrying
    #     must match the cache-free oracle bit-for-bit.
    ex_oom = CompositeIncrementalExecutor(model, num_kv_pages=2, page_size=4)
    ex_oom.init_slot(0, enc)
    ex_oom.init_slot(1, enc)
    ex_oom.execute_varlen_step(
        token_ids=toks[:1],
        positions=np.array([0], dtype=np.int64),
        query_start_loc=np.array([0, 1], dtype=np.int32),
        req_slot_ids=np.array([1], dtype=np.int32),
        sample_rows=np.array([0], dtype=np.int32),
    )
    l0_4, _ = ex_oom.execute_varlen_step(
        token_ids=toks[:4],
        positions=np.arange(0, 4, dtype=np.int64),
        query_start_loc=np.array([0, 4], dtype=np.int32),
        req_slot_ids=np.zeros(4, dtype=np.int32),
        sample_rows=np.array([3], dtype=np.int32),
    )
    assert ex_oom.kv_pool.num_free_pages == 0
    snap_oom = _snapshot_executor(ex_oom, 0)
    with pytest.raises(RuntimeError, match="Out of KV pages"):
        ex_oom.execute_varlen_step(
            token_ids=toks[4:5],
            positions=np.array([4], dtype=np.int64),
            query_start_loc=np.array([0, 1], dtype=np.int32),
            req_slot_ids=np.zeros(1, dtype=np.int32),
            sample_rows=np.array([0], dtype=np.int32),
        )
    _assert_snapshot_equal(snap_oom, _snapshot_executor(ex_oom, 0))

    # Free slot 1 so 1 page is available, retry pos=4..5, and confirm exact oracle match!
    ex_oom.free_slot(1)
    l4_6, _ = ex_oom.execute_varlen_step(
        token_ids=toks[4:6],
        positions=np.arange(4, 6, dtype=np.int64),
        query_start_loc=np.array([0, 2], dtype=np.int32),
        req_slot_ids=np.zeros(2, dtype=np.int32),
        sample_rows=np.array([1], dtype=np.int32),
    )
    assert compare_logits_against_oracle(np.concatenate([l0_4, l4_6], axis=0), oracle).passed

    # 2b. Non-monotonic position jump (`positions=[0, 9]`) leaves fresh slot untouched at seq_len=0.
    ex_err = CompositeIncrementalExecutor(model, num_kv_pages=8, page_size=4)
    ex_err.init_slot(0, enc)
    snap_fresh = _snapshot_executor(ex_err, 0)
    with pytest.raises(ValueError, match="Position mismatch"):
        ex_err.execute_varlen_step(
            token_ids=toks[:2],
            positions=np.array([0, 9], dtype=np.int64),
            query_start_loc=np.array([0, 2], dtype=np.int32),
            req_slot_ids=np.zeros(2, dtype=np.int32),
            sample_rows=np.array([1], dtype=np.int32),
        )
    _assert_snapshot_equal(snap_fresh, _snapshot_executor(ex_err, 0))

    # 2c. Out-of-bounds `sample_rows=[4]` leaves fresh slot untouched at seq_len=0.
    with pytest.raises(IndexError, match="sample_rows index 4 out of bounds"):
        ex_err.execute_varlen_step(
            token_ids=toks[:2],
            positions=np.array([0, 1], dtype=np.int64),
            query_start_loc=np.array([0, 2], dtype=np.int32),
            req_slot_ids=np.zeros(2, dtype=np.int32),
            sample_rows=np.array([4], dtype=np.int32),
        )
    _assert_snapshot_equal(snap_fresh, _snapshot_executor(ex_err, 0))

    # 2d. Bad query_start_loc leaves state intact.
    with pytest.raises(ValueError, match="query_start_loc"):
        ex_err.execute_varlen_step(
            token_ids=toks[:2],
            positions=np.array([0, 1], dtype=np.int64),
            query_start_loc=np.array([0, 3], dtype=np.int32),
            req_slot_ids=np.zeros(2, dtype=np.int32),
            sample_rows=np.array([1], dtype=np.int32),
        )
    _assert_snapshot_equal(snap_fresh, _snapshot_executor(ex_err, 0))

    # Retrying full valid sequence after all errors matches oracle bit-for-bit.
    valid_l, _ = ex_err.execute_varlen_step(
        token_ids=toks,
        positions=np.arange(0, 6, dtype=np.int64),
        query_start_loc=np.array([0, 6], dtype=np.int32),
        req_slot_ids=np.zeros(6, dtype=np.int32),
        sample_rows=np.array([5], dtype=np.int32),
    )
    assert compare_logits_against_oracle(valid_l, oracle).passed

    # 2e. COW page OOM (num_kv_pages=1: APC holds shared partial page 0, 0 free pages for COW)
    #     must fail cleanly without mutating shared page or recurrent state!
    ex_cow_oom = CompositeIncrementalExecutor(model, num_kv_pages=1, page_size=4)
    ex_cow_oom.init_slot(0, enc)
    ex_cow_oom.execute_varlen_step(
        token_ids=toks[:2],
        positions=np.array([0, 1], dtype=np.int64),
        query_start_loc=np.array([0, 2], dtype=np.int32),
        req_slot_ids=np.zeros(2, dtype=np.int32),
        sample_rows=np.array([1], dtype=np.int32),
    )
    key2 = tuple(int(t) for t in toks[:2].tolist())
    ex_cow_oom.save_apc_prefix(0, key2)
    ex_cow_oom.free_slot(0)
    ex_cow_oom.restore_apc_prefix(1, key2, enc)
    snap_cow = _snapshot_executor(ex_cow_oom, 1)
    with pytest.raises(RuntimeError, match="Out of KV pages"):
        ex_cow_oom.execute_varlen_step(
            token_ids=toks[2:3],
            positions=np.array([2], dtype=np.int64),
            query_start_loc=np.array([0, 1], dtype=np.int32),
            req_slot_ids=np.ones(1, dtype=np.int32),
            sample_rows=np.array([0], dtype=np.int32),
        )
    _assert_snapshot_equal(snap_cow, _snapshot_executor(ex_cow_oom, 1))


def test_apc_isolates_same_token_prefix_with_different_encoder_conditioning() -> None:
    """Finding #4 regression: same token prefix with different enc_out must not cross-hit APC."""
    model = CompositeReferenceModel(seed=951)
    rng = np.random.default_rng(952)
    enc_a = rng.standard_normal((6, model.enc_dim)) * 0.3
    enc_b = rng.standard_normal((6, model.enc_dim)) * 0.3
    prefix = rng.integers(0, model.vocab_size, size=(6,), dtype=np.int64)
    suffix = rng.integers(0, model.vocab_size, size=(5,), dtype=np.int64)
    full_seq = np.concatenate([prefix, suffix])

    oracle_a = model.full_forward_cache_free(full_seq, enc_a)
    oracle_b = model.full_forward_cache_free(full_seq, enc_b)
    assert not compare_logits_against_oracle(oracle_a, oracle_b).passed

    ex = CompositeIncrementalExecutor(model, page_size=4)
    key = tuple(int(t) for t in prefix.tolist())

    ex.init_slot(0, enc_a)
    pf_a, _ = ex.execute_varlen_step(
        token_ids=prefix,
        positions=np.arange(0, 6, dtype=np.int64),
        query_start_loc=np.array([0, 6], dtype=np.int32),
        req_slot_ids=np.zeros(6, dtype=np.int32),
        sample_rows=np.array([5], dtype=np.int32),
    )
    ex.save_apc_prefix(0, key)
    ex.free_slot(0)

    # Restoring the same token prefix with `enc_b` MUST miss APC!
    assert ex.has_apc_prefix(key, enc_a) is True
    assert ex.has_apc_prefix(key, enc_b) is False
    with pytest.raises(KeyError):
        ex.restore_apc_prefix(1, key, enc_b)

    ex.init_slot(1, enc_b)
    pf_b, _ = ex.execute_varlen_step(
        token_ids=prefix,
        positions=np.arange(0, 6, dtype=np.int64),
        query_start_loc=np.array([0, 6], dtype=np.int32),
        req_slot_ids=np.ones(6, dtype=np.int32),
        sample_rows=np.array([5], dtype=np.int32),
    )
    ex.save_apc_prefix(1, key)
    ex.free_slot(1)

    assert ex.restore_apc_prefix(2, key, enc_a) == 6
    assert ex.restore_apc_prefix(3, key, enc_b) == 6
    suf_logits, _ = ex.execute_varlen_step(
        token_ids=np.concatenate([suffix, suffix]),
        positions=np.concatenate([np.arange(6, 11, dtype=np.int64), np.arange(6, 11, dtype=np.int64)]),
        query_start_loc=np.array([0, 5, 10], dtype=np.int32),
        req_slot_ids=np.array([2] * 5 + [3] * 5, dtype=np.int32),
        sample_rows=np.array([4, 9], dtype=np.int32),
    )
    assert compare_logits_against_oracle(np.concatenate([pf_a, suf_logits[:5]], axis=0), oracle_a).passed
    assert compare_logits_against_oracle(np.concatenate([pf_b, suf_logits[5:]], axis=0), oracle_b).passed

    ex.free_slot(2)
    ex.free_slot(3)
    ex.clear_apc()
    assert ex.kv_pool.num_free_pages == ex.kv_pool.num_pages

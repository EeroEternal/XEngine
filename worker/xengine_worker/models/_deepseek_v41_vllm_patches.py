# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SM120 64-token page & TMA alignment patches for vLLM 0.31.0 DeepSeek-V4.1."""

from __future__ import annotations

import dataclasses

import torch

from xengine_worker.kernels_sm120.b12x_dsv41 import (
    SM120_DSA_CANDIDATE_COVER_TOKENS,
    install_b12x_dsv41_quant_patches,
    install_mxfp4_engram_patches,
    install_sm120_dsa_indexer_patches,
    is_sm120_dsa_decode_available,
)


def apply_vllm_sm120_dsv41_patches() -> None:
    """Idempotently apply SM120 64-token page & TMA alignment patches to vLLM 0.31.0."""
    import vllm.models.deepseek_v41.attention as dsv41_attn
    import vllm.models.deepseek_v41.compressor as dsv41_comp
    import vllm.models.deepseek_v41.nvidia.flashinfer_sparse as fi_sparse
    import vllm.v1.attention.backends.mla.indexer as mla_indexer
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    if getattr(fi_sparse, "_xengine_sm120_patched", False):
        return
    fi_sparse._xengine_sm120_patched = True

    # 1. DeepseekV4SWACache: 32 -> 64 token page, 512B TMA alignment, zero-init on bind
    orig_swa_init = DeepseekV4SWACache.__init__
    orig_swa_bind = DeepseekV4SWACache.bind_kv_cache

    def _patched_swa_init(self, *args, **kwargs):
        backend_cls = kwargs.get("backend_cls")
        if (
            backend_cls is not None
            and backend_cls.__name__ == "DeepseekSparseSWAFlashInferBackend"
            and kwargs.get("block_size") == 32
        ):
            kwargs["block_size"] = 64
            kwargs["packed_page_alignment"] = 512
        orig_swa_init(self, *args, **kwargs)

    def _patched_swa_bind(self, kv_cache: torch.Tensor) -> None:
        kv_cache.zero_()
        orig_swa_bind(self, kv_cache)

    DeepseekV4SWACache.__init__ = _patched_swa_init
    DeepseekV4SWACache.bind_kv_cache = _patched_swa_bind

    # 2. DeepseekV4FlashInferSM120Attention: 512B alignment + 64-token split on cr=1
    attn_cls = fi_sparse.DeepseekV4FlashInferSM120Attention
    orig_attn_init = attn_cls.__init__

    def _patched_attn_init(self, vllm_config, *args, **kwargs):
        orig_attn_init(self, vllm_config, *args, **kwargs)
        self.kv_page_alignment = 512

    def _patched_attn_bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        kv_cache.zero_()
        kv = kv_cache.squeeze(1)
        if kv.ndim == 3 and kv.shape[1] == 128:
            if kv.is_contiguous():
                kv = kv.reshape(kv.shape[0] * 2, 64, kv.shape[2])
            else:
                kv = torch.zeros(
                    (kv.shape[0] * 2, 64, kv.shape[2]),
                    dtype=kv.dtype,
                    device=kv.device,
                )
        self.kv_cache = kv

    attn_cls.__init__ = _patched_attn_init
    attn_cls.bind_kv_cache = _patched_attn_bind_kv_cache

    # 3. DeepseekV4IndexerCache + CompressorStateCache + DeepseekV32IndexerMetadataBuilder
    idx_cache_cls = dsv41_attn.DeepseekV4IndexerCache
    orig_idx_get_spec = idx_cache_cls.get_kv_cache_spec

    def _patched_idx_get_spec(self, vllm_config):
        spec = orig_idx_get_spec(self, vllm_config)
        return dataclasses.replace(
            spec,
            alignment=512,
            block_stride_alignment=512,
        )

    def _patched_idx_bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        kv_cache.zero_()
        kv = kv_cache.squeeze(1)
        if kv.ndim == 3 and kv.shape[1] == 128:
            if kv.is_contiguous():
                kv = kv.reshape(kv.shape[0] * 2, 64, kv.shape[2])
            else:
                kv = torch.zeros(
                    (kv.shape[0] * 2, 64, kv.shape[2]),
                    dtype=kv.dtype,
                    device=kv.device,
                )
        self.kv_cache = kv

    idx_cache_cls.get_kv_cache_spec = _patched_idx_get_spec
    idx_cache_cls.bind_kv_cache = _patched_idx_bind_kv_cache

    comp_cache_cls = dsv41_comp.CompressorStateCache
    orig_comp_bind = comp_cache_cls.bind_kv_cache

    def _patched_comp_bind(self, kv_cache: torch.Tensor) -> None:
        kv_cache.zero_()
        orig_comp_bind(self, kv_cache)

    comp_cache_cls.bind_kv_cache = _patched_comp_bind

    orig_get_paged_meta = mla_indexer.get_paged_mqa_logits_metadata
    skip_paged_meta_state: list[bool] = [False]
    empty_sched_by_dev: dict[torch.device, torch.Tensor] = {}

    def _patched_get_paged_meta(context_lens, block_kv, num_sms, *args, **kwargs):
        if skip_paged_meta_state[0]:
            dev = context_lens.device
            empty = empty_sched_by_dev.get(dev)
            if empty is None:
                empty = torch.empty((0, 2), dtype=torch.int32, device=dev)
                empty_sched_by_dev[dev] = empty
            return empty
        effective_block_kv = 64 if block_kv == 128 else block_kv
        return orig_get_paged_meta(
            context_lens, effective_block_kv, num_sms, *args, **kwargs
        )

    mla_indexer.get_paged_mqa_logits_metadata = _patched_get_paged_meta

    idx_builder_cls = mla_indexer.DeepseekV32IndexerMetadataBuilder
    orig_idx_builder_init = idx_builder_cls.__init__
    orig_idx_builder_build = idx_builder_cls.build

    def _patched_idx_builder_init(self, *args, block_table_width: int, **kwargs):
        orig_idx_builder_init(
            self, *args, block_table_width=block_table_width, **kwargs
        )
        self._sm120_dsa_decode_active = bool(
            is_sm120_dsa_decode_available()
            and not self.use_pcp
            and self.dcp_world_size <= 1
            and not self.supports_varlen
        )
        self._sm120_split_cr1_64 = (
            self.compress_ratio == 1 and self.kv_cache_spec.num_states == 128
        )
        if self._sm120_split_cr1_64:
            max_rows = max(
                self.vllm_config.scheduler_config.max_num_batched_tokens,
                self.vllm_config.scheduler_config.max_num_seqs,
            )
            self._sm120_cr1_bt_buf = torch.zeros(
                (max_rows, block_table_width * 2),
                dtype=torch.int32,
                device=self.device,
            )

    def _patched_idx_builder_build(
        self, common_prefix_len, common_attn_metadata, fast_build: bool = False
    ):
        compressed_max_seq = (
            int(common_attn_metadata.max_seq_len) + self.compress_ratio - 1
        ) // self.compress_ratio
        skip_sched = bool(
            getattr(self, "_sm120_dsa_decode_active", False)
            and (
                self.compress_ratio > 1
                or compressed_max_seq <= SM120_DSA_CANDIDATE_COVER_TOKENS
            )
        )
        prev_skip = skip_paged_meta_state[0]
        skip_paged_meta_state[0] = skip_sched
        try:
            meta = orig_idx_builder_build(
                self, common_prefix_len, common_attn_metadata, fast_build=fast_build
            )
        finally:
            skip_paged_meta_state[0] = prev_skip
        if getattr(self, "_sm120_split_cr1_64", False):
            if meta.prefill is not None:
                for chunk in meta.prefill.chunks:
                    bt = chunk.block_table
                    bt64 = torch.empty(
                        (bt.shape[0], bt.shape[1] * 2),
                        dtype=bt.dtype,
                        device=bt.device,
                    )
                    bt64[:, 0::2] = bt * 2
                    bt64[:, 1::2] = bt * 2 + 1
                    chunk.block_table = bt64
            if meta.decode is not None:
                bt = meta.decode.block_table
                rows, cols2 = bt.shape[0], bt.shape[1] * 2
                if (
                    self._sm120_cr1_bt_buf.shape[0] < rows
                    or self._sm120_cr1_bt_buf.shape[1] < cols2
                ):
                    self._sm120_cr1_bt_buf = torch.zeros(
                        (
                            max(rows, self._sm120_cr1_bt_buf.shape[0]),
                            max(cols2, self._sm120_cr1_bt_buf.shape[1]),
                        ),
                        dtype=torch.int32,
                        device=self.device,
                    )
                buf = self._sm120_cr1_bt_buf[:rows, :cols2]
                buf[:, 0::2] = bt * 2
                buf[:, 1::2] = bt * 2 + 1
                meta.decode.block_table = buf
        return meta

    idx_builder_cls.__init__ = _patched_idx_builder_init
    idx_builder_cls.build = _patched_idx_builder_build
    install_b12x_dsv41_quant_patches()
    install_mxfp4_engram_patches()
    install_sm120_dsa_indexer_patches()

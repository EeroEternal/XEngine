# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Offline greedy generation through XEngine's L2 transfer client and native XCache."""

import inspect

import pytest


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
@pytest.mark.parametrize("stale_probe", [False, True])
def test_missing_middle_block_recomputes_suffix(device_name, stale_probe, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("xcache")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    device = torch.device(device_name)
    config = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        model = transformers.LlamaForCausalLM(config).eval().to(device)

    with torch.inference_mode():
        prompt = ((torch.arange(65, device=device) * 17 + 3) % 128).unsqueeze(0)
        source = model(prompt, use_cache=True).past_key_values
        pages = [
            tensor[0, :, :64].transpose(0, 1).contiguous().view(4, 16, 2, 16)
            for layer in source.layers
            for tensor in (layer.keys, layer.values)
        ]
        client = SharedL2KvClient(
            pages,
            total_hbm_blocks=4,
            device=device,
            rank=0,
            world_size=1,
            config=SharedL2Config(backend="xcache", segment_mb=1),
        )
        try:
            # Block 3 exists beyond the hole. A stale probe exercises a miss during get.
            keys = ["p0", "p1", "hole", "p3"]
            assert client.enqueue_put([0, 1, 3], [keys[0], keys[1], keys[3]]) == 3
            for page in pages:
                page.fill_(float("nan"))
            client.flush_puts()
            assert client.put_blocks == 3
            if stale_probe:
                backend = client._backend

                class StaleProbe:
                    def is_exist_batch(self, names):
                        return [True] * len(names)

                    def get_batch_into_ptrs(self, *args):
                        return backend.get_batch_into_ptrs(*args)

                with monkeypatch.context() as patch:
                    patch.setattr(client, "_backend", StaleProbe())
                    pulled = client.pull_prefix_into_hbm([0, 1, 2, 3], keys)
            else:
                pulled = client.pull_prefix_into_hbm([0, 1, 2, 3], keys)
            assert pulled == 2
            for page in pages:
                assert torch.isnan(page[pulled:]).all()

            restored = transformers.DynamicCache(config=config)
            for i, layer in enumerate(source.layers):
                k, v = [
                    page[:pulled].flatten(0, 1).transpose(0, 1).unsqueeze(0)
                    for page in pages[2 * i : 2 * i + 2]
                ]
                assert torch.equal(k, layer.keys[:, :, :32])
                assert torch.equal(v, layer.values[:, :, :32])
                restored.update(k, v, i)

            cache_arg = (
                "cache"
                if "cache" in inspect.signature(model.forward).parameters
                else "past_key_values"
            )
            full = prompt
            suffix = prompt[:, 16 * pulled :]
            for _ in range(8):
                cold = model(full, use_cache=False).logits[:, -1]
                warm = model(suffix, **{cache_arg: restored}, use_cache=True).logits[:, -1]
                torch.testing.assert_close(warm, cold, atol=1e-5, rtol=1e-5)
                suffix = warm.argmax(-1, keepdim=True)
                assert torch.equal(suffix, cold.argmax(-1, keepdim=True))
                full = torch.cat((full, suffix), dim=1)
        finally:
            client.close()

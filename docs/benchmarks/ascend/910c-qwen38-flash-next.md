# Qwen3.8-Flash-Next on Huawei Ascend 910C: `xengine` vs `vllm-ascend 0.34.0` (Updated 2027-01-01)

> **2027-01-01 `FULL_DECODE_ONLY` Re-Benchmark (`EeroEternal/XEngine#175`)**:
> The 2026-12-23 same-precision re-benchmark (`#139`) pinned `vllm-ascend 0.34.0` to `cudagraph_mode="PIECEWISE"` (with 9 capture buckets) after the default 61-bucket capture hit hardware Notify exhaustion (`EE1023`), while `xengine` ran full decode/verify `NPUGraph`s. On `vllm-ascend:v0.34.0rc1-a3` (CANN `9.3.0.P257`), bounding capture sizes to cover the workload (`[1,2,4,8,16,32,64]` for No-MTP; `[1,2,4,8,16,32,64,128]` for MTP-3 so `c=32 × 4` decode tokens stay inside graph capture) captures **`FULL_DECODE_ONLY`** (`splitting_ops=[]`) cleanly with zero `EE1023`. Section 2 now uses **`FULL_DECODE_ONLY`** as the primary `vllm-ascend` head-to-head baseline and preserves the 2026-12-23 `PIECEWISE` results in side-by-side comparison tables (noting the combined runtime-stack differences between the two dates).
>
> **2026-12-23 Same-Precision Re-Benchmark (`EeroEternal/XEngine#139`)**:
> The original 2026-12-08 Section 2 table compared `vllm-ascend 0.34.0` running **BF16** weights against `xengine` running **online-quantized `mix_w8a8` / `w8a8_gmm`** MoE weights (both loaded from the same 336 GiB BF16 checkpoint on the 910C node, where no pre-quantized Qwen3.8 W8A8 checkpoint is present). Because BF16 and W8A8 differ in weight footprint, matmul throughput, and numerical path, Section 2 reports **same-precision BF16 vs BF16** head-to-head results (both **No-MTP** and **MTP-3**) alongside an explicit **same-engine online `mix_w8a8` precision ablation** measured with the hardened streaming client (`scripts/bench_openai_stream.py --require-usage`). For a same-precision **INT8 W8A8 vs INT8 W8A8** comparison on a pre-quantized `Qwen3.8-Flash-Next-w8a8-mtp` checkpoint, see [`910b-qwen38-flash-next.md`](./910b-qwen38-flash-next.md).

## 1. Environment & Methodology

- **Hardware**: `16 × Huawei Ascend 910C` (`Ascend910_9392`, 24 AIC / 48 AIV cores, 64 GiB HBM / `65,536 MiB` per die)
- **Runtime**: `HCCL_BUFFSIZE=512`, `TASK_QUEUE_ENABLE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`.
  - `xengine` (`bf16_gmm` & online `mix_w8a8`) and the 2026-12-23 `vllm-ascend` `PIECEWISE` runs executed on CANN `9.3.0-beta.1` (dies `0..7`).
  - The 2027-01-01 `vllm-ascend` `FULL_DECODE_ONLY` re-benchmark ran on the same 16-Die 910C host (isolated dies `8..15`) inside `vllm-ascend:v0.34.0rc1-a3` bundling CANN `9.3.0.P257` (`enable_npugraph_ex=True`, native `LightningIndexerV2` + `GBSA`).
- **Model & Checkpoint Precision**: `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`, 48 layers: 36 GatedDeltaNet + 12 QSA, `H=2560`, `hc_hidden=10240`, `E=512`, `top_k=10`, `I=640`, PLE + MTP-3). **On-node checkpoint is 336 GiB `BF16` (`dtype=bfloat16`)**; no pre-quantized Qwen3.8 W8A8 checkpoint is present on the 910C host.
- **Weight Precision & Graph Mode per Engine Configuration (Explicit)**:
  - **`vllm-ascend 0.34.0` (`BF16`, Primary Baseline — `FULL_DECODE_ONLY`)**: `vllm 0.34.0` + `vllm-ascend 0.34.0rc1` (`vllm-ascend:v0.34.0rc1-a3`, CANN `9.3.0.P257`, `torch 2.10.0`, `torch-npu 2.10.0.post7`). Runs **100% BF16** weights (`quantization=None`, dense + MoE + MTP in BF16), `LightningIndexerV2`, `GBSA`, and **`FULL_DECODE_ONLY` ACLGraph** (`splitting_ops=[]`, `enable_npugraph_ex=True`):
    - **No-MTP**: `cudagraph_capture_sizes=[1,2,4,8,16,32,64]` (`decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32,64]`, 7 full decode graphs captured in `95 s`, `0.25–0.26 GiB`, zero `EE1023`, zero `EZ1001`).
    - **MTP-3**: `cudagraph_capture_sizes=[1,2,4,8,16,32,64,128]` (`decode_cudagraph_capture_request_sizes=[1,2,4,8,16,32]`, covering up to `32 × (1+3) = 128` decode tokens; target + speculator full graphs captured in `117 s`, `0.28–0.29 GiB`, zero `EE1023`, zero `EZ1001`).
    - *Tested `EE1023` & capture-bucket scope (`#175`)*: In the 2026-12-23 CANN `9.3.0-beta.1` run, the default 61-bucket ACLGraph configuration exhausted hardware Notify resources (`EE1023`) on bucket #48. In the 2027-01-01 `vllm-ascend:v0.34.0rc1-a3` (CANN `9.3.0.P257`) runs, bounding capture sizes to the workload buckets above captured `FULL_DECODE_ONLY` cleanly with zero `EE1023`. Note that under MTP-3, capping `cudagraph_capture_sizes` at `32` limits `decode_cudagraph_capture_request_sizes` to `[1,2,4,8]` (`32 / 4 = 8` requests) and forces `c=32` (`128` tokens) onto eager (`277.0 tok/s`, `89.74 ms` TPOT); setting the upper capture size to `128` keeps `c=32` inside `FULL_DECODE_ONLY` (`653.3 tok/s`, `31.10 ms` TPOT).
    - *Checkpoint alignment-pad shim (`vllm-ascend:v0.34.0rc1-a3`)*: `Qwen4Exp`'s `MergedColumnParallelLinear` pads `input_mix_weight_down_block_inject` (`[320, 4]`) with 12 unused alignment rows (`.weight.2`) that are absent from the BF16 checkpoint and sliced out during forward (`hc_fused.py`). Loading the checkpoint in `vllm-ascend:v0.34.0rc1-a3` uses a read-only `PYTHONPATH` `sitecustomize.py` shim (detailed with a hardened reusable example in Section 8) that zero-fills the 12 unused tail rows and marks `.weight.2` initialized in `DefaultModelLoader.track_weights_loading`. (No `gbsa_union` fallback shim was needed on CANN `9.3.0.P257`.)
    - *Historical 2026-12-23 `PIECEWISE` runs*: Preserved in Section 2 for reference (`CANN 9.3.0-beta.1`, dies `0..7`, 9-bucket `PIECEWISE` `[1,2,4,8,16,32,64,128,256]`, plus a read-only `PYTHONPATH` fallback from experimental `gbsa_union` `blockShapeX=8` (`EZ1001`) to stock `qsa_gbsa_attention` `blockShapeX=1`).
    - *W8A8 note*: `vllm-ascend 0.34.0` supports ModelSlim pre-quantized checkpoints (`--quantization ascend`), not online BF16→W8A8 MoE quantization from a BF16 checkpoint.
  - **`xengine` Pure `BF16` (`bf16_gmm`)**: `xengine` `main` (`XENGINE_ASCEND_MOE_BACKEND=grouped_matmul`, `npu_moe_init_routing_v2` + BF16 `npu_grouped_matmul`, `NPUGraph=1`, `fia_dec=1`, AOT Ascend C ops).
    - **No-MTP (`spec=none`)**: **100% BF16** across all 48 backbone layers, all 512 routed MoE experts, shared experts, PLE, and `lm_head` (zero W8A8 weights anywhere).
    - **MTP-3 (`spec=mtp:3`)**: **BF16** across all 48 backbone layers + MTP layer 0 (dense and MoE `bf16_gmm`); note that `Qwen4MtpAscendRunner._init_w8a8_lm_head()` retains an internal online W8A8 projection for the single draft MTP `lm_head` matrix (~80 MiB/die), while target verification `lm_head` and all 49 MoE/attention layers run in BF16.
  - **`xengine` Online `mix_w8a8` (Cross-Precision Ablation)**: Default `xengine` (`XENGINE_ASCEND_MOE_BACKEND=mix_w8a8`). Loads the **same 336 GiB BF16 checkpoint** from disk and **online-quantizes the 512 routed MoE experts to INT8 W8A8** during startup while keeping dense layers, shared experts, and target `lm_head` in BF16.
- **Topologies & Aligned Client Methodology**:
  - **8-Die `TP=8 / EP=8`**, `--no-enable-prefix-caching`, greedy `temperature=0.0`, `max_tokens=128`, fixed Chinese prompt (`646` prompt tokens in `vllm-ascend`, `616` in `xengine`), `c=1, 8, 32, 64` (1 warmup round + 2 measured rounds per concurrency).
  - **Strict Client Accounting**: Every Section 2 configuration was measured with `scripts/bench_openai_stream.py --require-usage` (`stream_options.include_usage=true`, enforcing `usage.completion_tokens`, non-empty `finish_reason in {"stop","length"}`, `[DONE]`, and zero failed requests across all rounds; every configuration recorded `0` failures and `token_sources=["usage"]`).
  - **Full-node scaling (Sections 3, 5, 6)**: **16-Die `2 × TP=8`** (`xengine` online `mix_w8a8` + MTP-3).

## 2. 8-Die TP=8 Head-to-Head Results (2026-12-23 / 2027-01-01, `--require-usage`)

### 2.1 Same-Precision `BF16` vs `BF16` — No-MTP (100% Pure BF16 + Full Decode Graph on Both Engines)

Matched workload configuration on both engines: `8-Die TP=8 / EP=8`, `max_model_len=4096`, `max_step_tokens / max_num_batched_tokens=4096`, `max_seqs / max_num_seqs=64`, `--no-enable-prefix-caching`, `spec=none`. Primary `vllm-ascend` baseline runs **`FULL_DECODE_ONLY`** (`[1,2,4,8,16,32,64]`, 2027-01-01, dies `8..15`, CANN `9.3.0.P257`); `xengine` columns ran on 2026-12-23 (dies `0..7`, CANN `9.3.0-beta.1`). Because CANN patch level and die subset differ between the cross-engine columns, treat the `xengine` vs `vllm-ascend` column as the **combined end-to-end difference between the two measured configurations** (not a single-variable isolation of engine architecture). The right-hand column holds `xengine`, CANN `9.3.0-beta.1`, and dies `0..7` fixed and switches only `bf16_gmm` → online `mix_w8a8`.

| Concurrency / Metric | `vllm-ascend 0.34.0` (**Pure BF16**, `FULL_DECODE_ONLY`) | `xengine` `bf16_gmm` (**100% Pure BF16**, NPUGraph) | **Measured BF16 Comparison (`xengine` vs `vllm-ascend`)** | `xengine` Online `mix_w8a8` *(Cross-Precision Ablation)* | Online `mix_w8a8` vs `xengine` BF16 *(Same-Stack Quant Delta)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Weight Precision** | **BF16 (100%)** | **BF16 (100%)** | **Same precision (BF16)** | BF16 dense + **online INT8 MoE** | MoE BF16 → INT8 |
| **Decode Graph Mode** | **`FULL_DECODE_ONLY`** (`7` buckets) | **Full `NPUGraph`** | **Full decode graph (both)** | Full `NPUGraph` | Same graph mode |
| **Cold Startup** | `425.0 s` | **`64.6 s`** (`58.3 s` internal) | **`6.58×` faster** *(BF16 vs BF16)* | `23.9 s` (`17.3 s` internal) | **`2.71×` faster** (`-40.7 s`) |
| **HBM Usage / Die (post-bench)** | **`57.6 GiB`** (`89.9%`, `58,933 MiB`) | `61.1 GiB` (`95.4%`, `62,540 MiB`) | **`+3.5 GiB/die`** (`+5.5 pp`) | **`46.5 GiB`** (`72.6%`, `47,565 MiB`) | **`-14.6 GiB/die`** (`-22.9 pp`) |
| **`c=1` Steady (`out_tps` / `per_user`)** | `41.7` / `41.7 tok/s` | **`93.1`** / **`93.1 tok/s`** | **`2.23×`** | `99.3` / `99.3 tok/s` *(2.38× vs vLLM)* | **`+6.6%`** (`1.07×`) |
| **`c=1` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `339ms` / `21.52ms` / `24.9ms` | **`73ms` / `10.25ms` / `10.7ms`** | TTFT **`-78.4%`**, TPOT **`-52.4%`** | `54ms` / `9.72ms` / `10.9ms` | TTFT `-26.0%`, TPOT `-5.2%` |
| **`c=8` Steady (`out_tps` / `per_user`)** | `244.5` / `30.6 tok/s` | **`429.6`** / **`53.7 tok/s`** | **`1.76×`** | `536.4` / `67.0 tok/s` *(2.19× vs vLLM)* | **`+24.9%`** (`1.25×`) |
| **`c=8` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `594ms` / `28.20ms` / `34.0ms` | **`359ms` / `16.06ms` / `31.9ms`** | TTFT **`-39.6%`**, TPOT **`-43.0%`** | `244ms` / `13.15ms` / `25.7ms` | TTFT `-32.0%`, TPOT `-18.1%` |
| **`c=32` Steady (`out_tps` / `per_user`)** | `662.5` / `20.7 tok/s` | **`893.4`** / **`27.9 tok/s`** | **`1.35×`** | `1,158.8` / `36.2 tok/s` *(1.75× vs vLLM)* | **`+29.7%`** (`1.30×`) |
| **`c=32` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1260ms` / `38.42ms` / `321.0ms` | **`953ms` / `28.66ms` / `301.7ms`** | TTFT **`-24.4%`**, TPOT **`-25.4%`** | `634ms` / `22.81ms` / `200.2ms` | TTFT `-33.5%`, TPOT `-20.4%` |
| **`c=64` Steady (`out_tps` / `per_user`)** | `920.1` / `14.4 tok/s` | **`1,158.9`** / **`18.1 tok/s`** | **`1.26×`** | `1,514.5` / `23.7 tok/s` *(1.65× vs vLLM)* | **`+30.7%`** (`1.31×`) |
| **`c=64` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `2087ms` / `52.27ms` / `336.7ms` | **`1561ms` / `41.81ms` / `312.6ms`** | TTFT **`-25.2%`**, TPOT **`-20.0%`** | `1038ms` / `33.22ms` / `209.7ms` | TTFT `-33.5%`, TPOT `-20.5%` |
| **Total Measured Requests (`ok/fail`)** | `210/0` (`usage`, `128.0` tok) | `210/0` (`usage`, `128.0` tok) | `0` failures | `210/0` (`usage`, `128.0` tok) | `0` failures |

#### `vllm-ascend 0.34.0` Historical `PIECEWISE` vs Current `FULL_DECODE_ONLY` — No-MTP (`#175`)

*(Combined configuration comparison: between the 2026-12-23 and 2027-01-01 runs, `cudagraph_mode`, capture bucket list, CANN `9.3.0-beta.1` → `9.3.0.P257`, the `qsa_gbsa_attention` fallback shim, and die subset `0..7` → `8..15` all changed. The delta below reflects the combined upgrade between those two measured setups and does not isolate graph mode alone.)*

| Concurrency / Metric | `vllm-ascend` `PIECEWISE` *(2026-12-23, CANN `beta.1`, 9 buckets)* | `vllm-ascend` `FULL_DECODE_ONLY` *(2027-01-01, CANN `P257`, 7 buckets)* | Combined Config Delta | Prior `xengine` BF16 vs `PIECEWISE` |
| :--- | ---: | ---: | ---: | ---: |
| **Cold Startup / Post-Bench HBM** | `224.6 s` / `57.8 GiB` (`59,215 MiB`) | `425.0 s` / `57.6 GiB` (`58,933 MiB`) | `+200.4 s` startup (`-0.2 GiB`) | `3.48×` startup |
| **`c=1` Output TPS / Mean TPOT** | `20.1 tok/s` / `47.79 ms` | **`41.7 tok/s`** / **`21.52 ms`** | **`2.07×` TPS**, **`-55.0%` TPOT** | `4.64×` |
| **`c=8` Output TPS / Mean TPOT** | `143.1 tok/s` / `50.85 ms` | **`244.5 tok/s`** / **`28.20 ms`** | **`1.71×` TPS**, **`-44.5%` TPOT** | `3.00×` |
| **`c=32` Output TPS / Mean TPOT** | `483.3 tok/s` / `54.92 ms` | **`662.5 tok/s`** / **`38.42 ms`** | **`1.37×` TPS**, **`-30.0%` TPOT** | `1.85×` |
| **`c=64` Output TPS / Mean TPOT** | `309.5 tok/s` / `186.60 ms` | **`920.1 tok/s`** / **`52.27 ms`** | **`2.97×` TPS**, **`-72.0%` TPOT** | `3.74×` |

### 2.2 Same-Precision `BF16` vs `BF16` — Strictly Matched `MTP-3` (`max_model_len=2048`, `max_seqs=32`)

Because BF16 weights leave less HBM headroom alongside `xengine`'s `max_seqs × 4` FP32 GDN MTP save slots and pre-captured NPUGraphs, `xengine` `bf16_gmm` + MTP-3 OOMs 64 GiB/die at `max_seqs=64` (by ~17 MiB during prefill graph capture). To keep **all three MTP-3 columns strictly matched on `max_model_len`, `max_step_tokens / max_num_batched_tokens`, and `max_seqs`**, every engine below runs `8-Die TP=8 / EP=8`, `max_model_len=2048`, `max_step_tokens / max_num_batched_tokens=2048`, `max_seqs / max_num_seqs=32`, `--no-enable-prefix-caching`, `MTP-3` (with `kv_pages=2048` on both `xengine` columns, and `cudagraph_capture_sizes=[1,2,4,8,16,32,64,128]` on `vllm-ascend` so all `c=1..32` decode steps stay in `FULL_DECODE_ONLY`). As in Section 2.1, the `xengine` columns ran on 2026-12-23 (dies `0..7`, CANN `9.3.0-beta.1`, with an internal online-W8A8 draft `lm_head` in `xengine`), whereas `vllm-ascend` `FULL_DECODE_ONLY` ran on 2027-01-01 (dies `8..15`, CANN `9.3.0.P257`, 100% BF16), so the cross-engine ratio reflects the **combined end-to-end difference between the two measured configurations** rather than a single-variable isolation of engine architecture.

| Concurrency / Metric | `vllm-ascend 0.34.0` (**BF16** + MTP-3, `FULL_DECODE_ONLY`) | `xengine` `bf16_gmm` (**BF16 MoE** + MTP-3\*) | **Measured BF16 Comparison (`xengine` vs `vllm-ascend`)** | `xengine` Online `mix_w8a8` + MTP-3 *(Strictly Matched Ablation)* | Online `mix_w8a8` vs `xengine` BF16 *(Same-Stack Quant Delta)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Weight Precision** | **BF16 (100%)** | **BF16 backbone/MoE** (\*draft `lm_head` W8A8) | **Same backbone & MoE precision (BF16)** | BF16 dense + **online INT8 MoE** | MoE BF16 → INT8 |
| **Decode Graph Mode** | **`FULL_DECODE_ONLY`** (`max=128` tok) | **Full `NPUGraph`** | **Full decode graph (both)** | Full `NPUGraph` | Same graph mode |
| **Cold Startup** | `467.6 s` | **`63.1 s`** (`56.8 s` internal) | **`7.41×` faster** *(BF16 vs BF16)* | `24.9 s` (`18.0 s` internal) | **`2.53×` faster** (`-38.2 s`) |
| **HBM Usage / Die (post-bench)** | **`57.4 GiB`** (`89.6%`, `58,739 MiB`) | `62.7 GiB` (`97.9%`, `64,163 MiB`) | **`+5.3 GiB/die`** (`+8.3 pp`) | **`48.2 GiB`** (`75.2%`, `49,314 MiB`) | **`-14.5 GiB/die`** (`-22.7 pp`) |
| **`c=1` Steady (`out_tps` / `per_user`)** | `75.7` / `75.7 tok/s` | **`162.8`** / **`162.8 tok/s`** | **`2.15×`** | `214.1` / `214.1 tok/s` *(2.83× vs vLLM)* | **`+31.5%`** (`1.32×`) |
| **`c=1` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `344ms` / `10.64ms` / `36.2ms` | **`76ms` / `5.61ms` / `15.5ms`** | TTFT **`-77.9%`**, TPOT **`-47.3%`** | `57ms` / `4.32ms` / `13.1ms` | TTFT `-25.0%`, TPOT `-23.0%` |
| **`c=8` Steady (`out_tps` / `per_user`)** | `355.4` / `44.4 tok/s` | **`555.7`** / **`69.5 tok/s`** | **`1.56×`** | `726.9` / `90.9 tok/s` *(2.05× vs vLLM)* | **`+30.8%`** (`1.31×`) |
| **`c=8` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `668ms` / `16.06ms` / `294.1ms` | **`362ms` / `11.06ms` / `87.0ms`** | TTFT **`-45.8%`**, TPOT **`-31.1%`** | `253ms` / `8.70ms` / `72.1ms` | TTFT `-30.1%`, TPOT `-21.3%` |
| **`c=32` Steady (`out_tps` / `per_user`)** | `653.3` / `20.4 tok/s` | **`955.5`** / **`29.9 tok/s`** | **`1.46×`** | `1,211.0` / `37.8 tok/s` *(1.85× vs vLLM)* | **`+26.7%`** (`1.27×`) |
| **`c=32` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1967ms` / `31.10ms` / `383.5ms` | **`1054ms` / `23.76ms` / `219.7ms`** | TTFT **`-46.4%`**, TPOT **`-23.6%`** | `756ms` / `18.78ms` / `159.0ms` | TTFT `-28.3%`, TPOT `-21.0%` |
| **Total Measured Requests (`ok/fail`)** | `82/0` (`usage`, `44.9–47.5` SSE/req) | `82/0` (`usage`, `127.4` SSE/req) | `0` failures | `82/0` (`usage`, `127.3–128.0` SSE/req) | `0` failures |

#### `vllm-ascend 0.34.0` Historical `PIECEWISE` vs Current `FULL_DECODE_ONLY` — MTP-3 (`#175`)

*(Combined configuration comparison: as in Section 2.1, `cudagraph_mode`, capture bucket list, CANN `9.3.0-beta.1` → `9.3.0.P257`, the `qsa_gbsa_attention` fallback shim, and die subset `0..7` → `8..15` all changed between the two dates, so the delta reflects the combined configuration upgrade rather than graph mode alone.)*

| Concurrency / Metric | `vllm-ascend` `PIECEWISE` *(2026-12-23, CANN `beta.1`, 9 buckets)* | `vllm-ascend` `FULL_DECODE_ONLY` *(2027-01-01, CANN `P257`, `max=128` tok)* | Combined Config Delta | Prior `xengine` BF16 vs `PIECEWISE` |
| :--- | ---: | ---: | ---: | ---: |
| **Cold Startup / Post-Bench HBM** | `230.8 s` / `57.6 GiB` (`58,992 MiB`) | `467.6 s` / `57.4 GiB` (`58,739 MiB`) | `+236.8 s` startup (`-0.2 GiB`) | `3.66×` startup |
| **`c=1` Output TPS / Mean TPOT** | `32.9 tok/s` / `27.50 ms` | **`75.7 tok/s`** / **`10.64 ms`** | **`2.30×` TPS**, **`-61.3%` TPOT** | `4.95×` |
| **`c=8` Output TPS / Mean TPOT** | `219.4 tok/s` / `28.97 ms` | **`355.4 tok/s`** / **`16.06 ms`** | **`1.62×` TPS**, **`-44.6%` TPOT** | `2.53×` |
| **`c=32` Output TPS / Mean TPOT** | `289.5 tok/s` / `85.01 ms` | **`653.3 tok/s`** / **`31.10 ms`** | **`2.26×` TPS**, **`-63.4%` TPOT** | `3.30×` |

#### High-Capacity `MTP-3` Capacity Envelope (`max_model_len=16384`, `max_step_tokens=4096`, `max_seqs=128`, Cross-Precision + `PIECEWISE` Baseline)

At `16k` context and `max_seqs=128` (`c=64` active batching), `xengine` `bf16_gmm` + MTP-3 does not fit in 64 GiB/die, whereas online `mix_w8a8` unlocks `max_seqs=128` + `16k` long-context tiers alongside `vllm-ascend 0.34.0` BF16 + MTP-3. Because both weight precision **and** the 2026-12-23 `vllm-ascend` graph mode (`PIECEWISE`) differ here, treat this table strictly as a **cross-precision capacity envelope reference** (not a single-variable engine, graph-mode, or quantization ablation):

| Concurrency / Metric | `vllm-ascend 0.34.0` (**BF16** + MTP-3, `PIECEWISE`, `16k / max_seqs=128`) | `xengine` Online **`mix_w8a8`** + MTP-3 (`16k / max_seqs=128`) | Cross-Precision Ratio *(Engine + Graph Mode + Online W8A8)* |
| :--- | ---: | ---: | ---: |
| **Cold Startup / Post-Bench HBM** | `267.8 s` / `58.1 GiB` (`90.7%`) | `35.1 s` / `58.8 GiB` (`91.9%`, `8192` pages) | `7.64×` startup *(cross-precision)* |
| **`c=1` / `c=8` / `c=32` / `c=64` Output TPS** | `33.7` / `225.8` / `307.5` / `490.8 tok/s` | `184.4` / `738.6` / `1,313.0` / `1,785.3 tok/s` | `5.47×` / `3.27×` / `4.27×` / `3.64×` *(cross-precision)* |
| **`c=64` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `2676ms` / `96.89ms` / `447.7ms` | `1148ms` / `24.00ms` / `243.3ms` | `210/0` vs `210/0` (`usage`, `0` failures) |

### 2.3 Configuration Scope & Observed Differences (`#139` + `#175`)

Sections 2.1 (`4k / max_seqs=64`, No-MTP) and 2.2 (`2k / max_seqs=32`, MTP-3) hold the 336 GiB BF16 checkpoint, `max_model_len`, `max_step_tokens`, `max_seqs`, and `--require-usage` client fixed across all columns. Within Section 2, only the same-engine `xengine` `bf16_gmm` → online `mix_w8a8` comparison (2026-12-23, dies `0..7`, CANN `9.3.0-beta.1`) is a strictly single-variable ablation; the cross-date `vllm-ascend` comparison and the cross-engine BF16 comparisons reflect **combined configuration differences** across runtime stack, capture bucket sets, die subsets (`0..7` vs `8..15`), and (for MTP-3) `xengine`'s W8A8 draft `lm_head`:

1. **`vllm-ascend` 2026-12-23 `PIECEWISE` → 2027-01-01 `FULL_DECODE_ONLY` Combined Upgrade (`#175`)**: Moving from the 2026-12-23 `PIECEWISE` setup (CANN `9.3.0-beta.1`, 9 capture buckets, `qsa_gbsa_attention` fallback shim, dies `0..7`) to the 2027-01-01 `FULL_DECODE_ONLY` setup (`vllm-ascend:v0.34.0rc1-a3`, CANN `9.3.0.P257`, bounded 7/8 buckets, native GBSA, dies `8..15`) raises No-MTP Output TPS by **`2.07× / 1.71× / 1.37× / 2.97×`** (`c=1/8/32/64`, lifting `c=64` from `309.5 → 920.1 tok/s`, TPOT `-72.0%`) and MTP-3 Output TPS by **`2.30× / 1.62× / 2.26×`** (`c=1/8/32`, lifting `c=32` from `289.5 → 653.3 tok/s`, TPOT `-63.4%`), while increasing cold startup by ~`2×` (`224.6 → 425.0 s` No-MTP; `230.8 → 467.6 s` MTP-3) and leaving post-bench HBM nearly unchanged (`57.4–57.6 GiB/die`). Because CANN version, GBSA path, capture buckets, and die subset also changed, these ratios measure the combined configuration upgrade rather than graph mode in isolation.
2. **Cross-Engine BF16 Comparison (`xengine` NPUGraph vs `vllm-ascend` `FULL_DECODE_ONLY`)**: Across the two measured BF16 configurations with full decode graphs enabled on both engines, `xengine` `bf16_gmm` achieves **`1.26×–2.23×`** higher Output TPS without MTP (`c=1/8/32/64`: `2.23× / 1.76× / 1.35× / 1.26×`, 100% pure BF16 on both engines) and **`1.46×–2.15×`** higher Output TPS with MTP-3 (`c=1/8/32`: `2.15× / 1.56× / 1.46×`, `2k / max_seqs=32`, noting `xengine`'s W8A8 draft `lm_head`), with `24%–78%` lower TTFT and `20%–52%` lower TPOT. Because the two sets of runs also differ in CANN patch level (`9.3.0-beta.1` vs `9.3.0.P257`) and die subset (`0..7` vs `8..15`), this reflects the combined difference between the two measured stacks rather than engine architecture alone.
3. **Cold Startup**: Across the measured BF16 setups, `xengine` `bf16_gmm` starts **`6.58×` faster** than `vllm-ascend` `FULL_DECODE_ONLY` in No-MTP (`64.6 s` vs `425.0 s`; `3.48×` vs the 2026-12-23 `PIECEWISE` run) and **`7.41×` faster** in MTP-3 (`63.1 s` vs `467.6 s`; `3.66×` vs `PIECEWISE`). On the same 2026-12-23 `xengine` stack, switching `bf16_gmm` → online `mix_w8a8` yields an additional **`2.53×–2.71×`** startup reduction (`64.6 s → 23.9 s` No-MTP; `63.1 s → 24.9 s` MTP-3) as INT8 packed weights reduce NZ format-conversion and HBM allocation pressure.
4. **Per-Die HBM Usage**: In the strictly same-stack `xengine` comparison (2026-12-23, dies `0..7`, CANN `9.3.0-beta.1`), switching `bf16_gmm` → online `mix_w8a8` consistently reclaims **`-14.5` to `-14.6 GiB/die`** (`61.1 → 46.5 GiB` No-MTP; `62.7 → 48.2 GiB` MTP-3), which is what unlocks `max_seqs=128` + `16k` MTP-3 headroom. Across the BF16 comparisons, `xengine` `bf16_gmm` uses `3.5–5.3 GiB/die` more HBM than `vllm-ascend` (`61.1` vs `57.6 GiB/die` No-MTP; `62.7` vs `57.4 GiB/die` MTP-3) and BF16 + MTP-3 cannot fit `max_seqs=64` within 64 GiB/die.
5. **Same-Engine Online `mix_w8a8` Quantization Delta (`xengine` `bf16_gmm` → `mix_w8a8`)**: Holding `xengine`, topology, dies `0..7`, and CANN `9.3.0-beta.1` strictly fixed, switching from `bf16_gmm` to online `mix_w8a8` adds **`+6.6%`** (`c=1`) to **`+30.7%`** (`c=64`) without MTP (`4k / max_seqs=64`), and **`+26.7%`** (`c=32`) to **`+31.5%`** (`c=1`) with MTP-3 (`2k / max_seqs=32`), due to halved MoE weight bandwidth and higher Ascend INT8 Cube throughput. *(Note: Section 2.1 No-MTP is the strictest 100% pure-BF16 baseline because MTP-3 `bf16_gmm` retains a single online-W8A8 draft `lm_head` matrix.)*
6. **Numerical Path vs Accuracy Parity**: `mix_w8a8` and `BF16` take distinct numerical paths and are not bit-identical. In addition, the two engines tokenize the chat-formatted benchmark prompt slightly differently (`646` prompt tokens in `vllm-ascend` vs `616` in `xengine`), matching the tokenization difference noted in [`910b-qwen38-flash-next.md`](./910b-qwen38-flash-next.md). Note also that with MTP-3 enabled, `vllm-ascend 0.34.0` emits ~2.7–2.9 tokens per SSE event (`avg_sse_events = 44.9–47.5` for `128.0` `usage.completion_tokens`; `c=32` had `63` `length` + `1` `stop`, `avg_out_tokens=127.98`), confirming why `--require-usage` is mandatory for accurate token accounting.
7. **Historical 2026-12-08 Cross-Precision Note**: The initial 2026-12-08 run (pre-`#138`/`#140`, different benchmark client) reported `vllm-ascend 0.34.0` BF16+MTP-3 (`232.0 s` startup, `91%` HBM, `c=1/8/32/64` = `68.8 / 76.1 / 644.7 / 878.3 tok/s`) against `xengine#207` online `mix_w8a8`+MTP-3 (`22.2 s` startup, `81%` HBM, `c=1/8/32/64` = `144.9 / 489.3 / 975.5 / 1160.5 tok/s`). Those cross-precision startup (`10.5×`) and HBM (`-6.5 GiB/die`) comparisons are superseded by the same-precision tables in Sections 2.1–2.2 above.

## 3. 16-Die Full-Node Scaling (`2 × TP=8`, `xengine` Online `mix_w8a8` + MTP-3)

*(Measured with `xengine` default online `mix_w8a8` MoE + MTP-3 from the 336 GiB BF16 checkpoint; single-engine scaling study, not a cross-engine comparison.)*

| Total Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Median TTFT | Mean TPOT | Max P99 ITL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `c=16` (`2 × 8`) | **`1,190.6 tok/s`** | `96.1 tok/s` | `222.9 ms` | `10.41 ms` | `47.2 ms` |
| `c=64` (`2 × 32`) | **`2,608.1 tok/s`** | `52.6 tok/s` | `360.0 ms` | `19.02 ms` | `212.4 ms` |
| `c=128` (`2 × 64`) | **`3,692.4 tok/s`** | `39.5 tok/s` | `494.3 ms` | `25.33 ms` | `255.7 ms` |

## 4. Die-0 Microbenchmark: `mix_w8a8` vs `w8a8_gmm` (`H=2560, I=640, E=512, E_loc=64, K=10`)

*(Both kernels operate on INT8 W8A8 MoE weights on Die 0.)*

| Tokens `T` | `mix_w8a8` (µs) | `w8a8_gmm` (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | `44.0` | `228.4` | **`5.19×`** |
| 4 | `53.0` | `226.8` | **`4.28×`** |
| 8 | `67.5` | `224.3` | **`3.33×`** |
| 16 | `73.1` | `225.5` | **`3.08×`** |
| 32 | `89.1` | `226.0` | **`2.54×`** |
| 64 | `188.6` | `285.1` | **`1.51×`** |
| 128 | `328.2` | `352.8` | **`1.08×`** |
| 256 | `419.8` | `428.7` | **`1.02×`** |
| 512 | `528.5` | `579.7` | **`1.10×`** |
| 1024 | `761.6` | `787.4` | **`1.03×`** |

## 5. High-Concurrency Scaling (`EeroEternal/XEngine#210`, `xengine` Online `mix_w8a8` + MTP-3)

Extended decode NPUGraph buckets (`96, 128, 192, 256`), verify NPUGraph buckets (`96, 128`), compact `save_stride=4` (reclaiming ~7.25 GiB/die HBM), and default `mtp_max_batch_size=128` (all measured with `xengine` online `mix_w8a8` MoE):

| Topology & Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Notes |
| :--- | ---: | ---: | :--- |
| **8-Die TP=8 `c=256`** | **`3,316.8 tok/s`** | `13.0 tok/s` | Full NPUGraph decode (`86%` HBM/die, `mix_w8a8`) |
| **16-Die `2 × TP=8` `c=512`** | **`6,714.7 tok/s`** | `13.1 tok/s` | Linear 2× scaling across 16 dies (`mix_w8a8`) |

## 6. Long-Context, Multi-Turn Agent & `T=4096` Prefill (`#211` + `T=4096` MIX MoE, `xengine` Online `mix_w8a8`)

Added **Hybrid APC** (`--enable-prefix-caching`, `--apc-gdn-node-tokens 256|512|1024`, MTP-3 APC continuity), `c=16` long-context verify/MTP + `c=64` long-context decode NPUGraphs, and **single-launch `T=4096` MIX W8A8 MoE** (`Q4_MIX_MAX_SLOTS=768`, `Q4_MIX_MAX_PER_EXP=1024`, `XSC_CACHE_CAP=4096`, `cos=1.000000`, `max_abs=0.00000` vs `4×1024`):

| Workload | Baseline (`4×1024`, APC OFF) | Optimized (`T=4096` / Hybrid APC) | Improvement |
| :--- | ---: | ---: | :--- |
| **8k Cold Prefill (`c=1`)** | `727.4 ms` (`11,262 pf_tok/s`) | **`644.7 ms`** (**`12,706 pf_tok/s`**) | **`+12.8%` pf_tok/s** |
| **16k Cold Prefill (`c=1`)** | `1,439.6 ms` (`11,381 pf_tok/s`) | **`1,280.3 ms`** (**`12,797 pf_tok/s`**) | **`+12.4%` pf_tok/s** |
| **24k Cold Prefill + Decode (`c=1`)** | `2,145.2 ms` (`191.2 dec_tok/s`) | **`1,962.2 ms`** (**`197.7 dec_tok/s`**) | **`+9.3%` pf**, `198 tok/s` dec |
| **8k Unique-Prefix `c=4`** | `118.9 tok/s` agg, `2,259.8 ms` med TTFT | **`132.9 tok/s`** agg, **`2,048.2 ms`** med TTFT | **`+11.8%` agg**, **`-9.4%` TTFT** |
| **8k 4-Turn Agent — Turn 2..4 Avg TTFT** | `704.3 ms` | **`134.6 ms`** (`node=512`) / **`140.5 ms`** (`node=256`) | **`5.0× – 5.2×` faster** |
| **8k 4-Turn Agent — 4-Turn Total E2E** | `4,686.1 ms` | **`2,821.5 ms`** (`node=256`) | **`-39.8%` E2E** |
| **16k 4-Turn Agent — Turn 2..4 Avg TTFT** | `1,591.8 ms` (Turn 1) | **`181.0 ms`** (`node=256`) | **`8.8×` faster TTFT** |
| **8k Shared-Prefix Concurrent Agents (`c=16`, 8-Die)** | `~11,500 ms` med TTFT | **`576.9 ms`** med TTFT, **`508.1 tok/s`** agg | **`~20×` faster TTFT** |
| **16-Die `c=64` (`2×32`) 8k Shared-Prefix Agents** | Eager (`c=128`: `481.3 tok/s`) | **`1,543.1 tok/s`** agg, **`945.2 ms`** med TTFT, `32.4 tok/s/user` | **`3.2×` vs eager** |
| **16-Die `c=32` (`2×16`) 16k Shared-Prefix Agents** | 512k active ctx | **`1,028.0 tok/s`** agg, **`561.7 ms`** med TTFT, `42.9 tok/s/user` | `3.97s` wall (`16384` KV pages/inst) |
| **16-Die `c=16` (`2×8`) 4-Turn 8k Multi-Turn Agents** | 64 total turns | **`429.3 tok/s`** agg, **`288.0 ms`** med Turn 2..4 TTFT | `7.58s` total wall |

## 7. Key Engineering Wins (`xengine#207`, `#210`, `#211`, `T=4096` MIX MoE)

1. **GDN `conv1d` `CHUNK=256` fix**: Resolved silent truncation of channels `1024..1279` when `conv_dim=1280` (`1280 / 512 = 2`), restoring greedy output-quality parity with `vllm-ascend` BF16 and doubling decode AIV parallelism. *(Note: output-quality parity verifies numerical correctness of the fix, not bit-identity or like-for-like performance comparability between `mix_w8a8` and `BF16`; see Section 2.1–2.3 for same-precision `BF16` vs `BF16` performance comparisons.)*
2. **Single-kernel MIX W8A8 MoE (`T=4096`, `slots=768`, `XSC=4096`)**: Eliminated 4× HBM weight read amplification during 4096-token prefill chunks (MoE `146.2ms -> 108.2ms` per 48L chunk, bit-exact `max_abs=0.00000` vs `4×1024`), lifting 8-Die cold prefill to `12.8k pf_tok/s` while saving `-14.6 GiB/die` HBM vs BF16 MoE (`bf16_gmm`).
3. **Compact `save_stride=4` + High-Concurrency NPUGraphs (`#210`)**: Reclaimed ~7.25 GiB/die HBM and extended NPUGraphs to `c=256` decode / `c=128` verify, reaching `6,714.7 tok/s` on 16-Die (`c=512`).
4. **Hybrid APC + Long-Context Concurrent Agent NPUGraphs (`#211`)**: Enabled full 5-state recurrent prefix caching with MTP-3 continuity and expanded long-context verify/MTP NPUGraphs to `c=16` (`c=64` decode).

## 8. Reproduction Commands (2026-12-23 / 2027-01-01 Same-Precision Runs)

### `xengine` Pure BF16 (`XENGINE_ASCEND_MOE_BACKEND=grouped_matmul`)

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_BUFFSIZE=512 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export XENGINE_ASCEND_MOE_BACKEND=grouped_matmul

# 100% Pure BF16, No-MTP (c=1/8/32/64)
xengine serve --host 127.0.0.1 --port 18920 \
  --model-dir <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --world-size 8 --max-model-len 4096 --max-step-tokens 4096 \
  --max-seqs 64 --num-kv-pages 4096 --no-enable-prefix-caching \
  --speculative-method none

# BF16 MoE + MTP-3 (c=1/8/32)
xengine serve --host 127.0.0.1 --port 18920 \
  --model-dir <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --world-size 8 --max-model-len 2048 --max-step-tokens 2048 \
  --max-seqs 32 --num-kv-pages 2048 --no-enable-prefix-caching \
  --speculative-method mtp --num-speculative-tokens 3
```

### `xengine` Online `mix_w8a8` (Precision Ablation)

Same commands with `XENGINE_ASCEND_MOE_BACKEND=mix_w8a8` (No-MTP: `--max-model-len 4096 --max-step-tokens 4096 --max-seqs 64 --num-kv-pages 4096`; strictly matched MTP-3: `--max-model-len 2048 --max-step-tokens 2048 --max-seqs 32 --num-kv-pages 2048`; high-capacity MTP-3: `--max-model-len 16384 --max-step-tokens 4096 --max-seqs 128 --num-kv-pages 8192`).

### `vllm-ascend 0.34.0` Pure BF16 (`FULL_DECODE_ONLY` Primary + Historical `PIECEWISE`)

On `vllm-ascend:v0.34.0rc1-a3` (CANN `9.3.0.P257`), `Qwen4Exp`'s `MergedColumnParallelLinear` pads `input_mix_weight_down_block_inject` (`output_sizes=(320, 4, 12)`, `disable_tp=True`, `shape=(336, 10240)`) with 12 unused alignment rows (`.weight.2`) that are absent from the BF16 checkpoint. Place the hardened reusable `sitecustomize.py` example below in a read-only directory `<SHIM_DIR>` (mounted read-only into the container, e.g. `-v <SHIM_DIR>:/shim:ro -e PYTHONPATH=/shim`) so Python loads it automatically on startup, zeroes only those 12 verified pad rows (`324:336`), and leaves vLLM's original loader check intact if shapes or loaded shards do not match. *(Note: the 2027-01-01 measurement script used a minimal version of this hook without the extra `(336, 10240)` / `output_sizes` / `.weight.{0,1}` guards; the snippet below is hardened for safe reuse.)*

```python
# <SHIM_DIR>/sitecustomize.py (hardened reusable example for Qwen3.8-Flash-Next
# on vllm-ascend:v0.34.0rc1-a3)
try:
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
except ImportError:
    DefaultModelLoader = None

if DefaultModelLoader is not None:
    _orig_track = DefaultModelLoader.track_weights_loading

    def _patched_track(self, model, loaded_weights, quantized=False):
        if loaded_weights is not None:
            for name, module in model.named_modules():
                if not name.endswith("input_mix_weight_down_block_inject"):
                    continue
                w = getattr(module, "weight", None)
                output_sizes = tuple(getattr(module, "output_sizes", ()))
                pad_key = f"{name}.weight.2"
                if (
                    w is not None
                    and w.ndim == 2
                    and tuple(w.shape) == (336, 10240)
                    and output_sizes == (320, 4, 12)
                    and f"{name}.weight.0" in loaded_weights
                    and f"{name}.weight.1" in loaded_weights
                    and pad_key not in loaded_weights
                ):
                    w.data[324:336].zero_()
                    loaded_weights.add(pad_key)
        return _orig_track(self, model, loaded_weights, quantized=quantized)

    DefaultModelLoader.track_weights_loading = _patched_track
```

```bash
# Container device mapping note (2027-01-01 run):
# The 2027-01-01 FULL_DECODE_ONLY benchmark ran inside a Docker container passed
# host devices `/dev/davinci8`..`/dev/davinci15` (so container-local indices
# `0,1,2,3,4,5,6,7` mapped to host dies `8..15`). On a bare-metal host without
# container device isolation, set `ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15`
# (or `0,1,2,3,4,5,6,7` on an idle 8-die slice).
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_BUFFSIZE=512 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="<SHIM_DIR>${PYTHONPATH:+:$PYTHONPATH}"

# Primary: Pure BF16, No-MTP, FULL_DECODE_ONLY (c=1/8/32/64)
vllm serve <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --host 127.0.0.1 --port 18930 --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64]}'

# Primary: Pure BF16, strictly matched MTP-3, FULL_DECODE_ONLY (c=1/8/32)
# Note: upper capture size 128 covers max_num_seqs=32 x (1+3) = 128 decode tokens.
vllm serve <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --host 127.0.0.1 --port 18930 --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128]}'

# Historical 2026-12-23 PIECEWISE reference (CANN 9.3.0-beta.1 + stock qsa_gbsa_attention fallback):
#   Replace --compilation-config with:
#   '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256]}'
# High-capacity cross-precision reference (2026-12-23, PIECEWISE):
#   --max-model-len 16384 --max-num-batched-tokens 4096 --max-num-seqs 128
#   --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

### Benchmark Client (`--require-usage`)

```bash
# Section 2.1 No-MTP (4k / max_seqs=64, 210 measured requests) and
# Section 2.2 high-capacity MTP-3 (16k / max_seqs=128, 210 measured requests):
python3 scripts/bench_openai_stream.py \
  --base-url http://127.0.0.1:<PORT> \
  --model qwen38 \
  --concurrency 1 8 32 64 \
  --max-tokens 128 \
  --rounds 2 \
  --require-usage

# Section 2.2 strictly matched MTP-3 (2k / max_seqs=32, 82 measured requests):
#   Replace `--concurrency 1 8 32 64` with `--concurrency 1 8 32`.
```

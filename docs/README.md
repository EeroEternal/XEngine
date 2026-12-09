# XEngine Documentation

Welcome to the **XEngine** documentation hub. Documentation is organized into four focused sections:

## 1. Architecture & Protocol (`docs/architecture/`)

Core system design, control/data-plane boundary, shared-memory wire protocol, and enforced runtime invariants.

| Document | Summary |
| :--- | :--- |
| [System Architecture](architecture/overview.md) | Pure-Rust master control plane, explicit GPU/NPU step workers, NUMA topology, overlap loop, and KV cache design |
| [SHM Wire Protocol](architecture/shm-protocol.md) | `#[repr(C)]` POSIX `/dev/shm` + `eventfd` memory map, cacheline alignment, `XENGINE1` magic, and lifecycle contracts |
| [Design Rationale](architecture/design-rationale.md) | Architectural trade-offs vs embedded Python engines and shared-memory worker topology rationale |
| [Invariants & Evolution Lessons](architecture/invariants-and-lessons.md) | CUDA Graph, SM120, Triton, collective, and hot-path invariants enforced by `test_hotpath_ast_guards.py` |

## 2. Guides & Operations (`docs/guides/`)

Deployment, production operations, support matrix, and release reproducibility.

| Document | Summary |
| :--- | :--- |
| [Support Matrix & Dependencies](guides/support-matrix.md) | Verified hardware backends (`sm120`, `sail`, `ascend`), models, containers, and version pins |
| [Online Serving & Nebula Integration](guides/online-serving-and-nebula.md) | `xengine serve` OpenAI HTTP/SSE lifecycle, health/readiness probes, graceful drain, and Nebula gateway integration |
| [Operations & Fault Recovery](guides/operations-and-recovery.md) | Runbooks, telemetry, timeout/fault isolation, and `/dev/shm` recovery procedures |
| [Release Reproducibility & Licenses](guides/release-and-licenses.md) | Release manifest generation (`scripts/generate_release_manifest.py`) and third-party license audit |

## 3. Benchmarks (`docs/benchmarks/`)

Primary benchmark reports grouped by hardware platform, alongside the canonical raw JSON/SVG ledger.

| Section | Documents |
| :--- | :--- |
| **Overview & Raw Ledger** | [2026-12-08 Cross-Hardware Summary](benchmarks/summary_20261208/README.md) · [Master Benchmark Overview](benchmarks/overview.md) · [Canonical Raw JSON/SVG Ledger](benchmarks/README.md) |
| **NVIDIA SM120 (`RTX 6000D` / `RTX 5090`)** | [`DeepSeek-V4.1` v1.6.0 Online Serving](benchmarks/sm120/dsv41-v160-serving.md) · [`DeepSeek-V4.1` `vllm bench serve`](benchmarks/sm120/dsv41-online-serving.md) · [`DeepSeek-V4.1` Matrix Standard](benchmarks/sm120/dsv41-matrix-standard.md) · [`DeepSeek-V4.1` Long Context](benchmarks/sm120/dsv41-longctx.md) · [`Hy4-Flash` Online Serving](benchmarks/sm120/hy4-flash-serving.md) · [`Qwen3.5-35B-A3B`](benchmarks/sm120/qwen35-35b-a3b.md) · [`DeepSeek-V4.1` Phase 3](benchmarks/sm120/dsv41-phase3.md) · RSI Rounds ([1–2](benchmarks/sm120/rsi-rounds/round1-round2.md), [5](benchmarks/sm120/rsi-rounds/round5-fi076.md), [6](benchmarks/sm120/rsi-rounds/round6-engram-dspark.md), [7](benchmarks/sm120/rsi-rounds/round7-cold-prefill.md), [8](benchmarks/sm120/rsi-rounds/round8-rans-vmm-dp2tp4.md)) |
| **T-Head PPU-ZW810E (`SAIL`)** | [`Qwen4-35B-A3B` MTP-3 & High-Conc (`v1.6.1`)](benchmarks/sail/qwen4-mtp-highconc.md) · [`DeepSeek-V4.1` Gen-1→Gen-5 Evolution](benchmarks/sail/dsv41-evolution.md) |
| **Huawei Ascend 910C (`Atlas A3`)** | [`DeepSeek-V4.1` Wave-7/8 16-Die](benchmarks/ascend/910c-dsv41-wave7-wave8.md) · [`Qwen3.8-Flash-Next` vs `vllm-ascend 0.34.0`](benchmarks/ascend/910c-qwen38-flash-next.md) · [`DeepSeek-V4.1` Wave-4 vs `vllm-ascend`](benchmarks/ascend/910c-dsv41-vs-vllm-ascend.md) |

## 4. Historical Phase Plans (`docs/history/`)

Archived design plans from earlier bring-up phases kept for engineering provenance.

| Document | Summary |
| :--- | :--- |
| [Phase 0 — SM120 Microbenchmark Plan](history/phase0-sm120-plan.md) | Initial SM120 operator and NUMA AllReduce bring-up plan |
| [Phase 1 — SHM Engine Bring-up](history/phase1-shm-engine.md) | Rust master IPC bring-up (`4.69 µs/step`) and `/dev/shm` RAII teardown |
| [Phase 3 — DeepSeek-V4.1 Optimization Plan](history/phase3-dsv41-optimization-plan.md) | APC metrology alignment, deterministic Top-2 logit audit, and ablations |

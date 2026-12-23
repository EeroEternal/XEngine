# Qwen3.8-Flash-Next on Huawei Ascend 910B4：`xengine` 与 `vllm-ascend` 头对头实测报告（2026-12-23）

本报告沿用 `docs/benchmarks/ascend/910c-qwen38-flash-next.md` 的环境描述方式、负载口径与指标定义，在同一台 8 × 910B4 机器上、同一模型上，给出 `xengine` 与 `vllm-ascend` 两个引擎的可复现实测数据。

与 910C 报告相比，本报告有三处必须提前说明的限制，否则数字会被误读：

1. **`xengine` 只能在 eager 模式下运行**。开启 NPUGraph 图捕获后，引擎能加载模型、能高速解码，但在任何序列结束的那一步必然挂死（定位过程见第 4 节）。因此本报告的 `xengine` 数字是 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` 下的结果，不能与 910C 的图模式数字直接比较。
2. **本机未启用 MTP 投机解码**。910C 报告的两个引擎都启用了 MTP-3。本报告给出了 `vllm-ascend` 开启 MTP-3 的对照（第 7 节），结论是该平台下 MTP 为负收益。
3. **`vllm-ascend` 版本低于 910C 报告**。本机只有 `0.32.0rc1`，而 910C 报告使用 `0.34.0`。

## 1. 环境与测试方法

- **硬件**：`8 × Huawei Ascend 910B4-1`（Atlas A2 代，每 die 20 个 AI Cube 核 / 40 个 AI Vector 核，64 GiB HBM，`npu-smi` 报告 65,536 MiB）
- **系统**：openEuler 22.03 SP4，Linux 5.10，驱动 25.5.0，CANN 9.2.1，SELinux Enforcing，cgroup v1，192 个 CPU 核
- **模型**：`Qwen3.8-Flash-Next-w8a8-mtp`（挂载为容器内 `/weights`，宿主机路径记作 `<MODEL_DIR>`；`Qwen4ExpForConditionalGeneration`，`model_type=qwen4_exp`，48 层，INT8 权重量化，234 GB，66 个分片，含 MTP 权重）
- **引擎 A**：`xengine` `localhost/nebula:v1.7.5-ascend`（配置摘要 `sha256:d73a196dfa41...`，与 ACR 发布版 `v1.7.5-ascend` 完全一致）；`TP=8 EP=8`，`--max-model-len 4096`，`--num-kv-pages 8192`，`--no-enable-prefix-caching`，`--speculative-method none`，`XENGINE_ASCEND_ENABLE_NPUGRAPH=0`
- **引擎 B**：`vllm 0.32.0` + `vllm-ascend 0.32.0rc1`（镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1`）；`TP=8`，`--max-model-len 4096`，`--gpu-memory-utilization 0.80`，`--no-enable-prefix-caching`
- **共同运行时**：`TASK_QUEUE_ENABLE=1`；vLLM 一侧另设 `HCCL_BUFFSIZE=512`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
- **负载**：固定中文提示词，`646` 个 token（`xengine` 侧分词后为 `616` 个）；并发 `c=1/8/32/64/128`；每档先预热一轮再取两轮均值；贪心解码（`temperature=0.0`），`max_tokens=128`
- **精度口径（重要）**：本机两个引擎加载的是同一个 INT8 w8a8 检查点，属于同精度对比。vLLM 日志为 `Auto-detected quantization method 'ascend' from model files`、`quantization=ascend`、`dtype=torch.bfloat16`（权重 INT8、激活 BF16）；xengine 日志为 `moe=mix_w8a8`、`dynquant=aclnn`。需要注意，同一份权重检查点不等于数值完全一致：两个引擎可能量化不同的算子子集，KV 缓存类型也未必相同（vLLM 为 `kv_cache_dtype=auto`，xengine 未实测）。
- **与 910C 的精度差异**：910C 报告的两列并非同精度——`xengine` 是 INT8 w8a8（基线 `w8a8_gmm`、优化版 `mix_w8a8`），`vllm-ascend 0.34.0` 是 BF16。因此第 10 节的跨报告对照除了硬件代际、引擎版本、图模式与 MTP 之外，还叠加了权重精度差异。
- **指标定义**：Output TPS = `completion_tokens / 墙钟时间`；TTFT = 请求发出到首个输出 token；TPOT = `(结束时间 - TTFT) / (输出 token 数 - 1)`；P99 ITL = 相邻 token 间隔的 99 分位
- **客户端一致性**：两个引擎都用同一个 `scripts/bench_openai_stream.py`，逐 token 时间戳由流式 SSE 采集。需要注意 `xengine` 把生成内容放在 `delta.reasoning_content` 而不是 `delta.content`，脚本对两个字段同时识别，否则会把输出计成 0 个 token。

关于计数口径的校验：两个引擎的 Output TPS 都按 SSE 事件数统计，而不是按分词器 token 数。为验证这一口径，对同一提示词分别做非流式与流式请求：非流式返回 `usage.completion_tokens=64`，流式产生 63 条带内容的 SSE 事件、且流式末尾的 `usage` 同样为 64，两者墙钟时间分别为 `2.27 s` 与 `2.26 s`。也就是说按事件计数每个请求少算约 1 个 token（64 token 时约 `1.6%`，128 token 时约 `0.8%`），偏差很小且方向偏保守，不影响两引擎对比的结论。

## 2. 启动时间与显存占用

| 项目 | `xengine`（v1.7.5, eager） | `vllm-ascend`（0.32.0rc1） |
| :--- | ---: | ---: |
| 冷启动（容器启动 → 引擎就绪） | `62–80 s` | `768 s` |
| 其中权重加载 | 未单独计时 | `108.58 s`（约 `2.15 GB/s`） |
| 其中引擎初始化（profile、KV 分配、预热） | 未单独计时 | `297.80 s`，其中编译 `71.47 s` |
| 其中图捕获 | 未执行（已关闭） | `152 s`，占 `0.94 GiB` |
| 每 die HBM 占用 | `40,435 MiB` / `65,536`（`61.7%`） | `54.2 GiB` / `65.5`（`82.7%`） |
| 可用 KV 缓存 | `8192` 页（`131,072` token） | `18.26 GiB` |

`xengine` 的启动优势非常明显，约为 `vllm-ascend` 的十分之一。差距主要来自 `vllm-ascend` 的引擎初始化（`297.80 s`，含编译 `71.47 s`）与 ACLGraph 图捕获（`152 s`），而不是权重加载——本机权重加载只需 `108.58 s`，约 `2.15 GB/s`。另外，`768 s` 是从容器启动到 `Application startup complete` 的外部墙钟测量，vLLM 日志内部首尾时间戳跨度为 `741 s`，两者差额是进程启动、设备初始化与分布式建连的开销。

`xengine` 只用了 61.7% 的 HBM，说明它还有提高并发容量或上下文长度的空间。

## 3. 前置问题与修复

### 3.1 vLLM 启动失败的根因：容器进程数上限

第一次启动时 vLLM 在 `determine_available_memory()` 阶段全部 worker 崩溃，接口只报 `Engine core initialization failed` 和 `RuntimeError: cancelled`。完整日志中的真实异常是：

```
pyo3_runtime.PanicException: The global thread pool has not been initialized.:
ThreadPoolBuildError { kind: IOError(Os { code: 11, kind: WouldBlock,
message: "Resource temporarily unavailable" }) }
```

错误码 11 是 `EAGAIN`，即 `pthread_create` 创建线程失败。根因是 podman 默认的容器进程数上限 `pids_limit=2048`，而本机 192 个 CPU 核让 8 个 worker 的线程池迅速膨胀，实测峰值线程数 `3311`。加上 `--pids-limit=-1` 后启动与推理都正常。该问题与模型、硬件、CANN 版本无关，属于容器运行时配置；docker 默认不限制进程数，所以同样的镜像在 docker 下不会复现。

### 3.2 xengine 需要关闭 NPUGraph 才能工作

`xengine` 在默认配置下（图捕获开启）可以在 `62–80 s` 内就绪，能力探测正常：

```
[xengine-qwen4-ascend] capabilities soc=Ascend910B4-1 cann=9.2.1 devs=8 aic=20 aiv=40
  aclgraph=1 ipc_p2p=1 torch_npu=1 mega_moe=0 ... fia_dec=1 npugraph=1
  decode_buckets=[1,2,3,4,6,8,12,16,24,32,48,64,96,128]
```

但请求一旦需要生成超过数个 token，就会在序列结束那一步挂死，约 `120 s` 后调度器报 `rank 0 timed out waiting for phase <step>`；只有 `max_tokens=4` 这类极短请求曾成功返回。加上 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` 后一切正常，`c=1` 到 `c=128` 五档共 `699` 个请求全部成功。详细定位过程见第 4 节。

## 4. xengine 在 910B4 上的故障定位

这一节是整个测试中最耗时的部分，也是本报告最有工程价值的部分：它回答“是测试方式不对，还是引擎代码本身有问题”。

### 4.1 现象

图模式下，解码本身完全正常而且很快。以流式请求为例，提示词 27 token、`max_tokens=16`，token 间隔约 `9 ms`（折合约 `110 token/s`），客户端收到 15 个 token 后硬停：没有错误帧，没有 `[DONE]`，`120 s` 后调度器超时报错。

| 请求 | 已推送 token | 停止时 phase | 设备侧错误 |
| --- | ---: | ---: | ---: |
| `max_tokens=4`（非流式） | 4 | 正常结束 | 0 |
| `max_tokens=16`（流式） | 15 | 16 | 0 |
| `max_tokens=32`（流式） | 10 | 32 | 0 |
| `max_tokens=64`（流式） | 58 | 62 | 0 |
| `max_tokens=64`（非流式） | — | 64 | 0 |
| `max_tokens=128`（非流式） | — | 68 | 0 |

需要说明一点方法上的取舍：极短请求（`max_tokens=1/5/8`）的流式返回曾在 `0.03–0.10 s` 内结束且未解析到任何 token，无法判定是否完成过一次真实生成，因此这些样本不进入本表，也不参与任何结论。

共同点：预填充正常，解码速度正常，卡点在序列收尾附近；8 张卡的 device 日志中 AI Core / AI Vector 错误计数全部为 `0`，worker 进程无 `Traceback`、无 panic。这是纯等待型挂死，不是算子崩溃。

### 4.2 六组排除实验

统一请求：27 token 提示词，`max_tokens=64`，每组使用全新容器，只改变一个变量。

| 组别 | 变更 | 能力探测关键字段 | 结果 |
| --- | --- | --- | --- |
| A | 让模型自然结束（问“1+1 等于几”，不靠 `max_tokens` 截断） | `fia_dec=1 npugraph=1` | 挂死，phase 21 |
| B | `HCCL_BUFFSIZE=512` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| C | `XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE=AI_CPU` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| D | **`XENGINE_ASCEND_ENABLE_NPUGRAPH=0`** | `fia_dec=0 npugraph=0` | **成功，64 token，`2.72 s`** |
| E | 全新内核编译缓存目录（排除陈旧产物） | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| F | `--max-model-len 16384` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |

A 组排除了“只有被 `max_tokens` 截断才挂”的假设：模型自然收尾同样挂死，说明触发条件是序列进入结束流程本身。B、C、E、F 分别排除了集合通信缓冲不足、HCCL 展开模式、内核编译产物陈旧、上下文长度配置这四类外部猜测。

### 4.3 结论与边界

**这是 `xengine` 在 910B4 + CANN 9.2.1 上的引擎侧缺陷，不是测试方式问题。**

依据是一条只含单一变量的因果链：镜像、模型、驱动、启动参数、硬件全部相同，唯一变化是 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0`，结果从必然挂死变为正常返回。

故障链路可以描述得比较具体：图捕获成功，图回放期间解码正常（约 `9 ms/token`），但在序列结束的那一步，worker 没有回送完成信号，调度器在 `crates/xe-scheduler/src/coordinator.rs` 的 `wait_all` 中一直等到 `--step-timeout-secs` 超时，随后报 `rank N timed out waiting for phase <step>`，并置引擎为 faulted 状态。

有两点需要保守表述：

1. D 组同时把 `fia_dec`（融合增量注意力解码路径）从 1 变成 0。查看源码可知二者在实现上耦合：`use_fia_decode_graph` 由 `enable_npugraph and has_fia_op and num_qsa_layers > 0 and ...` 推导得出，没有独立开关，也无法通过环境变量单独关闭。因此目前能确定的是“关闭这条 NPUGraph 快速解码路径即可正常工作”，尚不能把责任唯一归到图捕获模块本身，也可能是该路径依赖的融合解码算子在图模式下出错。
2. 在挂载 plog 做排查之前的两次运行中，曾出现过另一种现象：设备侧 AI Vector 核陷阱，程序计数器固定为 `0x124e0107f83c`，报错 `errorStr: timeout or trap error ... subErrType:4`，上层报 `rank 2 reported worker error 1 in phase 16`。该现象在后续运行中未再复现，当前可稳定复现的是等待型挂死。两者是否为同一根因尚未确定，判断时需要 910C 上的对照实验。

顺带说明，源码中确实存在针对 910B4 的实测调优痕迹（`_qwen4_common.py` 中有 `910B4-1 (20 AIC/40 AIV, CANN 9.2.1)` 的注释，内核注释也写明 `20 AIC + 40 AIV, KERNEL_TYPE_MIX_AIC_1_2`），所以不能说“完全没有适配 910B”。更准确的描述是：910B 的基础适配存在，但 NPUGraph 图模式这条路径在 910B4 上没有走通。

## 5. vllm-ascend 稳态吞吐与延迟

每档预热一轮，取两轮均值；全部请求成功。

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 成功/失败 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `32.2` | `32.2` | `497 ms` | `27.33 ms` | `29.4 ms` | 1/0 |
| `c=8` | `161.0` | `20.1` | `1,369 ms` | `38.97 ms` | `514.9 ms` | 8/0 |
| `c=32` | `358.2` | `11.2` | `3,678 ms` | `60.24 ms` | `587.1 ms` | 32/0 |
| `c=64` | `428.2` | `6.7` | `6,677 ms` | `94.73 ms` | `599.6 ms` | 64/0 |
| `c=128` | `483.1` | `3.8` | `12,804 ms` | `156.82 ms` | `695.5 ms` | 128/0 |

扩展效率（以 `c=1` 为基准的吞吐倍数）：`c=8` 为 `5.0×`，`c=32` 为 `11.1×`，`c=64` 为 `13.3×`，`c=128` 为 `15.0×`。并发超过 64 后吞吐趋于饱和，`c=128` 相对 `c=64` 仅提升 `12.8%`，而 TTFT 与 TPOT 都接近翻倍，说明系统在约 `480–500 tok/s` 附近达到解码吞吐上限。

## 6. xengine 稳态吞吐与延迟（eager 模式）

同一负载、同一客户端、同一模型，`XENGINE_ASCEND_ENABLE_NPUGRAPH=0`。每档预热 1 轮、再取 2 轮实测均值，五档合计 `699` 个请求全部成功，无一次挂死。

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 成功/失败 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `22.7` | `22.7` | `71 ms` | `43.88 ms` | `87.0 ms` | 1/0 |
| `c=8` | `166.4` | `20.8` | `281 ms` | `46.02 ms` | `69.0 ms` | 8/0 |
| `c=32` | `595.0` | `18.6` | `734 ms` | `47.43 ms` | `261.4 ms` | 32/0 |
| `c=64` | `738.0` | `11.5` | `1,377 ms` | `73.57 ms` | `285.4 ms` | 64/0 |
| `c=128` | `1,171.8` | `9.2` | `2,784 ms` | `82.73 ms` | `292.0 ms` | 128/0 |

扩展效率：`c=8` 为 `7.3×`，`c=32` 为 `26.2×`，`c=64` 为 `32.5×`，`c=128` 为 `51.6×`。到 `c=128` 仍在上升，尚未出现明显饱和，与 `vllm-ascend` 在 `c=64` 后即趋平形成对比。

## 7. 两引擎头对头

同机、同模型、同负载、同客户端，均为关闭投机解码的结果。

| 并发 | `xengine` TPS | `vllm-ascend` TPS | 比值（xengine / vllm） |
| ---: | ---: | ---: | ---: |
| `c=1` | `22.7` | `32.2` | `70%` |
| `c=8` | `166.4` | `161.0` | `103%` |
| `c=32` | `595.0` | `358.2` | `166%` |
| `c=64` | `738.0` | `428.2` | `172%` |
| `c=128` | `1,171.8` | `483.1` | `243%` |

| 指标 | `xengine` | `vllm-ascend` | 说明 |
| :--- | ---: | ---: | :--- |
| `c=1` TTFT | `71 ms` | `497 ms` | `xengine` 快 `7×` |
| `c=1` TPOT | `43.88 ms` | `27.33 ms` | `vllm` 单 token 更快 |
| `c=32` TTFT | `734 ms` | `3,678 ms` | `xengine` 快 `5×` |
| `c=32` TPOT | `47.43 ms` | `60.24 ms` | `xengine` 反超 |
| `c=128` TTFT | `2,784 ms` | `12,804 ms` | `xengine` 快 `4.6×` |
| `c=128` P99 ITL | `292.0 ms` | `695.5 ms` | `xengine` 尾延迟更低 |

结论可以概括为三点：

1. **单用户场景 `vllm-ascend` 更好**。`xengine` 的 Output TPS 只有其 `70%`，主要差在每 token 耗时（`43.88 ms` 对 `27.33 ms`）。这一项差距的直接原因是 `xengine` 被迫使用 eager 模式，图上原本可达到约 `9 ms/token` 的回放速度无法使用。
2. **并发场景 `xengine` 明显更好**。`c=32` 起就反超，`c=128` 达到 `2.4 倍`。`xengine` 的 TTFT 在所有并发下都比 `vllm-ascend` 低 4 到 7 倍，P99 间隔也更低，说明它的调度与分块预填充实现更适合高并发；而 `vllm-ascend 0.32` 在 `c=64` 之后吞吐即饱和。
3. **两边的短板不同**。`vllm-ascend` 的问题是尾延迟（`c=8` 时 TPOT 均值 `39 ms`、P99 间隔 `515 ms`，相差 13 倍）与高并发饱和；`xengine` 的问题是无法启用图模式，以及图模式本身在 910B4 上不可用。

## 8. MTP 投机解码（vllm-ascend 对照）

模型自带 MTP 权重（`text_config.mtp.num_hidden_layers=1`），按 910C 报告的口径以 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` 启用 MTP-3。

| 并发 | 关闭 MTP TPS | MTP-3 TPS | 变化 | MTP-3 TTFT | MTP-3 TPOT | MTP-3 P99 ITL |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `32.2` | `14.6` | `-55%` | `707 ms` | `54.01 ms` | `86.9 ms` |
| `c=8` | `161.0` | `66.1` | `-59%` | `1,633 ms` | `83.04 ms` | `800.2 ms` |
| `c=32` | `358.2` | `115.8` | `-68%` | `5,114 ms` | `159.47 ms` | `802.2 ms` |
| `c=64` | `428.2` | `140.9` | `-67%` | `8,687 ms` | `253.83 ms` | `809.7 ms` |

MTP-3 不仅吞吐下降，延迟也全面变差：以 `c=1` 为例，TTFT `707 ms`、TPOT `54.01 ms`、P99 ITL `86.9 ms`，分别劣于关闭 MTP 时的 `497 ms`、`27.33 ms`、`29.4 ms`。

接受率统计（取服务端 `/metrics` 前后差分）：投递 `14,496` 次，草稿 token `43,488` 个，接受 `25,969` 个，接受率 `59.7%`，平均每次投递接受 `1.79` 个 token。

这个接受率本身不低，但吞吐仍下降一半以上，说明该实现的验证与回滚开销远超收益。启动日志中的警告也提示了原因：`num_speculative_tokens > 1 will run multiple times of forward on same MTP layer, which may result in lower acceptance rate`；同时 `max_num_scheduled_tokens` 被压到 `2048`，进一步限制了批处理规模。

**结论：在 910B4 上，MTP-3 对 `vllm-ascend` 是明确的负收益，不建议启用。** 需要注意，这与 910C 上的结论不同——910C 报告的 `xengine` 启用 MTP-3 后 `c=1` 的 `per_user` 为 `162.1 tok/s`（`out_tps` 为 `144.9`），说明 MTP 的收益高度依赖平台与实现。

## 9. 冷预填充（vllm-ascend）

固定唯一前缀（关闭前缀缓存，重复两次均不复用），`max_tokens=1`：

| 输入长度 | 墙钟时间 | 预填充吞吐 |
| ---: | ---: | ---: |
| 1,077 token | `1.542 s` | `699 tok/s` |
| 3,117 token | `2.023 s`（第一次，含调度开销） | `1,541 tok/s` |
| 3,117 token | `1.230 s`（第二次，稳态） | `2,534 tok/s` |

对照 910C 报告：`xengine` 在 8k 冷预填充为 `12,706 pf_tok/s`、16k 为 `12,797 pf_tok/s`。本机 3.1k 预填充约 `2.5k pf_tok/s`，相差约 5 倍，方向上与 910B4 相对 910C 的算力与内存带宽差距一致。需要注意本项不是同引擎对比（910C 数据来自 `xengine`），只用于说明量级。

## 10. 与 910C 报告的对照

910C 报告的两列分别是 `xengine` 优化版（`mix_w8a8` + P2P AllReduce + NPUGraph + MTP-3）与 `vllm-ascend 0.34.0`（BF16 + MTP-3 + 9-bucket ACLGraph），因此必须按引擎分别对照，不能混用。

还必须指出一个精度上的混淆因素：**910C 的两列不是同精度**，`xengine` 跑 INT8 w8a8，`vllm-ascend` 跑 BF16。BF16 权重的显存占用与带宽开销约为 INT8 的两倍，所以 910C 上 xengine 相对 vllm-ascend 的优势里有一部分来自量化而非引擎实现。这一因素影响下面的两组对照：xengine 一侧是“同精度、跨硬件与跨优化路径”的比较，可信度较高；vllm-ascend 一侧则是“本机 INT8 对 910C BF16”，差距中混有精度差异，不能全部归因于硬件代际与版本。相比之下，本报告第 7 节的本机头对头是同一个 INT8 检查点，不存在这个混淆。

`xengine` 一侧：910C 是图模式加 MTP-3 的优化版，本机是 eager 且无 MTP，两者差异不止硬件一代。

| 并发 | 910C `xengine` | 910B4 `xengine`（eager） | 比值 |
| ---: | ---: | ---: | ---: |
| `c=1` | `144.9` | `22.7` | `15.7%` |
| `c=8` | `489.3` | `166.4` | `34.0%` |
| `c=32` | `975.5` | `595.0` | `61.0%` |
| `c=64` | `1,160.5` | `738.0` | `63.6%` |

单用户只剩 `15.7%`，这与图模式被禁用、以及未启用 MTP 直接相关；中高并发恢复到 `61%–64%`，说明 eager 路径的批处理扩展仍然有效，但绝对吞吐落后一代硬件加两条优化路径的总量。需要强调：910C 的 xengine 在 `c=1` 到 `c=8` 扩展正常（`144.9 → 489.3`），不存在异常，因此这里没有任何需要替 910C 解释的口径问题。

`vllm-ascend` 一侧：版本不同（910C 为 0.34.0，本机为 0.32.0rc1），只能看量级。

| 并发 | 910C（0.34.0） | 910B4（0.32.0rc1） | 比值 |
| ---: | ---: | ---: | ---: |
| `c=1` | `68.8` | `32.2` | `46.8%` |
| `c=8` | `76.1` | `161.0` | `211.6%` |
| `c=32` | `644.7` | `358.2` | `55.6%` |
| `c=64` | `878.3` | `428.2` | `48.8%` |

`c=8` 的 `211.6%` 不能理解为 910B4 更强：910C 的 `vllm-ascend` 从 `c=1` 到 `c=8` 吞吐仅从 68.8 升到 76.1，几乎没有扩展，属于其自身异常（该报告记录 61-bucket ACLGraph 触发 `EE1023` 通知资源耗尽、实验性 `gbsa_union` 触发 `EZ1001`，最终只保留 9 个捕获尺寸）。剔除这一档后，`c=1`、`c=32`、`c=64` 稳定在 910C 的 `47%–56%`，每 token 耗时约为 910C 的 2.4 倍，符合硬件代际差距的量级。

## 11. 观察与建议

1. **`xengine` 的图模式缺陷应优先修复**。这是本机唯一挡住“正常口径对比”的问题。图回放实测约 `9 ms/token`，而 eager 模式 `43.88 ms/token`，两者相差约 `4.9 倍`，修复后单用户吞吐有望接近或超过 `vllm-ascend`。
2. **`xengine` 适合高并发、`vllm-ascend` 适合低并发**。在本机现有条件下，若目标是单用户低延迟，选 `vllm-ascend`；若目标是吞吐，`xengine` 在 `c≥32` 后优势明显，`c=128` 达到 `1,171.8 tok/s`。
3. **`vllm-ascend` 的尾延迟需要单独优化**。`c=8` 时 TPOT 均值 `39 ms` 而 P99 间隔 `515 ms`，相差 13 倍，典型成因是预填充任务与解码任务交错执行，解码请求被迫等待整块预填充完成。改善方向是分块预填充粒度与调度优先级。
4. **MTP 在该平台为负收益**，不建议在 910B4 上启用，除非换成其他实现或调小 `num_speculative_tokens` 做进一步验证。
5. **容器进程数上限容易被忽略**。podman 默认 `pids_limit=2048` 在高核数机器上会导致 vLLM 启动失败，报错还会被上层掩盖成 `RuntimeError: cancelled`。部署脚本应显式设置 `--pids-limit=-1`。
6. **两个引擎都有启动时间工程问题**。`vllm-ascend` 冷启动 `768 s`，其中图捕获 `152 s`；`xengine` 只需 `62–80 s`。频繁重启的评测或弹性伸缩场景应优先考虑后者，或对前者做镜像预热与 bucket 精简。

## 12. 复现方式

### xengine（eager 模式，可用）

```bash
podman run -d --name xengine-qwen --network=host --ipc=host \
  --stop-timeout 30 --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e PYTHONPATH=/opt/xengine/worker \
  -e XENGINE_PYTHON=/usr/local/python3.12.16/bin/python3 \
  -e XENGINE_WORKER_ROOT=/opt/xengine/worker -e XENGINE_BACKEND=ascend \
  -e WORLD_SIZE=8 -e TASK_QUEUE_ENABLE=1 \
  -e XENGINE_ASCEND_ENABLE_NPUGRAPH=0 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /usr/local/bin/xe-server localhost/nebula:v1.7.5-ascend \
  serve --host 127.0.0.1 --port 8000 --model-dir /weights --served-model-name qwen38 \
    --world-size 8 --max-model-len 4096 --num-kv-pages 8192 \
    --no-enable-prefix-caching --speculative-method none
```

一键脚本：`<WORK_DIR>/xe-bench.sh`

### vllm-ascend

```bash
podman run -d --name vllm-qwen --network=host --ipc=host --pids-limit=-1 \
  --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e TASK_QUEUE_ENABLE=1 -e HCCL_BUFFSIZE=512 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /bin/bash quay.io/ascend/vllm-ascend:v0.32.0rc1 \
  -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec vllm serve /weights \
    --served-model-name qwen38 --tensor-parallel-size 8 --max-model-len 4096 \
    --gpu-memory-utilization 0.80 --no-enable-prefix-caching --trust-remote-code'
```

### 基准客户端

```bash
python3 scripts/bench_openai_stream.py --base-url http://127.0.0.1:8000 \
  --model qwen38 --concurrency 1 8 32 64 128 --max-tokens 128 --rounds 2
```

## 13. 结论

1. **两个引擎在本机都能跑通，但 `xengine` 必须关闭 NPUGraph**。默认配置下，`xengine` 会在序列结束那一步稳定挂死（`rank N timed out waiting for phase <step>`，设备侧无算子错误）。六组单变量实验确认：只有 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` 能绕过，其余四类外部猜测（集合通信缓冲、HCCL 展开模式、内核编译缓存、上下文长度）全部排除。判定为引擎侧缺陷，不是测试方式问题。
2. **关闭图模式后，`xengine` 单用户 `22.7 tok/s`、`c=32` 达 `595.0 tok/s`、`c=128` 达 `1,171.8 tok/s`**，五档 `699` 个请求零失败。`vllm-ascend` 对应为 `32.2 / 358.2 / 483.1`，单用户更高，`c≥32` 明显更低。
3. **TTFT 上 `xengine` 全面领先 4 到 7 倍**（`c=1` 为 `71 ms` 对 `497 ms`），**单用户 TPOT 落后**（`43.88 ms` 对 `27.33 ms`），后者的直接原因是图模式不可用。
4. **MTP-3 在 910B4 上对 `vllm-ascend` 是负收益**，接受率 `59.7%` 但吞吐下降 `55%–68%`。
5. **本机头对头是同精度对比，910C 的不是**。本机两个引擎都加载 INT8 w8a8 检查点；910C 的 xengine 是 INT8、vllm-ascend 是 BF16，跨报告比较时必须把这一精度差异计入，不能把差距全部归因于硬件或引擎。
6. **与 910C 的差距需要按引擎分别看**：`vllm-ascend` 在 `c=1/32/64` 为 910C 的 `47%–56%`（`c=8` 的 `211.6%` 源于 910C 自身异常，不可用于判断强弱）；`xengine` 在 `c=1` 仅为 `15.7%`，`c=32/64` 恢复到 `61.0%/63.6%`，差距主要来自本机被迫关闭 NPUGraph 且未启用 MTP。

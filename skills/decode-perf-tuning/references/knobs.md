# 参数字典：换了栈怎么对应、怎么扫、案例实测值

## 换了软件栈怎么对应

案例里的名字属于 Ascend 上的 sglang 分支。到了新的栈，按下面十类去找到对应物，再套用后面的扫描方法：

| 类别 | 控制什么 | 到哪里找 |
| --- | --- | --- |
| 并发 | 同时在跑的请求数 | 启动参数里的最大运行请求数；压测工具的并发参数 |
| 每步 token 容量 | MoE 分发或路由每步能处理的 token 数 | 与 batch、草稿长度相关的容量参数 |
| 实现开关 | 同一功能的不同实现，按阶段或按规模选 | 环境变量；后端选择参数 |
| 内存池 | KV 池、滑动窗口池、上下文上限 | 启动参数里的 token 容量类参数；内存分配比例 |
| 图捕获 | 哪些 batch 走图模式 | 图捕获的最大 batch、捕获列表 |
| 聚合与节奏 | 等多久把新到的请求合成一波；prefill 多久插一次 decode | 调度器相关的环境变量与参数 |
| 卸载与放置 | 哪些权重放设备、哪些放主机 | 卸载或放置类参数 |
| 并行 | TP、DP、EP 的规模 | 启动参数 |
| prefill 的实现路径 | MoE 的 prefill 走哪条路径、是否与 decode 共用缓冲；快实现覆盖哪些批次模式 | MoE 后端配置参数；实现开关 |
| 主机缓存 | L3 / HiCache 开不开、容量比例、写策略、预取策略、存储后端 | 启动参数里的分层缓存一组；存储目录的环境变量 |

找法：启动参数的 `--help`，代码里带前缀的环境变量（案例中是 `SGL_`、`SGLANG_NPU_`），以及同系列分支的提交记录。先在代码里确认参数的语义和取值范围，再动它。上游 sglang 的现成对应见下一节。

## 上游 sglang 的参数名与官方调参顺序

下面的参数名取自上游 `sgl-project/sglang` 的 `main` 分支，提交 `d483a8b`（2026-12-15）。参数名逐个在源码 `python/sglang/srt/arg_groups/fields/` 下核对过字段定义；语义、默认值和调法取自官方文档 `docs/docs/advanced_features/hyperparameter_tuning.mdx` 与 `docs/docs/hardware-platforms/ascend-npus/optimization/parameter_tuning.mdx`。环境变量只取自文档，没有在源码里逐一核对。

**换版本先核对。** 上游的参数名改得很勤：旧的 `--cuda-graph-max-bs` 在这个提交里已经没有了，分成 `--cuda-graph-max-bs-decode` 和 `--cuda-graph-max-bs-prefill`；`--enable-dp-attention` 在这个提交的参数定义里找不到字段，只剩帮助文字和报错信息里还提到它，是否启用 DP attention 在代码里由 `--attn-dp-size` 算出。到了新的版本，先跑 `python -m sglang.launch_server --help`，或到 `arg_groups` 下搜字段名，确认参数还在、语义没变，再套用下面的调法。

### 按类别对应的参数

| 类别 | 参数 | 一句话 |
| --- | --- | --- |
| 并发 | `--max-running-requests` | 同时运行的最大请求数。decode 阶段 OOM 时调低它 |
| | `--max-running-requests-cap` | 在上面之内再加一层上限，用来守延迟目标；显存仍按 `--max-running-requests` 规划 |
| 内存池 | `--mem-fraction-static` | 权重加 KV 池占显存容量的比例。给激活和图缓冲留 5–8 GB |
| | `--max-total-tokens` | KV 池的 token 容量，不填时按内存比例自动算 |
| | `--kv-cache-dtype` | KV 的存储精度 |
| | `--chunked-prefill-size` | 每个 prefill 分块的最大 token 数，`-1` 表示关闭分块。prefill 阶段 OOM 时调小，代价是长 prompt 变慢 |
| 图捕获 | `--cuda-graph-max-bs-decode` | decode 图捕获的最大 batch，超过它的 batch 不走图。图更占显存，调大它时可能要同时调小 `--mem-fraction-static` |
| | `--cuda-graph-bs-decode` | 显式指定要捕获的 batch 列表 |
| 调度 | `--schedule-policy` | 默认 `fcfs`；共享前缀多时试 `lpm`；混合长度要压尾延迟时试 `uniboost` |
| | `--schedule-conservativeness` | 默认 1.0，越大越保守。频繁回撤时调大，池占用率低又有排队时调小 |
| | `--disable-overlap-schedule` | 关掉调度器与模型 worker 的重叠 |
| | `--enable-prefill-delayer` | DP attention 下推迟 prefill，减少空转；最多推迟的轮数由 `--prefill-delayer-max-delay-passes` 决定，默认 30 |
| | `--prefill-decode-interval` | 一次 prefill 之后跑多少轮 decode 再调度下一次 prefill；默认关闭，`0` 也表示关闭 |
| | `--min-free-slots-delay` | 等到有 N 个运行槽位空出来再放新 prefill，让新请求成批进入 |
| | `--enable-mixed-chunk` | 分块 prefill 时把 prefill 和 decode 混进同一个 batch |
| 并行 | `--tp-size`、`--dp-size` | 显存够时 DP 对吞吐更有利；更好的做法是多个独立服务放在 `sgl-router` 后面 |
| | `--attn-dp-size` | 注意力的数据并行组数，默认 1；FFN 仍按 TP 切。DeepSeek 类模型试 8 |
| | `--load-balance-method` | DP 间的负载均衡策略，默认 `auto` |
| | `--moe-dense-tp-size`、`--enable-dp-lm-head` | 通信占比高时调整切分方式 |
| 投机解码 | `--speculative-num-steps`、`--speculative-num-draft-tokens` | 调 TPOT 时先试它们 |
| 其他 | `--enable-torch-compile` | 小模型、小 batch 时加速 |
| | `--quantization fp8` | FP8 量化 |
| | `--tokenizer-worker-num` | 分词的 worker 数，吞吐卡在分词时加 |
| | `--disable-radix-cache` | 关掉前缀缓存 |

### 读日志

启动日志里找这样一行：

```text
max_total_num_tokens=665690, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=4096, context_len=65536, available_gpu_mem=13.50 GB
```

看 `available_gpu_mem`：5–8 GB 合适；10–20 GB 说明留多了，调高 `--mem-fraction-static`；太低则随时会 OOM，调低它。

稳态下周期性打印的调度日志行：

```text
Decode batch. #running-req: 233, #token: 370959, token usage: 0.82, cuda graph: True, gen throughput (token/s): 4594.01, #queue-req: 317
```

| 字段 | 健康的样子 | 不健康时怎么办 |
| --- | --- | --- |
| `#queue-req` | 100–2000 | 经常是 0：客户端发得太慢；太大：调度开销上升 |
| `token usage` | 大于 0.9 | 经常小于 0.9 且有排队：调小 `--schedule-conservativeness`，例如 0.3；贴顶且频繁出现 `KV cache pool is full. Retract requests.`：调大，例如 1.3。约每分钟回撤一次是正常的 |
| `cuda graph` | `True` | `False` 说明 batch 超过了捕获上限：调大 `--cuda-graph-max-bs-decode` |
| `gen throughput` | 和压测报数对得上 | 对不上先查口径（playbook 第 1 类） |
| `accept len`、`accept rate`（有投机解码时） | 固定样本和统计口径，分开记录接受长度和接受比例 | 异常时检查草稿质量、验证块、bonus 记账与步时，另测模型精度 |

开了 DP attention 时，`--schedule-conservativeness` 在启动时会乘以 0.3。以启动日志 `server_args` 里打印的生效值为准，按生效值去调。

### 官方给的调参顺序

1. 先定拓扑：用几张卡，TP 和 DP 怎么切，是否拆成多个服务实例。
2. 再调决定负载形状的参数：分块大小、图捕获的最大 batch、投机解码的深度。
3. 最后才动内存比例。

每改一个参数走三步验证：服务能起，精度测评通过，压测变好。三步里任何一步不过就回退。

带约束的目标，先扫划定约束的那个参数，把受约束的指标钉在刚好在线内，再扫最大化目标的参数。上游 Ascend 文档给的两条顺序：

| 目标 | 依次尝试 |
| --- | --- |
| 降 TPOT | 投机解码的步数与草稿 token 数 → `--cuda-graph-max-bs-decode` → `--attn-dp-size` → `SGLANG_SCHEDULER_SKIP_ALL_GATHER=1` → `--enable-prefill-delayer` |
| 提吞吐 | `--attn-dp-size` → `--max-running-requests` → `--tokenizer-worker-num` → `--mem-fraction-static` |

按现象找参数：

| 现象 | 先看什么 |
| --- | --- |
| batch 比预期小 | 客户端并发；`--max-running-requests`；`--min-free-slots-delay` |
| decode 在 prefill 附近停顿 | `--chunked-prefill-size`；`--enable-prefill-delayer` |
| 通信占比高 | `--tp-size`；`--moe-dense-tp-size`；`--enable-dp-lm-head` |
| 各 rank 负载不均 | `--load-balance-method` |

取证工具：上游提供 `/start_profile` 与 `/stop_profile` 两个管理接口，需要设置 `SGLANG_ADMIN_API_KEY` 或 `--admin-api-key`；`num_steps` 指定抓多少步，`detailed_annotations` 会把每步的请求与长度信息并进 `step[...]` 标记。配合 `--enable-layerwise-nvtx-marker` 可以逐层看。

## 扫描方法

| 类别 | 怎么扫 | 看什么 | 停在哪里 |
| --- | --- | --- | --- |
| 并发 | 从小到大，步长约 25% | 吞吐是否还在涨；TPOT 是否过线 | 约束内达到最佳吞吐 95% 的最小值 |
| 每步 token 容量 | 跟着并发走，至少覆盖每个 DP 每步的 token 数 | 容量不足时的报错或掉速；容量过大时的 TPOT | 刚好覆盖所选并发的最小值 |
| 实现开关 | 逐个开关做 A/B | 单步耗时；数值 diff | 收益为正且精度不变 |
| 内存池 | 按池算术留出余量，先从两成试 | 是否还有排队与 OOM | 最大并发下没有请求卡在队列 |
| 内存分配比例 | 每次加 0.01 | 启动后剩余显存；是否 OOM | 剩余显存降到预留量、还没 OOM 的最后一档 |
| 图捕获的最大 batch | 覆盖到稳态 batch 以上，留一些余量 | 调度日志里的 `cuda graph` 是否为真；显存 | 稳态 batch 全部走图的最小值 |
| 聚合窗口 | 对照客户端到达曲线，在首批请求的到达时间附近取值 | 每波的新请求数、整轮时长、平均 TPOT | 波次形态稳定、整轮最短 |
| prefill 与 decode 的间隔 | 先用 `step_budget.py prefill` 按约束算出最小间隔，再在它上下各取两档 | Mean TPOT 与吞吐；每秒轮数与每轮请求数；TTFT | TPOT 在线内、TTFT 可接受的最小值 |
| 分块大小（prefill 受限时） | 从小到大，每档约翻倍 | 单请求的 prefill 时间、TTFT、是否 OOM | 不 OOM 的最大一档，或 TTFT 不再明显下降的那一档 |
| 主机缓存换入 | 只试开与关 | 命中率、存储层命中的 token 数、带换入的请求数、换入耗时 | 三样证据对得上，且 TTFT 在约束内 |
| 卸载与放置 | 只试放设备与放主机两档 | 剩余显存；读取开销的微基准 | 显存够下一步用为止 |

先扫划定约束的参数，再扫最大化目标的参数。例如目标是“TPOT 不超过 20 ms 时吞吐最高”：先把决定单步耗时的参数扫到 TPOT 刚好在线内，再扫并发。反过来做，每换一次并发都要把前面的参数重调一遍。

每个点的结果记进一张表，交给 `rank_runs.py` 汇总：

```text
scenario,param,throughput_tps,tpot_ms,accept_len,note
16K/1K 非稳态,448,18735.8,19.9,7.5,第一次
16K/1K 非稳态,448,18805.7,19.9,7.5,第二次
```

## 案例一的实测值

口径：16K 与 64K 各一个服务脚本，各自承载非稳态与稳态两个压测场景。

| 类别 | 案例一的参数 | 16K 场景 | 64K 场景 | 超线或出错时的表现 |
| --- | --- | --- | --- | --- |
| 并发与请求数 | 启动并发 C；压测请求数 N | 非稳态 448 / 448；稳态 448 / 1536 | 非稳态 416 / 416；稳态 384 / 1536 | 并发 480 或 512 时 TPOT 21–22 ms |
| 上下文与 KV 池 | `--context-length`；`--max-total-tokens` | 20,480；163,840 | 69,632；196,608 | 池太小：请求卡在队列；池太大：OOM |
| SWA 池 | `--swa-full-tokens-ratio` | 0.7，即 114,688 token | 默认，即 85,120 token | 16K 用默认值时，两波交错，2 条请求/DP 卡 18 s |
| 索引实现 | `SGLANG_NPU_DSV41_PAGED_INDEXER` | 0，原生 | 1，阈值 24,576 | 16K 误开：+9.3 ms/步；64K 用原生：82.9 ms/步 |
| 每步 token 容量 | `DISPATCH_TOKENS` | 224，对应每 DP 的 batch 28 | 同左 | 开到 256 并推并发：TPOT 超线 |
| MoE 实现 | `SGL_MEGA_MOE_ARCH22_IMPL`；前后端选择 | `cann_ops_transformer`；prefill 用 `alltoallv`，decode 用 `fused_op` | 同左 | kernel 仓的实现：拉起困难、不稳定 |
| 聚合窗口 | `SGL_IDLE_COALESCE_MS`；`SGL_IDLE_COALESCE_QUIET_MS` | 1850；350 | 1100；250 | 单波 3500：设备空等 2.65 s |
| prefill 与 decode 的间隔 | `--prefill-decode-interval` | 4 | 8 | |
| 首波最小 batch | `PD_MIN_BS` | 未改动 | 未改动 | 设 18：首波连续 15 次 prefill，草稿接受率崩 |
| KV 写入 | `SGLANG_NPU_USE_SCATTER_PA_KV_CACHE` | 1 | 0 | |
| 卸载 | `--engram-config` | `{"placement":"cpu","replication":"per_node"}` | 同左 | 放设备：每 die +11 GB，预热 OOM |

## 案例二的实测值

口径：128K 输入、1K 输出，两个场景各一个服务脚本。场景一 100% 命中；场景二 90% 命中，其余从 L3 换入。参数名是 `Ascend/sglang` `release/20261215` 分支上的。

| 类别 | 参数 | 场景一 | 场景二 | 超线或出错时的表现 |
| --- | --- | --- | --- | --- |
| 投机解码 | `--speculative-dspark-block-size`；`--speculative-num-draft-tokens` | 7 / 8 | 5 / 6 | 7/8 并发 264：20.12 ms，越线；接受长度在运行间 7.14–7.56 波动 |
| prefill 与 decode 的间隔 | `--prefill-decode-interval` | 17 | 0 | 7/8 用 13：并发 232 起越线；5/6 用 13 或 28：越线 |
| 并发 | 压测并发 | 256 | 2 | 并发 264：越线 |
| 分块 | `--chunked-prefill-size` | 4096，即每 rank 256 | 40960，即每 rank 2,560 | 每 rank 4,096：第一步 OOM；fused prefill 下每 rank 1,024 就在图捕获时 OOM |
| MoE 路径 | `--moe-ascend-ops-config` | prefill 与 decode 均 `fused_op` | prefill `alltoallv`，decode `fused_op` | prefill 用 `fused_op` 时分块开不上去，两条路径共用 EP 缓冲 |
| decode 图与分发上限 | `--cuda-graph-bs-decode`；`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` | `1 4 8 12 14 16 18 20`；160 | `1 2 4`；32 | |
| 索引重打分 | 当时的开关是 `SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER` 加补丁里的 `SGLANG_OPT_DSV41_A3_PAGED_EXTEND_INDEXER`；上游 #1577 之后合并为 `SGLANG_NPU_DSV41_PAGED_INDEXER` | 开 | 开 | 不开：cached-extend 步每 128 行多 165 ms，同配置 22.26 ms，越线 |
| 多流 | `SGLANG_NPU_USE_MULTI_STREAM` | 1 | 1 | |
| 其他开关 | `SGLANG_ENABLE_OVERLAP_PLAN_STREAM`；`SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT`；分发上限 256 | 不需要 | 开着 `FUSED_GMM`，没有单独消融 | 前两项加分发上限 256 合起来只多 1.0% 吞吐，TPOT 相同 |
| bounded replay | `--no-enable-decoder-swa-bounded-replay` | 关 | 关 | |
| L3（HiCache） | `--enable-hierarchical-cache --hicache-ratio 1.15 --hicache-io-backend kernel_ascend --hicache-mem-layout page_first --hicache-write-policy write_through --hicache-storage-backend file --hicache-storage-prefetch-policy wait_complete` | 不开 | 开 | 换入 117,888 token（每 rank 1.67 GB）用 0.8–1.0 s |

## 禁区清单

| 开关或改动 | 结论 | 原因 |
| --- | --- | --- |
| Engram 放设备 | 不要 | 每 die 多占 11 GB，抓图后只剩 1.93 GB，预热直接 OOM；用 CPU 卸载 |
| `PAGE8_INDEXER=1` | 不要 | CANN B066 缺少 `aclnnLightningIndexerV2Page8` 符号 |
| `TASK_QUEUE_ENABLE=2` | 不要 | 与图捕获冲突，抓图直接报错 |
| A3 上开元数据胶合图 | 不要 | 冻结 AICPU 的 tiling，接受长度跌到 1.0 |
| `kv_norm` 与 RoPE 的融合（实验 4A） | 回退 | 1 ULP 的 BF16 舍入让接受长度从 7.54 掉到 6.15 |
| 小矩阵 `wq_a`、`wkv`、`gate` 换 FRACTAL_NZ | 回退 | 微基准 0.98 倍，负收益；只对 `wo_b` 与 `lm_head` 做 |
| `DISPATCH_TOKENS=256` 配并发 480 或 512 | 不要 | TPOT 冲到 21–22 ms，越过 20 ms 红线 |
| `PD_MIN_BS=18` | 不要 | 首波连续 15 次 prefill，草稿接受率崩 |
| fused MoE 的 prefill 配每 rank 分块 ≥ 1,024（案例二） | 不要 | prefill 与 decode 共用 EP 缓冲，图捕获时 OOM；prefill 改 `alltoallv` |
| 每 rank 分块 4,096，prefill `alltoallv`、decode 图 bs 1 / 2 / 4（案例二） | 不要 | 第一步需要 4.7 GB 以上，图捕获后只剩 3.6–3.9 GB |
| 7/8 用 `--prefill-decode-interval 13` 配并发 ≥ 232（案例二） | 不要 | Mean TPOT 20.17 ms 起越线 |
| 5/6 用间隔 13 或 28（案例二） | 不要 | 21.37 ms（并发 184）；20.43–20.75 ms（并发 224–256），越线 |
| `SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER`、`SGLANG_OPT_DSV41_A3_PAGED_EXTEND_INDEXER` | 上游 #1577 之后失效 | 开关合并成了 `SGLANG_NPU_DSV41_PAGED_INDEXER`；旧名字不报错，只是不生效 |

这份清单只对两个案例各自的软硬件组合有效：案例一是 A3、CANN 9.2 B066、代码基线 `f7e3b1a191`；案例二是 A3、CANN 9.2 B064、代码基线 `3e74375bf4` 加补丁。换版本后先验证再引用。每条禁区在新的栈上都可能变成可用，每个可用开关在新版本上也可能是禁区，所以版本号要和清单一起记。

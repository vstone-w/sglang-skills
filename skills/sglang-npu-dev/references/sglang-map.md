# 从需求定位 SGLang 的责任模块

先按用户观察到的行为选入口，再沿生产者、边界、消费者、返回与清理路径找修改点。对照版本为 [d0c9021669 的源码树](https://github.com/vstone-w/sglang/tree/d0c9021669352aa564bdcbbc128072eb1eb680d6)。下表的 `srt/`、`kernels/` 等相对 `python/sglang/`。标注仓库根的目录单独定位。其他版本从目标分支重新搜索，尤其检查重构后被移动的类和注册表。按任务选行即可。

## 先辨认运行路径

**常规在线文本生成。** 在 Python SRT 上用一次真实请求核对下列路径。箭头表示数据流和所有权交接，部分跨进程、异步或经包装类分发。

1. `srt/entrypoints/http_server.py` 的 `/generate`，或 `srt/entrypoints/openai/serving_chat.py` 等协议适配器接收请求。进程内调用从 `entrypoints/engine.py` 的 `Engine.generate` 进入。核对输入如何归一化、谁设置默认值。
2. `TokenizerManager.generate_request` 负责输入准备和请求关联。追踪 `managers/io_struct.py` 中跨进程对象及 `_send_one_request`。查请求 ID、分词结果和取消消息如何传递。
3. `Scheduler` 收取请求，`get_next_batch_to_run` 决定本轮成员，`run_batch` 调度执行。区分排队、分块、命中、抢占、回填和空闲步。`ScheduleBatch` 的请求顺序会改变。
4. 按 worker 和模式追踪 `tp_worker.py`、`speculative/` 或其他实现。检查 `ForwardBatch.init_new`、`ModelRunner.forward`、图或 eager、模型及具体后端。区分构造期、每批、每层和每个 token 的工作。
5. 生成路径跟到 logits、采样或验证，再看 `Scheduler.process_batch_result` 和 `scheduler_components/`。核对输出行与请求、缓存提交、停止和资源回收。embedding、打分、预填充专用路径分别检查其实际结果类型。
6. 输出经 `output_streamer.py`、`output_sender.py` 等组件发送。按模式追到 `DetokenizerManager`、`TokenizerManager.handle_loop` 或直接返回 token 的路径。核对协议封装、增量、最终 usage 和断连处理。

**非默认入口。** 用 Router 时还有选路、重试与 worker 生命周期。离线 Engine 不要求 HTTP。Rust 服务、编码器、PD 分离、扩散模型有各自的请求与执行边界。先证明实际经过哪条链，再选择下方检查项。

## 模块职责与验收

### 接口、路由和请求处理

| 需求与定位 | 责任边界 | 最小对照 |
| --- | --- | --- |
| Python 客户端与前端 `lang/api.py`、`lang/ir.py`、`lang/interpreter.py`、`lang/backend/` | 前端表达调用语义，后端适配线协议。区分客户端默认值与服务端决策 | 同请求走前端和原始 API，比较序列化参数、异常和停止行为 |
| 网关 `sgl-router/src/{policies,workers,health,discovery,proxy}`（根） | 选 worker、健康和路由策略。实例内谁进批由 scheduler 决定 | worker 下线、超时、粘性路由、首字节前后故障。流式已输出时检查重复响应 |
| 原生、OpenAI 和其他协议 `srt/entrypoints/`、`api/v1/`、`proto/`（根） | 协议适配负责解析和响应格式，规范化后共享模型语义。变更 schema 追生成器和所有客户端 | 旧客户端、省略值、显式零值、非法值、流式与非流式、错误码 |
| Rust 服务与处理器 `rust/{sglang-server,sglang-processor,sglang-api-types,sglang-api-codegen}`（根） | 核对真实部署后端、类型生成源和 Python 兼容边界。不要手改生成文件 | 同一请求对照模板、特殊 token、媒体占位、响应和错误。运行对应 crate 与 parity 用例 |
| 分词、约束和输出 `srt/{tokenizer,parser,function_call,constrained}`、`managers/` | 分词与模板确定输入，语法限制候选，输出解析持有跨 chunk 状态。不要用文本后处理掩盖采样问题 | Unicode 拆分、停止串跨 chunk、多工具调用、空结果、取消时清理 |
| 多模态理解 `srt/multimodal/`、`managers/multimodal_processor.py`、`disaggregation/encoder/` | 媒体处理负责预处理、位置与对应关系，模型消费特征。核对本地与远端编码、缓存键和传输 | 混合文本与图片、图文顺序、音视频、损坏输入、变分辨率、重复媒体与取消 |

### 服务控制、调度与状态

| 需求与定位 | 责任边界 | 最小对照 |
| --- | --- | --- |
| 启动和配置 `launch_server.py`、`srt/{server_args.py,arg_groups,runtime_context.py,environ.py,platforms}` | 解析、规范化、能力判断、运行时只读配置分开。区分实例配置和进程环境 | CLI 与程序入口、缺省与显式值、冲突选项、无厂商包导入、实际生效值 |
| 请求与会话 `srt/managers/{req.py,io_struct.py,tokenizer_manager.py}`、`srt/session/` | 请求 ID 贯穿分词、IPC、调度和响应。会话状态不能靠批次下标持有 | 并发、会话续写、排队与运行中取消、重复结束、ID 复用 |
| 组批与公平性 `managers/{scheduler.py,schedule_batch.py,schedule_policies,scheduler_components}` | scheduler 管准入、顺序和预算，组件管理局部状态。检查 overlap 和异步完成顺序 | 短长混排、触发分块、抢占后恢复、缩批、空闲、饥饿与尾延迟 |
| KV 与前缀复用 `srt/mem_cache/{allocator,kv,layout,radix_cache.py,registry.py,unified_cache}` | 区分逻辑匹配、引用持有、物理页、分配归还与写入。布局描述存储事实 | 跨页、命中后分叉、重复释放、回收复用、空前缀，核对容量与峰值 |
| 分层缓存与卸载 `managers/cache_controller.py`、`mem_cache/{storage,memory_pool_host.py,l2_transfer.py}` | 管理传输完成、所有权转移和存储键。提交异步请求后仍需保护源数据 | 命中层次、驱逐与读取竞争、超时或取消、重试、并发释放与一致性 |
| PD 分离 `srt/disaggregation/{prefill.py,decode.py,transport,base,ascend}` | 分清角色协商、布局和传输实现，追双方的分配、完成确认与失败回收 | 与混部对照首 token、首步后 KV、不同分片、超时、重复回包与一端退出 |
| 推测解码 `srt/speculative/`、`srt/sampling/` | draft 提议，target 验证，按提交长度更新状态。分开计数候选、接受、额外 token 和验证轮 | 全拒绝、全接受、提前 EOS、上下文边界、缩批、回退。对照关闭投机与固定候选 |

表中 `managers/`、`mem_cache/`、`model_loader/`、`lora/`、`checkpoint_engine/` 和 `weight_sync/` 省略的父目录为 `srt/`。

### 模型、算子、通信与交付

| 需求与定位 | 责任边界 | 最小对照 |
| --- | --- | --- |
| 新增模型 `srt/{configs,models/registry.py,models,model_loader}` | 配置与注册选择架构，加载器解释权重，模型定义数学与前后依赖。先检查相近架构差异 | 权重名与分片、小输入参考、首步和后续步、不同模型共用组件 |
| 权重与适配器 `model_loader/`、`lora/`、`checkpoint_engine/`、`weight_sync/`、`srt/model_executor/model_runner_components/weight_updater.py` | 区分初始加载、适配器选择与在线权重更新。训练侧交付版本，服务侧核对所有 rank 切换时点及相关缓存 | 多适配器同批、卸载中请求、版本切换、部分 rank 失败、旧缓存与回退 |
| 注意力与量化 `srt/layers/{attention,quantization,linear.py,rotary_embedding}` | 统一数学契约，模型传逻辑参数，后端确定可用实现、格式与回退 | 参考实现、scale 方向与分组、异常 stride、不同长度、预填充和解码 |
| MoE 与分布式 `srt/{distributed,eplb,layers/moe,layers/cp,layers/dcp}` | 区分 top-k、分发、专家计算、合并和负载均衡。显式记录进程组及张量分片，通信实现不改变路由语义 | 单卡参考、TP/PP/DP/EP/CP 相关组合、空 rank、极端偏斜、重排后逆映射、集合通信顺序 |
| 编译与执行 `srt/{compilation,model_executor/runner,model_executor/runner_backend,hardware_backend}` | runner 管执行阶段与捕获键，后端管理静态缓冲和动态更新。检查编译、复用及 eager 回退 | 桶边界、动态批量、重复回放、地址稳定、编译次数与显存、退出清理 |
| 算子 `kernels/{ops,spec.py,registry.py,selector.py,fused_op.py}` 与外部库 | 定义一个契约，区分平台和实现选择。核对支持范围、依赖版本与可选导入 | 明确命中实现、参考输出、边界与别名、同步、端到端调用频率。见 [NPU 接入](repo-map.md) |
| 输出数值 `srt/{layers/logits_processor.py,layers/sampler.py,sampling,beam_search}` | 区分 logits、mask、采样分布、beam 父子映射、logprob 和最终编码 | 固定 logits 比较候选集、并列、全掩码、关键 token 概率、随机采样分布 |
| 图像与视频生成 `multimodal_gen/{configs,registry.py,runtime,test}` | 独立的流水线、组件加载、采样步、并行和后处理。查子项目规则及 `multimodal_gen/runtime/platforms/` | 固定初始噪声、分辨率和采样器，比较逐步 latent、输出质量、峰值显存和每步耗时 |
| 可观测性和性能 `srt/observability/`、`benchmark/`、根目录 `benchmark/` | 指标由掌握时间和状态的组件产生，核对分母、时钟、聚合与敏感字段 | 失败和取消计数、流式首包、指标开关开销、低基数标签、逐请求与汇总一致 |
| 打包与 CI 根目录 `docker/`、`scripts/`、`.github/workflows/`、`test/registered/` | 明确构建期和运行期依赖、发布顺序、测试发现和适用平台 | 干净安装、无可选库导入、最小启动、实际命中版本与对应测试套件 |

## 三个跨模块评审示例

**流式请求取消后仍占用资源。** 从客户端断连出发，按请求 ID 找网关、协议适配器、TokenizerManager、调度器的 abort 和最后一次资源归还。区分请求仍在排队、运行中和完成后消息迟到。先复用现有取消消息与释放流程。若只在转发层丢失取消，修改转发层，避免在执行器重复释放。用正常完成和断连竞争验证只结束一次、没有继续输出、资源回到基线。

**新增量化权重格式。** 找第一个解释 scale 或分组错误的消费者。若只是 checkpoint 键名不同，在加载映射处理。若物理编码不同，由量化描述与对应 kernel 解释，保持模型数学与调度不变。只有已有契约无法表示时才扩展接口。对比未分片和分片后的同一权重、尾组、旧格式、加载峰值和实际推理误差。

**MoE 并行出现长尾。** 串联同一步各 rank 的请求数、每个专家收到的 token、分发与合并的通信等待、算子时间。先固定路由单独测通信，再固定输入对照路由。如果空 rank 跳过了其他 rank 必经的集合通信，先恢复组内协议，再比较性能。不要用一个 rank 的最慢算子给全局吞吐归因。

在 [评审模板](../assets/change-plan.md) 中写下首个失效的模块、改动点、保持不动的层和失败时的恢复路径。

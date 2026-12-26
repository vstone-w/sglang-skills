# DSV4.1 开发实例

阅读主线代码时先确认版本。这里展示如何划分职责，复现实验参数见同目录的精度、性能与 profiling 文档。

## 案例一 · 把布局差异收敛到 KVLayout

以 [SGLang 的 d0c9021669](https://github.com/vstone-w/sglang/commit/d0c9021669352aa564bdcbbc128072eb1eb680d6) 为阅读坐标。具体文件位于 `python/sglang/srt/` 下。新分支上重新找同一职责的实现，避免照搬符号。

**问题。** 预算、建池和窗口分配都需要知道同一行占多少空间。旧的 `_request_window_config(layout, dtype)` 同时返回实现类、存储 dtype 和行字节。若再加一个平台字典维护行宽或新建一个仅用于 window 的布局类，新增量化格式时多个地方必须一起更新。

**不能直接复用什么。** 调用方传入的逻辑 dtype 不足以恢复物理行格式。以 `nope=448, rope=64` 为算例，逻辑头宽均为 512，BF16 为 1024 B，A5 V4.1 SWA FP8 包含 16 组双字节 scale，共 544 B，压缩 FP4 含 32 组双字节 scale，共 320 B。还须按对应布局对齐。把 512 当成行字节或全模型通用断言都会错。V4 的量化路径还可能由运行时决定。

**保留哪些边界。**

- `hardware_backend/npu/dsv4/dsv4_kv_layout.py` 的 `NPUDSV4KVLayout.resolve()` 处理代际、芯片和压缩角色。`kv_info(nope, rope)` 将模型维度转成 `KVRow`。行描述提供 dtype、每 token 字节、页字节和寻址信息。Layout 不依赖整个 ForwardBatch。
- `mem_cache/deepseek_v4_memory_pool.py` 的 `_window_kv_layout(request_window=True)` 说明本次需要请求窗口的行信息。普通池仍按原有默认值处理。NPU 子类覆写同一入口。若所有消费者将来都接受统一行描述，重新评估这个关键字是否仍必要。
- 基类的 `_request_window_memory_cls` 和 `RequestWindowMemory.window_cls` 决定用哪个实现。NPU 子类从 `spec.kv_layout.kv_dtype` 取存储类型，直接复用父类分配。避免再加 `_request_window_kwargs`、`NPUWindowKVLayout` 或用临时对象伪造布局。
- `dsv4_pool_configurator.py` 从 `_kv_info[ratio]` 取同一份行描述。检查 `RequestWindowSpec.nbytes` 中的 state、workspace、tags 与保留页。DSpark draft 可能读 V4 行，单独按实际层数、ring 和页计价。该基线保留 `max(父类预算, spec.nbytes + draft_bytes)`。要去掉上界，先逐项证明覆盖，避免遗漏 draft 或重复计价。
- 存储描述统一后继续审视行为。公共 `RequestWindow.buffer` 管理 direct、历史校验与 prepared 去重。NPU 只覆写历史搬运等差异。direct 原地写环与 staged 按掩码提交会改变 tags 和写回时序，不能仅凭相似代码删除。

**反向检查。** 若下一种格式只改字节布局，能否只改 Layout 和对应算子，预算、建池、controller 与模型都不需要再识别芯片？若仍要在三处同步增加 dtype 判断，差异没有真正收敛。

## 案例二 · 入图时按生命周期划分职责

BCG 捕获持久化地址与形状。每次 replay 先在主段和 tail 各自的 buffer 原地刷新。主段写完整压缩 KV，tail 只缩 Q，不能缩短 KV。每层输出要对应所属 source，不能靠最后写入的共享字段找回。按请求变化的有效长度和掩码不能固化为捕获时的 Python 常量。

- 以表宽为例，静态列数来自容量，逐行可见范围取决于 `seqused_k`、压缩余数、Q 边界和因果掩码。若 QSLI 用容量决定 UB 分支，先查算子能否复用有效长度。不要用限制模型最大上下文、每层建立图外切片或全局改 GPU 路径掩盖问题。
- 移除断点前列出其中每一项 Python 副作用、持久化地址、每轮必须变化的设备输入和图外读者。保留 DP 行布局，检查空闲卡、短 tail、scatter、SWA 写入和 DSpark 辅助输出。减少流只是性能假设，必须重新确认正确性。

## DSV4.1 容易遗漏的检查点

| 位置 | 检查内容 |
| --- | --- |
| 开关和模型角色 | 区分 target、draft、verify、PD 传输与混部。检查 CP 的实际切分、DP 空闲 rank、MoE 后端和图准入。开关可同时解析不代表同一批数据走图 |
| SWA | 追到 state、workspace、tags 和 commit。确认 direct 与 staged、有效槽和负哨兵、跨页和绕环、跳过行及空请求。输入只读行不能被 padding 回写 |
| 图内数据 | 核对每个 token 桶的 shape、地址、stride 和每轮有效长度。检查主段和 tail 的 positions 别名、写入位置、候选输出归属、掩码及切回主段。固定容量不能当成有效 KV 长度 |
| 低压缩比与投机 | C1/C2 的长度、余数、因果范围与候选块长度分别校验。区分 target 最终 KV 长度与 verify 前缀。对齐 GPU 语义前先对照同一版本的实际分支。避免顺带改动 Q norm 或全局多流 |
| 缩批和精度 | 同一个桶依次喂长、短、空、再长，跨桶检查恢复。先按请求与输出 token 对齐，再比前缀、位置、索引 K、候选、top-k、SWA、target logits 和 draft 辅助状态。不同批次路由和浮点并列也要记录 |

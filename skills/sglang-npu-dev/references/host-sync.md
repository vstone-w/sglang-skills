# 主机同步、数据搬运与图捕获

从一次请求确定代码运行在初始化、每批、每层还是每步。先定位主机为什么需要一个值，谁已经持有该值，最晚何时必须读取。把新增同步、原有同步调用频率变化和纯设备小算子分开记录。适用于调度、分配、采样、注意力、分布式、视觉预处理和扩散迭代等路径。

## 常见信号

| 代码 | 要确认的事实 |
| --- | --- |
| `.item()`、`int(t)`、`float(t)`、`bool(t)`、`if t.any()`、`assert t.all()` | 设备标量要先变成 Python 可见的值。有效 CPU 镜像上的标量读取不会因此等待设备 |
| `.cpu()`、`.to(device="cpu")`、`.tolist()`、打印或格式化张量 | 检查 D2H、主机等待和调用频率。普通 `.numpy()` 通常要求 CPU 张量，追前面的拷贝或强制转换 |
| `nonzero`、`x[mask]`、`masked_select`、`unique` | 输出大小可能依赖数据。查后端是否同步以获得大小。已知形状的 `shape`、`numel()` 和普通 view 通常只读元数据 |
| `stream.synchronize()`、`event.synchronize()`、设备同步 | 识别等待对象、已排队工作和依赖。区分主机阻塞与设备流间的 `wait_event` |
| Python 列表转设备张量、逐层建小 tensor、重复 cast、刷新静态缓冲 | 检查重复 H2D、分配、串行依赖和图地址要求。不要从函数名推断同步或删除必要写入 |

一处主机等待可能打断设备队列的连续提交，影响图捕获，并在下一次集合通信放大为跨 rank 等待。小 H2D 还可能排在大块缓存换入之后。用 trace 分别核对，不能用源码命中次数推算性能。

## 六种处理方法

1. **复用已有主机值。** 从 `ScheduleBatch` 到 `ForwardBatch` 检查 `seq_lens_cpu`、`extend_prefix_lens_cpu`、`extend_seq_lens_cpu`、`req_pool_indices_cpu`、`max_seq_len_host` 的来源。验证更新事件、请求顺序、缩批、投机和重放后新鲜度。容量提示只能用于定上界，不能代替每行实际长度。
2. **缺失时保留明确定义的回退。** `None` 不能替换成未刷新的非空图缓冲。优先保留设备侧计算。图外确需主机值时才走阻塞回退，明确触发条件，统计命中频率。图内需要动态值时设计设备输入或在图外准备。
3. **证明不需要再取消镜像。** 对照 `layers/attention/base_attn_backend.py` 的 `needs_cpu_seq_lens` 与 `managers/overlap_utils.py` 的 `decide_needs_cpu_seq_lens`、`resolve_seq_lens_cpu`。追踪所有子后端、草稿模型、混合路径及 `seq_lens_sum` 读者。核实 `SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS` 在本版本的实际生效条件。某个后端仍需主机长度时不能全局关闭。
4. **把不变工作移出循环。** 初始化后稳定的格式、芯片能力、头数和后端选择可提前确定。依赖设备绑定的查询在绑定后执行。不能把当前批的有效长度、媒体尺寸或请求角色冻结到下一轮。
5. **把选择留在设备。** 元素选择用等价的 `torch.where`，保持条件的标量或逐元素语义，确认两侧都能安全计算。压紧参考 `npu/attention/ascend_dsv4_backend.py` 的 `_stable_compact_1d`，预分配输出并携带有效掩码。等差序列可在设备 `arange` 生成。空 rank 先查批次模式与现有元数据，保留必要通信。
6. **真正需要搬运时明确依赖。** 优先复用现有传输流、事件与 pinned 缓冲。生产者完成后发起拷贝，消费者在首次读取前确认结束，完成前不得覆盖或释放存储。`non_blocking=True` 本身不保证重叠。查 `async_d2h_copy_worker.py`、`cuda_graph_buffer_registry.py` 和 `memory_pool_npu.py` 的分组与分块拷贝。避免每层创建流。

## 怎么判定一处命中

在 [补丁扫描](shared-code-review.md) 之外也检查已有路径。例如在 SGLang 仓库中执行下列命令，将 `FILE` 设为要复核的源码相对路径。

```bash
git grep -nE '\.(item|cpu|tolist|numpy|nonzero|synchronize)\(|\.to\(.*cpu|masked_select|torch\.unique' -- "$FILE"
```

- 查调用者与触发频率。初始化、预热、调试断言、释放、换出和统计也需确认是否进入热路径或图捕获。保留必要同步时注明等的是谁以及为什么不能推迟。
- 定位同一步 CPU 发射空隙、拷贝方向、事件依赖、设备空闲和其他 rank 的等待。核对图实际执行与回退，尤其是 `model_executor/runner/metadata_glue_graph.py`。启动成功和输出正确都不足以证明每轮在重放。
- 保持张量地址、写后读顺序和每个捕获键下的分支有效。对照图内外、镜像有无、长短切换、空批、错误和重复复用。复测时分离无采样的性能数据和 [profiling 证据](profiling.md)。

## 实例 · 分页分配和注意力元数据

[历史 PR #4](https://github.com/vstone-w/sglang-skills/pull/4) 中的 Ascend/sglang #1559 对应提交 `db8738cf74`。在含有该提交的仓库中复查原补丁。

```bash
git diff db8738cf74^ db8738cf74 | python3 "$SKILL/scripts/check_npu_patch.py"
```

`allocator_npu.py` 的 `alloc_extend` 优先用主机的序列和前缀长度计算新页数。缺镜像时才取设备标量。零页跳过切片、限制 JIT 特化范围解决的是另两类开销。`attention/ascend_backend.py` 改用 CPU 最大长度，按页步长切块表，优先复用 extend 长度列表，decode 序列直接在设备生成。

这笔补丁只改两个 NPU 文件。扫描器标出三处 SYNC，分别是缺少镜像时的 `.item()`、有效 CPU 镜像上的 `.max().item()`、缺少主机列表时的 `.cpu().int()`。应继续测两条回退是否频繁触发，不能把三个命中直接报告成每步三次同步。

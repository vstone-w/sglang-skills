# 主机同步：哪些调用会等设备、怎样避开、怎样排查

基线：Ascend/sglang `release/20261215` @ `f009ce9`。行号会漂，以路径和符号为准。

## 一、哪些写法会让主机等设备

### 显式同步

| 写法 | 为什么同步 | 备注 |
| --- | --- | --- |
| `tensor.item()` | 把设备上的一个标量取回主机 | 作用在主机张量上不触发同步，如 `forward_batch.seq_lens_cpu.max().item()` |
| `tensor.cpu()`、`tensor.to("cpu")` | 设备到主机拷贝，可分页内存的拷贝要等队列排空并阻塞到拷贝完成 | — |
| `tensor.tolist()`、`tensor.numpy()` | 内部先做设备到主机拷贝 | — |
| `tensor.nonzero()`、`torch.nonzero` | 输出形状取决于数据，必须先回到主机 | — |
| `stream.synchronize()`、`event.synchronize()`、`torch.npu.synchronize()` | 显式等待 | 私有流上的 `synchronize()` 只等那条流，见第四节 |
| `bool(tensor)`、`float(tensor)`、`int(tensor)`、`if tensor:` | 隐式调用 `.item()` | 单元素张量才会走到这里 |
| `print(tensor)`、日志里直接放设备张量 | 取值才能格式化 | — |

### 隐式同步

- 布尔掩码索引 `x[mask]`：输出形状依赖数据，紧接着的 `.numel()`、切片、`.view` 都要回到主机。`ascend_dsv4_backend.py` 的注释写明这一点，并用静态形状的 `_stable_compact_1d` 代替（输出缓冲按上界预分配，尾部填零）。
- `torch.unique`、`torch.masked_select`、依赖数据的 `reshape` / `cat` 后再读形状。
- 在 Python 里比较设备上的值再分支：`if seq_lens.max() > n:`。
- 非 `debug_mode` 下的 `assert torch.all(...)`。`allocator_npu.py` 把这类断言放在 `if self.debug_mode:` 里。

`check_npu_patch.py` 的 SYNC 规则只认上表前五种写法；隐式同步靠读代码。

## 二、为什么在昇腾上格外贵

1. **排空异步队列。** 一次可分页的设备到主机拷贝，要等流上已排队的任务全部完成。`hardware_backend/npu/dsv4/dsv4_common_hooks.py` 在镜像缺失的路径上没有用 `seq_lens.cpu()` 兜底，注释给出的原因就是它“会排空整条异步任务队列，造成每步的 StreamSynchronize 气泡”。
2. **图捕获期间非法。** 捕获图时主机同步会直接失败，或让 glue 图被静默关掉、退回 eager：`model_executor/runner/metadata_glue_graph.py` 的模块注释写道“任何捕获失败（例如后端在其准备阶段同步或读主机值）会永久禁用 glue 图并退回 eager”，并且“失败是静默的：捕获成功、输出正确，只是接受长度塌缩”。`ascend_dsv4_backend.py` 里对应的写法是判空 rank 用 `forward_batch.forward_mode.is_idle()`，注释说“不用 `.item()`，因为捕获期间主机同步非法”。
3. **DP attention 放大。** 各 DP rank 同步推进，一个 rank 的气泡让所有 rank 一起等。`decode-perf-tuning` 技能里 prefill 轮次与 DP 等待的账算的就是这件事。
4. **小的主机到设备拷贝也有代价。** `model_executor/forward_batch_info.py` 的注释提到，pinned 的主机到设备拷贝会排在拷贝引擎上、落在批量传输（如主机 KV 换回）后面，拖住当前 forward。那里用内核写入元数据来规避的开关只对 CUDA 生效；NPU 上仍走 pinned 拷贝，所以每步少传几个主机列表同样是收益。

## 三、六种手法

### 1. 读现成的主机镜像

`ForwardBatch`（`model_executor/forward_batch_info.py`）从 `ScheduleBatch` 借来的主机元数据：

| 字段 | 类型 | 何时有 |
| --- | --- | --- |
| `seq_lens_cpu` | `torch.Tensor`，`[b]` | 调度器维护；后端声明 `needs_cpu_seq_lens = False` 时为 `None` |
| `req_pool_indices_cpu` | `torch.Tensor` | 非投机的 extend 才保证最新；投机模式用设备槽位 |
| `extend_prefix_lens_cpu`、`extend_seq_lens_cpu` | `List[int]` | 主机列表走 H2D 的主路径；直接给设备张量的 `gpu_only` 路径不设 |
| `max_seq_len_host` | `int` | 调度器发布的主机提示，镜像缺失时用它定上界 |

后端自己也有镜像：`ascend_backend.py` 的 `ForwardMetadata` 带 `extend_seq_lens_cpu_int`、`seq_lens_cpu_int`、`seq_lens_cpu_list`，注释写明是给主机侧的 padding 裁剪和 FIA 的 Host 长度用的。

要读的值没有镜像时，先想能不能让调度器或调用方多传一个主机值，再想设备侧选择，最后才是读设备。

### 2. 镜像缺失就显式回退

镜像是可选的。读镜像的代码要处理 `None`，回退分支里才允许读设备：

```python
# allocator_npu.py, alloc_extend
if seq_lens_cpu is not None and prefix_lens_cpu is not None:
    num_new_pages_item = get_num_new_pages(seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu)
else:
    num_new_pages_tensor = (...).sum()
    num_new_pages_item = num_new_pages_tensor.item()      # 回退，保留
```

回退分支要写注释说明它什么时候会被走到。镜像缺失的传播也要保持：`decode_cuda_graph_runner.py` 在重建 `ForwardBatch` 时写的是 `seq_lens_cpu=None if forward_batch.seq_lens_cpu is None else buffers.seq_lens_cpu[:bs]`，注释解释“过期的非 None 张量会骗过所有 None 判断”。

### 3. 不需要镜像就声明不要

注意力后端基类（`layers/attention/base_attn_backend.py`）有 `needs_cpu_seq_lens: bool = True`，注释是“只有当这个后端从不读 `seq_lens_cpu` / `seq_lens_sum` 时才退出”。调度器在 `Scheduler.init_overlap` 时通过 `decide_needs_cpu_seq_lens` 汇总各后端的声明，然后在 `overlap_utils.py` 的 `resolve_seq_lens_cpu` 里：

- 声明为 False：`batch.seq_lens_cpu = None`、`batch.seq_lens_sum = None`，整段 D2H 不做；
- 声明为 True 且私有流可用：私有流等发布事件，拷进静态 pinned 缓冲，只 `synchronize()` 那条私有流；
- 私有流不可用：`batch.seq_lens.cpu()`，阻塞回退。

NPU 侧的开关是 `SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS`（默认 True）。`ascend_backend.py` 在 `__init__` 里读它：设为 0 时，若后端里有吃主机长度的路径（`use_fia` 且不是 QFA / FlashMLA / paged MTP），会打警告并保留镜像；否则 `self.needs_cpu_seq_lens = False`。混合后端取各子后端的“或”（同文件投机包装类）。

写一个新的后端或改现有后端时，问一句：它读不读 `seq_lens_cpu`？不读就声明，让调度器省掉每步的拷贝。

### 4. 构造期算好

每层、每步都相同的判断，放进 `__init__`：

- `layers/engram.py`：`self._use_a3_fused_gate = False`，随后 `if is_npu() and envs.SGLANG_NPU_A3_FUSED_ENGRAM_GATE.get(): ... = is_dsv41_a3(config)`。字段恒有，forward 里是一个普通布尔。
- `models/deepseek_v4.py`：`self._dsv41_a3 = _is_npu and is_dsv41_a3(config)`。
- 架构查询本身带 `lru_cache`：`is_npu_arch22()`、`is_npu_arch35()`、`is_ascend_910c()`，调用处不必自己缓存。
- `ascend_backend.py` 在 `__init__` 里决定 `use_quant_flash_attn`、`use_fia`、`use_flash_mla`、`use_paged_mtp`、头数 padding 等，`init_forward_metadata` 只读结果。

### 5. 设备侧选择

不让 Python 看到依赖数据的值：

| 要做的事 | 同步写法 | 设备侧写法 |
| --- | --- | --- |
| 按条件选值 | `if mask.any(): x = a else b` | `torch.where(cond, a, b)`（`ascend_dsv4_backend.py`、`dsv4_memory_pool.py` 的“把 -1 行映射到 sink 并清零载荷，不同步主机”） |
| 压紧有效行 | `x[mask]` | `_stable_compact_1d(dst, values, mask)`，输出定长 |
| 等差序列 | `[i * k for i in range(bs)]` 再上传 | `torch.arange(1, bs + 1, device=...)`（`ascend_backend.py` 的 `actual_seq_lengths_q`） |
| 空步、空 rank | 取 `bs = tensor.item()` 再比较 | `forward_batch.forward_mode.is_idle()`、`x.shape[0] == 0` |
| 分页上界 | 读设备上的最大长度 | 调度器发布的 `max_seq_len_host`，或按上界多分配（`forward_batch_info.py` 注释：gpu_only 批次让 `seq_lens_sum` 保持 None，由注意力后端按上界多分配） |

### 6. 异步拷贝与图内约束

- 私有 D2H 流 + 事件 + 固定 pinned 缓冲：`overlap_utils.py` 的 `fwd_prepare_d2h_stream`、`new_seq_lens_cpu_pinned`。要点是不在调度流上同步。
- 专用线程做阻塞拷贝：`managers/async_d2h_copy_worker.py` 的 `AsyncD2HCopyWorker`、`HostCopyDone`；它的流是私有的，注释说明共用流上的 `synchronize()` 会连带等掉调用方之后排进去的工作。
- 批量拷贝进图缓冲：`model_executor/cuda_graph_buffer_registry.py` 的 `_grouped_foreach_copy_`。
- 大块传输分块：`memory_pool_npu.py` 的 `_chunk_copy_npu_to_cpu`，配合 `non_blocking=True`。
- 图捕获与 replay：元数据刷新只做 `copy_` / `fill_` 到静态缓冲（`ascend_backend.py` 的 `_apply_cuda_graph_metadata`，捕获和 replay 共用）；replay 时不分配；每个 replay key 下 Python 可见的分支恒定；每个 replay 在主机上算的值绝不能进 glue 图。
- 流和缓冲的创建放在初始化或预热阶段，不在捕获中做。

## 四、同步合法的位置

- 初始化、预热、图捕获之前（`init_backend`、`__init__`、warmup）。
- `if self.debug_mode:` 包着的断言。
- 释放、换出、统计这类不是每步都走的路径（`allocator_npu.py` 的 `free` 里有 `free_index.cpu()`）。
- 调度器两步之间打日志、算指标；上游 `debug-distributed-hang` 技能建议日志只打已经在主机上的值。
- 带注释的阻塞回退（私有流不可用、镜像不可用）。

保留的每一处，在旁边写清楚它为什么不同步在热路径上，或者为什么必须同步。

## 五、排查步骤

1. **列出来。** 跑 `check_npu_patch.py` 看新增行；要看存量代码，对目标文件 grep：

   ```bash
   grep -n -E '\.(item|cpu|tolist|numpy|nonzero|synchronize)\(|\.to\("cpu"' <file>
   ```

   逐条判断它作用在主机张量还是设备张量上，以及这段代码是不是每步都走。
2. **看它所在的函数被谁每步调用。** `init_forward_metadata*`、`forward`、`alloc_decode`、图 replay 路径是热路径；`__init__`、`free`、卸载不是。
3. **看注释。** NPU 目录里很多同步点旁边已经写了原因（“避免阻塞的 D2H”“捕获期间主机同步非法”）。改之前先读懂它保护的是什么。
4. **量。** 单个算子用 `msprof op python3 test_xxx.py`；整步的气泡用 sglang 的 profiler 抓 trace，看主机侧的等待是否贴着某个 D2H。方法见 `docs/docs/hardware-platforms/ascend-npus/` 下的性能测试与算子优化文档，以及 `decode-perf-tuning` 技能。
5. **DP 场景看所有 rank。** 一个 rank 多出的同步会表现为全体等待；对比各 rank 的步时间。
6. **图捕获场景看启动日志。** glue 图被静默关闭不会有报错，只能从日志里确认它仍然在跑。

## 六、范例：#1559 逐行看

提交 `db8738cf74`，标题“avoid host sync in paged allocator and attention metadata”，两个文件都在 `hardware_backend/npu/` 下。

`allocator_npu.py`，`alloc_extend`：

- 改前无条件 `num_new_pages_tensor = (...).sum(); num_new_pages_tensor.item()`——每条 extend 序列都要等设备。
- 改后先看镜像：`seq_lens_cpu` 和 `prefix_lens_cpu` 都在，就用 `get_num_new_pages(...)` 在主机上算；否则走原来的 `.item()` 回退。
- 顺手把 JIT 的 `max_num_extend_tokens` 下限固定为 2048（`_ALLOC_EXTEND_MIN_JIT_BOUND`），序列长度变化不再每次触发新的特化；`num_new_pages_item == 0` 时不再切 `free_pages`。这两处不是同步问题，是主机侧的固定开销。
- `alloc_decode` 同理，页数从 `seq_lens_cpu` 算，设备上的 `cumsum`、`clamp` 保留。

`ascend_backend.py`，`init_forward_metadata`：

- `seq_lens.max()` 换成 `int(forward_batch.seq_lens_cpu.max().item())`。看着像同步，其实 `seq_lens_cpu` 在主机上，这一步不碰设备。
- block table 直接按页步长切片 `req_to_token[req_pool_indices, :seq_lens_max:page_size] // page_size`，不再先把 `[:seq_lens_max]` 整段取出来。
- `extend_seq_lens_cpu_int` 优先 `torch.as_tensor(forward_batch.extend_seq_lens_cpu, device="cpu")`，只有主机列表不存在时才 `forward_batch.extend_seq_lens.cpu().int()`。
- decode 的 `actual_seq_lengths_q` 用 `torch.arange` 在设备上生成，不再从 Python 列表上传。

自检脚本在这个提交上报 3 处 SYNC：分配器的回退 `.item()`、注意力的 `seq_lens_cpu.max().item()`、`extend_seq_lens.cpu().int()` 回退。三处都该保留，这就是“命中不等于违规”的样子。

## 七、评审时逐条问

- 这个 `.item()` / `.cpu()` 作用在主机张量还是设备张量上？
- 它所在的函数每步都走吗？图捕获时会走到吗？
- 镜像存在吗？存在为什么不用？不存在是谁声明的，回退分支写清了吗？
- 这个判断每步的结果都一样吗？一样就挪到 `__init__`。
- 输出形状依赖数据吗？依赖就改成定长输出加掩码。
- 保留的同步，注释写清原因了吗？

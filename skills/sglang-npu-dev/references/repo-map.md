# Ascend 接入与平台接口

结合 [SGLang 模块地图](sglang-map.md) 确认语义归属后，再定位 NPU 实现。这里整合了 [历史规范 PR #4](https://github.com/vstone-w/sglang-skills/pull/4) 中基于 Ascend/sglang `release/20261215` 的经验。[原始接口清单](https://github.com/vstone-w/sglang-skills/blob/9883fe904856d4b0b12e73e32e131ce7396b8a29/skills/sglang-npu-code-conventions/references/repo-map.md) 对应 `f009ce9`。下面用 [d0c9021669](https://github.com/vstone-w/sglang/tree/d0c9021669352aa564bdcbbc128072eb1eb680d6/python/sglang) 对照。路径以 `python/sglang/` 为起点。

## 先确认现有扩展点实际可达

| 层 | 职责与入口 | 选择依据 |
| --- | --- | --- |
| 平台 | `srt/platforms/{__init__,interface,device_mixin,npu}.py`。`SRTPlatform` 提供工厂和生命周期钩子，`PlatformCapabilities` 声明公共代码需要的能力 | 多个后端有同一问题时先找现有能力或钩子。保留基类默认值和已有实现 |
| NPU 后端 | `srt/hardware_backend/npu/`。由注册表、工厂或现有设备入口延迟选择 | 设备特有的布局、注意力实现、图、通信及模型专属优化留在后端 |
| 算子入口 | `kernels/ops/<group>/`、`KernelSpec`、`BaseFusedOp` | 相同数学和副作用契约共用一个调度入口，按需求选择平台或实现 |
| 独立算子库 | [sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) 等。核实包版本和实装算子 | 依赖独立编译和发布的 Ascend C 或 Triton 实现按对应仓库流程接入 |

在目标仓库运行下面的查找。对每个候选入口核对定义、平台覆写、实际消费者、分支条件和返回值。没有覆写时可能继承了可用默认行为，也可能调用者根本绕过了工厂。

```bash
git rev-parse HEAD
git grep -nE 'class (SRTPlatform|PlatformCapabilities|NPUSRTPlatform)|def get_.*_cls' -- python/sglang/srt/platforms
git grep -nE 'current_platform\.|get_platform\(\)|_build_ascend_' -- python/sglang/srt
git grep -nE 'register_attention_backend|register_radix_cache_backend|register_kernel\(|forward_(torch_)?npu' -- python/sglang
```

**两个容易混淆的接口。** 对照版本中 `srt/platforms` 的 `current_platform` 是惰性解析的平台对象，`current_platform.is_npu()` 是方法。`srt/runtime_context.py` 的 `get_platform()` 返回 `PlatformContext`，`get_platform().is_npu` 是属性。依模块已有依赖使用，避免把方法本身当成布尔值。核对设备探测发生在什么进程、何时允许初始化运行时。

## 工厂与调用方

在对照版本的 `platforms/interface.py` 查看签名和默认行为。`platforms/npu.py` 为 NPU 声明 `supports_triton` 与 `graph_capture`。另查 `piecewise_graph`、`hicache_device_kernels`、`supports_pynccl` 等字段。单个能力无法证明每个算子、图模式、模型、dtype 或芯片都受支持。

| 搜索符号 | 继续追到的模块与问题 |
| --- | --- |
| `get_default_attention_backend`、`register_attention_backend` | `srt/layers/attention/attention_registry.py` 和 `npu/attention/`。NPU 平台默认名 `ascend`，再查参数覆盖、混合后端和模型特例 |
| `get_graph_runner_cls`、`get_full_graph_backend_cls`、`get_breakable_graph_backend_cls` | `model_executor/model_runner_components/cuda_graph_setup.py`、`runner_backend/` 和 `npu/graph_runner/`。按 phase 检查解析优先级和真实 replay |
| `get_compile_backend`、`get_piecewise_backend_cls` | `compilation/` 和 `npu/compile_backend.py`。确认是否要求编译、设备依赖及不支持时的回退 |
| `get_kv_pool_cls(kind=...)`、`get_paged_allocator_cls` | `mem_cache/kv_cache_configurator.py`、`mem_cache/allocator/`。确认池种类、返回类型、分配器和专用构造分支 |
| `get_moe_expert_executor_cls`、`get_quantization_config` | `layers/moe/`、`layers/quantization/` 及 `npu/{moe,quantization}/`。区分权重格式、专家执行与通信 |
| `get_speculative_worker_cls`、`get_speculative_graph_runner_cls`、`get_speculative_cache_locs_fn` | `speculative/`。区分算法选择、draft、verify、位置计算和缓存提交 |
| `supports_speculative_algorithm`、`supports_speculative_draft_attention_backend`、`supports_kv_cache_dtype`、`support_mamba_cache_extra_buffer` | 检查参数归一化、校验和实际后端支持。确认是否只服务树外平台 |
| `apply_server_args_defaults`、`init_backend`、`post_load_model`、`on_destroy_model_parallel` | 依次查配置、worker 初始化、权重加载后处理和通信资源清理。NPU 销毁钩子按需导入 MegaMoE 清理函数 |
| `get_dsv4_model_ops`、`get_dispatch_key_name` | 前者连接 `layers/engram.py`、`models/deepseek_v4_dspark.py` 等和 `npu/dsv4/model_ops.py`。后者提供分发键，另查算子对树内和插件平台的选择顺序 |

上表用 `npu/` 指代 `srt/hardware_backend/npu/`。其他 SRT 模块省略 `srt/` 前缀。

**实际反例。** `get_kv_pool_cls` 存在，但配置器中也有 `_build_ascend_*` 专用路径。必须先看目标池是否进入 `_resolve_kv_pool_class`。旧资料中的 `request_window_nbytes` 在对照版本的 `SRTPlatform` 中不存在。该版本从 `npu/dsv4/dsv4_pool_configurator.py` 查预算、`_kv_info` 和 `RequestWindowSpec`。具体取舍见 [KVLayout 案例](case-dsv41.md)。不要为迁移一张表把旧钩子装回主线。

## 后端实现与能力判断

- 注意力和元数据查 `attention/ascend_backend.py` 及模型后端。图捕获、回放和 ViT 专用路径查 `graph_runner/`。内存查 `allocator_npu.py`、`memory_pool_npu.py` 和具体布局。通信查 `collectives.py`、`eplb.py`、`disaggregation.py`。模型专属计算查 `modules/` 或已有模型子包。通用模型保留数学语义与依赖顺序。
- 同一能力优先复用 `hardware_backend/npu/utils.py`。对照版本中 `is_npu_arch22()` 包含 A2 和 A3，`is_npu_arch35()` 判断架构 35，内部先检查设备。避免在外层重复判断或从架构编号大小推断支持。`is_ascend_950()` 之类依赖设备的查询需先查初始化时序。
- 历史分支有 `is_ascend_910c()`、`is_dsv41_a3(config)`，对照版本没有这两个定义。只给 A3 的实现要核对目标版本如何准确区分 A2 和 A3。不能从单一机型的实测推出其他型号都不支持。芯片、模型约束和数据条件分别查证。
- 运行时条件包含 dtype、stride、对齐、长度、别名、分片和图模式。稳定条件在正确的初始化阶段求值，请求相关条件每批检查。已支持输入走安全回退，违反必需契约的调用按原语义报错。

## 算子选择与发版

1. 查 `kernels/{spec,registry,selector,fused_op}.py` 和同组已有入口。例子是 `kernels/ops/gemm/__init__.py` 登记的 `npu_w8a8_block_fp8_linear`。`KernelSpec` 的后端、目标与能力约束共同决定候选。可在注册时只提供目标路径，避免其他平台导入厂商依赖。
2. 区分 `BaseFusedOp.forward_npu` 的平台方法与 `forward_torch_npu` 的实现方法。后者对应 `KernelBackend.TORCH_NPU`。检查 `CapabilityRequirement.NPU`、优先级及强制选择路径。已有注册入口能覆盖时不新增模型级分发或第二套注册表。
3. 接入外部库前核对已有 `torch.ops.npu`、`sgl_kernel_npu` 接口、版本和输入约束。需要独立发布时分别跟踪算子实现与测试、库发版、SGLang 依赖更新与调用三个环节。按实际仓库流程拆 PR，确认 wheel、容器与运行时加载的是同一兼容版本。
4. 参考目标分支的 `docs/docs/hardware-platforms/ascend-npus/development/` 和算子库自己的构建规范。覆盖缺少可选库、旧版本、自动选择、强制路径、回退、精度和真实性能，记录真实调用证据。

公共代码的判断顺序、开关、测试和补丁扫描见 [公共代码评审](shared-code-review.md)。

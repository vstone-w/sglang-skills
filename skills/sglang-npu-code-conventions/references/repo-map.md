# 代码地图：NPU 代码放在哪、公共代码从哪接进来

基线：Ascend/sglang `release/20261215` @ `f009ce9`。行号会漂，以路径和符号为准。

## 一、目录总览

```
python/sglang/
├── srt/
│   ├── platforms/                      # 第一层：平台抽象
│   │   ├── __init__.py                 #   current_platform 惰性单例、平台探测顺序
│   │   ├── interface.py                #   SRTPlatform（工厂与钩子）、PlatformCapabilities
│   │   ├── device_mixin.py             #   DeviceMixin.is_npu() 等设备谓词
│   │   └── npu.py                      #   NPUSRTPlatform
│   └── hardware_backend/
│       ├── cpu/ gpu/ mlu/ mlx/ mps/ musa/ sail/ xpu/
│       └── npu/                        # 第二层：NPU 后端实现（84 个文件）
│           ├── attention/              #   注意力后端、分页索引器、DCP
│           ├── graph_runner/           #   图后端、ViT 图 runner
│           ├── moe/  quantization/     #   MoE、量化
│           ├── modules/                #   模型专属的 NPU 片段与多模态预处理
│           ├── dsv4/                   #   DeepSeek-V4.1 的池、分配器、布局、钩子
│           ├── sparsity_driven_kv_offload/
│           ├── batch_invariant_ops/  jpeg/
│           ├── allocator_npu.py  memory_pool_npu.py  utils.py
│           ├── compile_backend.py  eplb.py  disaggregation.py  kv_capability.py ...
│           └── __init__.py             #   只有 get_torch_npu()：可用时才加载 torch_npu
├── kernels/                            # 第三层：可调用算子
│   ├── spec.py  registry.py  selector.py  fused_op.py
│   └── ops/<group>/                    #   20 个算子组，KernelSpec 在各组 __init__.py 登记
└── （第四层在仓库外）sgl-kernel-npu：Ascend C 与 Triton 算子，独立发版

test/
├── registered/unit/npu/<subsystem>/    # NPU 单测：attention/ graph_runner/ moe/ quantization/ mem_cache/ ...
└── registered/npu/                     # NPU 端到端：llm_models/ vlm_models/ basic_function/ performance/ ...
```

`hardware_backend/` 根目录没有 `__init__.py`；它只是一个容器，各平台目录彼此不导入。

## 二、第一层：平台抽象 `srt/platforms/`

### `current_platform`

`from sglang.srt.platforms import current_platform`，首次访问时由 `_resolve_platform()` 选定：`SGLANG_PLATFORM` 环境变量指定树外插件，否则按 CPU → SAIL → CUDA → NPU → ROCm → XPU → MUSA → MPS → MLU 的顺序探测。NPU 的探测条件是 `hasattr(torch, "npu") and torch.npu.is_available()`。业务代码用 `current_platform.is_npu()`、`current_platform.get_*()`、`current_platform.capabilities.*`。

### `PlatformCapabilities`（`interface.py`）

冻结的 `msgspec.Struct`，每个字段的默认值都是保守答案。公共代码在构造任何东西之前读它，选一条平台走得通的路。

| 字段 | 含义 | 默认 | NPU 平台 |
| --- | --- | --- | --- |
| `supports_triton` | Triton 内核能否在该设备上启动；为 False 时核心用 torch 原生分配器和写入器 | False | True |
| `graph_capture` | decode 图 runner 是否运行 | False | True |
| `piecewise_graph` | prefill 的分段编译后端是否运行 | False | 未设（False） |
| `hicache_device_kernels` | `sgl_kernel` 的 HiCache 传输/回写内核是否可用；否则主机池跳过暂存缓冲 | False | 未设 |
| `supports_pynccl` | 模型并行组是否创建 PyNccl 通信器 | False | 未设 |

要表达一个新的硬件差异时，在这里加字段：写“能做什么”，不写平台名。

### `SRTPlatform` 钩子（`interface.py`）

| 钩子 | 返回 | 公共代码里的消费方 | `NPUSRTPlatform` 是否覆写 |
| --- | --- | --- | --- |
| `get_default_attention_backend()` | 默认注意力后端名 | 注意力后端注册表 | 是，`"ascend"` |
| `get_dispatch_key_name()` | `BaseFusedOp` 选择的 `forward_<key>` | `kernels/fused_op.py` | 是，`"npu"` |
| `get_graph_runner_cls()` | 图 runner 类，`None` 表示用树内默认 | `model_executor/cuda_graph_setup.py` | 否 |
| `get_full_graph_backend_cls()` / `get_breakable_graph_backend_cls(phase)` | 图后端类 | runner 后端解析 | 否 |
| `get_kv_pool_cls(*, kind)` | KV 池类（须是树内对应池的子类） | `mem_cache/kv_cache_configurator.py` 的 `_resolve_kv_pool_class` | 否 |
| `get_paged_allocator_cls()` | 分页分配器类 | `mem_cache/allocator/swa.py`、`hisparse.py` | 否 |
| `get_compile_backend(mode)` / `get_piecewise_backend_cls()` | 编译后端 | `utils/device.py` 的 `get_compiler_backend()` | 否 |
| `get_moe_expert_executor_cls(context)` | MoE 专家执行器类 | `layers/moe/ep_moe/layer.py` | 否 |
| `get_quantization_config(name)` | 平台专属量化配置 | 量化方法解析 | 否 |
| `get_speculative_worker_cls(algorithm)` / `get_speculative_graph_runner_cls(algorithm, phase)` / `get_speculative_cache_locs_fn()` | 投机解码的 worker、图 runner、KV 位置函数 | `speculative/` | 否 |
| `request_window_nbytes(**kwargs)` | 请求窗口的精确字节数 | `model_executor/pool_configurator.py` | 是，惰性导入 `npu/dsv4/npu_request_window.py` |
| `supports_speculative_algorithm(algorithm)`、`supports_speculative_draft_attention_backend(algorithm, backend)`、`supports_kv_cache_dtype(dtype)`、`support_mamba_cache_extra_buffer()` | 四个能力答复，默认都是 False | 投机解码与 KV dtype 校验 | 否 |
| `init_backend()` | 每个 worker 一次性初始化 | 启动流程 | 否（初始化走 `hardware_backend/npu/utils.py` 的 `init_npu_backend()`，由 `distributed/bootstrap.py` 和 `model_runner.py` 在设备判断后调用） |
| `post_load_model(model)` | 权重加载后调整模型、换量化方法、装 forward hook | 模型加载完成处 | 否 |
| `apply_server_args_defaults(server_args)` | 平台默认参数 | 参数解析后 | 否（走 `arg_groups/platform_hook.py` 的 `handle_npu_backends`） |
| `on_destroy_model_parallel()` | 通信组销毁前释放平台资源 | 销毁流程 | 是，惰性导入 `npu/moe/mega_moe.destroy_mega_moe_buffers` |

读法：右边“否”的行就是现状里仍由公共代码的 `_is_npu` 分支代劳的子系统。新代码优先把差异接到这些钩子上；把旧分支迁过来是另一项工作，单独成 PR。

## 三、第二层：NPU 后端 `srt/hardware_backend/npu/`

| 位置 | 内容 | 改动时的注意点 |
| --- | --- | --- |
| `attention/ascend_backend.py` | `AscendAttnBackend`：MLA/MHA 的 decode、extend、投机元数据；`ForwardMetadata` 同时携带设备张量和 CPU 镜像 | `needs_cpu_seq_lens` 的设置；图捕获与 replay 共用 `_apply_cuda_graph_metadata` |
| `attention/ascend_dsv4_backend.py` | DeepSeek-V4.1 的注意力后端 | `_stable_compact_1d` 静态形状 compact；`_is_npu_stream_capturing` 门控 |
| `attention/` 其余 | DSA、GDN、KDA、torch-native、混合线性注意力后端；`dsv41_a3_paged_indexer.py`（分页索引重打分）；DCP | — |
| `graph_runner/` | `NPUCudaGraphBackend`、`BreakableNPUGraphBackend`、`ViTNpuGraphRunner` | replay 路径上不分配、不同步 |
| `memory_pool_npu.py` | MHA、MLA、DSA 等 NPU KV 池 | 主机卸载用 `non_blocking=True` 和分块拷贝 |
| `allocator_npu.py` | `NPUPagedTokenToKVPoolAllocator` | 页数从 `seq_lens_cpu` 算，设备 `.item()` 只做镜像缺失时的回退 |
| `moe/` | `mega_moe.py`、`a3_moe_prep_fused.py`、路由、量化、分发 | 融合算子的开关是 `SGLANG_NPU_*` |
| `quantization/` | W8A8/W4A8/FP8/FP4/MXFP4 的线性与 MoE 方法 | — |
| `modules/` | `a3_engram_gate_fused.py`、`deepseek_v2_attention_mla_npu.py`、`engram_offload.py`、各视觉模型的预处理 | 模型文件里只留门控和委托，算法放这里 |
| `dsv4/` | 池、分配器、KV 布局、mHC、RoPE、`dsv4_common_hooks.py`、请求窗口 | 镜像缺失（mirrorless）路径要在设备上算完整 bundle |
| `utils.py` | 架构谓词、`init_npu_backend()`、`set_default_server_args()`、权重流、zbal 初始化 | 新的 SoC 判断加在这里并带 `lru_cache` |
| 其余顶层 | `compile_backend.py`、`eplb.py`、`disaggregation.py`、`kv_capability.py`、`extra_ops_loader.py`、`cmo.py`、`dvpp.py` 等 | — |

### 架构谓词（`hardware_backend/npu/utils.py`）

| 谓词 | 含义 | 缓存 |
| --- | --- | --- |
| `is_npu_arch22()` | 架构 22：Atlas A2 **和** A3 | `lru_cache(maxsize=1)` |
| `is_ascend_910c()` | SoC 名以 `Ascend910_93` 开头，即 A3 | `lru_cache(maxsize=1)` |
| `is_dsv41_a3(config)` | 模型是 `deepseek_v41` **且** arch22 **且** 910C；注释写明“只凭 arch22 会把 A2 也算进来” | 无（参数化） |
| `is_npu_arch35()` | 架构 35：Atlas A5 | `lru_cache(maxsize=1)` |
| `is_ascend_950()` | SoC 260 及以上的 A5 / 仅 aclnn 的 SoC；注释提醒设备选择之前不能调用 | 无 |

A3 专属的路径用 `is_npu_arch22() and is_ascend_910c()`，或直接用 `is_dsv41_a3(config)`；只写 `is_npu_arch22()` 会把 A2 带上。

## 四、第三层：可调用算子 `sglang/kernels/`

- 公共入口是 `sglang.kernels.ops.<group>`，共 20 个组（`activation`、`attention`、`communication`、`gemm`、`moe`、`quantization`、`speculative` …）。运行时代码和测试只从这里导入算子。
- 昇腾专有算子在所在组的 `__init__.py` 里登记，实现放在同组里名字带 `npu` 的文件。真实例子 `kernels/ops/gemm/__init__.py`：

  ```python
  for _name in ("npu_w8a8_block_fp8_linear", "npu_w8a8_block_fp8_grouped_matmul"):
      register_kernel(
          KernelSpec(
              op=f"gemm.{_name}",
              backend=KernelBackend.TORCH_NPU,
              target=f"sglang.kernels.ops.gemm.npu_block_fp8:{_name}",
              capabilities=frozenset({CapabilityRequirement.NPU}),
          )
      )
  ```

  登记只有元数据，不导入 `torch_npu`；`CapabilityRequirement.NPU` 让其他平台在静态阶段就排除它。
- `BaseFusedOp`（`kernels/fused_op.py`）给一个算子挂多个实现。与 NPU 有关的有两个名字，别混：
  - `forward_npu` 是**平台**方法，由 `_platform_key()`（内部调用 `is_npu()`）选中，是子类自己定义的设备路径；
  - `forward_torch_npu` 是**后端**方法（`KernelBackend.TORCH_NPU`），按优先级和 `capabilities` 参与自动选择。
  在已有 `BaseFusedOp` 上加 NPU 实现，调用点不需要任何平台判断。
- `sglang.srt.utils.custom_op.register_custom_op` 注册 torch 自定义算子时，`is_npu()`（或树外平台）会把 dispatch key 选成 `PrivateUse1`，这是昇腾在 PyTorch 里的设备键。

## 五、第四层：`sgl-kernel-npu`

独立仓库 <https://github.com/sgl-project/sgl-kernel-npu>，同时装着 Ascend C 算子（编译进 `libsgl_kernel_npu.so`，`torch.ops.npu.<op>` 调用）和 Triton 算子（`from sgl_kernel_npu.<dir> import ...`）。依赖更新要跨三个 PR：

1. 在 `sgl-kernel-npu` 里加或改算子并提 PR，带单元测试（`tests/python/sgl_kernel_npu/test_<op>.py`）；
2. 升版本号，合并后自动发 PyPI；
3. 在 sglang 里更新版本要求（`docker/npu.Dockerfile` 的 `SGLANG_KERNEL_NPU_TAG` 或 `python/pyproject.toml`），再在 `kernels/ops/<group>/` 登记并使用。

C++ 风格：C++17，实现放在 `sglang::npu_kernel` 命名空间，用 `TORCH_CHECK` 报错，不带多余的 GE 注册宏。详见 `docs/docs/hardware-platforms/ascend-npus/development/operator_development.mdx`。

## 六、公共代码今天怎样走到 NPU

| 入口 | 形态 | 例子 |
| --- | --- | --- |
| 注意力后端注册表 | `@register_attention_backend("<name>")` 装饰的工厂函数，NPU 类在函数体里惰性导入 | `layers/attention/attention_registry.py` 的 `create_ascend_backend` |
| 量化方法注册表 | `layers/quantization/__init__.py` 在 `if is_npu():` 下往 `BASE_QUANTIZATION_METHODS` 里登记 `GPTQAscendConfig`、`Mxfp4W4A4Config` | 同左 |
| Radix cache 注册表 | `mem_cache/registry.py` 的 `register_radix_cache_backend` / `get_radix_cache_factory` | `create_unified_radix_cache` 惰性导入 `npu/dsv4/c128_sidecar_component` |
| 平台钩子 | `current_platform.get_*()` | 见第二节的表 |
| 设备判断 + 惰性导入 | 模块级 `_is_npu = is_npu()`，分支里导入 NPU 模块 | `mem_cache/kv_cache_configurator.py`、`model_executor/runner_backend/utils.py`、`speculative/draft_utils.py`、`eplb/eplb_manager.py` |
| 参数解析钩子 | `arg_groups/platform_hook.py` 的 `handle_npu_backends` 调 `set_default_server_args` | 同左 |

### 旧式分支现状

`f009ce9` 上的粗略统计（`git grep`，只看 `python/sglang/srt` 且排除 `hardware_backend/`）：

- `is_npu(` 约 235 行；
- 直接导入 `hardware_backend.npu` 的文件约 90 个；
- 提到 `torch_npu` 的约 131 行，最多的是 `models/deepseek_v4.py`（14 行），其余散在 `layers/quantization/modelslim/`、`layers/layernorm.py`、`layers/sampler.py`，以及 `observability/profile_analysis_npu.py`、`layers/attention/dsa/dsa_npu_indexer.py` 这类放在公共目录里的 NPU 文件；
- 昇腾的 `modelslim` 量化栈整个住在公共目录 `layers/quantization/modelslim/` 下（18 个文件）。

处理原则：不在这些地方再添新的；碰到的那个分支按 SKILL.md 原则 3 的五条写法收敛；整体迁移单独成 PR，并按原则 5 证明其他平台不变。

## 七、命名与放置约定

| 东西 | 约定 | 例子 |
| --- | --- | --- |
| NPU 专属文件 | 名字带 `_npu` 或 `ascend` | `allocator_npu.py`、`memory_pool_npu.py`、`ascend_backend.py`、`npu_block_fp8.py` |
| 融合算子的 NPU 路径 | `forward_npu`（平台）/ `forward_torch_npu`（后端） | `kernels/fused_op.py` |
| 环境变量 | `SGLANG_NPU_*`，功能开关 `EnvBool(False)`，杀开关 `EnvBool(False)` 且不以 `EnvBool(True)` 的 `DISABLE_` 出现 | `srt/environ.py` |
| 后端能力开关 | 类属性，恒定赋默认值 | `needs_cpu_seq_lens: bool = True` |
| 单测 | `test/registered/unit/npu/<subsystem>/test_*.py`；纯 CPU 逻辑 `register_cpu_ci(...)`，需要 NPU `register_npu_ci(est_time=N, suite="extra-a-test-npu")` | `test_dsv41_a3_page8_portable.py`（CPU）、`test_dsv41_a3_paged_indexer.py`（NPU） |
| 端到端 | `test/registered/npu/{llm_models,vlm_models,basic_function,performance,...}/`，`register_npu_ci` | — |

`est_time`、`stage`、`runner_config`、`suite` 必须是字面量，CI 用 AST 解析它们；`register_*_ci` 不能出现在 `python/sglang/` 包内。

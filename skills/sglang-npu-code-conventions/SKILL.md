---
name: sglang-npu-code-conventions
description: 在 sglang（含 Ascend/sglang 分支）里编写、修改、评审 NPU（昇腾）相关代码的规范：NPU 代码该放在哪个目录、通过哪个“缝”接进公共代码、怎样避免 .item()/.cpu()/.tolist() 这类主机同步、少加 is_npu 分支、复用现有实现、以及改公共代码时怎样不波及其他模型和平台，并附一个对补丁做机械自检的脚本。用户要新增或修改 NPU 算子、注意力后端、图捕获、KV 池或分配器、MoE 或量化路径，要给模型层、调度器或 runner 加 NPU 分支或开关，要排查主机同步气泡、图捕获失败、DP 各 rank 互相等待，要评审或提交一个 NPU PR，或者问“这段 NPU 代码该放哪”时使用。改动里出现 is_npu、hardware_backend/npu、torch_npu、sgl_kernel_npu、SGLANG_NPU_ 时，即使没说“规范”也要使用。
---

# sglang-npu-code-conventions：NPU 代码编写规范

这份规范管五件事：NPU 代码放在哪、热路径上不要同步主机、少写 `is_npu` 分支、复用现有实现、改公共代码要克制。它们对应三种真实代价：公共代码里每多一个平台分支，其他平台就多一处没人跑的回归面；每步多一次主机同步，就多一个气泡，图捕获还可能失败；每多一份重复实现，就要两份一起维护、两份一起修 bug。

依据是 Ascend/sglang `release/20261215` 的 `f009ce9`（2026-12）以及同一版本的 `.claude/rules/`、`.agents/skills/` 和 `docs/docs/hardware-platforms/ascend-npus/`。代码会漂移，行号尤其；本文只引路径和符号名，动手前用 grep 重新确认它们还在。

下文“NPU 目录”指 `python/sglang/srt/hardware_backend/npu/`、`python/sglang/srt/platforms/npu.py`、文件名含 `npu` 或 `ascend` 的文件，以及 `test/registered/unit/npu/`、`test/registered/npu/`；“公共代码”指 `python/sglang/` 下其余的运行时代码。

## 心智模型：NPU 代码分四层

| 层 | 位置 | 放什么 | 公共代码怎样走到它 |
| --- | --- | --- | --- |
| 平台抽象 | `srt/platforms/` | `SRTPlatform` 的工厂与钩子、`PlatformCapabilities` 能力声明、`current_platform` 单例 | `current_platform.get_*()`、`current_platform.capabilities.*` |
| NPU 后端 | `srt/hardware_backend/npu/` | 注意力后端、图 runner、内存池与分配器、MoE、量化、模型专属的 NPU 片段 | 注册表按名字取、平台钩子返回类、设备判断后惰性导入 |
| 可调用算子 | `sglang/kernels/ops/<group>/` | `KernelSpec` 登记（`KernelBackend.TORCH_NPU` + `CapabilityRequirement.NPU`）、`BaseFusedOp.forward_npu` | `from sglang.kernels.ops.<group> import <op>`，调用点不写平台判断 |
| 厂商算子库 | `sgl-kernel-npu`（独立仓库、独立发版） | Ascend C 算子、Triton 算子 | `torch.ops.npu.<op>`、`from sgl_kernel_npu... import ...` |

公共代码只认前三层的入口。真正的昇腾实现越靠下越封闭：能放进 `sgl-kernel-npu` 的算子不要在 sglang 里手写；能放进 `hardware_backend/npu/` 的逻辑不要写进模型文件。各层的细节、每个钩子的签名和消费方见 [references/repo-map.md](references/repo-map.md)。

## 原则 1：NPU 修改收敛到 NPU 模块内部

**为什么。** 上游贡献指南写明“不要大幅改动现有代码，优先用新文件为你的硬件引入组件（如 `allocator_npu.py`）”。一段 NPU 逻辑写在模型文件里，就由维护那个模型的人替昇腾背书；写在 `hardware_backend/npu/` 里，公共代码可以等到设备判断之后才导入它，其他平台的运行路径碰不到它。#1559（`db8738cf74`，分配器与注意力元数据去主机同步）是范本：两个文件都在 NPU 目录内，公共代码零改动。

**怎么做。** 先在下表里找到你要改的东西，把实现放进对应目录，再决定公共代码那一侧需不需要动、走哪个入口。

| 要改或新增的东西 | 放哪 | 公共代码怎样接进来 |
| --- | --- | --- |
| 注意力后端 | `hardware_backend/npu/attention/` | `layers/attention/attention_registry.py` 里 `@register_attention_backend("<name>")` 的工厂函数惰性导入；NPU 平台默认后端名由 `NPUSRTPlatform.get_default_attention_backend()` 给出 |
| KV 池、分配器 | `hardware_backend/npu/memory_pool_npu.py`、`allocator_npu.py`，继承通用类、只覆写有差异的步骤 | `current_platform.get_kv_pool_cls(kind=)`、`get_paged_allocator_cls()` |
| 图捕获、图后端 | `hardware_backend/npu/graph_runner/` | `current_platform.get_graph_runner_cls()`、`get_breakable_graph_backend_cls(phase)` |
| MoE、量化 | `hardware_backend/npu/moe/`、`quantization/` | 量化方法注册表、`current_platform.get_quantization_config()` |
| 模型专属的 NPU 片段（融合门、注意力模块、多模态预处理） | `hardware_backend/npu/modules/` | 模型文件里只留一个构造期算好的布尔门控，加一行惰性委托 |
| 设备级后端（编译后端、EPLB、PD 分离、DCP、稀疏 KV 卸载） | `hardware_backend/npu/<name>.py` 或同名子包 | 平台钩子（`get_compile_backend`、`post_load_model`、`init_backend`）或已有的设备判断 |
| 架构、SoC 判断 | 复用 `hardware_backend/npu/utils.py` 的 `is_npu_arch22()`（A2 和 A3）、`is_ascend_910c()`（A3）、`is_npu_arch35()`（A5）、`is_dsv41_a3(config)`（模型 + A3）；前三个带 `lru_cache` | 公共代码只调用这些谓词，不自己查 `acl.rt.get_device_info` |
| 新的昇腾算子（Ascend C、Triton） | 先进 `sgl-kernel-npu` 仓库 | 发布新版本后，在 `kernels/ops/<group>/__init__.py` 登记 `KernelSpec`，运行时从 `sglang.kernels.ops.<group>` 导入 |
| 开关 | `srt/environ.py`，`SGLANG_NPU_*` 命名、默认关闭的 `EnvBool(False)` | 面向用户的开关进 `server_args`；两处只选一处 |
| 测试 | 纯 CPU 逻辑和需要 NPU 的单测都放 `test/registered/unit/npu/<subsystem>/`；端到端放 `test/registered/npu/` | 前者用 `register_cpu_ci` 或 `register_npu_ci(suite="extra-a-test-npu")` |

**现状与分寸。** 平台抽象层已经存在，但 NPU 后端还没有全部接上去：`NPUSRTPlatform` 目前只覆写了四个方法，KV 池、分配器、图 runner 仍由公共代码里的 `_is_npu` 分支选中（`mem_cache/kv_cache_configurator.py` 的 `_build_ascend_*`、`model_executor/runner_backend/utils.py` 的 `resolve_decode_backend`）。遇到这些旧分支，按原则 3 的写法让它不再变坏；把旧分支迁到平台钩子是另一件事，单独成 PR，并按原则 5 证明其他平台不变。

## 原则 2：热路径上不做主机同步

**为什么。** 设备张量上的 `.item()`、`.cpu()`、`.tolist()` 会让主机等设备。在昇腾上它比看起来更贵：一次可分页的设备到主机拷贝会等整条异步任务队列排空，代码注释里叫它“每步的 StreamSynchronize 气泡”（`hardware_backend/npu/dsv4/dsv4_common_hooks.py`）；图捕获期间主机同步是非法的，捕获失败后 glue 图会被静默关掉、退回 eager，正确性不变但每步多出主机开销（`model_executor/runner/metadata_glue_graph.py` 的模块注释）；DP attention 下各 rank 同步推进，一个 rank 的气泡会让所有 rank 一起等。decode 每一步都经过的代码，一次同步就是一步的固定税。

**怎么做。** 写到需要“主机知道一个设备上的值”的地方，按下面的顺序找办法。

| 手法 | 做法 | 代码里的样子 |
| --- | --- | --- |
| 读现成的主机镜像 | `ForwardBatch` 和 `ScheduleBatch` 带着成对的主机副本：`seq_lens_cpu`、`extend_prefix_lens_cpu`、`extend_seq_lens_cpu`、`req_pool_indices_cpu`、`max_seq_len_host` | `NPUPagedTokenToKVPoolAllocator.alloc_extend` 用 `get_num_new_pages(seq_lens_cpu, ...)` 算新页数 |
| 镜像缺失就显式回退 | 镜像可以是 `None`（后端声明不需要它）。回退分支才允许读设备，并保留 `.item()` | 同一函数里 `else` 分支的 `num_new_pages_tensor.item()` |
| 不需要镜像就声明不要 | 后端从不读 `seq_lens_cpu` / `seq_lens_sum` 时把 `needs_cpu_seq_lens` 设为 `False`，调度器随之不再做每步的 D2H | `layers/attention/base_attn_backend.py` 的字段注释；`managers/overlap_utils.py` 的 `resolve_seq_lens_cpu` |
| 构造期算好 | 能力判断、形状、架构判断放进 `__init__`，存成普通布尔值或整数，forward 里不再判断 | `layers/engram.py` 的 `self._use_a3_fused_gate` |
| 设备侧选择 | 用掩码和 `torch.where` 选值、用静态形状的 compact，不让输出形状依赖数据；空 rank 用模式判断，不从设备张量取值再比较 | `ascend_dsv4_backend.py` 的 `_stable_compact_1d`；同文件用 `forward_batch.forward_mode.is_idle()` 判空 rank，注释写明“capture 期间主机同步非法，所以不用 `.item()`” |
| 异步拷贝 | 确实每步要一个主机值时，用私有流 + 事件 + 固定 pinned 缓冲，只同步那条私有流 | `overlap_utils.py` 的 `fwd_prepare_d2h_stream`、`new_seq_lens_cpu_pinned`；`managers/async_d2h_copy_worker.py` |
| 图内不碰主机 | 图捕获和 replay 的元数据刷新只做 `copy_` / `fill_` 到静态缓冲，Python 可见的分支在每个 replay key 下恒定 | `ascend_backend.py` 的 `init_forward_metadata_out_graph`、`_apply_cuda_graph_metadata` |

`.item()` 作用在**主机**张量上（如 `forward_batch.seq_lens_cpu.max().item()`）不触发同步，是正确写法。静态检查分不清这两种，所以脚本的 SYNC 命中要逐条看。

同步合法的位置：初始化和预热阶段；`if self.debug_mode:` 包着的断言（`allocator_npu.py` 就是这么做的）；释放、换出这类非每步路径；调度器两步之间打日志。同步的完整清单、隐式同步、排查步骤和 #1559 的逐行讲解见 [references/host-sync.md](references/host-sync.md)。

## 原则 3：少写 `is_npu` 分支

**为什么。** 分支散在公共代码里会两样一起坏：一是没人跑的平台悄悄回归，二是同一件事写在十几个地方，改一处漏九处。`f009ce9` 上公共代码里有约 235 行 `is_npu(`、约 90 个文件直接导入 `hardware_backend.npu`（粗略 grep），这就是要止住的量。上游清理目录把这条定为规则 D4：硬件差异通过声明的 capability 或后端钩子离开共享代码，不新增 `is_xxx()` 分支；NPU 图 runner 并入后端钩子的路线图是 sgl-project/sglang #46487。

**怎么做。** 公共代码需要一个 NPU 差异时，按顺序试这四级，前一级走得通就不看下一级。

1. **公共代码不动。** 差异放进 NPU 模块，由已有的注册表或工厂取到：注意力后端走注册表名字，算子走 `BaseFusedOp` 的 `forward_npu` / `forward_torch_npu`，量化方法走注册表。
2. **用已有的平台钩子。** `current_platform.get_kv_pool_cls`、`get_paged_allocator_cls`、`get_graph_runner_cls`、`get_compile_backend`、`get_quantization_config`、`post_load_model` 等已经覆盖了一批子系统，钩子里惰性导入 NPU 类即可（`platforms/npu.py` 的 `on_destroy_model_parallel` 就是这个写法）。
3. **新增一个 capability 或钩子。** 需要表达一个新差异时，给 `PlatformCapabilities` 加一个字段（写它**能做什么**，如 `hicache_device_kernels`，而不是列平台名），或给 `SRTPlatform` 加一个带保守默认实现的方法。公共代码从此判断 capability，所有平台一次到位。
4. **最后才是 `is_npu` 分支。** 走到这里时遵守五条写法：
   - 模块级 `_is_npu = is_npu()` 先短路，NPU 模块只在分支里惰性导入。`torch_npu`、`sgl_kernel_npu`、`acl` 在其他平台上不存在，顶层导入等于让别人导入即失败；`hardware_backend.npu.*` 目前能被安全导入，只是因为它自己把 `torch_npu` 留在函数体内，顶层依赖它会让所有平台都背上它的导入图。`layers/moe/topk.py` 的 `_is_npu_arch22()` 是标准形：`if not _is_npu: return False`，然后才 `from sglang.srt.hardware_backend.npu.utils import is_npu_arch22`。
   - 多分支里公共路径写在前面的 `if`，NPU 写在后面的 `elif`（贡献指南的要求）。
   - 门控写窄。只给 A3 的路径用 `is_dsv41_a3()`，或 `is_npu_arch22()` 加 `is_ascend_910c()`——`is_npu_arch22()` 本身包含 A2；不要图省事写成“arch22 或 arch35”。再叠一层对数据性质的检查（dtype、shape、连续性），不满足就落回通用路径。#1595（`b8405b9`）做的正是这两件事。
   - 分支体只做委托。公共代码里那一两行是导入加调用，算法在 NPU 模块里。
   - 能在构造期算的就别每步判断：`self._dsv41_a3 = _is_npu and is_dsv41_a3(config)`（`models/deepseek_v4.py`）。字段恒定赋初值，读取处直接访问，不用 `getattr(obj, "flag", False)`。

PR 正文里为每个第 4 级分支写一句为什么前三级不适用。

**不要做的。** 给同一个算子建第二个注册表；用 `hasattr` 探测某个 NPU 能力再用；在 import 时按平台改绑函数；在共享基类的 `__init__` 里放平台分支（每个子类都会执行它）。这些在上游清理目录的 B5、G6 里都是出过事故的写法。

## 原则 4：复用现有代码，保持简洁

**为什么。** NPU 路径最容易长出“复制一份 GPU 实现再改几行”的代码：两份实现各自演化，修 bug 只修一份。`hardware_backend/npu/` 里已经沉淀了一批可复用的部件，公共层也有通用基类。

**怎么做。**

- 动手前先找：同一个计算在注册表（`registry.all_specs()`）、所在算子组、`srt/layers` 的内联实现、`sgl_kernel_npu` 里是否已有实现。找到了就扩展它（补一个 shape、dtype 或开关），不要新写。
- 继承通用类，只覆写有差异的一步。`NPUPagedTokenToKVPoolAllocator` 继承 `PagedTokenToKVPoolAllocator`，只在 `__init__` 里多存一个 `roundup`，再覆写 `alloc_extend`、`alloc_decode`、`free` 三个方法，其余复用父类和 `alloc_extend_naive`、`get_num_new_pages`。
- 同一段代码出现第二次（超过五行）就抽成函数；NPU 模块里的公共部分放进 `hardware_backend/npu/` 对应子包，而不是在几个模型文件里各抄一遍。
- 没有第二个使用者就不要加抽象：只有一个实现的方法、单字段包装类、只为“以后可能用”留的 helper 都不加。
- 沿用仓库的通用风格：函数一百行以内、文件两千行以内、编排函数读起来像伪代码；新数据容器用 `msgspec.Struct`；不给参数做原地修改；`ScheduleBatch` 字段改值用重新绑定；环境变量走 `srt/environ.py` 的 `Envs`（规则见上游技能 `env-var-conventions`）。
- 一个算子契约只有一个调度入口：多个实现登记在同一个 op 名下，由一处选择，并在选择点写清各自存在的理由（上游技能 `kernel-organization`）。

## 原则 5：公共代码修改要克制

**为什么。** `models/`、`layers/`、`managers/`、`model_executor/` 里的代码同时在 CUDA、ROCm、XPU、MUSA、CPU 和 NPU 上跑。一个为 NPU 写的 `if`，在其他平台上最好的情况是多一次无意义的判断，最坏的情况是把别人的路径改掉，而提 PR 的人没有那些机器。两个真实提交可以对照：#1559（`db8738cf74`）新增的 54 行全部在 NPU 目录；#1598（`f009ce9`）新增 1313 行，668 行在 `hardware_backend/npu/`、225 行是 NPU 单测，但仍有 416 行落在公共文件里，`models/deepseek_v4.py` 一个文件就新增 131 行，内容是多流 KV 重叠和 `torch_npu` 调用这类本该放进 `hardware_backend/npu/modules/` 的逻辑。目标形状是前一个；自检脚本的 SHARED 列表就是为了把后一种摆到眼前。

**怎么做。**

1. 先问能不能不改公共代码（原则 3 的第 1、2 级）。能不改就不改。
2. 必须改时把改动压到最小：不顺手重排格式、不顺手改名、不夹带无关修复（重构、bug 修复、迁移分成独立提交）；NPU 分支放在公共路径之后；新快路径默认关闭，开关是 `EnvBool(False)`，只在你验证过的架构上打开，并留一行日志证明它真的走了。
3. 默认不改公共路径的行为。要让其他平台的行为可证明地不变：它们的目录和测试零改动，用 `git diff --stat <base>...HEAD -- python/sglang/srt/hardware_backend/ test/registered/` 核对，输出里不该出现 `npu/` 以外的平台目录。
4. 按改动类型补齐证据，每条结果写明基线与头提交的 SHA：

| 改动类型 | 至少要有的证据 |
| --- | --- |
| 只动 NPU 目录 | NPU 上与基线对比：贪心输出或精度一致，性能前后同一压测同一口径；纯逻辑有 CPU 单测 |
| 公共代码加了门控或分支 | 上一条第 3 点的零改动核对；NPU 上走到新路径的日志行；其他平台跑通，或由其 owner 签字 |
| 改了公共路径的行为 | 其他平台的贪心 token 和 logprob 与基线逐位一致（小规模精度评测分辨不出这种差异） |
| 合并了两份实现 | `torch.equal` 覆盖所有调用方的 shape 与 dtype，含空输入、全掩码行、并列最大值 |
| 改默认值、打开默认关闭的快路径 | 端到端精度（如 `sgl-eval run gsm8k --num-examples 200`）、证明新默认生效的日志、性能 |
| 改架构门控 | 门控写成能力参数的纯函数，在 CPU 上对各架构族单测 |

写不出来的一栏，在 PR 正文里明确列为“未验证”，不要留白。证据要求、门控规则、环境变量和 NPU PR 正文模板的全文见 [references/shared-code-review.md](references/shared-code-review.md)。

## 工作流

1. **定位。** 弄清要改的是哪一类（原则 1 的表），读它所在的上游必读规则：`.claude/rules/modify-component-must-read.md` 列了改投机解码、`Scheduler` / `TokenizerManager` / `ModelRunner` 三个大类、环境变量、算子之前各要读什么。
2. **找缝。** grep 现有的入口：`current_platform.get_`、`register_attention_backend`、`register_kernel(`、`forward_npu`。能接上就不动公共代码。
3. **写。** 实现进 NPU 目录；公共代码那一侧按原则 3 的阶梯和写法；每步路径按原则 2 过一遍同步。
4. **自检。** 在 sglang 仓库里跑：

   ```bash
   python <skill 目录>/scripts/check_npu_patch.py --base origin/<目标分支>
   ```

   它只看新增行，列出热路径上的同步调用、公共代码里新增的平台分支、模块顶层导入的 NPU 专有模块，以及改动到的公共文件。命中不等于违规，逐条处理：修掉，或在 PR 正文里写明为什么保留。拿真实提交试过：#1559 报 3 处 SYNC、0 个公共文件，三处都是镜像缺失时的回退或读主机张量，属合法保留；#1598 报 7 处 BRANCH、10 个公共文件、0 处 SYNC，正好是评审该逐个看的影响面。
5. **验证。** 按原则 5 的表补证据；测试按上游技能 `write-sglang-test` 放置和登记。
6. **提 PR。** 按仓库的 `git-pr-workflow` 走；正文用 [references/shared-code-review.md](references/shared-code-review.md) 里的 NPU 模板。

## 自检清单

提交前逐条勾，勾不上的写原因。

- [ ] 实现在 NPU 目录内；公共文件里没有超过委托所需的逻辑
- [ ] 没有在公共代码的模块顶层导入 `hardware_backend.npu`、`torch_npu`、`sgl_kernel_npu`、`acl`
- [ ] 公共代码新增的每个 `is_npu` 分支都写了为什么钩子或注册表不够用，且分支体只做委托
- [ ] 架构门控与路径的适用范围一样宽，不满足数据性质时落回通用路径
- [ ] 每步都执行的路径上没有新增的主机同步；保留的每一处都说明了原因
- [ ] 能在构造期算的判断没有留到 forward
- [ ] 没有复制已有的实现；新算子先查过注册表和 `sgl_kernel_npu`
- [ ] 新开关默认关闭、命名 `SGLANG_NPU_*`、登记在 `srt/environ.py`
- [ ] 其他平台的目录和测试零改动；结果写了基线与头提交的 SHA；未验证项已列明
- [ ] `check_npu_patch.py` 的每条命中都已处理或说明

## 参考文件

| 文件 | 内容 | 什么时候读 |
| --- | --- | --- |
| [references/repo-map.md](references/repo-map.md) | 四层目录的逐项说明、每个平台钩子的签名与消费方、旧式分支清单、架构谓词、`sgl-kernel-npu` 的多 PR 流程 | 不确定代码该放哪，或要找现成的入口时 |
| [references/host-sync.md](references/host-sync.md) | 同步调用清单与隐式同步、每种代价的出处、六种手法的代码锚点、排查步骤、#1559 逐行讲解 | 写或评审每步都执行的代码时 |
| [references/shared-code-review.md](references/shared-code-review.md) | 改公共代码的决策顺序、按类型的证据表、门控与环境变量规则、NPU PR 正文模板、上游规则对照 | 要动 `models/`、`layers/`、`managers/`、`model_executor/` 时 |
| [scripts/check_npu_patch.py](scripts/check_npu_patch.py) | 补丁自检脚本，纯标准库 | 提交前 |

上游规则与本文的对应：`.claude/rules/general-code-style.md` 对应原则 2、4；`.claude/rules/no-getattr-defensive.md` 对应原则 3 的门控写法；`.agents/skills/env-var-conventions` 对应开关；`.agents/skills/kernel-organization` 对应原则 4 的算子部分；`.agents/skills/code-cleanup/patterns.md` 的 D1、D4、G1、G6、G12、G13 对应原则 3、5；`docs/docs/developer_guide/contribution_guide.mdx` 的 Code style guidance 是五条原则的共同来源。完整的对照表在 [references/shared-code-review.md](references/shared-code-review.md) 第九节。

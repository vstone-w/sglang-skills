# 公共代码评审与补丁自检

先读目标分支的 `AGENTS.md`、子项目规则和贡献指南。此处整合 [PR #4](https://github.com/vstone-w/sglang-skills/pull/4) 的代码评审经验。文件归属是查找线索，运行时影响由实际调用链决定。其他平台目录没有 diff 仍可能受公共行为变化影响。

## 设计决策

1. **判断问题是否跨平台。** 用同一输入追到首个失败点。例如所有 rank 的调度条件不一致，先核对公共进度协议。不要仅因在 NPU 上观察到问题，就在设备层绕过协议。
2. **复用已有入口。** 先查注册表、平台工厂、已有参数、布局、基类覆写和后端。在 [平台地图](repo-map.md) 核对该入口在本配置下确实被调用。已有能力可表达时避免重复设置平台标志。
3. **有证据再扩展。** 公共层需要知道某个稳定能力时，声明能力并给出兼容默认值。共同流程中仅一步因后端而异时，优先窄钩子。不要为传递同一事实同时增加布尔值、配置和子类方法。
4. **最后考虑设备分支。** 说明前三步哪里失败。在最接近选择点的位置做判断，按现有约定保留公共路径及优先级，设备分支惰性导入并委托。避免公共模块顶层加载 `torch_npu`、`sgl_kernel_npu`、`acl` 和后端依赖树。验证无可选包时的导入和默认行为。
5. **验证边界。** 架构、算子能力与数据前提分别检查。稳定字段在构造时初始化，不用 `getattr(..., False)` 掩盖缺少初始化。对不支持的输入验证回退，对违反接口契约的输入验证错误。将基线已有问题和本次引入的问题分别记录。

## 配置、编码和测试

- 面向部署的选项优先复用 `server_args` 和 `arg_groups/`，模型默认值在配置阶段处理。模型 forward 不应修改全局配置。环境开关按目标仓库规则登记在 `srt/environ.py` 的 `Envs`，如 `SGLANG_NPU_ENABLE_*`。通过 `envs.X.get()` 读取，测试用 `envs.X.override(...)`。厂商与启动器已有变量保留其命名和来源。
- 只保留一个配置来源。新增实验快路径保留安全默认行为，启用条件及退出机制可观察。检查 `ENABLE`、`DISABLE` 的真假值，避免双重否定。默认值变更单独给出验证依据。
- 遵循当前代码风格。SRT 中检查结构化数据类型、`ForwardBatch.init_new` 对 `ScheduleBatch` 的只读契约和后者直接字段的非原地更新。确认共享张量、视图和延迟消费者的读写时序。避免在大类里堆叠初始化，优先复用其组件。
- 先复用已有套件。SRT 示例位置有 `test/registered/{scheduler,openai_server,model_loading,lora,moe,disaggregation,vlm,rl}`，设备测试另查 `test/registered/unit/npu/` 和 `test/registered/npu/`。按变更模块和目标分支的准入规则决定是否新增用例。
- 可在 CPU 单独核对纯数学、状态机和索引。**能在本地 CPU 跑不代表适合 CPU CI。** 对照版本禁止将硬件专属逻辑放进 `base-a-test-cpu`。按同目录已登记用例选择 `register_cpu_ci` 或 `register_npu_ci`，核对静态解析所需的字面量参数、实际 suite 和硬件。注册留在测试树。服务测试负责异常时也释放自己启动的进程。
- Router 和 Rust 用对应工程的测试及兼容样本，扩散模型查 `python/sglang/multimodal_gen/test/`。CI 标签、命令和 PR 标题以目标仓库当前工作流为准，不套用其他分支的标签。

## 用脚本做第一轮检查

在 SGLang 仓库根设置 `SKILL` 为已安装的 `sglang-npu-dev` 绝对路径、`BASE` 为已核实的目标引用。先检查包含哪些文件，再选相应的命令。只读本地 Git 或补丁，脚本不导入 SGLang。

```bash
git diff --name-status "$BASE"...HEAD
python3 "$SKILL/scripts/check_npu_patch.py" --base "$BASE"
git diff --cached | python3 "$SKILL/scripts/check_npu_patch.py"
git diff | python3 "$SKILL/scripts/check_npu_patch.py"
python3 "$SKILL/scripts/check_npu_patch.py" --diff "$PATCH" --strict
```

`--base` 只看合并基点到 HEAD 的提交并打印两个 SHA。工作区、暂存区和未跟踪文件要另查。最后一条仅适用于已有补丁文件。使用常规 Git unified diff，保留上下文。默认输出提示，`--strict` 在前三类有命中时返回 1。按源码逐项判断，作为评审辅助使用。

| 输出 | 覆盖与局限 | 核查动作 |
| --- | --- | --- |
| SYNC | SRT Python 新增行中的显式调用，跳过测试、调试及观测目录。不推断张量设备和控制流 | 按 [主机同步排查](host-sync.md) 追踪设备、有效镜像、频率及图内外回退，另查隐式同步 |
| BRANCH | 公共 Python 文件的常见 `if`、`elif`、`while` 及可见的续行。赋值、别名、缺上下文的条件可能漏报 | 检查能力与分发入口、数据条件、回退和其他平台的调用路径 |
| IMPORT | 公共 Python 模块顶层的常见 NPU 导入语句 | 核实惰性加载、包可选性、插件和无 NPU 机器的启动 |
| SHARED | 按文件名和目录估计公共 Python 文件。删除和纯重命名也需检查 | 逐文件补充实际消费者和回归证据。跨目录移动要看新旧路径 |

扫描器使用文本规则，注释、字符串及嵌套条件可能多报。不会自动证明执行频率、数值正确性或兼容性。对 Rust、C++、外部库、配置、构建和生成文件始终查完整 diff。不要以零命中替代功能测试。

## 有什么变化就提供什么证据

| 变更 | 需说明的证据 |
| --- | --- |
| 设备实现或平台门控 | 实际入选的实现、其他架构与无厂商包回退、旧模型和特性关闭路径。对比同一输入 |
| 公共接口或行为 | 列出所有消费者和默认值。对相关平台跑代表性用例，缺设备时给静态证据和待验证项。评审确认与实测分开 |
| 合并或替换实现 | 覆盖每种调用形状、dtype、空输入、全掩码、并列和溢出。要求精确时核对值、dtype 和形状，允许数值误差时说明既有容差 |
| 改默认值 | 证明新默认实际生效，对比显式旧值、关闭、正确性、资源和性能。说明何时回退 |
| 移动、删除或改名 | 查字符串、配置、序列化、导入和公共 API。区分纯搬迁与行为改动，核对测试发现和兼容升级 |
| 跨进程、协议或存储 | 列出版本组合、兼容方向、失败清理与重试。用旧客户端、并发、断连与迟到消息核对 |

在 [设计与 PR 模板](../assets/change-plan.md) 中写明每个公共文件、保留的设备分支与同步、其他平台的验证程度、两侧 SHA、精度与性能口径。更新提交后标明历史证据适用的版本，按最终差异重查。

## 对照目标仓库的专项规则

查目标版本实际存在的文件，以下为对照版本的索引。

| 范围 | 查阅位置 |
| --- | --- |
| 任务入口、风格、不可变性、测试准入 | `AGENTS.md`、`.claude/rules/modify-component-must-read.md`、`general-code-style.md`、`no-getattr-defensive.md`、`schedule-batch-out-of-place-mutation.md`、`forward-batch-init-new-purity.md`、`unit-test-admission.md` |
| 核心大类、投机、配置 | `.agents/skills/` 下的 `large-class-style`、`speculative-naming`、`sglang-runtime-context`、`env-var-conventions` |
| 算子、重构与测试 | `kernel-organization`、`add-jit-kernel`、`add-sgl-kernel`、`mechanical-refactor-verify`、`code-cleanup`、`write-sglang-test` |
| Rust 渲染、媒体与运行时 | `processor-model-parity`、`processor-mm-parity`、`scripted-runtime-notes`，以及子项目的贡献规则 |
| 评测、发布与 CI | 当前 cookbook、评测规则、`.github/`、`docs/docs/developer_guide/`、`docs/docs/hardware-platforms/ascend-npus/` |

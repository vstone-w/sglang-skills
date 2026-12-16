# 改公共代码：决策顺序、证据要求与 PR 写法

基线：Ascend/sglang `release/20261215` @ `f009ce9`。行号会漂，以路径和符号为准。

“公共代码”指 `python/sglang/` 下 NPU 目录之外的运行时代码，主要是 `srt/models/`、`srt/layers/`、`srt/managers/`、`srt/model_executor/`、`srt/mem_cache/`、`srt/speculative/`、`srt/eplb/`、`srt/environ.py`、`srt/server_args.py`，以及 `kernels/ops/` 里名字不带 `npu` 的文件。这些代码同时在 CUDA、ROCm、XPU、MUSA、CPU 和 NPU 上运行。

## 一、先决定要不要动

```
要做的改动是 NPU 专属的吗？
├─ 是 → 实现能否完整放进 hardware_backend/npu/，由已有注册表或平台钩子取到？
│        ├─ 能 → 公共代码不动。结束。
│        └─ 不能 → 差异能否表达成 PlatformCapabilities 的一个字段，或 SRTPlatform 的一个钩子？
│                 ├─ 能 → 公共代码只加“判断 capability / 调用钩子”这一处，所有平台共用。
│                 └─ 不能 → 加一个 is_npu 分支，按 SKILL.md 原则 3 的五条写法，并在 PR 里说明原因。
└─ 不是（修公共逻辑、改公共默认值）→ 这不是 NPU 改动。按上游常规流程走，
                                          证据要求见第三节的表，NPU 只是你要跑的平台之一。
```

NPU 的 bug 看起来出在公共代码里时，先确认它是不是平台无关的问题。#1595 修 A5 的 MetadataGlueGraph 时，调度器里那处 DP rank 分叉就是按平台无关的方式修的（调整两个判断的先后），没有加 NPU 分支。

## 二、必须动时的最小化规则

1. **改动只做这件事。** 不顺手改格式、改名、调 import 顺序；重构、bug 修复、迁移各成独立提交。`git diff --stat <base>...HEAD` 里不该出现题目之外的文件。
2. **公共路径在前。** 多分支时 `if` 写公共路径，`elif` 写 NPU（贡献指南的要求）。
3. **默认不变。** 新快路径默认关闭（`EnvBool(False)`）；不改公共路径的默认值；不在 `__init__` 里改公共对象的构造方式。
4. **门控与路径的适用范围一样宽。** A3 专属的逻辑不要写成 arch22 或 arch35 都算；门控上叠一层对数据性质的检查，不满足就落回原来的路径。
5. **分支体只做委托。** 公共文件里出现的是 `from ...hardware_backend.npu... import fn` 加一次调用；超过这个量，说明实现该挪进 `hardware_backend/npu/modules/`。
6. **不在模块顶层依赖 NPU 专有模块。** `hardware_backend.npu`、`torch_npu`、`sgl_kernel_npu`、`acl` 只在函数体内或设备判断之后导入。厂商模块在其他平台上不存在，顶层导入等于让别人导入即失败；NPU 工具模块（如 `hardware_backend/npu/utils.py`）目前能被安全导入，只是因为它自己把 `torch_npu` 留在函数体内，顶层依赖它会让所有平台都加载它的导入图。基线上 `models/deepseek_v4_mhc.py` 有一处顶层导入 `is_npu_arch22`，自检脚本会报出来；`layers/moe/topk.py` 的 `_is_npu_arch22()` 才是标准形。
7. **配置不在模型代码里改。** 模型专属的参数调整通过 `srt/arg_groups/model_overrides/` 声明，不在模型里给 `server_args` 赋值（规则见上游技能 `sglang-runtime-context`）。
8. **新字段恒定赋值。** 公共类上给 NPU 路径用的门控字段要有默认值（通常是 `False`），读取处直接访问，不用 `getattr(obj, "flag", False)`。

## 三、按改动类型的证据

每条结果写明它在哪个提交上跑的（基线 SHA 和头提交 SHA）、在什么硬件上、跑了什么命令。写不出来的一栏明确写“未验证”。

| 改动类型 | 至少要有的证据 |
| --- | --- |
| 只动 NPU 目录 | 目标硬件上与基线对比：贪心输出或精度一致；性能前后用同一压测、同一口径、同一并发；纯逻辑（门控、索引算术、布局）有 CPU 单测 |
| 公共代码加了门控或分支 | 其他平台目录和测试零改动（见下方命令）；NPU 上走到新路径的日志行；其他平台跑通，或由其 owner 签字 |
| 改了公共路径的行为 | 其他平台的贪心 token 与 logprob 和基线逐位一致。小规模精度评测分辨不出这种差异：上游记录过代码原样搬动就让 200 题 GSM8K 变了 0.03 |
| 合并或替换了两份实现 | `torch.equal` 覆盖每个调用方的 shape 与 dtype，含空输入、全掩码行、并列最大值、全下溢；默认配置跳过的路径要强制走到并留下计数或日志 |
| 改默认值，或打开默认关闭的快路径 | 端到端精度（如 `sgl-eval run gsm8k --base-url ... --num-examples 200`）；证明新默认生效的日志或 trace；该路径是快路径时给性能 |
| 改架构门控 | 门控写成能力参数的纯函数，CPU 上对各架构族单测；每个受影响架构上各跑一次探针 |
| 删除代码、开关、兼容层 | 全仓 grep 含字符串与配置；import 走查和 `pytest --collect-only` 没有新增失败；相关测试通过 |
| 移动、拆分文件 | 用上游技能 `mechanical-refactor-verify` 复现搬动，残留为空 |

其他平台零改动的核对：

```bash
# 期望输出为空：hardware_backend 与 test/registered 下只出现了 npu 目录
git diff --stat <base>...HEAD -- python/sglang/srt/hardware_backend test/registered \
  | grep -v -E 'hardware_backend/npu/|registered/(unit/)?npu/'
# 公共代码里改了哪些文件（影响面清单）
python <skill 目录>/scripts/check_npu_patch.py --base <base>
```

NPU 的 CI 要显式打开：PR 同时带 `run-ci` 和 `run-ci-npu-extra` 两个标签才会跑；有权限的人用 `/tag-and-rerun-ci npu` 或 `/run-ci npu`。单个测试用 `/rerun-test <file>::<Class>[.<method>]`。

## 四、架构门控

- 用家族允许表，不用“大于等于”或取反。NPU 侧的谓词在 `hardware_backend/npu/utils.py`：`is_npu_arch22()`（A2 和 A3）、`is_ascend_910c()`（A3）、`is_npu_arch35()`（A5）、`is_dsv41_a3(config)`（模型 + A3）。
- 一个谓词只管一件事。`is_npu_arch22()` 包含 A2，所以“只给 A3”要再加 `is_ascend_910c()`，或直接用 `is_dsv41_a3(config)`。#1595 把 `kernels/ops/speculative/cache_locs.py` 的门控从 `is_npu_arch22() or is_npu_arch35()` 收窄成 `is_npu_arch22()`，就是不让 A5 误入 A3 的路径。
- 门控决定“能不能用”，契约违反要报错。不要用门控去掩盖调用方的错误（形状、设备不一致应当在启动器里 `raise`）。
- 在 `__init__` 里读门控并存成字段；不要在 forward 里每次重新查询。
- `is_ascend_950()` 这类会初始化 NPU 状态的查询，不要在设备选择之前调用（函数注释有说明）。

## 五、开关与环境变量

- sglang 自己的环境变量一律登记在 `srt/environ.py` 的 `Envs` 类里，用 `envs.X.get()` 读；不再新增 `os.getenv("SGLANG_...")` 或 `get_bool_env_var` 调用点。
- 命名 `SGLANG_NPU_<动词>_<对象>`。功能开关 `ENABLE_FOO` / `USE_FOO` / `OPT_FOO`，默认值就是生产行为：`EnvBool(False)` 表示默认关。杀开关用 `DISABLE_FOO = EnvBool(False)`；禁止 `DISABLE_FOO = EnvBool(True)`，那会在调用点变成双重否定。
- 一个开关只选一个入口：面向用户、要按部署调整的进 `server_args`；专家开关、A/B 对照、厂商集成用环境变量。不要加一个只转发到环境变量的命令行参数。
- 只在验证过的架构上把默认打开；PR 里给出端到端精度和证明新默认生效的日志。默认关闭的快路径，在启动日志里打一行它是否启用，方便事后核对。
- 测试里用 `with envs.SGLANG_NPU_FOO.override(True):`，不直接改 `os.environ`。
- `ASCEND_*` 这类厂商前缀的变量要集中管理时也登记在 `Envs`，保留原前缀；`RANK`、`MASTER_ADDR` 这类启动器给的变量仍用 `os.getenv`。

规则的完整版在仓库的 `.agents/skills/env-var-conventions/SKILL.md`。

## 六、测试

- 纯 CPU 能跑的逻辑（门控函数、索引算术、元数据布局）放 `test/registered/unit/npu/<subsystem>/`，用 `register_cpu_ci`，这样每个 PR 的 CPU 门禁都会跑。
- 需要 NPU 的单测放同一目录，用 `register_npu_ci(est_time=N, suite="extra-a-test-npu")`。
- 端到端放 `test/registered/npu/` 对应子目录，同样用 `register_npu_ci`。
- 继承 `CustomTestCase`；起服务器的测试在 `tearDownClass` 里用 `terminate_and_kill_process_tree`。
- `est_time`、`stage`、`runner_config`、`suite` 必须是字面量；`register_*_ci` 不能出现在 `python/sglang/` 包内。
- 只加确实会变红的用例：bug 回归、需要推理才能得出的性质、关键路径上的簿记。完整的准入标准见 `.claude/rules/unit-test-admission.md`。

## 七、NPU PR 正文模板

标题沿用目标分支近期合并的 NPU PR 的格式。上游指南规定 `[Type] [Hardware] scope: title`，硬件标签的规范拼写是 `Ascend`；Ascend/sglang 分支近期合并的 PR 用的是 `[NPU]`（如 `[Perf] [NPU] dsv4.1: ...`）。动手前看一眼目标分支最新的合并记录，照它来。

正文按仓库的 `.github/pull_request_template.md` 的标题组织，NPU 改动在每个标题下补这些内容：

```markdown
## Motivation
要解决的问题、量化的现状（如：每步 125 ms 里主机侧等待占多少）、目标。

## Modifications
- NPU 目录内：做了什么（文件、机制）。
- 公共代码：逐个文件写影响面。格式：`<path>` —— <改了什么>；<其他平台怎样不受影响>。
- 新增的 is_npu 分支：<位置> —— 为什么注册表 / 平台钩子 / capability 都不适用。
- 开关：名字、默认值、在哪个架构上验证过。
- 保留的主机同步：<位置> —— 为什么必须保留。

## Accuracy Tests
| 平台 / 硬件 | 模型 | 命令 | 基线 SHA | 头 SHA | 基线结果 | 本 PR 结果 |
写明用的评测工具与设置（如 sgl-eval gsm8k 200 例）；贪心逐位对比写明比了什么。

## Speed Tests and Profiling
| 硬件 | 场景（输入/输出长度、并发、缓存命中） | 命令 | 基线 SHA | 头 SHA | 指标（TPOT、单卡输出吞吐、TTFT） |
性能数字写明口径：每卡 = 总量 ÷ 卡数；稳态段还是全程。
附证明新路径生效的日志行或 trace 截图。

## Checklist
- [ ] pre-commit 全过
- [ ] check_npu_patch.py 的每条命中已处理或说明
- [ ] 其他平台的 hardware_backend 目录与测试零改动（贴核对命令的输出）
- [ ] 未验证的平台和路径已列出：
```

上游清理目录（`.agents/skills/code-cleanup/patterns.md`）G13 的要求适用于这里：每个数字都带它跑过的提交；PR 合并主分支或强推之后，之前的运行结果只能算历史。

## 八、评审别人的 NPU 改动

1. `git diff --stat` 先看文件分布。NPU 目录之外的每个文件都要有理由。
2. 公共代码里的每个 `if is_npu()` / `_is_npu`：能不能换成钩子或 capability？分支体是否只有委托？门控是否与适用范围同宽？
3. 模块顶层有没有新导入 `torch_npu`、`sgl_kernel_npu`、`hardware_backend.npu`？在 CPU 机器上 `python -c "import sglang.srt.layers.moe"` 这类 import 是否仍然通过。
4. 每步路径上新增的 `.item()` / `.cpu()` / `.tolist()`：主机张量还是设备张量？镜像缺失时的回退写了吗？
5. 每个新开关默认关闭吗？在非目标架构上会误开吗？
6. 证据表里有没有缺 SHA、缺“未验证”清单的行？其他平台是跑了、签了字，还是只是“应该没问题”？
7. 改动里有没有夹带的格式化、改名、无关修复？
8. 发现的问题分成“本 PR 引入”和“基线上已有”两类，后者单独记，不在本 PR 里顺手修。

## 九、上游规则与本文对照

| 上游文件 | 与本规范的关系 |
| --- | --- |
| `.claude/rules/general-code-style.md` | 无状态、不可变、构造期算好静态值、函数与文件长度、编排函数像伪代码、`msgspec.Struct`、传所需值而不传大对象 |
| `.claude/rules/no-getattr-defensive.md` | 门控字段恒定赋值、`isinstance` 收窄类型 |
| `.claude/rules/comment-style.md` | 注释写代码看不出来的事实；临时方案带退出条件；不写历史和 PR 号 |
| `.agents/skills/env-var-conventions` | 第五节 |
| `.claude/rules/unit-test-admission.md`、`.agents/skills/write-sglang-test` | 第六节 |
| `.claude/rules/schedule-batch-out-of-place-mutation.md`、`forward-batch-init-new-purity.md`、`large-class-style` | 改调度器和 runner 时的通用约束 |
| `.agents/skills/kernel-organization`、`add-jit-kernel`、`add-sgl-kernel` | 算子放哪、怎样登记、一个契约一个调度入口 |
| `.agents/skills/code-cleanup/patterns.md` | D1 架构门控、D4 硬件差异走 capability 或钩子、B5 一个调度实现、G1 重构不带行为变化、G6 其他平台的路径、G12 diff 不跑题、G13 结果带 SHA |
| `.agents/skills/sglang-runtime-context` | 配置读取与覆盖的入口 |
| `docs/docs/developer_guide/contribution_guide.mdx` 的 Code style guidance | 去重、减少设备同步、新硬件用新文件、公共路径在前 |
| `docs/docs/hardware-platforms/ascend-npus/development/*.mdx` | NPU 测试组织、`sgl-kernel-npu` 的开发与多 PR 流程、算子性能优化 |

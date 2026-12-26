# sglang-skills

sglang 学习笔记、技能积累与实验记录。

## 目录规划

- `notes/` — 源码阅读与机制笔记
- `skills/` — 可复用的操作技能与脚本
- `experiments/` — 实验记录与结果

> 骨架搭建中，内容陆续补充。

## Skills

| 技能 | 说明 |
| --- | --- |
| [`sglang-npu-dev`](skills/sglang-npu-dev/SKILL.md) | SGLang 开发规范与 Ascend NPU 适配。覆盖[各子系统的职责与验收](skills/sglang-npu-dev/references/sglang-map.md)、[后端接入](skills/sglang-npu-dev/references/repo-map.md)、[同步与补丁评审](skills/sglang-npu-dev/references/shared-code-review.md)、验证与提交。[English contributor guide](skills/sglang-npu-dev/references/contributing.en.md) · [设计评审模板](skills/sglang-npu-dev/assets/change-plan.md) |
| [`git-pr-workflow`](skills/git-pr-workflow/SKILL.md) | 从拉代码到 PR 合并的完整 git 贡献工作流：fork/clone、同步上游、pre-commit 整理格式、逐文件格式与可编译性检查、按目标分支规范提交 PR |
| [`decode-perf-tuning`](skills/decode-perf-tuning/SKILL.md) | 核验 AISBench 全程与稳态窗口，按活跃批次、提交长度、步时和生成时间占比分解收益，定位算子、通信与补批瓶颈。附复测排名、参数字典与两个 Ascend A3 案例。 |
| [`prefill-perf-tuning`](skills/prefill-perf-tuning/SKILL.md) | 核验单 token 压测的实际输入、前缀命中与 TTFT，用逐请求时间线定位发压、排队、分块和 MoE 跨卡偏斜。 |

开发者和评审人可以直接阅读规范，复制模板到 issue 或 PR，无需安装工具或访问特定设备。

把 `skills/<name>/` 复制或链接到项目的 `.agents/skills/`（仅该项目）或 `~/.agents/skills/`（全局），ZCode 就能发现并触发它。

SGLang 开发规范和两个性能技能都可独立使用，离线核验脚本只需要 Python 3.10+ 标准库。Codex 用户也可以将对应目录放进 `~/.codex/skills/`，在新会话中引用技能。例如：

- `$sglang-npu-dev` 请定位流式请求取消后仍占用资源的问题，沿网关、协议、调度到回收明确责任边界和最小验证方案。
- `$sglang-npu-dev` 请评审一个新的 NPU 算子适配需求。先说明现有框架能否复用、模块职责与需要修改的函数，再给验证矩阵。
- `$decode-perf-tuning` 请检查日志的稳态口径。候选的接受长度降了，结合两份逐步记录解释吞吐为何仍提高，并给出质量验证方案。
- `$prefill-perf-tuning` 两次长输入压测吞吐相近但 TTFT 不同，请核对缓存和到达时间线，设计一次能区分排队与计算变慢的对照。

在仓库根目录运行离线测试：

```bash
python3 -m unittest discover -s skills/sglang-npu-dev/scripts/tests
python3 -m unittest discover -s skills/decode-perf-tuning/scripts/tests
python3 -m unittest discover -s skills/prefill-perf-tuning/scripts/tests
```

## 贡献

- 从 `main` 切分支开发，通过 PR 合并，不直接推送 `main`。
- 克隆和推送优先使用 SSH 地址（`git@github.com:<owner>/<repo>.git`）。
- 提交前运行 `pre-commit run --all-files`（首次使用先 `pre-commit install`），全部通过后再推送。
- 新文件先 `git add` 再运行 pre-commit，否则不会被检查。
- PR 标题使用 Conventional Commits，例如 `feat(skills): 新增 git-pr-workflow 技能`。
- 完整流程见 [`skills/git-pr-workflow`](skills/git-pr-workflow/SKILL.md)。

## 相关链接

- [SGLang 推理调优实战 · 从 Prefill 的排队到 Decode 的投机验证](https://vstone-w.github.io/posts/sglang-prefill-decode-performance/)

- 博客：https://vstone-w.github.io/

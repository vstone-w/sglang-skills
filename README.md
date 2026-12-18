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
| [`git-pr-workflow`](skills/git-pr-workflow/SKILL.md) | 从拉代码到 PR 合并的完整 git 贡献工作流：fork/clone、同步上游、pre-commit 整理格式、逐文件格式与可编译性检查、按目标分支规范提交 PR |
| [`sglang-pr-review`](skills/sglang-pr-review/SKILL.md) | 复审作者回复和当前代码，检查跨模型、跨平台影响及精度和性能证据，给出合入建议与简短评论。附 GitHub 只读取证脚本。 |
| [`decode-perf-tuning`](skills/decode-perf-tuning/SKILL.md) | 核验 AISBench 全程与稳态窗口，按活跃批次、提交长度、步时和生成时间占比分解收益，定位算子、通信与补批瓶颈。附复测排名、参数字典与两个 Ascend A3 案例。 |
| [`prefill-perf-tuning`](skills/prefill-perf-tuning/SKILL.md) | 核验单 token 压测的实际输入、前缀命中与 TTFT，用逐请求时间线定位发压、排队、分块和 MoE 跨卡偏斜。 |

把 `skills/<name>/` 复制或链接到项目的 `.agents/skills/`（仅该项目）或 `~/.agents/skills/`（全局），ZCode 就能发现并触发它。

检视技能和两个性能技能可独立使用，脚本只需要 Python 3.10+ 标准库。Codex 用户也可以将对应目录放进 `~/.codex/skills/`，在新会话中引用技能。例如：

- `$sglang-pr-review` 请复审这几个 PR，逐条核对作者的回复，指出仍会影响其他模型或平台的问题，给出合入建议和简短英文评论。
- `$decode-perf-tuning` 请检查日志的稳态口径。候选的接受长度降了，结合两份逐步记录解释吞吐为何仍提高，并给出质量验证方案。
- `$prefill-perf-tuning` 两次长输入压测吞吐相近但 TTFT 不同，请核对缓存和到达时间线，设计一次能区分排队与计算变慢的对照。

在仓库根目录运行离线测试：

```bash
python3 -m unittest discover -s skills/sglang-pr-review/scripts/tests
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

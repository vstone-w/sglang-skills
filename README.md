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
| [`decode-perf-tuning`](skills/decode-perf-tuning/SKILL.md) | LLM 推理 Decode 性能调优：量化差距、建立单步时间预算、按信号识别七类瓶颈及对应打法、prefill 轮次与 TTFT 的账、参数字典与避坑清单；附两个 Ascend A3 × DeepSeek-V4.1-Flash 实战案例（16K / 64K 纯 Decode、128K 长前缀命中） |

把 `skills/<name>/` 复制或链接到项目的 `.agents/skills/`（仅该项目）或 `~/.agents/skills/`（全局），ZCode 就能发现并触发它。

## 贡献

- 从 `main` 切分支开发，通过 PR 合并，不直接推送 `main`。
- 克隆和推送优先使用 SSH 地址（`git@github.com:<owner>/<repo>.git`）。
- 提交前运行 `pre-commit run --all-files`（首次使用先 `pre-commit install`），全部通过后再推送。
- 新文件先 `git add` 再运行 pre-commit，否则不会被检查。
- PR 标题使用 Conventional Commits，例如 `feat(skills): 新增 git-pr-workflow 技能`。
- 完整流程见 [`skills/git-pr-workflow`](skills/git-pr-workflow/SKILL.md)。

## 相关链接

- 博客：https://vstone-w.github.io/

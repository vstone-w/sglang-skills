# sgl-project/sglang 与 sglang-skills：核实过的贡献规范

事实核实于 2026-12-15，对应 sgl-project/sglang 的 `main` 分支提交 `f78d9ce1234db4a5f7bc89f7f51125443408697a`。上游迭代很快，动手前用文末的命令核对一遍；与本文冲突时以仓库文件为准。

## 规范卡片：sgl-project/sglang

| 项目 | 规则 | 来源 |
| --- | --- | --- |
| 目标分支 | `main`（远端没有 `master`） | `git ls-remote --symref` |
| 权限 | 新贡献者没有推送权限，先 fork | 贡献指南 “Fork and clone the repository” |
| 分支命名 | `feature/my-new-feature` | 贡献指南 |
| 格式化 | pre-commit；推送前 `pre-commit run --all-files`，首次失败后重跑 | 贡献指南、`.pre-commit-config.yaml` |
| lint CI | Python 3.12 上执行 `SKIP=no-commit-to-branch pre-commit run --all-files --show-diff-on-failure`，另查 README 链接与文档内链 | `.github/workflows/lint.yml` |
| PR 标题 | `[Type] scope: title` 或 `[Type] [Hardware] scope: title`，CI 正则强校验 | `.github/workflows/pr-title.yml` |
| PR 正文 | Motivation、Modifications、Accuracy Tests、Speed Tests and Profiling、Checklist | `.github/pull_request_template.md` |
| 单元测试 | 放在 `test/registered/unit/`，目录结构镜像 `python/sglang/srt/`；CI 注册的测试要用 `CustomTestCase`、`register_*_ci(...)` 和 `__main__` 入口 | 贡献指南 |
| 合并 | 需要 Merge Oncall 与 CODEOWNERS 批准，并且 CI 通过 | `.github/MAINTAINER.md` |

## PR 标题规则

CI 在 `pull_request_target` 事件上用一条正则校验标题，不合规的 PR 无法合并。规则只针对 PR 标题，不校验单个提交的信息。

```text
[Type] scope: title
[Type] [Hardware] scope: title
```

- **Type**：`Feat`、`Fix`、`Refactor`、`Perf`、`Doc`、`Test`、`CI`、`Chore`、`Misc`，区分大小写。
- **scope**（必填）：模块名或模型名，子模块用 `/`，如 `diffusion/scheduler`。只能包含字母、数字和 `. _ / -`，不能有空格，没有固定列表，大小写不限。
- **Hardware**（可选）：仅用于硬件相关的改动，单个标签，不含空格。必须全大写（`AMD`、`NVIDIA`、`NPU`、`MI300X`），只有 `Intel`、`Apple`、`Huawei`、`Ascend` 四个保留规范拼写。
- **title**：祈使句的简短描述。字段之间恰好一个空格，冒号后恰好一个空格，首尾不能有空白，不能有换行。可以用中文。
- **Revert**：保持 GitHub 默认的 `Revert "原始标题"`。

```text
[Fix] attention: Fix KV cache indexing
[Perf] diffusion/scheduler: Reduce scheduling overhead
[Perf] [AMD] diffusion/attention: Optimize decode performance
[Doc] contribution: 文档更新
```

常见错误：`[Feature]`（应为 `Feat`）、`[fix]`（大小写）、漏掉 scope、scope 带空格（`flash attn`）、`[amd]`（应大写）、`[Fix] attention:Fix`（冒号后缺空格）。

`scripts/check_pr_title.py` 移植了这条正则和硬件大小写判定，并用上游 `pr-title.test.cjs` 里的全部有效、无效用例做过逐例对齐。开 PR 前在仓库目录里运行：

```bash
python <skill 目录>/scripts/check_pr_title.py "[Feat] qwen3: Add model support"   # --style auto 会根据远端判定为 sglang 规则
```

## pre-commit 钩子清单

配置的 `default_stages` 是 `[pre-commit, pre-push, manual]`，所以执行 `pre-commit install --hook-type pre-push` 之后，推送时也会运行这些钩子。

| 钩子 | 版本 | 作用 | 会自动修复 |
| --- | --- | --- | --- |
| trailing-whitespace、end-of-file-fixer | pre-commit-hooks v6.0.0 | 行尾空白、文件末尾换行 | 是 |
| check-yaml、check-toml、check-ast | 同上 | YAML、TOML 可解析，Python 可解析为 AST | 否 |
| check-added-large-files（上限 1500 KB）、check-merge-conflict、detect-private-key、debug-statements 等 | 同上 | 大文件、冲突标记、私钥、调试语句 | 否 |
| no-commit-to-branch | 同上 | 禁止直接提交到 `main`、`master` | 否 |
| isort | 7.0.0 | import 排序；`.isort.cfg` 设置 `profile=black`、`known_first_party=sglang` | 是 |
| ruff | v0.15.1 | `--select=F401,F821,F823,UP037 --fix`（未使用的 import、未定义的名字、多余的引号）；`forbid-orjson` 别名禁止 `orjson` | 是 |
| ruff-format | v0.15.1 | Python 格式化；仓库根目录与 `python/pyproject.toml` 都没有 ruff 配置节，使用默认值 | 是 |
| codespell | v2.4.1 | 英文拼写；词表在 `.codespellrc` | 否 |
| clang-format | v20.1.7 | C++ 与 CUDA，`--style=file`（`.clang-format` 在各内核目录内） | 是 |
| nbstripout | 0.9.0 | 去掉 notebook 的输出 | 是 |
| 若干 local 钩子 | 无 | 拒绝已退役的路径（`test/srt/`、`docs_new/`）、拒绝 `multimodal_gen` 中的中文字符等 | 否 |
| lychee（仅 manual 阶段） | v0.22.0 | README 链接：`pre-commit run --hook-stage manual lychee --all-files` | 否 |

排除规则与 `files` 范围以配置文件原文为准。文档内链由 CI 里的 Mintlify 检查；本地可选运行：`npm install -g mint@4.2.559`，然后在 `docs/` 下执行 `mint broken-links --check-anchors --check-redirects`。

## “能编译通过”在 sglang 里指什么

| 改动 | 最低要求 |
| --- | --- |
| `python/sglang/` 下的 Python | `pre-commit run --all-files` 全绿（含 `check-ast`）；相关单元测试通过 |
| 改了导入关系或依赖 | 在 `python/` 目录下用项目环境执行 `python -c "import sglang.srt.<包>.<模块>"` |
| 还没有可用的开发环境 | 按官方方式安装：`uv pip install --prerelease=allow -e "python"`（需要 `cargo` 与 Python 3.11 及以上） |
| `python/sglang/kernels/aot/`（AOT 内核） | 按 `python/sglang/kernels/aot/README.md` 构建并测试；不要只为测试就修改 `python/pyproject.toml` 里固定的 `sglang-kernel` 版本 |
| `sgl-router`、`rust/` | `cargo fmt --all -- --check`、`cargo clippy`（pre-commit 的 `rustfmt-*`、`clippy-rust-workspace` 钩子会运行） |
| `docs/` | Mintlify 内链检查 |

单元测试的运行方式（最接近 CI 的做法）：

```bash
python3 test/registered/unit/mem_cache/test_radix_cache_unit.py           # 单个文件
python3 test/run_suite.py --hw cpu --suite base-a-test-cpu                # 一整个注册套件
pytest test/registered/unit/mem_cache/ -v                                 # 本地按目录发现
```

## CI 与合并流程

1. 提交 PR 并填好 checklist。机器人会指派 Merge Oncall，GitHub 自动请求 CODEOWNERS 评审。
2. CI 需要 `run-ci` 标签，并且 PR 不是 Draft。没有权限时请维护者评论 `/tag-and-rerun-ci`；作者自己随时可以评论 `/rerun-failed-ci` 重跑失败的任务。每次 push 之后都需要重新批准当前的提交（`/approve-ci`）。
3. Merge Oncall 与 CODEOWNERS 批准、CI 通过之后，由 Merge Oncall 或有写权限的人合并。

上游自带一批 agent 技能，克隆后在 `.agents/skills/` 下，与本流程相关的有：`babysit-pr-to-pass-ci`、`rerun-test`、`write-sglang-test`、`ci-workflow-guide`。

## 规范卡片：vstone-w/sglang-skills（本仓库）

| 项目 | 规则 | 来源 |
| --- | --- | --- |
| 目标分支 | `main` | `git ls-remote --symref` |
| 权限 | 仓库所有者可以直推，其他人先 fork | |
| 格式化 | 仓库根目录的 `.pre-commit-config.yaml`（基础钩子、isort、ruff、codespell）；`.gitattributes` 统一为 LF | 仓库文件 |
| 传输方式 | 克隆与推送优先使用 SSH 地址 | README 的贡献约定 |
| PR 标题 | Conventional Commits；没有 CI 强制，沿用提交历史里“前缀: 中文描述”的风格 | 提交历史 |
| PR 正文 | 没有 PR 模板；按兜底默认写 Motivation、Modifications、Verification、Checklist | |
| Skill 目录 | `skills/<name>/SKILL.md`，`name` 必须等于目录名 | README 的目录规划 |

## 核对上游是否有变化

```bash
git ls-remote --symref https://github.com/sgl-project/sglang.git HEAD      # 默认分支
git ls-remote https://github.com/sgl-project/sglang.git refs/heads/main     # 当前 HEAD
git -C <sglang 克隆> diff --stat f78d9ce..upstream/main -- \
  .pre-commit-config.yaml .isort.cfg .codespellrc \
  .github/workflows/pr-title.yml .github/workflows/lint.yml \
  .github/pull_request_template.md .github/MAINTAINER.md \
  docs/docs/developer_guide/contribution_guide.mdx
```

最后一条有输出，就按差异更新本文和 `scripts/check_pr_title.py`，并重跑 `scripts/tests`。

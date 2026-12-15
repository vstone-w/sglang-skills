# pre-commit：安装、运行范围与故障排查

## 它做什么

pre-commit 按 `.pre-commit-config.yaml` 里声明的钩子，在各自独立的虚拟环境里运行格式化与 lint 工具。上游 CI 跑的是同一条命令，所以本地全绿基本等于 CI 的 lint 能过。钩子分三类，行为不同：

- **只检查**（`check-ast`、`check-yaml`、`codespell` 等）：有问题就失败，不改文件。
- **修复型**（`trailing-whitespace`、`end-of-file-fixer`、`isort`、`ruff-format` 等）：直接修改工作区文件，并把本次运行标记为失败，提醒你复核。
- **条件拦截**（`no-commit-to-branch`、各仓库的 local 钩子）：命中条件就失败，只给出提示。

## 安装

```bash
pip install pre-commit          # 三种方式任选其一；uv 是隔离安装，不碰系统 Python
uv tool install pre-commit
pipx install pre-commit
pre-commit --version
```

`pre-commit install` 只是把 hook 脚本写进 `.git/hooks/`，每个克隆要做一次。CI 不依赖这个 hook，它直接执行 `pre-commit run --all-files`。

## 常用命令

| 目的 | 命令 |
| --- | --- |
| 安装 commit 时的 hook | `pre-commit install` |
| 安装 push 时的 hook（配置里有 `pre-push` 阶段才有意义） | `pre-commit install --hook-type pre-push` |
| 检查整个仓库，推送前必跑 | `pre-commit run --all-files` |
| 只检查指定文件 | `pre-commit run --files a.py b.md` |
| 只检查已暂存的文件 | `pre-commit run`（默认行为，文件列表取自暂存区） |
| 只跑一个钩子 | `pre-commit run ruff-format --all-files` |
| 检查某个提交范围 | `pre-commit run --from-ref origin/main --to-ref HEAD` |
| 失败时显示 diff | 加 `--show-diff-on-failure` |
| 运行 manual 阶段的钩子 | `pre-commit run --hook-stage manual lychee --all-files` |
| 升级钩子版本 | `pre-commit autoupdate`（改的是配置文件里的 `rev`，属于仓库改动，不要夹带进功能 PR） |
| 清理钩子环境 | `pre-commit clean` 清空缓存仓库里的构建产物，`pre-commit gc` 删除不再使用的缓存 |

## 自动修复之后

1. 看钩子改了什么：`git diff`。格式化器只应做折行、排序这类改动；出现语义变化要停下来看。
2. 重新暂存：`git add -u`，或明确列出路径。
3. 再跑 `pre-commit run --all-files`，直到全部 `Passed`。

## 控制检查范围

- pre-commit 只看 **git 已跟踪**的文件。新建的文件必须先 `git add`，否则 `--all-files` 和 `--files` 都会报 “no files to check”。
- `--all-files` 检查仓库里的每个文件，历史遗留问题也会被翻出来。上游 CI 确实这么跑，但修复无关文件会淹没真正的 diff；无关文件的修复用 `git restore <文件>` 还原，并在 PR 里提一句。
- 日常迭代用 `--files $(git diff --name-only --cached)` 或 `--from-ref`、`--to-ref` 缩小范围，推送前再用 `--all-files` 收尾。

## 没有 `.pre-commit-config.yaml` 的仓库

用 `assets/pre-commit-config.yaml`。它只含通用检查，`mixed-line-ending` 设为 `--fix=no`，不会改写文件：

```bash
pre-commit run --config <skill 目录>/assets/pre-commit-config.yaml --files $(git diff --name-only --cached)
```

仓库有自己的格式化器（black、prettier 等）时，以仓库的配置为准，不要用便携配置替代。

## 故障排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `pre-commit: command not found` | 没装，或不在 PATH 里 | 按上面的方式安装；`uv tool install` 装在 `~/.local/bin`，确认该目录在 PATH 里 |
| 首次运行卡在 `Initializing environment`，或克隆失败 | 钩子仓库要从 GitHub 克隆并建虚拟环境 | 给 git 配好代理（`git config --global http.proxy …`）后重试；必要时先 `pre-commit clean` |
| 安装某个钩子环境时报 Python 版本不兼容 | 钩子不支持当前解释器 | 换用项目要求的 Python 安装 pre-commit（上游 sglang 的 CI 用 3.12），或在配置里设置 `default_language_version` |
| `Unstaged files detected` 之后卡住或报 stash 错误 | pre-commit 运行前会把未暂存的改动先暂存起来 | 先把手头的改动提交或 `git stash`，再运行 |
| `don't commit to branch` 失败 | 正在直接提交到受保护的分支 | 切到特性分支，不要用 `SKIP` 绕过 |
| 新文件没有被检查 | 文件未被 git 跟踪 | 先 `git add` |
| Windows 上 `mixed-line-ending --fix=lf` 把整个工作区都改了，`git status` 出现大量“已修改” | 这个钩子把“存在非 LF 行”一律判失败并改写，纯 CRLF 文件也不例外；而 `core.autocrlf=true` 的机器检出的正是 CRLF | 给仓库加 `.gitattributes`（`* text=auto eol=lf`）并重新检出；没有 `.gitattributes` 的仓库改用 `--fix=no` |
| `git commit` 时不触发钩子 | `.git/hooks/pre-commit` 没装上，或它指向的解释器已被移动、卸载 | 重新 `pre-commit install` |
| 需要临时跳过一个钩子 | 有正当理由 | `SKIP=<hook-id> git commit`，并在 PR 里写明原因。`--no-verify` 会跳过全部钩子，只在维护者要求时使用 |
| `codespell` 把专有名词报成拼写错误（如 `CANN ==> CAN`） | 词不在它的词典里 | 把词加进 `.pre-commit-config.yaml` 里 codespell 的 `--ignore-words-list`；不要改写专有名词，也不要用 `SKIP` 绕过 |

## 读一份 pre-commit 配置

```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit   # 钩子仓库
    rev: v0.15.1                                          # 固定的版本
    hooks:
      - id: ruff-format          # 钩子仓库里定义的钩子名
        files: ^(python/|test/)  # 只对这些路径生效（正则）
        exclude: ^vendor/        # 排除的路径
        args: [--check]          # 传给工具的参数
        stages: [manual]         # 只在这些阶段运行：pre-commit、pre-push、manual
  - repo: local                  # 不拉取外部仓库，直接执行命令
    hooks:
      - id: my-check
        language: system         # 用当前系统直接运行 entry
        entry: python scripts/check.py
        pass_filenames: false    # 不把文件名追加到命令后面
```

侦察目标仓库时，把 `repo`、`id`、`args`、`files` 抄进规范卡片，就能知道它会检查什么、会不会改文件、作用于哪些路径。

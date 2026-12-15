---
name: git-pr-workflow
description: 从拉代码到 PR 合并的完整 git 贡献工作流：fork/clone、同步上游、建分支、pre-commit 整理格式、逐文件格式与可编译性检查、commit、push、按目标分支规范开 PR、跟进评审，含 SSH key 与令牌的使用规则。用户提到向 sglang、sglang-skills 或任何 GitHub 仓库贡献代码、提交 PR、拉代码、同步上游、push、pre-commit、格式化、检查能否编译通过、SSH key、密钥、令牌、PAT 时使用，即使没有明说 git。
---

# git-pr-workflow：从拉代码到 PR 合并

一套可复用的提交流程：先弄清目标仓库自己的规则，再按“同步 → 分支 → 修改 → 整理 → 验证 → 提交 → 推送 → PR → 跟进”走完。

规则永远以目标仓库**当前的文件**为准，不凭记忆。默认分支叫 `main` 还是 `master`、PR 标题必须是什么格式，各家都不同：sglang 的默认分支是 `main` 而不是 `master`，标题由 CI 正则强制校验。猜错一次就要返工。

下文 `<skill 目录>` 指本技能所在的目录（含 `scripts/`、`assets/`、`references/`），`BASE` 指目标分支在本地的引用：直推流程是 `origin/main`，fork 流程是 `upstream/main`。

## 五条原则

1. **规范来自仓库本身。** 每次先做第 0 步的侦察并产出规范卡片，再动手。
2. **一切经 PR。** 不直接提交或推送到默认分支，改动放在特性分支上。
3. **推送前过三道门。** `pre-commit run --all-files` 全绿、逐文件格式与可编译性检查通过、PR 标题校验通过。任何一道没过就不推送。
4. **只报告真实跑过的检查。** 说“编译通过”时要能指出对哪些文件跑了哪条命令、结果如何；跳过的检查要说明跳过了及原因。
5. **密钥先行，令牌其次。** git 传输优先 SSH；需要令牌时先查本机已有的，不乱要，也不外泄。

push、开 PR、改写历史（rebase、force push）是对外或不可逆的动作：用户在当前任务里明确要求了才做，并且做之前先展示要推送的内容（`git log --oneline "$BASE"..HEAD` 和 `git diff --stat "$BASE"...HEAD`）。

## 凭据与密钥

git 传输优先走 SSH。只有 `gh` 和 REST API 需要令牌，用到时先查本机已经有什么，不让用户重复提供：

1. **先查 SSH key**：`ls ~/.ssh/*.pub` 看有没有公钥，`ssh -T -o BatchMode=yes git@github.com` 看它是否已登记到 GitHub。回显 `Hi <用户名>!` 就可以用。
2. **没有 key，或 key 没登记**：停下来请用户配置，给出需要执行的命令，等用户完成后再继续。不替用户生成私钥，也不让用户把私钥内容贴进对话。
3. **SSH 可用**：克隆和推送一律用 `git@github.com:<owner>/<repo>.git`。已有的克隆若是 HTTPS 远端，用 `git remote set-url origin` 切换。
4. **需要令牌**（开 PR、评论、查 CI）：先查本地，即 `gh auth status`、`git credential fill`（只取用户名这一行）、环境变量 `GH_TOKEN`。有已存的凭据就用；没有就请用户选：安装 `gh` 并执行一次 `gh auth login`，或推送后用比较链接在网页上开 PR，后者不需要本地任何令牌。
5. **任何时候都不输出密钥**：不打印、不落盘、不提交私钥、令牌、口令。令牌只经管道直接交给要使用它的命令。

盘点、切换远端、查找与使用令牌的完整命令见 [references/credentials.md](references/credentials.md)。

## 第 0 步：侦察目标仓库的规范

花一分钟查清下面这些事。查不到就按“兜底默认”处理，并在 PR 里说明没有找到成文规范。

| 要确认 | 去哪里看 |
| --- | --- |
| 默认分支（PR 的 base，即“目标分支”） | 远端的 HEAD |
| 是否有推送权限 | 仓库权限 |
| 格式化与 lint 工具 | `.pre-commit-config.yaml`、`pyproject.toml` 的 `[tool.*]`、`ruff.toml`、`.isort.cfg`、`.clang-format`、`.editorconfig` |
| CI 实际怎么跑 lint | `.github/workflows/*.yml` |
| PR 标题规则 | 标题检查工作流、贡献指南 |
| PR 正文模板 | `.github/pull_request_template.md`（大小写都看） |
| 分支命名、提交流程 | `CONTRIBUTING.md`、`docs/**/contribution_guide*` |
| 提交签署要求 | 贡献指南 |

```bash
git ls-remote --symref https://github.com/<owner>/<repo>.git HEAD     # 第一行 ref: 指向的就是默认分支
gh repo view <owner>/<repo> --json defaultBranchRef,viewerPermission   # 没装 gh 时看仓库网页的 Settings
git ls-files                                                         # 上面这些文件在不在
grep -rn -E 'pre-commit run|ruff|clang-format' .github/workflows      # CI 实际执行的检查命令
grep -rniE 'title' .github/workflows CONTRIBUTING.md docs             # 标题规则
grep -rniE 'sign-?off|DCO|CLA' CONTRIBUTING.md docs                   # 签署与协议要求
```

把结果写成一张规范卡片。目标仓库是 sglang 或 sglang-skills 时，可以直接用 [references/sglang.md](references/sglang.md) 里核实过的卡片，但要按文末的命令确认上游没有变化。

**兜底默认**（仓库没有任何成文规范时）：分支名 `feat/<描述>`；标题用 Conventional Commits（`type(scope): description`）；正文写 Motivation、Changes、Verification 三节；格式检查用本技能的便携配置 `assets/pre-commit-config.yaml`。

## 第 1 步：拉代码

有推送权限（自己的仓库、组织内仓库）：

```bash
git clone git@github.com:<owner>/<repo>.git
cd <repo>
```

没有推送权限（例如上游 sglang）：先在 GitHub 上 fork，克隆自己的 fork，再把上游加为 `upstream`。公开仓库用 SSH 地址同样可以读取：

```bash
git clone git@github.com:<你的账号>/sglang.git
cd sglang
git remote add upstream git@github.com:sgl-project/sglang.git
git fetch upstream
```

已经有本地克隆时，开工前先同步默认分支。`--ff-only` 让“本地默认分支有分叉”这种情况直接报错，而不是悄悄产生一次合并：

```bash
git switch main
git pull --ff-only upstream main    # fork 流程；直推流程写成 git pull --ff-only
```

sglang 有一万四千多个文件，网络慢时用 `--filter=blob:none` 做部分克隆：历史完整，文件内容按需下载。

## 第 2 步：建分支

从刚同步好的默认分支切出来，名字跟随仓库约定（sglang 用 `feature/my-new-feature`）：

```bash
git switch -c feature/<简短描述>
```

一个分支只做一件事：一个 PR 对应一个可以独立说明、独立回滚的改动。

## 第 3 步：改代码

正常修改。注意两点：不要顺手格式化自己没碰过的文件，那会淹没真正的 diff；新文件要先 `git add`，否则下一步的 pre-commit 看不见它们，因为 pre-commit 只处理 git 已跟踪的文件。

## 第 4 步：用 pre-commit 整理格式

pre-commit 在本地运行仓库声明的格式化与 lint 规则，能自动修的直接修掉。上游的 lint CI 跑的就是同一条命令，本地全绿基本等于 CI 的 lint 能过。

```bash
pre-commit install                   # 一次性：安装 git hook，之后每次 commit 自动运行
pre-commit run --all-files           # 第一遍：会修复能修的，并报告剩下的问题
git add -u                           # 钩子改过的文件重新暂存
pre-commit run --all-files           # 再跑，直到每一项都是 Passed
```

需要跑第二遍，是因为修改了文件的钩子会被标记为失败（提醒你复核它的修改），必须重新暂存后再跑一遍确认全绿。只改了少数文件时（例如 sglang 这样的大仓库），只跑相关文件更快：

```bash
pre-commit run --files $(git diff --name-only --cached)
```

钩子修改了与自己改动无关的文件时，用 `git restore <文件>` 还原它们，只保留本次改动相关的修复。不要用 `SKIP=<hook>` 或 `git commit --no-verify` 绕过钩子；确实需要跳过时要在 PR 里写明原因。

仓库没有 `.pre-commit-config.yaml` 时，用本技能的便携配置：

```bash
pre-commit run --config <skill 目录>/assets/pre-commit-config.yaml --files $(git diff --name-only --cached)
```

安装方法、常用命令和故障排查（网络、Windows 换行、Python 版本）见 [references/pre-commit.md](references/pre-commit.md)。

## 第 5 步：逐文件检查格式与可编译性

pre-commit 只覆盖仓库配置了的检查，也不负责“代码能不能编译”。推送前对改动文件逐个过一遍：

```bash
python <skill 目录>/scripts/check_changed_files.py --base "$BASE"
```

它对每个改动文件做文本卫生检查（UTF-8、行尾空白、文件末尾换行、LF/CRLF 混用、冲突标记），再按类型解析或编译：`.py` 用 `compile()`，`.sh` 用 `bash -n`，JSON、YAML、TOML、XML、INI 解析，`SKILL.md` 校验 frontmatter 和相对链接。结果有四种状态：

- `PASS`：全部检查通过。
- `FAIL`：有问题，附具体原因和行号，退出码为 1。
- `WARN`：没有失败，但有检查被跳过或需要留意（例如原生代码的编译要走项目构建系统），并注明原因。
- `SKIP`：二进制文件。

“能编译通过”是分层的，脚本只覆盖最下面的两层。按改动的内容补齐上面的层，并如实汇报到哪一层：

| 层 | 含义 | 怎么做 |
| --- | --- | --- |
| 语法 | 能被解析、编译成字节码 | 脚本自动完成 |
| 导入 | 依赖齐全，模块能被加载 | `check_changed_files.py --import`（用项目虚拟环境的 python 运行） |
| 构建 | 原生代码能编译链接 | 走项目构建系统，例如 sglang 的 `uv pip install --prerelease=allow -e "python"` |
| 测试 | 行为正确 | 跑与改动相关的测试 |

各语言的具体命令见 [references/verification.md](references/verification.md)。

## 第 6 步：提交

明确地暂存文件，提交前过一眼暂存内容：

```bash
git add <本次改动涉及的路径>
git status                       # 不该进仓库的文件不要出现
git diff --cached --stat
git commit -m "type(scope): description"
```

提交信息用 Conventional Commits（`feat:`、`fix:`、`docs:`、`chore:`、`refactor:`、`test:`、`ci:` 等）。sglang 的 CI 只校验 PR 标题，不校验单个提交的信息。仓库要求签署（DCO）时加 `-s`。

## 第 7 步：推送

```bash
git log --oneline "$BASE"..HEAD            # 先看清楚要推的提交
git diff --stat "$BASE"...HEAD
git push -u origin feature/<简短描述>
```

根据评审意见补提交后直接再 `git push`。需要同步上游的新提交时优先 rebase，rebase 之后要重新验证再推：

```bash
git fetch upstream
git rebase upstream/main
# 冲突：解决后 git add <文件>，再 git rebase --continue
pre-commit run --all-files
python <skill 目录>/scripts/check_changed_files.py --base upstream/main
git push --force-with-lease
```

用 `--force-with-lease` 而不是 `--force`：远端分支被别人更新过时它会拒绝覆盖。

## 第 8 步：开 PR

先校验标题。规则由脚本的 `--style` 决定：`auto` 时仓库远端是 `sgl-project/sglang` 就按 sglang 的 CI 规则，否则按 Conventional Commits：

```bash
python <skill 目录>/scripts/check_pr_title.py --repo . "[Fix] attention: Fix KV cache indexing"
```

正文按仓库的 PR 模板填，每个章节都写真话：没有做基准测试就写“不涉及性能”，不要留空，也不要勾没做过的项。装了 GitHub CLI：

```bash
gh pr create --base main --head feature/<简短描述> --title "<校验通过的标题>" --body-file pr-body.md
```

没装 `gh`，或不想在本机保存令牌时，推送后用比较链接在网页上创建，标题和正文通过 URL 带过去。这条路不需要任何本地令牌：

```text
https://github.com/<owner>/<repo>/compare/main...<head-owner>:<分支>?quick_pull=1&title=<URL 编码的标题>&body=<URL 编码的正文>
```

没准备好评审就开 Draft，准备好再标记 ready for review（sglang 的 CI 不会在 Draft 上跑）。

## 第 9 步：跟进评审直到合并

- CI 没跑起来不等于失败：sglang 需要有权限的人打 `run-ci` 标签并批准当前提交，作者自己可以评论 `/rerun-failed-ci`。其他仓库先看 Checks 页签的说明。
- 每次回应评审意见都重复第 4 到第 7 步：修、pre-commit、逐文件检查、新提交、push。评审进行中不要 force push，除非维护者要求整理提交历史。
- 落后于目标分支时 rebase 并重新验证；合并方式（squash、merge commit）按仓库惯例。

## 收尾汇报

向用户汇报时带上：分支名与提交列表（`git log --oneline "$BASE"..HEAD`）、每项检查的命令与结果、PR 链接、被跳过的检查及原因、所有按“兜底默认”做的决定，以及这次走的是 SSH 还是哪个已存的令牌。

## 参考文件

| 文件 | 何时读 |
| --- | --- |
| [references/sglang.md](references/sglang.md) | 向 sgl-project/sglang 或 sglang-skills 提 PR 之前：核实过的规范卡片、PR 标题规则、CI 触发方式 |
| [references/credentials.md](references/credentials.md) | 检查 SSH key、把克隆切到 SSH、查找或使用令牌之前 |
| [references/pre-commit.md](references/pre-commit.md) | 安装 pre-commit、选择运行范围，或 pre-commit 报错、行为不符合预期时 |
| [references/verification.md](references/verification.md) | 需要判断“编译通过”具体指什么、某种语言或文件类型该怎么验证时 |
| [assets/pre-commit-config.yaml](assets/pre-commit-config.yaml) | 目标仓库没有自己的 pre-commit 配置时 |
| [scripts/check_pr_title.py](scripts/check_pr_title.py) | 开 PR 前校验标题 |
| [scripts/check_changed_files.py](scripts/check_changed_files.py) | 推送前逐文件检查 |

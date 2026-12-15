# 逐文件验证：格式正确与编译通过

## “编译通过”分五层

| 层 | 回答的问题 | 手段 | 由谁完成 |
| --- | --- | --- | --- |
| L0 文本卫生 | 编码、空白、换行是否干净 | UTF-8、行尾空白、文件末尾换行、换行符统一、冲突标记 | `check_changed_files.py`；pre-commit 的 `trailing-whitespace` 等 |
| L1 语法 | 能否被解析、编译 | `.py` 用 `compile()`，`.sh` 用 `bash -n`，配置文件解析 | `check_changed_files.py`；pre-commit 的 `check-ast`、`check-yaml` |
| L2 格式 | 是否符合仓库的格式化器 | `pre-commit run --files …` | pre-commit |
| L3 导入与类型 | 依赖是否齐全，模块能否被加载 | `python -c "import …"`；仓库使用时还有 `mypy`、`pyright` | `check_changed_files.py --import` |
| L4 构建与测试 | 原生代码能否编译链接，行为是否正确 | 项目构建系统、测试框架 | 项目自己的命令 |

汇报时说到哪一层。L1 通过只说明没有语法错误，不等于能 import，更不等于能运行。一个可以写进 PR 的表述：

> 对改动的 6 个 `.py` 文件执行了 `compile()` 检查（通过），对改动的 2 个模块执行了 `python -c "import …"`（通过），相关的 12 个单元测试通过。未运行 GPU 端到端测试。

## 按文件类型

| 类型 | 格式 | 语法与编译 | 备注 |
| --- | --- | --- | --- |
| `.py`、`.pyi` | `ruff format --check`、`isort --check-only`、`black --check`，以仓库配置为准 | `python -m py_compile <file>`；导入：`python -c "import pkg.mod"` | `py_compile` 不执行代码；导入会执行模块顶层代码，并要求依赖已安装 |
| `.sh`、`.bash` | `shfmt -d <file>` | `bash -n <file>`；`shellcheck <file>` | CRLF 换行的脚本在 Linux 上会报 `$'\r': command not found` |
| `.json`、`.ipynb` | `prettier --check` | `python -m json.tool <file>` | notebook 还要确认输出已清除（`nbstripout`） |
| `.yaml`、`.yml` | `prettier --check`、`yamlfmt` | `pre-commit run check-yaml --files <file>`；GitHub 工作流用 `actionlint` | YAML 1.1 会把 `no`、`on` 解析成布尔值，键名要加引号 |
| `.toml` | 无 | `python -c "import sys, tomllib; tomllib.load(open(sys.argv[1], 'rb'))" <file>` | 需要 Python 3.11 及以上 |
| `.ini`、`.cfg`、`.editorconfig` | 无 | `configparser` 解析 | |
| `.md`、`.mdx` | `prettier --check`、`markdownlint`、`codespell` | 围栏代码块闭合；相对链接存在；文档站的内链检查 | `SKILL.md` 的 frontmatter：`name` 为 kebab-case 且等于目录名，`description` 非空 |
| C、C++、`.cu`、头文件 | `clang-format --dry-run --Werror <file>` | 项目的构建系统（cmake、`pip install -e` 等） | 没有构建系统就无法单独编译一个源文件 |
| `.rs` | `cargo fmt --check` | `cargo check`、`cargo clippy` | 以 crate 为单位，不按单个文件 |
| `.js`、`.mjs`、`.cjs` | `prettier --check` | `node --check <file>` | |
| `.ts`、`.tsx`、`.jsx` | `prettier --check` | `tsc --noEmit`、项目的 build | |
| `Dockerfile`、`Makefile` | `hadolint`（可选） | `make -n <target>`，只展开命令不执行 | |
| `.proto`、`.sql`、`.go`、`.java` 等 | 对应工具链 | 对应工具链 | 脚本只做 L0 检查，并标注为 `WARN` |

## 脚本能做什么、不能做什么

`scripts/check_changed_files.py` 不依赖第三方包，覆盖 L0 和 L1，外加 `SKILL.md` 的 frontmatter 与相对链接：

```bash
python scripts/check_changed_files.py --base origin/main     # 分支相对目标分支的改动，加上未提交的改动
python scripts/check_changed_files.py --staged                # 只查已暂存的文件
python scripts/check_changed_files.py --all                   # 全部已跟踪文件
python scripts/check_changed_files.py path/to/a.py            # 指定文件
python scripts/check_changed_files.py --import --python .venv/bin/python   # 追加导入冒烟；Windows 上是 .venv\Scripts\python.exe
python scripts/check_changed_files.py --pre-commit            # 追加 pre-commit run --files，钩子可能自动修复
```

省略 `--base` 时脚本按 `origin/HEAD`、`main`、`master` 的顺序推断目标分支；fork 流程里 `origin/HEAD` 指向自己的 fork，要显式写 `--base upstream/main`。

它做不到、需要你补的：仓库特定格式化器的 `--check`（交给 pre-commit）、原生代码的编译（走构建系统）、类型检查、测试。被跳过的检查以 `WARN` 标出并写明原因，汇报时带上。

## 环境里的工具齐不齐

L1 以上的检查依赖工具。动手前确认版本，并确认用的是项目环境里的那一个：

```bash
python --version && which python          # 应是项目虚拟环境里的解释器
ruff --version && isort --version-number  # 仓库用到时才需要
pre-commit --version
```

工具缺失时如实报告“该项检查因缺少某个工具未执行”，不要用“应该没问题”代替。

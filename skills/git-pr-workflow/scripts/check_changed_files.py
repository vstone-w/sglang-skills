"""逐文件检查改动文件的格式与可编译性，在 push 之前给出一张清单。

默认只读：不修改文件、不安装依赖，除 git 外只依赖标准库。

用法::

    python check_changed_files.py                       # 当前分支相对默认分支的改动 + 未提交改动
    python check_changed_files.py --base upstream/main  # 指定对比基线（即 PR 的目标分支）
    python check_changed_files.py --staged              # 只查已暂存的文件
    python check_changed_files.py --all                 # 仓库内全部已跟踪文件
    python check_changed_files.py a.py b.md             # 只查指定文件
    python check_changed_files.py --import              # 额外对改动的 Python 模块做导入冒烟
    python check_changed_files.py --pre-commit          # 额外跑 pre-commit run --files（可能自动修复）

退出码：0 全部通过；1 有失败；2 参数或 git 错误。

检查分四层，每一层都对应一次真实执行的解析或命令（详见 references/verification.md）：

- text：UTF-8、行尾空白、文件末尾换行、LF/CRLF 混用、冲突标记
- syntax：按类型解析或编译：.py 用 compile()，.sh 用 bash -n，JSON/YAML/TOML/XML/INI 解析
- import：仅 --import，在项目环境里真正 import 改动的 Python 模块
- format：仅 --pre-commit，交给仓库自己的 .pre-commit-config.yaml

原生代码（C/C++/CUDA/Rust）的编译要走项目的构建系统，这里只做 text 检查并给出提示。
"""

from __future__ import annotations

import argparse
import configparser
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

try:
    import tomllib
except ImportError:  # Python < 3.11
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
STATUS_RANK = {FAIL: 3, WARN: 2, SKIP: 1, PASS: 0}
STATUS_LABEL = {FAIL: "失败", WARN: "需留意", PASS: "通过", SKIP: "跳过"}

BINARY_SUFFIXES = frozenset(
    ".png .jpg .jpeg .gif .webp .ico .bmp .pdf .zip .gz .tgz .xz .bz2 .7z .rar "
    ".jar .class .exe .dll .so .dylib .a .o .obj .lib .pyc .pyd .whl .egg "
    ".pt .pth .ppt .safetensors .bin .ttf .otf .woff .woff2 .mp3 .mp4 .mov .wav".split()
)
PY_SUFFIXES = (".py", ".pyi")
SHELL_SUFFIXES = (".sh", ".bash")
MARKDOWN_SUFFIXES = (".md", ".mdx")
JSON_SUFFIXES = (".json", ".ipynb")
YAML_SUFFIXES = (".yaml", ".yml")
XML_SUFFIXES = (".xml", ".svg", ".xsd", ".xsl")
JS_SUFFIXES = (".js", ".mjs", ".cjs")
NATIVE_SUFFIXES = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cu",
    ".cuh",
)
# 这些类型没有可做的语法检查，只做文本卫生检查
TEXT_ONLY_SUFFIXES = (".txt", ".csv", ".tsv", ".rst", ".log", ".in", ".patch", ".diff")
TEXT_ONLY_NAMES = (
    ".gitignore",
    ".gitattributes",
    ".gitmodules",
    ".dockerignore",
    ".mailmap",
    ".gitkeep",
    ".env.example",
    "LICENSE",
    "Makefile",
    "Dockerfile",
)

CONFLICT_START_RE = re.compile(rb"^<{7} ", re.MULTILINE)
CONFLICT_END_RE = re.compile(rb"^>{7} ", re.MULTILINE)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
INLINE_CODE_RE = re.compile(r"(`+)[^\n]*?\1")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REF_LINK_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$", re.MULTILINE)

IMPORT_PREFIX = "::import-report::"
IMPORT_DRIVER = (
    "import importlib, json, sys\n"
    f"for name in sys.argv[1:]:\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "        print('{prefix}' + json.dumps(dict(name=name, ok=True)))\n"
    "    except BaseException as exc:  # import 阶段 sys.exit() 也要算失败\n"
    "        print('{prefix}' + json.dumps(dict(name=name, ok=False, "
    "error=type(exc).__name__ + ': ' + str(exc))))\n"
).format(prefix=IMPORT_PREFIX)


@dataclass
class Result:
    path: str
    checks: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    skipped: bool = False

    @property
    def status(self) -> str:
        if self.problems:
            return FAIL
        if self.skipped:
            return SKIP
        return WARN if self.notes else PASS


class GitError(Exception):
    """git 命令失败，或仓库状态不满足前提。"""


def git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip()
        raise GitError(message or f"git {' '.join(args)} 执行失败")
    return proc.stdout.decode("utf-8", "replace")


def git_names(repo: Path, *args: str) -> list[str]:
    return [name for name in git(repo, *args).split("\0") if name]


def default_branch(repo: Path) -> str | None:
    """PR 的目标分支：先看 origin/HEAD 指向哪，再依次猜 main、master。"""
    try:
        ref = git(repo, "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD").strip()
    except GitError:
        ref = ""
    if ref.startswith("refs/remotes/origin/"):
        return "origin/" + ref.removeprefix("refs/remotes/origin/")
    for name in ("main", "master"):
        for ref_prefix, prefix in (
            ("refs/remotes/origin/", "origin/"),
            ("refs/heads/", ""),
        ):
            found = git(
                repo, "for-each-ref", "--format=%(refname)", ref_prefix + name
            ).strip()
            if found:
                return prefix + name
    return None


def collect_files(args: argparse.Namespace, repo: Path) -> tuple[list[str], str]:
    """返回要检查的文件（相对仓库根目录的路径）和范围说明。"""
    if args.files:
        names = []
        for item in args.files:
            try:
                names.append(Path(item).resolve().relative_to(repo).as_posix())
            except ValueError as exc:
                raise GitError(f"{item} 不在仓库内") from exc
        return names, f"指定的 {len(names)} 个文件"
    if args.all:
        return git_names(repo, "ls-files", "-z"), "仓库内全部已跟踪文件"
    if args.staged:
        names = git_names(
            repo, "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"
        )
        return names, "已暂存的文件"
    try:
        git(repo, "rev-parse", "--verify", "--quiet", "HEAD")
    except GitError:
        names = git_names(
            repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
        )
        return names, "仓库还没有提交：全部已跟踪与未忽略的文件"
    base = args.base or default_branch(repo)
    if base is None:
        raise GitError("无法确定目标分支，请用 --base 指定，例如 --base origin/main")
    try:
        merge_base = git(repo, "merge-base", base, "HEAD").strip()
    except GitError as exc:
        raise GitError(f"无法与 {base} 找到共同祖先（{exc}）") from exc
    names = git_names(
        repo, "diff", "--name-only", "-z", "--diff-filter=ACMR", merge_base
    )
    names += git_names(repo, "ls-files", "-z", "--others", "--exclude-standard")
    scope = f"当前分支相对 {base}（merge-base {merge_base[:9]}）的改动，加上未跟踪文件"
    return names, scope


def _has_trailing_whitespace(line: str, markdown: bool) -> bool:
    stripped = line.rstrip(" \t")
    if line == stripped:
        return False
    # Markdown 里行尾恰好两个空格表示硬换行，pre-commit 的 trailing-whitespace 同样放行
    return not (markdown and line == stripped + "  ")


def check_text(raw: bytes, markdown: bool) -> list[str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"不是合法 UTF-8（{exc.reason}，字节偏移 {exc.start}）"]
    problems: list[str] = []
    crlf = text.count("\r\n")
    if text.count("\r") != crlf:
        problems.append("含孤立的 CR 换行符")
    if crlf and crlf != text.count("\n"):
        lf = text.count("\n") - crlf
        problems.append(f"LF/CRLF 混用（{crlf} 行 CRLF，{lf} 行 LF）")
    text = text.replace("\r\n", "\n")
    trailing = [
        number
        for number, line in enumerate(text.split("\n"), 1)
        if _has_trailing_whitespace(line, markdown)
    ]
    if trailing:
        problems.append(f"{len(trailing)} 行有行尾空白（首次在第 {trailing[0]} 行）")
    if text and not text.endswith("\n"):
        problems.append("文件末尾缺少换行符")
    elif text.endswith("\n\n"):
        problems.append("文件末尾有多余空行")
    if CONFLICT_START_RE.search(raw) or CONFLICT_END_RE.search(raw):
        problems.append("含合并冲突标记")
    return problems


def check_python(path: str, text: str) -> list[str]:
    """compile() 只把源码编译成字节码，不执行代码，也不写 .pyc。"""
    try:
        compile(text, path, "exec", dont_inherit=True)
    except SyntaxError as exc:
        where = f"第 {exc.lineno} 行" if exc.lineno else ""
        where += f"第 {exc.offset} 列" if exc.offset else ""
        return [f"Python 语法错误（{where}）：{exc.msg}"]
    except ValueError as exc:  # 例如源码里有 NUL 字节
        return [f"Python 源码无法编译：{exc}"]
    return []


def _run_tool(argv: list[str], cwd: Path, label: str) -> tuple[list[str], list[str]]:
    """跑一个外部检查工具。找不到工具时给出一条说明，而不是判失败。"""
    if shutil.which(argv[0]) is None:
        return [], [f"未找到 {argv[0]}，未做检查（{label}）"]
    proc = subprocess.run(argv, cwd=cwd, capture_output=True)
    if proc.returncode == 0:
        return [], []
    detail = proc.stderr.decode("utf-8", "replace").strip()
    detail = detail or proc.stdout.decode("utf-8", "replace").strip()
    return [
        f"{label} 未通过：{detail.splitlines()[0] if detail else '退出码 ' + str(proc.returncode)}"
    ], []


def _parse(parse, data, label: str) -> tuple[list[str], list[str]]:
    try:
        parse(data)
    except Exception as exc:  # 各解析器的异常类型不同，一律视为解析失败
        return [f"{label} 解析失败：{' '.join(str(exc).split())[:300]}"], []
    return [], []


def check_yaml(path: Path, text: str, repo: Path) -> tuple[list[str], list[str]]:
    try:
        import yaml
    except ImportError:
        return _check_yaml_with_pre_commit(path, repo)
    try:
        list(yaml.safe_load_all(text))
    except yaml.YAMLError as exc:
        return [f"YAML 解析失败：{' '.join(str(exc).split())[:300]}"], []
    return [], []


def _check_yaml_with_pre_commit(path: Path, repo: Path) -> tuple[list[str], list[str]]:
    """没装 PyYAML 时，借仓库 pre-commit 配置里的 check-yaml 做只读解析。"""
    exe = shutil.which("pre-commit")
    config = repo / ".pre-commit-config.yaml"
    try:
        available = exe is not None and "check-yaml" in config.read_text(
            encoding="utf-8"
        )
    except OSError:
        available = False
    if not available:
        return [], ["未安装 PyYAML，也未找到可用的 check-yaml，未解析 YAML"]
    proc = subprocess.run(
        [exe, "run", "check-yaml", "--files", path.as_posix()],
        cwd=repo,
        capture_output=True,
    )
    output = proc.stdout.decode("utf-8", "replace")
    output += proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        return [
            f"check-yaml 未通过：{_pre_commit_detail(output) or proc.returncode}"
        ], []
    if "Passed" not in output:
        # 文件被钩子的 files/exclude 规则跳过时 pre-commit 也返回 0，这不算检查过
        return [], [
            "check-yaml 没有处理该文件（被 files/exclude 规则跳过），未解析 YAML"
        ]
    return [], []


def _pre_commit_detail(output: str) -> str:
    """从 pre-commit 的输出里取第一条真正的错误信息，去掉状态行。"""
    for line in output.splitlines():
        stripped = line.strip()
        if (
            stripped
            and not stripped.startswith("- ")
            and not stripped.endswith(("Passed", "Failed", "Skipped"))
        ):
            return stripped
    return ""


def check_toml(text: str) -> tuple[list[str], list[str]]:
    if tomllib is None:
        return [], ["Python < 3.11 且未安装 tomli，未解析 TOML"]
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return [f"TOML 解析失败：{exc}"], []
    return [], []


def _looks_like_ini(text: str) -> bool:
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and stripped[0] not in "#;":
            return stripped.startswith("[")
    return True


def check_ini(text: str) -> list[str]:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    return _parse(parser.read_string, text, "INI")[0]


def split_frontmatter(text: str) -> tuple[str | None, str]:
    lines = text.split("\n")
    if lines and lines[0].strip() == "---":
        for number in range(1, len(lines)):
            if lines[number].strip() == "---":
                return "\n".join(lines[1:number]), "\n".join(lines[number + 1 :])
    return None, text


def parse_frontmatter(block: str) -> dict[str, object]:
    """frontmatter 转成字典。装有 PyYAML 就用它，否则退回内置的简化解析。"""
    try:
        import yaml
    except ImportError:
        return parse_frontmatter_lines(block)
    data = yaml.safe_load(block)
    return data if isinstance(data, dict) else {}


def parse_frontmatter_lines(block: str) -> dict[str, object]:
    """不依赖 PyYAML 的 frontmatter 解析：支持单行值和 |、> 块标量。"""
    result: dict[str, object] = {}
    current = None
    for line in block.split("\n"):
        head = re.match(r"^([A-Za-z_][\w-]*):[ \t]*(.*)$", line)
        if head:
            current = head.group(1)
            value = head.group(2).strip()
            if value in ("|", "|-", "|+", ">", ">-", ">+"):
                result[current] = ""
            elif len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                result[current] = value[1:-1]
            else:
                result[current] = value
        elif current is not None and line[:1] in (" ", "\t"):
            previous = str(result[current])
            result[current] = f"{previous} {line.strip()}" if previous else line.strip()
    return result


def check_skill(path: Path, block: str | None) -> list[str]:
    """SKILL.md 的 frontmatter：name 是 kebab-case 且等于目录名，description 非空。"""
    if block is None:
        return ["SKILL.md 缺少 frontmatter（首行应为 ---）"]
    data = parse_frontmatter(block)
    problems = []
    name = data.get("name")
    if not isinstance(name, str) or not name:
        problems.append("frontmatter 缺少 name")
    else:
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            problems.append(f"name 必须是小写 kebab-case：{name!r}")
        if len(name) > 64:
            problems.append(f"name 长度 {len(name)} 超过 64")
        if name != path.parent.name:
            problems.append(
                f"name（{name!r}）必须与所在目录名一致：{path.parent.name!r}"
            )
    description = data.get("description")
    if not isinstance(description, str) or not description.strip():
        problems.append("frontmatter 缺少非空的 description（它决定技能何时被触发）")
    return problems


def strip_code(text: str) -> tuple[str, list[str]]:
    """去掉围栏代码块和行内代码，避免把示例里的链接当真。围栏没闭合时报告。"""
    kept: list[str] = []
    closing: str | None = None
    for line in text.split("\n"):
        fence = FENCE_RE.match(line)
        if closing is None:
            if fence:
                closing = fence.group(1)
            else:
                kept.append(line)
        elif (
            fence
            and not fence.group(2).strip()
            and fence.group(1)[0] == closing[0]
            and len(fence.group(1)) >= len(closing)
        ):
            closing = None
    body = INLINE_CODE_RE.sub("", "\n".join(kept))
    return body, ["代码围栏没有闭合（``` 或 ~~~）"] if closing is not None else []


def check_links(path: Path, text: str) -> list[str]:
    problems = []
    for match in [*LINK_RE.finditer(text), *REF_LINK_RE.finditer(text)]:
        target = match.group(1)
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target) or target.startswith(
            ("#", "/")
        ):
            continue  # 外部链接、页内锚点、站点根相对路径：不在这里验证
        if re.match(r"^[A-Za-z]:[\\/]", target):
            continue  # Windows 绝对路径
        target = unquote(target.split("#", 1)[0].split("?", 1)[0])
        if target and not (path.parent / target).exists():
            problems.append(f"链接目标不存在：{match.group(1)}")
    return problems


def _has_clang_format_config(repo: Path, path: Path) -> bool:
    directory = path.parent
    while True:
        if (directory / ".clang-format").is_file():
            return True
        if directory == repo:
            return False
        directory = directory.parent


def check_file(repo: Path, name: str) -> Result:
    path = repo / name
    result = Result(path=name)
    suffix = path.suffix.lower()
    if suffix in BINARY_SUFFIXES:
        result.checks.append("binary")
        result.skipped = True
        return result
    try:
        raw = path.read_bytes()
    except OSError as exc:
        result.problems.append(f"无法读取：{exc}")
        return result
    if b"\0" in raw[:8192]:
        result.checks.append("binary")
        result.skipped = True
        return result

    markdown = suffix in MARKDOWN_SUFFIXES
    result.checks.append("text")
    result.problems += check_text(raw, markdown)
    if raw.startswith(b"\xef\xbb\xbf"):
        result.notes.append("带 UTF-8 BOM")
    text = raw.decode("utf-8", "replace")
    problems: list[str] = []
    notes: list[str] = []

    if suffix in PY_SUFFIXES:
        result.checks.append("compile")
        problems = check_python(name, text)
    elif suffix in SHELL_SUFFIXES:
        result.checks.append("bash -n")
        problems, notes = _run_tool(["bash", "-n", path.as_posix()], repo, "bash -n")
    elif suffix in JSON_SUFFIXES:
        result.checks.append("json")
        problems, notes = _parse(json.loads, text, "JSON")
    elif suffix in YAML_SUFFIXES:
        result.checks.append("yaml")
        problems, notes = check_yaml(path, text, repo)
    elif suffix == ".toml":
        result.checks.append("toml")
        problems, notes = check_toml(text)
    elif suffix in XML_SUFFIXES:
        result.checks.append("xml")
        problems, notes = _parse(ET.fromstring, raw, "XML")
    elif (
        suffix == ".ini"
        or path.name == ".editorconfig"
        or (suffix == ".cfg" and _looks_like_ini(text))
    ):
        result.checks.append("ini")
        problems = check_ini(text)
    elif suffix in JS_SUFFIXES:
        result.checks.append("node --check")
        problems, notes = _run_tool(
            ["node", "--check", path.as_posix()], repo, "node --check"
        )
    elif markdown:
        result.checks.append("markdown")
        frontmatter, body = split_frontmatter(text)
        if path.name == "SKILL.md":
            result.checks.append("skill-frontmatter")
            problems = check_skill(path, frontmatter)
        body, fence_problems = strip_code(body)
        problems = problems + fence_problems + check_links(path, body)
    elif suffix == ".rs":
        notes = ["Rust 按整个 crate 做格式与编译检查：cargo fmt --check、cargo check"]
    elif suffix in NATIVE_SUFFIXES:
        if _has_clang_format_config(repo, path):
            result.checks.append("clang-format")
            argv = ["clang-format", "--dry-run", "--Werror", path.as_posix()]
            problems, notes = _run_tool(argv, repo, "clang-format")
        else:
            notes = ["未找到 .clang-format，未做格式检查"]
        notes.append("编译需走项目构建系统（见 references/verification.md）")
    elif suffix not in TEXT_ONLY_SUFFIXES and path.name not in TEXT_ONLY_NAMES:
        notes = ["该类型没有内置的语法或格式检查，请用对应工具链验证"]

    result.problems += problems
    result.notes += notes
    return result


def python_module(repo: Path, name: str) -> tuple[str, Path]:
    """由仓库相对路径推出（模块名, 导入根目录）。导入根目录是最外层带 __init__.py 的包目录的上一级。"""
    directory = Path(name).parent
    module = Path(name).stem
    while (repo / directory / "__init__.py").is_file():
        if str(directory) == ".":
            break
        module = f"{directory.name}.{module}"
        directory = directory.parent
    return module, directory


def run_imports(repo: Path, results: list[Result], python: str) -> None:
    """在导入根目录下用项目环境的 python 逐个 import 改动的 Python 模块，结果写回 Result。"""
    by_module: dict[str, Result] = {}
    groups: dict[str, list[str]] = {}
    for result in results:
        if result.path.endswith(".py"):
            module, root = python_module(repo, result.path)
            by_module[module] = result
            groups.setdefault(root.as_posix(), []).append(module)
    for root, modules in groups.items():
        argv = [python, "-c", IMPORT_DRIVER, *modules]
        try:
            proc = subprocess.run(
                argv,
                cwd=repo / root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            for module in modules:
                by_module[module].problems.append(f"import 未能执行：{exc}")
            continue
        reports = [
            json.loads(line[len(IMPORT_PREFIX) :])
            for line in proc.stdout.splitlines()
            if line.startswith(IMPORT_PREFIX)
        ]
        for module in modules:
            by_module[module].checks.append("import")
        if not reports:
            for module in modules:
                by_module[module].problems.append(
                    f"import 没有返回结果：{(proc.stderr.strip() or proc.stdout.strip())[:300]}"
                )
            continue
        for report in reports:
            if not report["ok"]:
                by_module[report["name"]].problems.append(
                    f"import 失败：{report['error'][:300]}"
                )


def run_pre_commit(repo: Path, results: list[Result]) -> bool:
    """把改动文件交给仓库自己的 .pre-commit-config.yaml。钩子可能自动修改文件。"""
    exe = shutil.which("pre-commit")
    if exe is None or not (repo / ".pre-commit-config.yaml").is_file():
        missing = "pre-commit" if exe is None else ".pre-commit-config.yaml"
        print(f"pre-commit: 仓库里找不到 {missing}，已跳过")
        return True
    names = [result.path for result in results if not result.skipped]
    ok = True
    for start in range(0, len(names), 50):  # Windows 命令行长度有限，分批
        proc = subprocess.run(
            [exe, "run", "--files", *names[start : start + 50]], cwd=repo
        )
        ok = ok and proc.returncode == 0
    if not ok:
        print(
            "pre-commit: 有钩子未通过（见上方输出）。钩子若改了文件，git add 后需要重跑。"
        )
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="逐文件检查改动文件的格式与可编译性")
    parser.add_argument(
        "files", nargs="*", help="只检查这些文件；省略时按下面的模式选取"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true", help="只检查已暂存的文件")
    mode.add_argument("--all", action="store_true", help="检查仓库内全部已跟踪文件")
    parser.add_argument(
        "--base",
        help="对比基线（PR 的目标分支）；默认自动检测 origin/HEAD、main、master",
    )
    parser.add_argument(
        "--repo", type=Path, default=Path("."), help="仓库内的任意路径（默认当前目录）"
    )
    parser.add_argument(
        "--import",
        dest="import_modules",
        action="store_true",
        help="额外对改动的 Python 模块做导入冒烟",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="--import 使用的解释器；用项目虚拟环境里的 python",
    )
    parser.add_argument(
        "--pre-commit",
        action="store_true",
        help="额外跑 pre-commit run --files（钩子可能自动修复）",
    )
    args = parser.parse_args(argv)

    try:
        top = git(args.repo, "rev-parse", "--show-toplevel").strip()
        repo = Path(top).resolve()
        names, scope = collect_files(args, repo)
    except GitError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2

    results: list[Result] = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        if (repo / name).is_file():  # 已删除的文件不检查
            results.append(check_file(repo, name))
    if not results:
        print(f"范围: {scope}\n没有需要检查的文件。")
        return 0

    print(f"范围: {scope}")
    if args.pre_commit:
        print("---- pre-commit ----")
    pre_commit_ok = run_pre_commit(repo, results) if args.pre_commit else True
    if args.import_modules:
        run_imports(repo, results, args.python)

    results.sort(key=lambda result: (-STATUS_RANK[result.status], result.path))
    for result in results:
        print(f"{result.status:<4}  {result.path}  [{', '.join(result.checks)}]")
        for problem in result.problems:
            print(f"       - {problem}")
        for note in result.notes:
            print(f"       · {note}")
    counts = Counter(result.status for result in results)
    summary = "，".join(
        f"{STATUS_LABEL[status]} {counts[status]}"
        for status in (FAIL, WARN, PASS, SKIP)
        if counts[status]
    )
    print(f"合计 {len(results)} 个文件：{summary}")
    return 1 if counts[FAIL] or not pre_commit_ok else 0


if __name__ == "__main__":
    # 管道和重定向下固定用 UTF-8，否则 Windows 上会按本地代码页（如 GBK）输出
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())

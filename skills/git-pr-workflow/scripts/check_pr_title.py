"""在开 PR 之前，按目标仓库的规则校验 PR 标题。

用法::

    python check_pr_title.py "[Fix] attention: Fix KV cache indexing"
    python check_pr_title.py --style sglang --stdin < title.txt
    python check_pr_title.py --style auto --repo . "feat(skills): add skill"

规则来源：

- ``sglang``：移植自 sgl-project/sglang 的 ``.github/workflows/pr-title.yml``
  （“Validate PR title” 步骤，核实于 f78d9ce，2026-12-15）。上游改了规则时，以工作流文件为准。
- ``conventional``：Conventional Commits（取 commitlint config-conventional 的核心约束），
  用于没有标题检查的仓库，保持风格统一。

脚本只在本地校验，不会创建或修改 PR。
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

SGLANG_TYPES = ("Feat", "Fix", "Refactor", "Perf", "Doc", "Test", "CI", "Chore", "Misc")
SGLANG_BRANDS = ("Intel", "Apple", "Huawei", "Ascend")
SGLANG_FORMAT = "[Type] scope: title 或 [Type] [Hardware] scope: title"
SGLANG_EXAMPLE = "[Fix] attention: Fix KV cache indexing"
SGLANG_REMOTE = re.compile(r"[:/]sgl-project/sglang(?:\.git)?/?$")

# JavaScript 正则的 `$`（不带 m 标志）只匹配字符串末尾，Python 的 `$` 还会匹配末尾换行之前。
# 这里用 `\Z`，让“末尾多一个换行”的标题判失败，与 CI 行为一致。
# 两边 `\S` 的定义只在个别 Unicode 空白字符上不同，不影响正常标题。
SGLANG_RE = re.compile(
    rf"^\[(?P<type>{'|'.join(SGLANG_TYPES)})\] "
    r"(?:\[(?P<hardware>[A-Za-z0-9][A-Za-z0-9._+-]*)\] )?"
    r"(?P<scope>[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*): "
    r"(?P<title>\S(?:[^\r\n]*\S)?)\Z"
)
SGLANG_REVERT_RE = re.compile(r'^Revert "\S(?:[^\r\n]*\S)?"\Z')

CONVENTIONAL_TYPES = (
    "build",
    "chore",
    "ci",
    "docs",
    "feat",
    "fix",
    "perf",
    "refactor",
    "revert",
    "style",
    "test",
)
CONVENTIONAL_FORMAT = "type(scope)!: description"
CONVENTIONAL_EXAMPLE = "feat(skills): add git-pr-workflow skill"
CONVENTIONAL_MAX_HEADER = 100  # commitlint config-conventional 的 header-max-length
CONVENTIONAL_RE = re.compile(
    rf"^(?P<type>{'|'.join(CONVENTIONAL_TYPES)})"
    r"(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: (?P<subject>.+?)\Z",
    re.DOTALL,
)


def _sglang_hardware_ok(hardware: str | None) -> bool:
    """硬件标签可省略；写了就必须全大写，只有四个品牌名保留规范拼写。"""
    if hardware is None:
        return True
    brand = next((b for b in SGLANG_BRANDS if b.lower() == hardware.lower()), None)
    return hardware == (brand or hardware.upper())


def _one_space(after: str) -> bool:
    """`after` 是某个字段之后的内容：必须恰好以一个空格开头。"""
    return after.startswith(" ") and not after.startswith(("  ", "\t"))


def _sglang_hints(title: str) -> list[str]:
    """整体不匹配时尽量指出具体原因。只用于提示，不参与判定。"""
    problems: list[str] = []
    body = title.strip()
    if body.lower().startswith("revert"):
        problems.append('Revert 标题须保持 GitHub 默认格式：Revert "原始标题"。')
        return problems

    head = re.match(r"^\[(?P<type>[^\]\r\n]*)\](?P<rest>.*)", body, re.DOTALL)
    if head is None:
        problems.append(f"缺少 [Type] 前缀；期望格式：{SGLANG_FORMAT}。")
        return problems
    if head.group("type") not in SGLANG_TYPES:
        problems.append(
            f"Type 必须是 {'、'.join(SGLANG_TYPES)} 之一（区分大小写）；"
            f"当前是 [{head.group('type')}]。"
        )
    rest = head.group("rest")
    if not _one_space(rest):
        problems.append(f"[Type] 后面必须有且只有一个空格；示例：{SGLANG_EXAMPLE}。")
        return problems
    rest = rest[1:]

    if rest.startswith("["):
        hardware = re.match(r"^\[(?P<hw>[^\]]*)\](?P<after>.*)", rest, re.DOTALL)
        if hardware is None:
            problems.append("[Hardware] 没有闭合的 ]。")
            return problems
        tag = hardware.group("hw")
        if not tag:
            problems.append("[Hardware] 不能为空。")
        elif " " in tag:
            problems.append(
                "[Hardware] 只能是一个不含空格的标签，例如 [AMD]、[NVIDIA]。"
            )
        elif not _sglang_hardware_ok(tag):
            problems.append(
                f"Hardware 须全大写（如 AMD、NVIDIA、MI300X），"
                f"只有 {'/'.join(SGLANG_BRANDS)} 保留规范拼写；当前是 [{tag}]。"
            )
        after = hardware.group("after")
        if after.startswith("["):
            problems.append("最多只能有一个 [Hardware]。")
        if not _one_space(after):
            problems.append("[Hardware] 后面必须有且只有一个空格。")
            return problems
        rest = after[1:]

    if ":" not in rest:
        problems.append(f"缺少“scope: ”；期望格式：{SGLANG_FORMAT}。")
        return problems
    scope, after = rest.split(":", 1)
    if not scope:
        problems.append(
            "scope 不能为空：填模块名或模型名，例如 attention、diffusion/scheduler。"
        )
    elif not re.fullmatch(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*", scope):
        problems.append(
            f"scope 只能由字母、数字和 . _ / - 组成（子模块用 /），不能含空格；当前是 {scope!r}。"
        )
    if not _one_space(after):
        problems.append("冒号后必须有且只有一个空格。")
        return problems
    if not after[1:].strip():
        problems.append("冒号后的 title 不能为空。")
    elif after[1:] != after[1:].rstrip():
        problems.append("title 末尾不能有空格。")
    return problems


def check_sglang(title: str) -> list[str]:
    """返回问题列表；空列表表示标题合规。判定逻辑与上游 CI 一致。"""
    if "\n" in title or "\r" in title:
        return ["标题不能包含换行。"]
    problems: list[str] = []
    if title != title.strip():
        problems.append("标题首尾不能有空白字符。")
    match = SGLANG_RE.match(title)
    if not (match and _sglang_hardware_ok(match.group("hardware"))):
        if not SGLANG_REVERT_RE.match(title):
            problems.extend(_sglang_hints(title))
    return problems


def _conventional_hints(title: str) -> list[str]:
    problems: list[str] = []
    body = title.strip()
    head = re.match(r"^(?P<type>[^\s(:]+)(?P<rest>.*)", body, re.DOTALL)
    if head is None:
        problems.append(
            f"缺少 type 前缀；期望格式：{CONVENTIONAL_FORMAT}，例如 {CONVENTIONAL_EXAMPLE}。"
        )
        return problems
    if head.group("type") not in CONVENTIONAL_TYPES:
        problems.append(
            f"type 必须是 {'、'.join(CONVENTIONAL_TYPES)} 之一（小写）；"
            f"当前是 {head.group('type')!r}。"
        )
    rest = head.group("rest")
    if rest.startswith("("):
        scope = re.match(r"^\((?P<scope>[^)]*)\)", rest)
        if scope is None:
            problems.append("scope 的括号没有闭合。")
        elif not scope.group("scope"):
            problems.append(
                "scope 不能为空：写成 type: description 或 type(scope): description。"
            )
        elif re.search(r"\s", scope.group("scope")):
            problems.append("scope 不能含空白字符。")
    if ": " not in body and ":" in body:
        problems.append("冒号后必须有一个空格。")
    return problems


def check_conventional(title: str) -> list[str]:
    """返回问题列表；空列表表示标题合规。"""
    if "\n" in title or "\r" in title:
        return ["标题不能包含换行。"]
    problems: list[str] = []
    if title != title.strip():
        problems.append("标题首尾不能有空白字符。")
    if len(title) > CONVENTIONAL_MAX_HEADER:
        problems.append(f"标题长度 {len(title)} 超过上限 {CONVENTIONAL_MAX_HEADER}。")
    match = CONVENTIONAL_RE.match(title)
    if match is None:
        problems.extend(_conventional_hints(title))
    elif match.group("subject").rstrip().endswith("."):
        problems.append("描述末尾不要加句号。")
    return problems


CHECKS = {"sglang": check_sglang, "conventional": check_conventional}


def detect_style(repo: Path) -> tuple[str, str]:
    """仓库的任一远端指向 sgl-project/sglang 就用 sglang 规则，否则退回 Conventional Commits。"""
    proc = subprocess.run(
        ["git", "-C", str(repo), "remote"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    remotes = proc.stdout.split() if proc.returncode == 0 else []
    for remote in remotes:
        proc = subprocess.run(
            ["git", "-C", str(repo), "remote", "get-url", remote],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        url = proc.stdout.strip()
        if SGLANG_REMOTE.search(url):
            return "sglang", f"远端 {remote} -> {url}"
    return (
        "conventional",
        "未发现 sgl-project/sglang 远端，按 Conventional Commits 检查",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="在开 PR 之前校验标题是否符合目标仓库的规则"
    )
    parser.add_argument("title", nargs="?", help="PR 标题；省略时从标准输入读取")
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="从标准输入读取第一行作为标题（自动去掉行尾换行）",
    )
    parser.add_argument(
        "--style",
        choices=("sglang", "conventional", "auto"),
        default="auto",
        help="auto：仓库远端是 sgl-project/sglang 用 sglang，否则用 conventional（默认）",
    )
    parser.add_argument(
        "--repo", type=Path, default=Path("."), help="--style auto 时查看的仓库路径"
    )
    args = parser.parse_args(argv)

    title = args.title
    if args.stdin or title is None:
        title = sys.stdin.readline().rstrip("\r\n")
    if not title:
        parser.error("缺少标题：作为参数传入，或用 --stdin 从标准输入读取")

    style, why = detect_style(args.repo) if args.style == "auto" else (args.style, "")
    problems = CHECKS[style](title)
    print(f"规则: {style}" + (f"（{why}）" if why else ""))
    if problems:
        print(f"FAIL  {title}")
        for problem in problems:
            print(f"      - {problem}")
        return 1
    print(f"PASS  {title}")
    return 0


if __name__ == "__main__":
    # 管道和重定向下固定用 UTF-8，否则 Windows 上会按本地代码页（如 GBK）输出
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())

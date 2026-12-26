"""列出 SGLang 补丁中值得复核的同步、平台分支、导入和公共文件。

只检查新增的 Python 代码行。每条命中都需结合调用链判断。
例如在有效的 CPU 镜像上调用 .item() 不会触发设备同步。
参见 references/shared-code-review.md 获取范围说明和使用示例。

    python check_npu_patch.py --base origin/main
    git diff --cached | python check_npu_patch.py
    python check_npu_patch.py --diff patch.diff --strict
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass, field

PACKAGE_ROOT = "python/sglang/"
RUNTIME_ROOT = "python/sglang/srt/"
NPU_DIRS = ("python/sglang/srt/hardware_backend/npu/",)
NPU_FILES = ("python/sglang/srt/platforms/npu.py",)
NPU_NAME = re.compile(r"(?:^|[_.-])(?:npu|ascend)(?=[_.0-9-]|$)", re.IGNORECASE)
TEST_DIR = re.compile(r"(?:^|/)(?:tests?|manual|benchmark)(?:/|$)")
SYNC_SKIP_DIRS = ("/debug_utils/", "/observability/")

SYNC_CALL = re.compile(
    r"\.(?:item|cpu|tolist|numpy|nonzero|synchronize)\s*\(|\.to\(\s*(?:device\s*=\s*)?['\"]cpu['\"]"
)
NPU_PREDICATE = re.compile(
    r"\bis_npu\(|(?<![\w.])_is_npu\b|\.is_npu\b|\bis_npu_arch\d+\(|\bis_dsv41_a3\("
    r"|\bis_ascend_\w+\(|[=!]=\s*['\"]npu['\"]|['\"]npu['\"]\s*[=!]="
)
CONDITION = re.compile(r"^\s*(?:el)?if\b|^\s*while\b")
NPU_IMPORT = re.compile(
    r"^\s*(?:from\s+(?:sglang\.srt\.hardware_backend\.npu|torch_npu|sgl_kernel_npu|acl)\b[\w.]*"
    r"|import\s+(?:sglang\.srt\.hardware_backend\.npu|torch_npu|sgl_kernel_npu|acl)\b)"
)

RULE_MESSAGES = {
    "SYNC": "核对设备、调用频率、镜像是否最新和图内可达性。CPU 镜像取值可保留。",
    "BRANCH": "检查注册表、能力声明和平台钩子。保留平台判断时说明原因和回退路径。",
    "IMPORT": "检查缺少 NPU 依赖时的导入路径，优先在后端选择后惰性导入。",
}

DIFF_GIT = re.compile(r'^diff --git "?a/(.*?)"? "?b/(.*?)"?$')
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclass
class Finding:
    rule: str
    path: str
    line: int | None
    text: str

    def where(self) -> str:
        return f"{self.path}:{self.line}" if self.line is not None else self.path


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    npu_files: list[str] = field(default_factory=list)
    shared_files: list[str] = field(default_factory=list)
    other_files: list[str] = field(default_factory=list)
    package_touched: bool = False

    def of_rule(self, rule: str) -> list[Finding]:
        return [f for f in self.findings if f.rule == rule]


def classify(path: str) -> str:
    """把文件归为 "npu"（NPU 目录）、"test"（测试或手动脚本）或 "shared"（公共代码）。"""
    slashed = "/" + path
    name = path.rsplit("/", 1)[-1]
    if (
        path.startswith(NPU_DIRS)
        or path in NPU_FILES
        or "/npu/" in slashed
        or NPU_NAME.search(name)
    ):
        return "npu"
    if TEST_DIR.search(slashed):
        return "test"
    return "shared"


def _strip_prefix(ref: str) -> str:
    ref = ref.strip()
    if len(ref) > 2 and ref[1] == "/":
        ref = ref[2:]
    return ref.strip('"')


def check_patch(diff: str) -> Report:
    """逐行读补丁，返回命中列表和改动文件的分类。"""
    report = Report()
    path: str | None = None
    old_path: str | None = None
    new_no: int | None = None
    condition_depth = 0

    def record(changed: str) -> None:
        if changed.startswith(PACKAGE_ROOT):
            report.package_touched = True
        bucket = {
            "npu": report.npu_files,
            "test": report.other_files,
            "shared": report.shared_files,
        }[classify(changed) if changed.endswith(".py") else "test"]
        if changed not in bucket:
            bucket.append(changed)

    def visit(added: bool, line_no: int, text: str) -> None:
        nonlocal condition_depth
        if path is None or not path.endswith(".py"):
            return
        kind = classify(path)
        in_runtime = (
            kind != "test"
            and path.startswith(RUNTIME_ROOT)
            and not any(d in path for d in SYNC_SKIP_DIRS)
        )
        if added and in_runtime and SYNC_CALL.search(text):
            report.findings.append(Finding("SYNC", path, line_no, text.strip()))
        if kind != "shared":
            return

        if condition_depth or CONDITION.match(text):
            code = text.split("#", 1)[0]
            condition_depth = max(
                0, condition_depth + code.count("(") - code.count(")")
            )
            if added and NPU_PREDICATE.search(code):
                report.findings.append(Finding("BRANCH", path, line_no, text.strip()))

        if added and text[:1].strip() and NPU_IMPORT.match(text):
            report.findings.append(Finding("IMPORT", path, line_no, text.strip()))

    for raw in diff.splitlines():
        header = DIFF_GIT.match(raw)
        if header:
            path = old_path = None
            new_no = None
            condition_depth = 0
            continue
        if raw.startswith("--- "):
            old_path = (
                None if raw[4:].strip() == "/dev/null" else _strip_prefix(raw[4:])
            )
            continue
        if raw.startswith("+++ "):
            if raw[4:].strip() == "/dev/null":
                if old_path is not None:
                    record(old_path)
                path = None
            else:
                path = _strip_prefix(raw[4:])
                record(path)
            new_no = None
            condition_depth = 0
            continue
        if raw.startswith("rename to "):
            record(_strip_prefix("b/" + raw[10:].strip()))
            continue
        hunk = HUNK.match(raw)
        if hunk:
            new_no = int(hunk.group(1))
            condition_depth = 0
            continue
        if path is None or new_no is None:
            continue
        if raw.startswith("\\") or raw.startswith("Binary files"):
            continue
        if raw.startswith("+"):
            visit(True, new_no, raw[1:])
            new_no += 1
        elif not raw.startswith("-"):
            visit(False, new_no, raw[1:])
            new_no += 1
    return report


def _git(repo: str, *args: str) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} 失败:\n{done.stderr.strip()}")
    return done.stdout.strip()


def format_report(report: Report, revisions: str = "") -> str:
    out = ["sglang-npu-dev 补丁自检" + (f"（{revisions}）" if revisions else "")]
    if not report.package_touched and not report.findings:
        out.append("补丁没有改动 python/sglang/ 下的文件，无需检查。")
        return "\n".join(out)
    out.append(
        f"改动文件: NPU 目录 {len(report.npu_files)} 个, 公共代码 {len(report.shared_files)} 个, "
        f"测试及其他 {len(report.other_files)} 个"
    )
    for rule in ("SYNC", "BRANCH", "IMPORT"):
        hits = report.of_rule(rule)
        out.append("")
        out.append(f"[{rule}] {RULE_MESSAGES[rule]} 命中 {len(hits)} 处")
        out.extend(f"  {hit.where()}  {hit.text}" for hit in hits)
    out.append("")
    out.append("[SHARED] 改动的公共文件。逐个说明受影响的调用者、回退路径和验证范围。")
    out.extend(f"  {p}" for p in report.shared_files)
    if not report.shared_files:
        out.append("  （无）")
    total = len(report.findings)
    out.append("")
    out.append(f"结论: {total} 处命中需逐条确认。" if total else "结论: 没有命中。")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--base", help="在 --repo 里跑 git diff <base>...HEAD")
    source.add_argument("--diff", help="补丁文件路径。不给则读标准输入")
    parser.add_argument(
        "--repo", default=".", help="--base 所在的仓库目录，默认当前目录"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="SYNC / BRANCH / IMPORT 有命中时退出码为 1",
    )
    args = parser.parse_args(argv)

    revisions = ""
    if args.base:
        diff = _git(
            args.repo, "diff", "--no-color", "--no-ext-diff", f"{args.base}...HEAD"
        )
        revisions = (
            f"base {_git(args.repo, 'merge-base', args.base, 'HEAD')[:9]}, "
            f"head {_git(args.repo, 'rev-parse', 'HEAD')[:9]}"
        )
    elif args.diff:
        with open(args.diff, encoding="utf-8", errors="replace") as handle:
            diff = handle.read()
    else:
        diff = sys.stdin.read()

    report = check_patch(diff)
    print(format_report(report, revisions))
    return 1 if args.strict and report.findings else 0


if __name__ == "__main__":
    sys.exit(main())

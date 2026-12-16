"""检查一份 sglang 补丁在机械层面是否遵守 sglang-npu-code-conventions。

只看新增行（diff 里的 ``+``）。它替人把需要逐条确认的地方列出来，不是门禁：
命中不等于违规，例如 ``forward_batch.seq_lens_cpu.max().item()`` 作用在主机张量上，
不触发设备同步。每条命中要么修掉，要么在 PR 正文里说明为什么保留。

用法::

    python check_npu_patch.py --base origin/main             # 在 sglang 仓库里自己跑 git diff
    git diff origin/main...HEAD | python check_npu_patch.py  # 或从标准输入读补丁
    python check_npu_patch.py --diff patch.diff --strict     # 有命中时退出码为 1

规则::

    SYNC    运行时代码的新增行里有主机同步调用:
            .item(  .cpu(  .to("cpu")  .tolist(  .numpy(  .nonzero(  synchronize(
    BRANCH  公共代码新增了平台分支: if / elif / while 条件里出现 is_npu(、_is_npu、
            is_npu_arch22(、is_dsv41_a3(、is_ascend_*( 或与 "npu" 比较
    IMPORT  公共代码在模块顶层（零缩进）导入 NPU 专有模块:
            sglang.srt.hardware_backend.npu、torch_npu、sgl_kernel_npu、acl
            导入厂商模块会让其他平台导入即失败；导入 NPU 工具模块则让所有平台
            都加载它的导入图
    SHARED  改动的 NPU 目录之外的文件，逐个列出，供 PR 正文写影响面

"NPU 目录"指 python/sglang/srt/hardware_backend/npu/、python/sglang/srt/platforms/npu.py、
路径里带 /npu/ 的测试目录，以及文件名含 npu 或 ascend 的文件。
测试目录、debug_utils、observability 不查 SYNC；只有公共代码查 BRANCH 和 IMPORT。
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
NPU_NAME = re.compile(r"npu|ascend", re.IGNORECASE)
TEST_DIR = re.compile(r"(?:^|/)(?:tests?|manual|benchmark)(?:/|$)")
SYNC_SKIP_DIRS = ("/debug_utils/", "/observability/")

SYNC_CALL = re.compile(
    r"\.(?:item|cpu|tolist|numpy|nonzero|synchronize)\(|\.to\(\s*['\"]cpu['\"]"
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
    "SYNC": "主机同步调用。逐条确认：作用在主机张量上的不算；作用在设备张量上的改读 *_cpu 镜像、"
    "改设备侧选择，或挪到初始化 / 预热阶段。",
    "BRANCH": "公共代码新增平台分支。先看有没有现成的注册表或 current_platform 钩子可用；"
    "必须加时，分支体只做一件事：惰性导入并调用 NPU 模块里的函数。",
    "IMPORT": "公共代码在模块顶层导入 NPU 专有模块。导入 torch_npu / sgl_kernel_npu / acl 会让其他平台"
    "导入即失败；导入 hardware_backend.npu.* 则让所有平台都加载它的导入图。"
    "改为放进函数体或设备判断之后再导入。",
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


def _unclosed(text: str) -> bool:
    code = text.split(" #", 1)[0]
    return code.count("(") > code.count(")")


def check_patch(diff: str) -> Report:
    """逐行读补丁，返回命中列表和改动文件的分类。"""
    report = Report()
    path: str | None = None
    old_path: str | None = None
    new_no: int | None = None
    cond_open = False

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
        nonlocal cond_open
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

        if cond_open:
            hit = NPU_PREDICATE.search(text)
            cond_open = _unclosed(text)
        elif CONDITION.match(text):
            hit = NPU_PREDICATE.search(text)
            cond_open = _unclosed(text)
        else:
            hit = None
        if added and hit:
            report.findings.append(Finding("BRANCH", path, line_no, text.strip()))

        if added and text[:1].strip() and NPU_IMPORT.match(text):
            report.findings.append(Finding("IMPORT", path, line_no, text.strip()))

    for raw in diff.splitlines():
        header = DIFF_GIT.match(raw)
        if header:
            path = old_path = None
            new_no = None
            cond_open = False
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
            cond_open = False
            continue
        if raw.startswith("rename to "):
            record(_strip_prefix("b/" + raw[10:].strip()))
            continue
        hunk = HUNK.match(raw)
        if hunk:
            new_no = int(hunk.group(1))
            cond_open = False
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
    out = [
        "sglang-npu-code-conventions 补丁自检"
        + (f"（{revisions}）" if revisions else "")
    ]
    if not report.package_touched:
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
    out.append(
        "[SHARED] 改动的公共文件。PR 正文写明每份文件的影响面；其他平台要么跑过，要么保持字节不变。"
    )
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
    source.add_argument("--diff", help="补丁文件路径；不给则读标准输入")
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

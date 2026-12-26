"""check_npu_patch.py 的单元测试。

运行::

    python -m unittest discover -s skills/sglang-npu-dev/scripts/tests -v

补丁文本都是手写的最小 diff，只覆盖一条规则的一个分支。路径取自 Ascend/sglang 的真实目录
（f009ce9 上的 python/sglang/srt/...），规则变动时这些路径分类不应该悄悄改变。
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import check_npu_patch  # noqa: E402

SRT = "python/sglang/srt"
NPU = f"{SRT}/hardware_backend/npu"
MODELS = f"{SRT}/models"
TEST_NPU = "test/registered/unit/npu/attention/test_x.py"


def make_diff(path: str, lines: list[tuple[str, str]], new_start: int = 10) -> str:
    """拼一份单文件补丁。lines 是 (标记, 文本)，标记取 " "（上下文）、"+"（新增）、"-"（删除）。"""
    old = sum(1 for mark, _ in lines if mark != "+")
    new = sum(1 for mark, _ in lines if mark != "-")
    body = "\n".join(mark + text for mark, text in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        "index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"@@ -9,{old} +{new_start},{new} @@\n"
        f"{body}\n"
    )


def rules(report: check_npu_patch.Report, rule: str) -> list[int | None]:
    return [f.line for f in report.of_rule(rule)]


class ClassifyTest(unittest.TestCase):
    def test_npu_owned_paths(self):
        for path in (
            f"{NPU}/allocator_npu.py",
            f"{SRT}/platforms/npu.py",
            "python/sglang/kernels/ops/gemm/npu_block_fp8.py",
            f"{SRT}/observability/profile_analysis_npu.py",
            TEST_NPU,
            "test/registered/npu/llm_models/test_qwen.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(check_npu_patch.classify(path), "npu")

    def test_input_names_are_not_npu_markers(self):
        for name in ("input.py", "input_processor.py", "model_input.py"):
            with self.subTest(name=name):
                path = f"{SRT}/managers/{name}"
                diff = make_diff(
                    path, [("+", "import torch_npu"), ("+", "if _is_npu:")]
                )
                report = check_npu_patch.check_patch(diff)
                self.assertEqual(report.shared_files, [path])
                self.assertEqual(rules(report, "IMPORT"), [10])
                self.assertEqual(rules(report, "BRANCH"), [11])

    def test_shared_and_test(self):
        self.assertEqual(check_npu_patch.classify(f"{MODELS}/deepseek_v4.py"), "shared")
        self.assertEqual(
            check_npu_patch.classify("python/sglang/kernels/ops/gemm/__init__.py"),
            "shared",
        )
        self.assertEqual(
            check_npu_patch.classify("test/registered/unit/kernels/test_registry.py"),
            "test",
        )


class SyncRuleTest(unittest.TestCase):
    def test_flags_sync_calls_in_shared_and_npu_runtime_code(self):
        for path in (f"{NPU}/allocator_npu.py", f"{SRT}/mem_cache/memory_pool.py"):
            with self.subTest(path=path):
                diff = make_diff(path, [("+", "    n = need_new_pages.sum().item()")])
                self.assertEqual(rules(check_npu_patch.check_patch(diff), "SYNC"), [10])

    def test_host_tensor_item_is_still_listed_for_review(self):
        # 静态分不清主机张量和设备张量，所以照列，由人确认。
        diff = make_diff(
            f"{NPU}/attention/ascend_backend.py",
            [("+", "    m = int(forward_batch.seq_lens_cpu.max().item())")],
        )
        self.assertEqual(rules(check_npu_patch.check_patch(diff), "SYNC"), [10])

    def test_d2h_variants(self):
        for text in (
            "    x = seq_lens.cpu()",
            '    y = t.to("cpu")',
            '    y = t.to(device="cpu", non_blocking=True)',
            "    z = t.tolist()",
            "    torch.npu.synchronize()",
            "    stream.synchronize()",
        ):
            with self.subTest(text=text):
                diff = make_diff(f"{SRT}/managers/scheduler.py", [("+", text)])
                self.assertEqual(rules(check_npu_patch.check_patch(diff), "SYNC"), [10])

    def test_ignores_removed_and_context_lines(self):
        diff = make_diff(
            f"{SRT}/managers/scheduler.py",
            [
                ("+", "    x = seq_lens_cpu"),
                ("-", "    x = seq_lens.cpu()"),
                (" ", "    y = hidden.cpu()"),
            ],
        )
        self.assertEqual(check_npu_patch.check_patch(diff).findings, [])

    def test_skips_tests_debug_and_observability(self):
        for path in (
            TEST_NPU,
            f"{SRT}/debug_utils/dump.py",
            f"{SRT}/observability/p.py",
        ):
            with self.subTest(path=path):
                diff = make_diff(path, [("+", "    x = t.item()")])
                self.assertEqual(check_npu_patch.check_patch(diff).findings, [])


class BranchRuleTest(unittest.TestCase):
    def test_flags_npu_conditions_in_shared_code(self):
        for text in (
            "        if _is_npu:",
            "    elif is_npu():",
            "        if is_npu_arch22() and flag:",
            '    if model_runner.device == "npu":',
            "    while is_dsv41_a3(cfg):",
        ):
            with self.subTest(text=text):
                diff = make_diff(f"{MODELS}/deepseek_v4.py", [("+", text)])
                self.assertEqual(
                    rules(check_npu_patch.check_patch(diff), "BRANCH"), [10]
                )

    def test_predicate_on_continuation_line_reports_that_line(self):
        diff = make_diff(
            f"{SRT}/layers/moe/topk.py",
            [
                ("+", "    if ("),
                ("+", "        _is_npu"),
                ("+", "        and flag"),
                ("+", "    ):"),
            ],
        )
        self.assertEqual(rules(check_npu_patch.check_patch(diff), "BRANCH"), [11])

    def test_late_predicate_in_existing_multiline_condition(self):
        diff = make_diff(
            f"{MODELS}/model.py",
            [
                (" ", "if ("),
                (" ", "    enabled"),
                (" ", "    and (allow_a or allow_b)"),
                ("+", "    and get_platform().is_npu"),
                (" ", "):"),
                ("+", "    other = is_npu()"),
            ],
        )
        self.assertEqual(rules(check_npu_patch.check_patch(diff), "BRANCH"), [13])

    def test_init_time_gate_assignment_is_not_a_branch(self):
        # 构造期把判断算成一个布尔值，正是规范推荐的写法。
        diff = make_diff(
            f"{MODELS}/deepseek_v4.py",
            [("+", "        self._dsv41_a3 = _is_npu and is_dsv41_a3(config)")],
        )
        self.assertEqual(check_npu_patch.check_patch(diff).findings, [])

    def test_other_platform_conditions_and_npu_files_are_exempt(self):
        for path, text in (
            (f"{MODELS}/llama.py", "    if _is_cuda:"),
            (f"{SRT}/layers/engram.py", "    if is_hip():"),
            (f"{NPU}/utils.py", "    if is_npu_arch35():"),
            (TEST_NPU, "    if _is_npu:"),
        ):
            with self.subTest(path=path, text=text):
                diff = make_diff(path, [("+", text)])
                self.assertEqual(check_npu_patch.check_patch(diff).findings, [])


class ImportRuleTest(unittest.TestCase):
    def test_flags_module_level_npu_imports_in_shared_code(self):
        for text in (
            "from sglang.srt.hardware_backend.npu.utils import is_npu_arch22",
            "import torch_npu",
            "from sgl_kernel_npu.operators.mem_cache import alloc_extend_indices",
            "import acl",
        ):
            with self.subTest(text=text):
                diff = make_diff(f"{SRT}/layers/activation.py", [("+", text)])
                self.assertEqual(
                    rules(check_npu_patch.check_patch(diff), "IMPORT"), [10]
                )

    def test_lazy_import_and_npu_files_are_exempt(self):
        for path, text in (
            (
                f"{SRT}/layers/engram.py",
                "            from sglang.srt.hardware_backend.npu.utils import is_dsv41_a3",
            ),
            (f"{NPU}/moe/mega_moe.py", "import torch_npu"),
            (
                f"{SRT}/platforms/npu.py",
                "from sglang.srt.hardware_backend.npu.moe.mega_moe import x",
            ),
        ):
            with self.subTest(path=path, text=text):
                diff = make_diff(path, [("+", text)])
                self.assertEqual(check_npu_patch.check_patch(diff).findings, [])


class DiffParsingTest(unittest.TestCase):
    def test_new_file_and_line_numbers(self):
        diff = (
            f"diff --git a/{MODELS}/new.py b/{MODELS}/new.py\n"
            "new file mode 100644\n"
            "index 0000000..2222222\n"
            "--- /dev/null\n"
            f"+++ b/{MODELS}/new.py\n"
            "@@ -0,0 +1,3 @@\n"
            "+import torch\n"
            "+if _is_npu:\n"
            "+    x = torch.zeros(1).item()\n"
        )
        report = check_npu_patch.check_patch(diff)
        self.assertEqual(rules(report, "BRANCH"), [2])
        self.assertEqual(rules(report, "SYNC"), [3])
        self.assertEqual(report.shared_files, [f"{MODELS}/new.py"])

    def test_deletion_and_pure_rename_are_recorded_without_findings(self):
        diff = (
            f"diff --git a/{NPU}/old.py b/{NPU}/old.py\n"
            "deleted file mode 100644\n"
            "--- a/python/sglang/srt/hardware_backend/npu/old.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-import torch_npu\n"
            "-x = torch.zeros(1).item()\n"
            f"diff --git a/{MODELS}/a.py b/{MODELS}/b.py\n"
            "similarity index 100%\n"
            f"rename from {MODELS}/a.py\n"
            f"rename to {MODELS}/b.py\n"
        )
        report = check_npu_patch.check_patch(diff)
        self.assertEqual(report.findings, [])
        self.assertEqual(report.npu_files, [f"{NPU}/old.py"])
        self.assertEqual(report.shared_files, [f"{MODELS}/b.py"])

    def test_non_python_changes_are_not_checked(self):
        diff = make_diff(
            "docs/docs/developer_guide/x.mdx", [("+", "use .item() if is_npu()")]
        )
        self.assertFalse(check_npu_patch.check_patch(diff).package_touched)
        self.assertEqual(check_npu_patch.check_patch(diff).findings, [])


class ReportTest(unittest.TestCase):
    def test_lists_shared_files_as_blast_radius(self):
        diff = make_diff(f"{NPU}/allocator_npu.py", [("+", "    pass")]) + make_diff(
            f"{SRT}/mem_cache/allocator/swa.py", [("+", "    pass")]
        )
        report = check_npu_patch.check_patch(diff)
        self.assertEqual(report.npu_files, [f"{NPU}/allocator_npu.py"])
        self.assertEqual(report.shared_files, [f"{SRT}/mem_cache/allocator/swa.py"])
        text = check_npu_patch.format_report(report)
        self.assertIn("[SHARED]", text)
        self.assertIn(f"{SRT}/mem_cache/allocator/swa.py", text)
        self.assertIn("结论: 没有命中。", text)

    def test_patch_outside_package_says_so(self):
        text = check_npu_patch.format_report(check_npu_patch.check_patch(""))
        self.assertIn("补丁没有改动 python/sglang/ 下的文件", text)


class CommandLineTest(unittest.TestCase):
    DIFF = make_diff(f"{MODELS}/deepseek_v4.py", [("+", "    if _is_npu:")])

    def _run(self, argv: list[str], stdin: str = "") -> int:
        with (
            mock.patch("sys.stdin", io.StringIO(stdin)),
            redirect_stdout(io.StringIO()),
        ):
            return check_npu_patch.main(argv)

    def test_stdin_exit_code_depends_on_strict(self):
        self.assertEqual(self._run([], self.DIFF), 0)
        self.assertEqual(self._run(["--strict"], self.DIFF), 1)
        self.assertEqual(self._run(["--strict"], ""), 0)

    def test_diff_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            patch = Path(tmp) / "p.diff"
            patch.write_text(self.DIFF, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(
                    check_npu_patch.main(["--diff", str(patch), "--strict"]), 1
                )

    @unittest.skipIf(shutil.which("git") is None, "需要 git")
    def test_base_runs_git_diff_and_names_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:

            def git(*args: str) -> None:
                subprocess.run(
                    ["git", *args],
                    cwd=tmp,
                    check=True,
                    capture_output=True,
                    encoding="utf-8",
                )

            git("init", "-q")
            git(
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "base",
            )
            git("branch", "base")
            target = Path(tmp) / MODELS / "deepseek_v4.py"
            target.parent.mkdir(parents=True)
            target.write_text("if _is_npu:\n    pass\n", encoding="utf-8")
            git("add", "-A")
            git(
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "-m",
                "change",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                code = check_npu_patch.main(
                    ["--repo", tmp, "--base", "base", "--strict"]
                )
            self.assertEqual(code, 1)
            self.assertIn("[BRANCH]", out.getvalue())
            self.assertRegex(out.getvalue(), r"base [0-9a-f]{9}, head [0-9a-f]{9}")


if __name__ == "__main__":
    unittest.main()

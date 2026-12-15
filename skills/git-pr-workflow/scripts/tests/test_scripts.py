"""git-pr-workflow 自带脚本的单元测试。

运行::

    python -m unittest discover -s skills/git-pr-workflow/scripts/tests -v

标题用例移植自 sgl-project/sglang 的 .github/scripts/pr-title.test.cjs（核实于 f78d9ce），
用来确认 Python 移植版与上游 CI 的判定逐例一致。
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import check_changed_files as ccf  # noqa: E402
import check_pr_title as cpt  # noqa: E402

SCRIPT = SCRIPTS / "check_changed_files.py"
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}

UPSTREAM_VALID = [
    "[Fix] Attention: Fix output",
    "[Feat] Qwen3.5: add model support",
    "[Fix] Flash-Attn: FIX OUTPUT",
    "[Fix] [Apple] MLX: fix output",
    "[Fix] [HYGON] cpu: Fix output",
    "[Fix] [QUALCOMM] cpu: Fix output",
    "[Fix] [Huawei] model/Qwen3: Fix output",
    "[Fix] [Ascend] attention: Fix output",
    "[Perf] [TPU] Attention: optimize decode",
    'Revert "[Fix] attention: Fix output"',
    'Revert "A legacy title without tags or scope"',
    'Revert "Revert "[Fix] attention: Fix output""',
    'Revert "x"',
    *[f"[{type_}] attention: Update implementation" for type_ in cpt.SGLANG_TYPES],
    "[Feat] qwen3: Add model support",
    "[Perf] [AMD] flash-attn: Optimize decode performance",
    "[Fix] [Intel] sgl-kernel: Fix output",
    "[Fix] [NVIDIA] model/qwen3: Fix output",
    "[Test] qwen3.5: Add coverage",
    "[CI] pr_title: Check format",
    "[Perf] [MI300X] moe: Optimize dispatch",
    "[Doc] contribution: 文档更新",
    "[Chore] ci: x",
    '[Fix] ci: Handle `quotes`, "text", and $(commands) as data',
]

WRONG_HARDWARE = [
    "amd",
    "Amd",
    "nvidia",
    "Nvidia",
    "intel",
    "INTEL",
    "apple",
    "APPLE",
    "huawei",
    "HUAWEI",
    "ascend",
    "ASCEND",
    "tpu",
    "Tpu",
    "mi300x",
    "Mi300X",
]

UPSTREAM_INVALID = [
    "[Fix] [Hygon] cpu: Fix output",
    "[Fix] [Qualcomm] cpu: Fix output",
    *[f"[Fix] [{hardware}] attention: Fix output" for hardware in WRONG_HARDWARE],
    "[Revert] attention: Revert output fix",
    'Revert ""',
    'Revert "   "',
    'Revert " title"',
    'Revert "title "',
    'Revert "title',
    "Revert title",
    'revert "title"',
    'Revert  "title"',
    'Revert "title" extra text',
    'Revert "title"\n',
    'Revert "multi\nline"',
    "Fix KV cache indexing",
    "[Fix] Fix KV cache indexing",
    "[Feature] model: Add support",
    "[fix] attention: Fix output",
    "[Fix][AMD] attention: Fix output",
    "[Fix] [AMD][NVIDIA] attention: Fix output",
    "[Fix] [AMD] [NVIDIA] attention: Fix output",
    "[Fix] [] attention: Fix output",
    "[Fix] [ AMD ] attention: Fix output",
    "[Fix] [AMD GPU] attention: Fix output",
    "[Fix] : Fix output",
    "[Fix] flash attn: Fix output",
    "[Fix] attention : Fix output",
    "[Fix] attention:Fix output",
    "[Fix] attention:  Fix output",
    "[Fix] attention: ",
    "[Fix] attention:    ",
    "[Fix]  attention: Fix output",
    "[Fix]\tattention: Fix output",
    "[Fix] attention:\tFix output",
    " [Fix] attention: Fix output",
    "[Fix] attention: Fix output ",
    "[Fix] attention: Fix output\n",
    "[Fix] attention: Fix\noutput",
]


class SglangTitleTest(unittest.TestCase):
    def test_upstream_valid_titles_pass(self):
        for title in UPSTREAM_VALID:
            with self.subTest(title=title):
                self.assertEqual(cpt.check_sglang(title), [])

    def test_upstream_invalid_titles_fail_with_a_reason(self):
        for title in UPSTREAM_INVALID:
            with self.subTest(title=title):
                self.assertTrue(cpt.check_sglang(title), "应当判失败并说明原因")

    def test_hints_point_at_the_actual_mistake(self):
        cases = {
            "[fix] attention: Fix output": "区分大小写",
            "[Fix] [amd] attention: Fix output": "全大写",
            "[Fix] flash attn: Fix output": "scope",
            "[Fix] attention:Fix output": "冒号后",
            "[Fix] attention: Fix output ": "空白",
            "[Fix] attention: Fix\noutput": "换行",
            'Revert "title': "Revert",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertIn(expected, " ".join(cpt.check_sglang(title)))


class ConventionalTitleTest(unittest.TestCase):
    def test_valid_titles_pass(self):
        for title in [
            "feat(skills): add git-pr-workflow skill",
            "fix: 修复空指针",
            "docs(readme): 更新技能索引",
            "chore(deps)!: 升级依赖",
            "refactor: 简化分支同步逻辑",
        ]:
            with self.subTest(title=title):
                self.assertEqual(cpt.check_conventional(title), [])

    def test_invalid_titles_fail(self):
        for title in [
            "feat:新增",  # 冒号后缺空格
            "Feat: add skill",  # type 必须小写
            "init: 仓库骨架",  # type 不在约定列表里
            "feat(): add skill",  # scope 为空
            "feat(a b): add skill",  # scope 含空格
            "feat: add skill.",  # 描述末尾有句号
            " feat: add skill",
            "feat: add skill\n",
            "add skill",  # 缺少 type
            "feat: " + "很" * 101,  # 超过标题长度上限
        ]:
            with self.subTest(title=title):
                self.assertTrue(cpt.check_conventional(title), "应当判失败并说明原因")


class DetectStyleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "--quiet")

    def git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(self.repo), *args], check=True, capture_output=True
        )

    def test_style_follows_the_sglang_remote(self):
        self.assertEqual(cpt.detect_style(self.repo)[0], "conventional")
        urls = [
            "https://github.com/sgl-project/sglang.git",
            "git@github.com:sgl-project/sglang.git",
        ]
        for number, url in enumerate(urls):
            with self.subTest(url=url):
                if number == 0:
                    self.git("remote", "add", "upstream", url)
                else:
                    self.git("remote", "set-url", "upstream", url)
                style, why = cpt.detect_style(self.repo)
                self.assertEqual(style, "sglang")
                self.assertIn("upstream", why)

    def test_a_personal_fork_is_not_the_sglang_repo(self):
        self.git("remote", "add", "origin", "https://github.com/vstone-w/sglang.git")
        self.assertEqual(cpt.detect_style(self.repo)[0], "conventional")


class TextCheckTest(unittest.TestCase):
    def test_clean_file(self):
        self.assertEqual(ccf.check_text("a = 1\n# 注释\n".encode(), False), [])

    def test_trailing_whitespace_is_reported_with_first_line(self):
        problems = ccf.check_text(b"a \nb\t\nc\n", False)
        self.assertEqual(len(problems), 1)
        self.assertIn("2 行", problems[0])
        self.assertIn("第 1 行", problems[0])

    def test_markdown_allows_exactly_two_trailing_spaces(self):
        self.assertEqual(ccf.check_text("第一行  \n第二行\n".encode(), True), [])
        self.assertTrue(ccf.check_text("第一行   \n".encode(), True))

    def test_final_newline_rules(self):
        self.assertEqual(ccf.check_text(b"no newline", False), ["文件末尾缺少换行符"])
        self.assertTrue(ccf.check_text(b"a\n\n\n", False))
        self.assertEqual(ccf.check_text(b"", False), [])

    def test_line_endings(self):
        self.assertEqual(ccf.check_text(b"a\r\nb\r\n", False), [])  # 全 CRLF 不算错
        self.assertTrue(ccf.check_text(b"a\r\nb\n", False))  # 混用
        self.assertTrue(ccf.check_text(b"a\rb\n", False))  # 孤立 CR

    def test_invalid_utf8(self):
        problems = ccf.check_text(b"\xff\xfe\xff", False)
        self.assertEqual(len(problems), 1)
        self.assertIn("UTF-8", problems[0])

    def test_conflict_markers(self):
        marker = b"<<<<<<< HEAD\na\n=======\nb\n>>>>>>> branch\n"
        self.assertEqual(ccf.check_text(marker, False), ["含合并冲突标记"])
        self.assertEqual(
            ccf.check_text("标题\n=======\n".encode(), False), []
        )  # 下划线标题


class PythonCheckTest(unittest.TestCase):
    def test_syntax_error_reports_position(self):
        problems = ccf.check_python("bad.py", "def f(:\n    pass\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("第 1 行", problems[0])
        self.assertIn("列", problems[0])

    def test_compiling_does_not_execute_the_code(self):
        self.assertEqual(
            ccf.check_python("side_effect.py", "raise SystemExit('ran')\n"), []
        )


class ParserTest(unittest.TestCase):
    def test_json(self):
        self.assertEqual(ccf._parse(json.loads, '{"a": 1}', "JSON"), ([], []))
        problem = ccf._parse(json.loads, "{bad", "JSON")[0][0]
        self.assertIn("JSON 解析失败：", problem)
        self.assertIn("line 1 column 2", problem)

    def test_ini(self):
        self.assertEqual(ccf.check_ini("[settings]\nprofile = black\n"), [])
        self.assertTrue(ccf.check_ini("[settings\nprofile = black\n"))
        self.assertFalse(ccf._looks_like_ini('{\n  "json": true\n}\n'))

    def test_toml(self):
        if ccf.tomllib is None:
            self.skipTest("需要 tomllib 或 tomli")
        self.assertEqual(ccf.check_toml("a = 1\n"), ([], []))
        self.assertTrue(ccf.check_toml("a = [\n")[0])

    def test_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:  # 没有 pre-commit 配置可用：如实说明
            problems, notes = ccf._check_yaml_with_pre_commit(Path("a.yaml"), Path(tmp))
            self.assertEqual(problems, [])
            self.assertIn("未解析 YAML", notes[0])
        if importlib.util.find_spec("yaml") is None:
            self.skipTest("需要 PyYAML")
        good = ccf.check_yaml(Path("a.yaml"), "name: x\non: true\n", Path("."))
        self.assertEqual(good, ([], []))
        self.assertTrue(ccf.check_yaml(Path("a.yaml"), "a: [1,\n", Path("."))[0])


class SkillFrontmatterTest(unittest.TestCase):
    def problems(self, text: str, directory: str = "git-pr-workflow") -> list[str]:
        block, _ = ccf.split_frontmatter(text)
        return ccf.check_skill(Path(directory) / "SKILL.md", block)

    def test_valid(self):
        text = (
            "---\nname: git-pr-workflow\ndescription: 提交 PR 的工作流。\n---\n# 标题\n"
        )
        self.assertEqual(self.problems(text), [])

    def test_valid_with_quotes_and_block_scalar(self):
        text = (
            "---\n"
            'name: "git-pr-workflow"\n'
            "description: >-\n"
            "  第一行说明，\n"
            "  第二行说明。\n"
            "---\n"
        )
        self.assertEqual(self.problems(text), [])
        parsed = ccf.parse_frontmatter_lines(ccf.split_frontmatter(text)[0])
        self.assertEqual(parsed["name"], "git-pr-workflow")
        self.assertEqual(parsed["description"], "第一行说明， 第二行说明。")

    def test_name_must_match_directory(self):
        text = "---\nname: other-name\ndescription: 说明。\n---\n"
        self.assertIn("目录名", self.problems(text)[0])

    def test_name_must_be_kebab_case(self):
        text = "---\nname: Git_PR\ndescription: 说明。\n---\n"
        self.assertTrue(self.problems(text))

    def test_description_is_required(self):
        self.assertTrue(
            self.problems("---\nname: git-pr-workflow\ndescription:\n---\n")
        )
        self.assertTrue(self.problems("---\nname: git-pr-workflow\n---\n"))

    def test_missing_or_unclosed_frontmatter(self):
        self.assertTrue(self.problems("# 没有 frontmatter\n"))
        self.assertTrue(self.problems("---\nname: git-pr-workflow\n"))


class MarkdownStructureTest(unittest.TestCase):
    def test_links_resolve_relative_to_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "target.md").write_text("x\n", encoding="utf-8")
            doc = root / "docs" / "a.md"
            doc.parent.mkdir()
            text = (
                "[ok](../target.md) [miss](../missing.md) [ext](https://example.com/x) "
                "[anchor](#x) [part](../target.md#sec) [root](/docs/index.md) "
                "[win](C:/src/a.md)\n"
            )
            self.assertEqual(
                ccf.check_links(doc, text), ["链接目标不存在：../missing.md"]
            )

    def test_reference_style_links_are_checked(self):
        self.assertEqual(
            ccf.check_links(Path("a.md"), "[ok][x]\n\n[x]: https://example.com\n"), []
        )
        self.assertEqual(
            ccf.check_links(Path("a.md"), "[x]: missing.md\n"),
            ["链接目标不存在：missing.md"],
        )

    def test_examples_inside_code_are_ignored(self):
        text = "```md\n[not a link](nope.md)\n```\n行内的 `[x](nope.md)` 也一样\n"
        body, problems = ccf.strip_code(text)
        self.assertEqual(problems, [])
        self.assertEqual(ccf.check_links(Path("a.md"), body), [])

    def test_unclosed_fence_is_reported(self):
        _, problems = ccf.strip_code("```bash\necho hi\n")
        self.assertEqual(problems, ["代码围栏没有闭合（``` 或 ~~~）"])


class RepoFixture:
    """一个带 base 提交和特性分支的临时 git 仓库，隔离本机的全局 git 配置。"""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.repo = Path(scratch.name) / "repo"
        self.repo.mkdir()
        self.empty_config = Path(scratch.name) / "gitconfig"
        self.empty_config.write_text("", encoding="utf-8")
        self.write("README.md", "base\n")
        self.git("init", "-b", "main", "--quiet")
        self.git("add", ".")
        self.git("commit", "--quiet", "-m", "init")
        self.git("switch", "-c", "feature/x", "--quiet")

    def write(self, name: str, text: str) -> None:
        path = self.repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def git(self, *args: str) -> None:
        env = dict(
            os.environ,
            GIT_CONFIG_GLOBAL=str(self.empty_config),
            GIT_CONFIG_NOSYSTEM="1",
            **GIT_IDENTITY,
        )
        subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            env=env,
        )

    def run_script(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--repo", str(self.repo), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def add_broken_files(self) -> None:
        self.write("good.py", "x = 1\n")
        self.write("bad.py", "def f(:\n")
        self.write("notes.md", "[missing](nope.md)\n")
        self.write("data.json", "{bad}\n")
        self.write("trailing.txt", "hi \n")


class CommandLineTest(RepoFixture, unittest.TestCase):
    def test_untracked_files_fail_with_reasons(self):
        self.add_broken_files()
        proc = self.run_script()
        out = proc.stdout
        self.assertEqual(proc.returncode, 1, out + proc.stderr)
        for line in [
            "PASS  good.py",
            "FAIL  bad.py",
            "FAIL  notes.md",
            "FAIL  data.json",
            "FAIL  trailing.txt",
        ]:
            self.assertIn(line, out)
        self.assertIn("Python 语法错误（第 1 行", out)
        self.assertIn("链接目标不存在：nope.md", out)
        self.assertIn("JSON 解析失败", out)
        self.assertIn("行尾空白", out)
        self.assertIn("合计 5 个文件：失败 4，通过 1", out)
        self.assertIn("相对 main", out)

    def test_staged_mode(self):
        self.add_broken_files()
        self.git("add", "good.py", "bad.py")
        proc = self.run_script("--staged")
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("范围: 已暂存的文件", proc.stdout)
        self.assertIn("PASS  good.py", proc.stdout)
        self.assertIn("FAIL  bad.py", proc.stdout)
        self.assertNotIn("notes.md", proc.stdout)

    def test_all_mode_covers_tracked_files_only(self):
        self.add_broken_files()
        proc = self.run_script("--all")
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertEqual(proc.stdout.count("PASS"), 1)
        self.assertIn("范围: 仓库内全部已跟踪文件", proc.stdout)

    def test_explicit_files_and_subdirectory_repo(self):
        self.add_broken_files()
        nested = self.repo / "nested" / "deeper"
        nested.mkdir(parents=True)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--repo",
                str(nested),
                str(self.repo / "good.py"),
                "bad.py",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(
            proc.returncode, 2, proc.stdout
        )  # bad.py 相对当前目录，不在仓库内
        self.assertIn("不在仓库内", proc.stderr)

    def test_file_outside_the_repo_is_a_usage_error(self):
        proc = self.run_script(sys.executable)
        self.assertEqual(proc.returncode, 2)

    def test_clean_tree_passes(self):
        self.write("good.py", "x = 1\n")
        self.write(".gitignore", "")
        proc = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("合计 2 个文件：通过 2", proc.stdout)

    def test_deleted_files_are_ignored(self):
        self.git("rm", "-q", "README.md")
        proc = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_origin_head_wins_over_guessing(self):
        self.git("update-ref", "refs/remotes/origin/master", "HEAD")
        self.git(
            "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/master"
        )
        self.assertEqual(ccf.default_branch(self.repo), "origin/master")
        proc = self.run_script()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("相对 origin/master", proc.stdout)

    def test_unknown_base_is_a_usage_error(self):
        proc = self.run_script("--base", "no-such-branch")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no-such-branch", proc.stderr)


class ImportSmokeTest(RepoFixture, unittest.TestCase):
    def test_import_reports_the_first_failing_module(self):
        self.write("pkg/__init__.py", "")
        self.write("pkg/ok.py", "x = 1\n")
        self.write("pkg/broken.py", "import module_that_does_not_exist_xyz\n")
        proc = self.run_script("--import")
        out = proc.stdout
        self.assertEqual(proc.returncode, 1, out + proc.stderr)
        self.assertIn("PASS  pkg/ok.py  [text, compile, import]", out)
        self.assertIn("FAIL  pkg/broken.py", out)
        self.assertIn("ModuleNotFoundError", out)

    def test_module_name_follows_init_py_upwards(self):
        for package in [
            "python/sglang",
            "python/sglang/srt",
            "python/sglang/srt/models",
        ]:
            self.write(f"{package}/__init__.py", "")
        module, root = ccf.python_module(self.repo, "python/sglang/srt/models/foo.py")
        self.assertEqual(module, "sglang.srt.models.foo")
        self.assertEqual(root.as_posix(), "python")
        module, root = ccf.python_module(
            self.repo, "scripts/tool.py"
        )  # 不在包里的脚本以自身目录为根
        self.assertEqual(module, "tool")
        self.assertEqual(root.as_posix(), "scripts")


class YamlFallbackTest(RepoFixture, unittest.TestCase):
    """没装 PyYAML 时，YAML 解析借道仓库自己的 check-yaml 钩子。"""

    @unittest.skipUnless(shutil.which("pre-commit"), "需要 pre-commit")
    def test_yaml_is_parsed_by_the_repos_check_yaml_hook(self):
        self.write(
            ".pre-commit-config.yaml",
            "repos:\n"
            "  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
            "    rev: v6.0.0\n"
            "    hooks:\n"
            "      - id: check-yaml\n",
        )
        self.write("good.yaml", "name: x\n")
        self.write("bad.yaml", "a: [1,\n")
        proc = self.run_script()
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("PASS  good.yaml  [text, yaml]", proc.stdout)
        self.assertIn("FAIL  bad.yaml", proc.stdout)
        self.assertNotIn("WARN", proc.stdout)


if __name__ == "__main__":
    unittest.main()

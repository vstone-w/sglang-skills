"""decode-perf-tuning 自带脚本的单元测试。

运行::

    python -m unittest discover -s skills/decode-perf-tuning/scripts/tests -v

用例里的数字取自两个案例，都是 Ascend A3 上的 DeepSeek-V4.1-Flash：纯 Decode 调优，
以及 128K 长前缀命中下的 prefill 轮次与主机缓存换入。
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import rank_runs  # noqa: E402
import step_budget  # noqa: E402

BUDGET_SCRIPT = SCRIPTS / "step_budget.py"
RANK_SCRIPT = SCRIPTS / "rank_runs.py"

# 案例第 3 轮的热点表，单位毫秒每步
CASE_HOTSPOTS = [
    ("16K Indexer", 11.02, 2.53),
    ("mHC 79层", 8.56, 4.63),
    ("死行清零", 2.44, 0.19),
    ("KV Scatter", 2.02, 0.31),
    ("topk过滤", 1.15, 0.00),
    ("MoE Pad", 0.80, 0.31),
]
RANK_HEADER = "scenario,param,throughput_tps,tpot_ms,accept_len,note\n"


class CsvFile:
    """把 CSV 文本写进临时文件，测试结束后删除。"""

    def __init__(self, testcase: unittest.TestCase):
        directory = tempfile.TemporaryDirectory()
        testcase.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.csv"

    def write(self, text: str) -> Path:
        self.path.write_text(text, encoding="utf-8")
        return self.path


def tuples(hotspots):
    return [(hotspot.name, hotspot.before_ms, hotspot.after_ms) for hotspot in hotspots]


class GapTest(unittest.TestCase):
    def test_shortfall_from_the_case(self):
        result = step_budget.gap(18700, 18381.8, output_tokens=448 * 1024)
        self.assertAlmostEqual(result.shortfall_tps, 318.2, places=1)
        self.assertAlmostEqual(result.needed, 0.0173106, places=6)
        self.assertAlmostEqual(result.batch_factor, 1.0173106, places=6)
        self.assertAlmostEqual(result.step_factor, 1 / 1.0173106, places=6)
        self.assertAlmostEqual(
            result.time_saved_s, 0.425, places=3
        )  # 案例原文：约 0.43 秒

    def test_reached_target_reports_negative_shortfall(self):
        self.assertLess(step_budget.gap(18700, 18805.7).shortfall_tps, 0)

    def test_step_limit_follows_from_the_constraint(self):
        result = step_budget.gap(18700, 18381.8, accept_len=7.5, max_tpot_ms=20)
        self.assertEqual(result.step_limit_ms, 150.0)

    def test_optional_quantities_stay_none(self):
        result = step_budget.gap(18700, 18381.8)
        self.assertIsNone(result.time_saved_s)
        self.assertIsNone(result.step_limit_ms)


class CeilingTest(unittest.TestCase):
    # 8×H100 上的 Qwen3-32B：32K 输入、512 输出，报数 2,100 tok/s
    def test_reported_throughput_above_the_compute_bound(self):
        result = step_budget.ceiling(32.8, 7915, 32768, 512)
        self.assertAlmostEqual(result.flops_per_token, 65.6e9, places=0)
        self.assertAlmostEqual(result.output_ceiling_tps, 1856.24, places=2)
        self.assertAlmostEqual(result.prefill_share, 32768 / 33280, places=6)

    def test_prefix_hits_reduce_prefill_work(self):
        full = step_budget.ceiling(32.8, 7915, 32768, 512)
        cached = step_budget.ceiling(32.8, 7915, 0, 512)
        self.assertAlmostEqual(
            cached.output_ceiling_tps, full.output_ceiling_tps * 33280 / 512, places=0
        )
        self.assertEqual(cached.prefill_share, 0.0)


class FloorTest(unittest.TestCase):
    def test_step_floor_from_weights_and_kv(self):
        # 单卡权重 8.2 GB，KV 每个驻留 token 32 KiB，驻留 200 万个 token
        result = step_budget.floor(
            8.2,
            3.35,
            kv_gb=32768 * 2_000_000 / 1e9,
            accept_len=1,
            batch=256,
            max_tpot_ms=50,
        )
        self.assertAlmostEqual(result.step_ms, 73.736 / 3.35, places=4)
        self.assertAlmostEqual(result.tpot_ms, result.step_ms)
        self.assertAlmostEqual(result.throughput_cap_tps, 11_631, places=0)
        self.assertTrue(result.tpot_within_limit)
        self.assertFalse(
            step_budget.floor(8.2, 3.35, 65.536, 1, 256, 20).tpot_within_limit
        )

    def test_optional_quantities_stay_none(self):
        result = step_budget.floor(8.2, 3.35)
        self.assertAlmostEqual(result.step_ms, 8.2 / 3.35, places=6)
        self.assertIsNone(result.tpot_ms)
        self.assertIsNone(result.throughput_cap_tps)
        self.assertIsNone(result.tpot_within_limit)


class LimitTest(unittest.TestCase):
    def test_constraint_implies_a_batch_floor(self):
        result = step_budget.limit(448, 20, 7.5, step_ms=148, target=18700)
        self.assertEqual(result.step_limit_ms, 150.0)
        self.assertAlmostEqual(result.tpot_ms, 148 / 7.5, places=6)
        self.assertEqual(result.throughput_at_limit_tps, 22_400)
        self.assertEqual(result.min_batch, 374.0)

    def test_without_step_and_target(self):
        result = step_budget.limit(448, 20, 7.5)
        self.assertIsNone(result.tpot_ms)
        self.assertIsNone(result.min_batch)


class HotspotsTest(unittest.TestCase):
    def budget(self, step_ms=145.0):
        return step_budget.Budget(
            [step_budget.Hotspot(*row) for row in CASE_HOTSPOTS], step_ms
        )

    def test_case_table_totals(self):
        budget = self.budget()
        self.assertAlmostEqual(budget.before_ms, 25.99, places=2)
        self.assertAlmostEqual(budget.after_ms, 7.97, places=2)
        self.assertAlmostEqual(budget.saved_ms, 18.02, places=2)
        self.assertAlmostEqual(budget.new_step_ms, 145 - 18.02, places=2)

    def test_floor_marks_the_ceiling_of_this_route(self):
        self.assertAlmostEqual(self.budget().floor_step_ms, 145 - 25.99, places=2)
        self.assertIsNone(self.budget(step_ms=None).floor_step_ms)

    def test_saving_more_than_the_whole_step_is_an_error(self):
        with self.assertRaises(ValueError):
            step_budget.Budget([step_budget.Hotspot("x", 10.0, 0.0)], 5.0).new_step_ms

    def test_parse_rows_with_header_comment_and_blank_lines(self):
        rows = [
            ["name", "before_ms", "after_ms"],
            ["# 注释", "", ""],
            ["", "", ""],
            ["a", "1", "0.5"],
            ["b", "2", "2"],
        ]
        self.assertEqual(
            tuples(step_budget.parse_hotspot_rows(rows)),
            [("a", 1.0, 0.5), ("b", 2.0, 2.0)],
        )
        # 没有表头时，注释行不能被误认成表头
        self.assertEqual(
            [hotspot.name for hotspot in step_budget.parse_hotspot_rows(rows[1:])],
            ["a", "b"],
        )

    def test_parse_rows_rejects_bad_values_even_on_the_first_row(self):
        for rows in ([["a", "1", "x"]], [["a", "-1", "0"]], [["a"]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                step_budget.parse_hotspot_rows(rows)

    def test_parse_hotspot_args(self):
        hotspots = step_budget.parse_hotspot_args(["mHC 79层:8.56:4.63", "x:1:0"])
        self.assertEqual(tuples(hotspots), [("mHC 79层", 8.56, 4.63), ("x", 1.0, 0.0)])
        with self.assertRaises(ValueError):
            step_budget.parse_hotspot_args(["没有冒号"])
        with self.assertRaises(ValueError):
            step_budget.parse_hotspot_args(["x:1:-1"])

    def test_display_width_counts_full_width_characters_twice(self):
        self.assertEqual(step_budget.display_width("mHC"), 3)
        self.assertEqual(step_budget.display_width("死行清零"), 8)


class AcceptTest(unittest.TestCase):
    def test_accept_length_drop_from_the_case(self):
        result = step_budget.accept(7.54, 6.15)  # 案例：1 ULP 的舍入让接受长度跌到 6.15
        self.assertAlmostEqual(result.tokens_factor, 0.8156, places=4)
        self.assertAlmostEqual(result.tpot_factor, 1.2260, places=4)
        self.assertAlmostEqual(result.step_cut, 0.1844, places=4)

    def test_rising_accept_length_has_negative_cut(self):
        self.assertLess(step_budget.accept(6.15, 7.54).step_cut, 0)


class PrefillTest(unittest.TestCase):
    # 128K 长前缀案例的数字：decode 步 125 ms、接受长度 7.54、一个 prefill 轮次 350 ms
    CASE = dict(step_ms=125.0, accept_len=7.54, round_ms=350.0)

    def test_interval_mode_reproduces_the_measured_interval(self):
        result = step_budget.prefill(**self.CASE, interval=17, max_tpot_ms=20)
        self.assertAlmostEqual(result.pure_tpot_ms, 125 / 7.54, places=6)
        self.assertAlmostEqual(result.share, 350 / (17 * 125), places=6)
        self.assertAlmostEqual(
            result.tpot_ms, (125 / 7.54) / (1 - 350 / 2125), places=6
        )
        self.assertAlmostEqual(result.wait_ms, 2125.0)
        # 约束 20 ms 只允许 prefill 占 17.1% 的时间，间隔 17 是最小的合规值
        self.assertEqual(result.min_interval, 17)
        self.assertAlmostEqual(
            result.max_rounds_per_s, (1 - 125 / 7.54 / 20) * 1000 / 350, places=6
        )
        self.assertIsNone(result.max_rate)
        self.assertIsNone(result.per_round)

    def test_one_step_less_crosses_the_constraint(self):
        result = step_budget.prefill(**self.CASE, interval=16, max_tpot_ms=20)
        self.assertGreater(result.tpot_ms, 20)
        self.assertEqual(result.min_interval, 17)

    def test_measured_round_frequency_gives_requests_per_round(self):
        result = step_budget.prefill(**self.CASE, rounds_per_s=0.34, rate=9.4, dp=16)
        self.assertAlmostEqual(result.share, 0.119, places=6)
        self.assertAlmostEqual(result.per_round, 9.4 / 0.34, places=6)
        self.assertAlmostEqual(result.per_rank, 9.4 / 0.34 / 16, places=6)
        self.assertIsNone(result.wait_ms)

    def test_one_round_per_request_caps_the_request_rate(self):
        # 主机缓存换入的场景：后缀 prefill 一轮 6 s，纯 decode 的 TPOT 约 10.5 ms
        result = step_budget.prefill(
            60.9, 5.8, 6000.0, rate=0.09, max_tpot_ms=20, output_len=1024
        )
        self.assertAlmostEqual(result.pure_tpot_ms, 10.5, places=6)
        self.assertAlmostEqual(result.share_limit, 0.475, places=6)
        self.assertAlmostEqual(result.max_rate, 0.475 / 6, places=6)
        self.assertAlmostEqual(result.max_tps, 0.475 / 6 * 1024, places=6)
        self.assertGreater(result.tpot_ms, 20)
        # 按请求触发时谈不上间隔，也谈不上每轮几条
        self.assertIsNone(result.min_interval)
        self.assertIsNone(result.per_round)

    def test_rounds_that_fill_all_time_and_pure_decode_over_the_limit(self):
        result = step_budget.prefill(**self.CASE, interval=1)
        self.assertGreater(result.share, 1)
        self.assertIsNone(result.tpot_ms)
        result = step_budget.prefill(125.0, 5.8, 350.0, interval=17, max_tpot_ms=20)
        self.assertLess(result.share_limit, 0)
        self.assertIsNone(result.min_interval)
        self.assertIsNone(result.max_rounds_per_s)

    def test_frequency_is_given_one_way(self):
        with self.assertRaises(ValueError):
            step_budget.prefill(**self.CASE)
        with self.assertRaises(ValueError):
            step_budget.prefill(**self.CASE, interval=17, rounds_per_s=0.3)
        result = step_budget.prefill(**self.CASE, interval=17, rate=9.4)
        self.assertAlmostEqual(result.per_round, 9.4 * 17 * 0.125, places=6)


class RankRunsTest(unittest.TestCase):
    def setUp(self):
        self.csv = CsvFile(self)

    def load(self, body: str):
        return rank_runs.load(self.csv.write(RANK_HEADER + body))

    def test_statistics_and_worst_run_verdict(self):
        runs = self.load(
            "s,448,18735.8,19.9,7.5,\n"
            "s,448,18805.7,19.9,7.5,第三次\n"
            "s,448,18782.9,19.9,7.5,\n"
            "s,480,19012.0,20.5,7.5,\n"
            "s,480,19123.8,19.9,7.5,\n"
            "s,416,16827.1,19.8,7.5,\n"
        )
        groups = rank_runs.summarize(runs)["s"]
        self.assertEqual([group.param for group in groups], [416, 448, 480])
        steady = groups[1]
        self.assertEqual(len(steady.runs), 3)
        self.assertAlmostEqual(steady.mean_tps, 18774.8, places=1)
        self.assertAlmostEqual(steady.spread, 69.9 / 18774.8, places=6)
        self.assertEqual(steady.max_tpot, 19.9)
        self.assertEqual(steady.mean_accept, 7.5)
        higher = groups[2]
        self.assertLess(higher.mean_tpot, 20.5)  # 均值没有过线
        self.assertTrue(higher.failures(20.0, None))  # 但有一次运行超线，判不通过
        self.assertEqual(steady.failures(20.0, 18700), [])
        self.assertTrue(steady.failures(20.0, 18750))  # 最差一次只有 18735.8

    def test_choose_uses_the_worst_run_and_finds_the_knee(self):
        groups = rank_runs.summarize(
            self.load("s,256,8009,22.3,,\ns,416,16827.1,19.8,,\ns,448,18774.8,19.9,,\n")
        )["s"]
        best, knee = rank_runs.choose(groups, 20.0, None, 0.95)
        self.assertEqual(best.param, 448)
        self.assertEqual(knee.param, 448)  # 416 的吞吐不到最佳的 95%
        best, knee = rank_runs.choose(groups, 20.0, None, 0.85)
        self.assertEqual(knee.param, 416)
        best, _ = rank_runs.choose(
            groups, 19.85, None, 0.95
        )  # 448 超线，剩下最好的是 416
        self.assertEqual(best.param, 416)
        best, knee = rank_runs.choose(groups, 19.5, None, 0.95)  # 全部超线
        self.assertIsNone(best)
        self.assertIsNone(knee)

    def test_min_throughput_constraint(self):
        groups = rank_runs.summarize(
            self.load("s,416,16827.1,19.0,,\ns,448,18805.7,19.9,,\n")
        )["s"]
        self.assertEqual(rank_runs.choose(groups, None, 18700, 0.95)[0].param, 448)
        self.assertIsNone(rank_runs.choose(groups, 20.0, 19000, 0.95)[0])

    def test_without_constraints_everything_passes(self):
        groups = rank_runs.summarize(self.load("s,256,8009,22.3,,\n"))["s"]
        self.assertEqual(rank_runs.choose(groups, None, None, 0.95)[0].param, 256)

    def test_noisy_groups_are_flagged_only_with_repeats(self):
        groups = rank_runs.summarize(
            self.load("s,416,16000,19,,\ns,416,17000,19,,\ns,448,18000,19,,\n")
        )["s"]
        flagged = rank_runs.noisy(groups, 0.03)
        self.assertEqual(
            [group.param for group in flagged], [416]
        )  # 极差 6%；只跑一次的 448 不提示

    def test_scenarios_keep_first_seen_order_and_accept_len_is_optional(self):
        runs = self.load(
            "64K,416,16827.1,19.8,,\n16K,448,18805.7,19.9,7.5,\n16K,416,17000.0,19.5,,\n"
        )
        report = rank_runs.summarize(runs)
        self.assertEqual(list(report), ["64K", "16K"])
        self.assertEqual([group.param for group in report["16K"]], [416, 448])
        self.assertIsNone(report["16K"][0].mean_accept)
        self.assertEqual(report["16K"][1].mean_accept, 7.5)

    def test_bad_input(self):
        with self.assertRaisesRegex(ValueError, "缺少列"):
            rank_runs.load(self.csv.write("scenario,param,throughput_tps\ns,1,2\n"))
        with self.assertRaisesRegex(ValueError, "不是数字"):
            self.load("s,abc,1,2\n")
        with self.assertRaisesRegex(ValueError, "scenario 为空"):
            self.load(",416,1,2\n")
        with self.assertRaises(ValueError):
            rank_runs.load(self.csv.write(""))


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        self.csv = CsvFile(self)

    def run_script(self, script: Path, *args: str, stdin: str = ""):
        return subprocess.run(
            [sys.executable, str(script), *args],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_gap(self):
        proc = self.run_script(
            BUDGET_SCRIPT,
            "gap",
            "--target",
            "18700",
            "--current",
            "18381.8",
            "--requests",
            "448",
            "--output-len",
            "1024",
            "--accept-len",
            "7.5",
            "--max-tpot",
            "20",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("318.2 tok/s", proc.stdout)
        self.assertIn("0.42 s", proc.stdout)
        self.assertIn("150.0 ms", proc.stdout)

    def test_ceiling(self):
        base = [BUDGET_SCRIPT, "ceiling", "--params-b", "32.8", "--peak-tflops", "7915"]
        proc = self.run_script(
            *base, "--input-len", "32768", "--output-len", "512", "--current", "2100"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in (
            "1,856 tok/s",
            "928 tok/s",
            "98.5%",
            "1.13 倍",
            "超过物理上限",
        ):
            self.assertIn(expected, proc.stdout)
        proc = self.run_script(
            *base, "--input-len", "0", "--output-len", "512", "--current", "1000"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("没有超过上限", proc.stdout)
        proc = self.run_script(
            *base, "--input-len", "32768", "--output-len", "512", "--mfu", "1.5"
        )
        self.assertEqual(proc.returncode, 2)  # argparse 的参数类型错误

    def test_floor(self):
        proc = self.run_script(
            BUDGET_SCRIPT,
            "floor",
            "--weight-gb",
            "8.2",
            "--bandwidth-tbs",
            "3.35",
            "--kv-bytes-per-token",
            "32768",
            "--resident-tokens",
            "2000000",
            "--accept-len",
            "1",
            "--batch",
            "256",
            "--max-tpot",
            "50",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in ("73.74 GB", "22.01 ms", "11,631 tok/s", "在约束 50 ms 以内"):
            self.assertIn(expected, proc.stdout)
        proc = self.run_script(
            BUDGET_SCRIPT,
            "floor",
            "--weight-gb",
            "8.2",
            "--bandwidth-tbs",
            "3.35",
            "--kv-gb",
            "65.536",
            "--accept-len",
            "1",
            "--max-tpot",
            "20",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("已经越过约束 20 ms", proc.stdout)

    def test_limit(self):
        proc = self.run_script(
            BUDGET_SCRIPT,
            "limit",
            "--batch",
            "448",
            "--accept-len",
            "7.5",
            "--max-tpot",
            "20",
            "--step-ms",
            "148",
            "--target",
            "18700",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in (
            "150.00 ms",
            "19.73 ms，余量 1.3%",
            "22,400 tok/s",
            "batch ≥ 374",
        ):
            self.assertIn(expected, proc.stdout)
        proc = self.run_script(
            BUDGET_SCRIPT,
            "limit",
            "--batch",
            "448",
            "--accept-len",
            "7.5",
            "--max-tpot",
            "20",
            "--step-ms",
            "160",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("已经越线 1.33 ms", proc.stdout)

    def test_hotspots_from_stdin(self):
        table = "name,before_ms,after_ms\n" + "".join(
            f"{name},{before},{after}\n" for name, before, after in CASE_HOTSPOTS
        )
        proc = self.run_script(
            BUDGET_SCRIPT, "hotspots", "--step-ms", "145", stdin=table
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in ("25.99", "7.97", "18.02", "×1.142"):
            self.assertIn(expected, proc.stdout)

    def test_hotspots_report_idle_time_separately(self):
        proc = self.run_script(
            BUDGET_SCRIPT,
            "hotspots",
            "--step-ms",
            "145",
            "--busy-ms",
            "139",
            "--hotspot",
            "Indexer:11.02:2.53",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("空档 6.00 ms（占单步 4.1%）", proc.stdout)
        self.assertNotIn("重复计算", proc.stdout)
        proc = self.run_script(
            BUDGET_SCRIPT,
            "hotspots",
            "--step-ms",
            "145",
            "--busy-ms",
            "100",
            "--hotspot",
            "Indexer:11.02:2.53",
        )
        self.assertIn("同步与调度气泡", proc.stdout)  # 空档超过单步的 10%
        proc = self.run_script(
            BUDGET_SCRIPT,
            "hotspots",
            "--step-ms",
            "145",
            "--busy-ms",
            "5",
            "--hotspot",
            "Indexer:11.02:2.53",
        )
        self.assertIn("超过了设备忙碌时间 5.00 ms", proc.stdout)
        self.assertIn("分桶里有重复计算", proc.stdout)

    def test_hotspots_from_args_and_error_cases(self):
        proc = self.run_script(
            BUDGET_SCRIPT, "hotspots", "--hotspot", "Indexer:11.02:2.53"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("8.49", proc.stdout)
        proc = self.run_script(BUDGET_SCRIPT, "hotspots", stdin="")
        self.assertEqual(proc.returncode, 2)
        proc = self.run_script(BUDGET_SCRIPT, "hotspots", stdin="a,1,x\n")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("不是数字", proc.stderr)

    def test_accept(self):
        proc = self.run_script(
            BUDGET_SCRIPT, "accept", "--before", "7.54", "--after", "6.15"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("下降 18.4%", proc.stdout)
        self.assertIn("+22.6%", proc.stdout)

    def test_prefill(self):
        base = [
            BUDGET_SCRIPT,
            "prefill",
            "--step-ms",
            "125",
            "--accept-len",
            "7.54",
            "--round-ms",
            "350",
        ]
        proc = self.run_script(
            *base, "--interval", "17", "--max-tpot", "20", "--rate", "9.4", "--dp", "16"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for expected in (
            "TPOT 16.58 ms",
            "占用时间 16.5%",
            "有效 TPOT：19.85 ms",
            "余量 0.8%",
            "N 至少 17",
            "最长等 2.12 s",
            "每轮带 20.0 条请求",
            "每个 DP rank 1.25 条",
        ):
            self.assertIn(expected, proc.stdout)
        proc = self.run_script(*base, "--interval", "16", "--max-tpot", "20")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("越线 0.09 ms", proc.stdout)
        proc = self.run_script(
            BUDGET_SCRIPT,
            "prefill",
            "--step-ms",
            "60.9",
            "--accept-len",
            "5.8",
            "--round-ms",
            "6000",
            "--rate",
            "0.09",
            "--max-tpot",
            "20",
            "--output-len",
            "1024",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("越线 2.83 ms", proc.stdout)
        self.assertIn("请求速率最多 0.0792 条/s，折合输出吞吐 81 tok/s", proc.stdout)
        self.assertNotIn("N 至少", proc.stdout)
        proc = self.run_script(*base, "--interval", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("占满了全部时间", proc.stdout)
        proc = self.run_script(
            BUDGET_SCRIPT,
            "prefill",
            "--step-ms",
            "125",
            "--accept-len",
            "5.8",
            "--round-ms",
            "350",
            "--interval",
            "17",
            "--max-tpot",
            "20",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("先降单步耗时或提高接受长度", proc.stdout)
        proc = self.run_script(*base)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--interval", proc.stderr)
        proc = self.run_script(*base, "--interval", "0")
        self.assertEqual(proc.returncode, 2)  # argparse 的参数类型错误

    def test_rank(self):
        path = self.csv.write(
            RANK_HEADER
            + "16K,448,18735.8,19.9,7.5,\n16K,448,18805.8,19.9,7.5,\n16K,480,19123.8,20.5,7.5,\n"
        )
        proc = self.run_script(
            RANK_SCRIPT, str(path), "--max-tpot", "20", "--param-name", "c"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("== 16K ==", proc.stdout)
        self.assertIn(
            "\n     448     2  18,770.8 [18,735.8–18,805.8]", proc.stdout
        )  # 整数参数不带小数点，次数右对齐
        self.assertIn("约束内最佳：c=448，吞吐 18,770.8 tok/s", proc.stdout)
        self.assertIn("不通过：TPOT 超线", proc.stdout)
        self.assertIn("拐点：c=448", proc.stdout)

    def test_rank_exit_codes(self):
        path = self.csv.write(RANK_HEADER + "s,480,19000,21,,\n")
        proc = self.run_script(RANK_SCRIPT, str(path), "--max-tpot", "20")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("没有配置通过约束", proc.stdout)
        proc = self.run_script(RANK_SCRIPT, str(path), "--max-tpot", "abc")
        self.assertEqual(proc.returncode, 2)
        proc = self.run_script(RANK_SCRIPT, str(self.csv.write("a,b\n1,2\n")))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("缺少列", proc.stderr)


if __name__ == "__main__":
    unittest.main()

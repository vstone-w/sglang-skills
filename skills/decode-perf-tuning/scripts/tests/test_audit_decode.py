"""Synthetic AISBench and trace fixtures. Run without accelerators or model files."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_decode as audit
import rank_runs
import step_budget

TABLE = """│ Performance Parameters │ Stage │ Average │ Min │ Max │ Median │ P75 │ P90 │ P99 │ N │
│ TPOT │ stable │ 17 ms │ 15 ms │ 19 ms │ │ │ │ │ 4 │
│ ITL │ stable │ 60 ms │
│ OutputTokens │ stable │ 10.0 │ 10.0 │ 10.0 │ │ │ │ │ 4 │
│ Benchmark Duration │ stable │ 200 ms │
│ Total Requests │ stable │ 4 │
│ Failed Requests │ stable │ 0 │
│ Success Requests │ stable │ 4 │
│ Total Generated Tokens │ stable │ 40 │
│ OutputTokenThroughput │ stable │ 9999 token/s │
│ Output Token Throughput │ stable │ 200 token/s │
"""

STEPS = "start_ms,end_ms,active,committed,window_ms\n"
RUNS = "scenario,param,throughput_tps,tpot_ms,accept_len\n"


class TestAudit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data"

    def write(self, data):
        self.path.write_text(data, encoding="utf-8")
        return self.path

    def test_audit_cli(self):
        self.write("\033[32m" + TABLE + "\033[0m")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = audit.main(
                [
                    "window",
                    str(self.path),
                    "--stage",
                    "stable",
                    "--expected-requests",
                    "4",
                    "--output-len",
                    "10",
                ]
            )
        self.assertEqual(code, 0)
        r = json.loads(out.getvalue())[0]
        self.assertEqual(r["output_tps"], 200)
        self.assertEqual(r["itl_ms"], 60)
        self.assertEqual(r["coverage"], "check_time_bounds_separately")

    def test_actual_shape_and_cap(self):
        data = (
            TABLE
            + "│ InputTokens │ stable │ 120 │ 120 │ 120 │ │ │ │ │ 4 │\n│ Max Concurrency │ stable │ 8 │\n"
        )
        r = audit.audit_window(self.write(data), "stable", input_len=120, concurrency=8)
        self.assertEqual(r["issues"], [])
        r = audit.audit_window(self.path, "stable", input_len=116, concurrency=4)
        self.assertIn("unexpected_or_unverified_input_length", r["issues"])
        self.assertIn("unexpected_or_unverified_concurrency_cap", r["issues"])

    def test_window_coverage(self):
        r = audit.audit_window(self.write(TABLE), "stable", 512, 201, 16)
        self.assertCountEqual(
            r["issues"],
            ["unexpected_window_count", "below_min_output", "above_max_tpot"],
        )
        self.assertEqual(
            audit.audit_window(self.path, "stable")["coverage"], "count_not_checked"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                audit.main(
                    [
                        "window",
                        str(self.path),
                        "--stage",
                        "stable",
                        "--expected-requests",
                        "5",
                    ]
                ),
                1,
            )

    def test_stage_and_index(self):
        first = TABLE.replace("200 token/s", "180 token/s").replace("│", "|")
        self.write(first + TABLE.replace("stable", "total") + TABLE)
        with self.assertRaises(ValueError):
            audit.audit_window(self.path, "stable")
        self.assertEqual(audit.audit_window(self.path, "total")["tables_in_stage"], 1)
        self.assertEqual(audit.audit_window(self.path, "stable", table=2)["issues"], [])
        self.assertIn(
            "output_rate_disagrees_with_duration",
            audit.audit_window(self.path, "stable", table=1)["issues"],
        )
        for idx in (0, 3):
            with self.assertRaises(ValueError):
                audit.audit_window(self.path, "stable", table=idx)

    def test_failed_and_truncated(self):
        text = TABLE.replace(
            "Success Requests │ stable │ 4", "Success Requests │ stable │ 3"
        ).replace("10.0 │ 10.0 │ 10.0", "10.0 │ 9.0 │ 11.0")
        issues = audit.audit_window(self.write(text), "stable", output_len=10)["issues"]
        self.assertIn("request_failures_or_inconsistent_counts", issues)
        self.assertIn("incomplete_tpot_samples", issues)
        self.assertIn("unexpected_or_unverified_output_length", issues)

    def test_reject_unrecognized_tables(self):
        for data in [
            "",
            TABLE.replace("200 ms", "0.2 s"),
            TABLE.replace("17 ms", "nan ms"),
            TABLE.replace("TPOT", "xxx"),
            TABLE + TABLE.splitlines()[-1],
        ]:
            with self.subTest(data=data[-65:]), self.assertRaises(ValueError):
                audit.audit_window(self.write(data), "stable")

    def test_active_weight_and_idle(self):
        r = audit.read_steps(self.write(STEPS + "5,45,4,16,100\n55,95,2,6,100\n"), 250)
        self.assertEqual(r["B"], 3)
        self.assertAlmostEqual(r["A"], 22 / 6)
        self.assertEqual(r["T_ms"], 40)
        self.assertEqual(r["U"], 0.8)
        self.assertEqual(r["committed_tps"], 220)
        self.assertAlmostEqual(r["step_budget_ms"], 35.2)

    def test_lower_acceptance_can_win(self):
        base = audit.read_steps(self.write(STEPS + "0,80,5,20,80\n"))
        candidate = audit.read_steps(self.write(STEPS + "0,72,5,19,72\n"))
        comparison = audit.decompose(base, candidate)
        self.assertLess(comparison["factors"]["A"], 1)
        self.assertAlmostEqual(comparison["committed_rate_ratio"], 19 / 18)
        self.assertAlmostEqual(math.prod(comparison["factors"].values()), 19 / 18)

    def test_bad_steps(self):
        for row in [
            "",
            "0,10,1,1,9",
            "0,5,1,1,10\n4,8,1,1,10",
            "0,3,1,1,10\n3,8,1,1,12",
            "0,nan,1,1,10",
            "0,3,1.2,1,10",
            "0,5,0,1,10",
            "0,5,2,0,10",
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit.read_steps(self.write(STEPS + row))

    def test_repetitions_and_boundaries(self):
        runs = rank_runs.load(
            self.write(RUNS + "d,1,200,17,4\nd,2,180,18,4\nd,2,185,16,4\n")
        )
        groups = rank_runs.summarize(runs)["d"]
        self.assertEqual(rank_runs.choose(groups, 18, 180, 0.95)[0].param, 1)
        self.assertEqual(
            rank_runs.choose(groups, 18, 180, 0.95, min_runs=2)[0].param, 2
        )
        self.assertIsNone(
            rank_runs.choose(groups, 18, 180, 0.95, min_runs=2, strict=True)[0]
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                rank_runs.main(
                    [str(self.path), "--min-runs", "2", "--max-tpot", "18", "--strict"]
                ),
                1,
            )
        self.assertIn("复测不足", out.getvalue())

    def test_invalid_numbers(self):
        for value in ("nan", "inf", "-inf"):
            for get in (
                step_budget.positive,
                step_budget.non_negative,
                rank_runs.positive,
            ):
                with self.assertRaises(argparse.ArgumentTypeError):
                    get(value)
            with self.assertRaises(ValueError):
                step_budget._to_ms(value)
            for data in (
                f"d,4,1,1,{value}",
                f"d,4,{value},1,1",
                "d,4,0,1,1",
                "d,4,1,1,1,extra",
            ):
                with self.assertRaises(ValueError):
                    rank_runs.load(self.write(RUNS + data))


if __name__ == "__main__":
    unittest.main()

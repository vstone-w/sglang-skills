"""Offline tests for cache, latency and request arrival accounting."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit_prefill as p

METRICS = {
    "Total Requests": 2,
    "Success Requests": 2,
    "Failed Requests": 0,
    "Benchmark Duration": "1000 ms",
    "Input Token Throughput": "2000 token/s",
    "Prefill Token Throughput": "1 token/s",
    "Total Generated Tokens": 2,
    "Total Input Tokens": 2000,
    "Max Concurrency": 32,
}

TABLE = """Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N
TTFT,stable,1 ms,1 ms,1 ms,1 ms,1 ms,1 ms,1 ms,2
TTFT,total,250 ms,100 ms,400 ms,250 ms,325 ms,370 ms,397 ms,2
InputTokens,total,1000,900,1100,1000,1050,1080,1098,2
OutputTokens,total,1.0,1.0,1.0,1.0,1.0,1.0,1.0,2
"""

HEADER = "send_ms,first_ms,end_ms,input_tokens,output_tokens,success\n"
EVENTS = HEADER + "305,620,623,1024,1,1\n30,400,401,2048,1,true\n0,300,305,1024,1,1\n"


class TestPrefill(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "summary.json"
        self.csv = self.path.with_suffix(".csv")
        self.write()

    def write(self, updates=None, table=TABLE):
        data = {**METRICS, **(updates or {})}
        self.path.write_text(
            json.dumps({k: {"total": v} for k, v in data.items()}), encoding="utf8"
        )
        self.csv.write_text(table, encoding="utf8")

    def test_total_stage(self):
        r = p.native(self.path)
        self.assertEqual(r["input_tps"], 2000)
        self.assertEqual(r["ttft_ms"], 250)
        self.assertEqual(r["p90_ttft_ms"], 370)
        self.assertEqual(r["input_length_range"], [900, 1100])
        self.assertEqual(r["issues"], [])

    def test_mean_is_not_a_fixed_length(self):
        r = p.native(self.path, input_len=1000, concurrency=16)
        self.assertCountEqual(
            r["issues"], ["unexpected_input_length", "unexpected_concurrency_cap"]
        )
        self.assertEqual(p.native(self.path, concurrency=32)["issues"], [])

    def test_zero_cache_cli(self):
        out = io.StringIO()
        args = ["native", str(self.path), "--expected-requests", "2", "--zero-cache"]
        with contextlib.redirect_stdout(out):
            self.assertEqual(p.main(args), 1)
        self.assertEqual(json.loads(out.getvalue())["cache_evidence"], "incomplete")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                p.main(args + ["--new-tokens", "2000", "--cached-tokens", "0"]), 0
            )

    def test_prefix(self):
        r = p.native(self.path)
        p.cache_evidence(r, 1800, 200, True)
        self.assertEqual(r["hit_fraction"], 0.9)
        self.assertEqual(r["new_input_tps"], 200)
        self.assertIn("zero_cache_unverified_or_hit", r["issues"])

    def test_counter_coverage(self):
        for hit, new in [(None, 2000), (0, None), (0, 1999), (2001, 0)]:
            r = p.native(self.path)
            p.cache_evidence(r, hit, new, True)
            self.assertNotIn("new_input_tps", r)
            self.assertTrue(r["issues"])

    def test_strict_and_simultaneous(self):
        r = p.native(self.path)
        p.thresholds(r, 2, 251, 1999)
        self.assertFalse(r["issues"])
        p.thresholds(r, 3, 250, 2000)
        self.assertEqual(len(r["issues"]), 3)

    def test_integrity(self):
        self.write(
            {
                "Failed Requests": 1,
                "Input Token Throughput": "12 token/s",
                "Total Generated Tokens": 3,
            },
            TABLE.replace("397 ms,2", "397 ms,1").replace("1000,900", "999,900"),
        )
        issues = p.native(self.path)["issues"]
        self.assertCountEqual(
            issues,
            [
                "request_failures_or_inconsistent_counts",
                "incomplete_TTFT_samples",
                "not_single_token_output",
                "input_rate_disagrees_with_duration",
                "inconsistent_input_lengths",
            ],
        )

    def test_invalid_summary(self):
        for data, table in [
            ({"Benchmark Duration": "1 s"}, TABLE),
            ({"Input Token Throughput": "NaN token/s"}, TABLE),
            ({}, TABLE + TABLE.splitlines()[-1]),
        ]:
            self.write(data, table)
            with self.assertRaises(ValueError):
                p.native(self.path)

    def test_arrival_ties(self):
        self.csv.write_text(EVENTS, encoding="utf8")
        r = p.timeline(self.csv, 2, 8192)
        self.assertEqual(r["peak_inflight"], 2)
        self.assertAlmostEqual(r["ttft_ms"], 985 / 3)
        self.assertAlmostEqual(r["groups"][0]["send_span_s"], 0.03)
        self.assertEqual(r["groups"][1]["first_index"], 3)
        self.assertAlmostEqual(r["groups"][1]["mean_ttft_ms"], 315)
        self.assertAlmostEqual(r["drain_budget_s"], 0.195)
        self.assertAlmostEqual(r["drain_s"], 0.318)
        self.assertEqual(r["input_tokens"], 4096)

    def test_invalid_events(self):
        for row in [
            "",
            "4,3,7,1,1,1",
            "0,5,4,1,1,1",
            "0,1,2,3,1,0",
            "0,1,2,1,2,1",
            "0,inf,3,1,1,1",
        ]:
            self.csv.write_text(HEADER + row, encoding="utf8")
            with self.subTest(row=row), self.assertRaises(ValueError):
                p.timeline(self.csv)


if __name__ == "__main__":
    unittest.main()

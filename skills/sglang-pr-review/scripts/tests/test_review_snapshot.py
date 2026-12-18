"""Offline cases for PR evidence collection. No hardware or GitHub access needed."""

import argparse
import sys
import unittest
from pathlib import Path
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_snapshot import parse_url, snapshot  # noqa: E402


class TestReviewSnapshot(unittest.TestCase):
    def setUp(self):
        self.target = ("example", "project", "25")
        self.base = "example/project/"
        self.pr = {
            "head": {"sha": "abc"},
            "base": {"sha": "main-sha"},
            "changed_files": 1,
            "comments": 0,
            "review_comments": 0,
        }
        self.routes = {
            "pulls/25": self.pr,
            "pulls/25/files?per_page=100&page=1": [{"filename": "a.py"}],
            "issues/25/comments?per_page=100&page=1": [],
            "pulls/25/reviews?per_page=100&page=1": [],
            "pulls/25/comments?per_page=100&page=1": [],
            "commits/abc/check-runs?per_page=100&page=1": {
                "total_count": 1,
                "check_runs": [{"id": 1, "name": "NPU", "conclusion": "skipped"}],
            },
            "commits/abc/status?per_page=100&page=1": {
                "total_count": 0,
                "statuses": [],
            },
        }

    def read(self, path):
        self.assertTrue(path.startswith(self.base))
        item = self.routes[path.removeprefix(self.base)]
        if isinstance(item, Exception):
            raise item
        return item

    def test_original_paste_and_wrong_host(self):
        for url in (
            "https\\://github.com/example/project/pull/25\\",
            "https://github.com/example/project/pull/25/files#discussion_r2",
        ):
            self.assertEqual(parse_url(url), self.target)
        for url in (
            "https://github.com.fake/example/project/pull/25",
            "https://github.com/../project/pull/25",
        ):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_url(url)

    def test_reply_crosses_page_and_outdated_line_survives(self):
        self.pr["review_comments"] = 101
        self.routes["pulls/25/comments?per_page=100&page=1"] = [
            {"id": i, "original_line": 11, "line": None} for i in range(1, 101)
        ]
        self.routes["pulls/25/comments?per_page=100&page=2"] = [
            {"id": 101, "in_reply_to_id": 2, "user": {"login": "author"}}
        ]
        self.routes["pulls/25/reviews?per_page=100&page=1"] = [
            {"id": 1, "state": "CHANGES_REQUESTED", "commit_id": "old"}
        ]
        report = snapshot(self.target, self.read)
        self.assertEqual(report["gaps"], [])
        self.assertEqual(len(report["threads"]), 100)
        self.assertEqual(report["threads"][1]["root"]["original_line"], 11)
        self.assertEqual(report["threads"][1]["replies"][0]["author"], "author")
        self.assertEqual(report["reviews"][0]["commit_id"], "old")
        self.assertEqual(report["checks"][0]["conclusion"], "skipped")

    def test_partial_data_does_not_mean_no_comments(self):
        self.pr.update(changed_files=2, comments=9, review_comments=1)
        self.routes["issues/25/comments?per_page=100&page=1"] = HTTPError(
            "", 403, "rate limited", {}, None
        )
        self.routes["pulls/25/comments?per_page=100&page=1"] = [
            {"id": 2, "in_reply_to_id": 1, "body": "done"}
        ]
        report = snapshot(self.target, self.read)
        self.assertIn("missing thread root 1", report["gaps"])
        self.assertIn("pulls/25/files received 1 of 2", report["gaps"])
        self.assertTrue(any("403" in gap for gap in report["gaps"]))
        self.assertEqual(report["threads"][0]["replies"][0]["body"], "done")
        self.assertEqual(report["files"][0]["filename"], "a.py")

    def test_new_commit_does_not_inherit_the_old_checks(self):
        versions = iter([self.pr, {**self.pr, "head": {"sha": "def"}}])

        def read(path):
            return next(versions) if path.endswith("pulls/25") else self.read(path)

        report = snapshot(self.target, read)
        self.assertEqual(report["head"]["sha"], "abc")
        self.assertIn("head changed to def during review", report["gaps"])

    def test_unavailable_metadata(self):
        self.routes["pulls/25"] = TimeoutError()
        report = snapshot(self.target, self.read)
        self.assertTrue(report["gaps"])
        self.assertNotIn("checks", report)

    def test_general_reply_and_empty_checks_are_preserved(self):
        self.pr["comments"] = 1
        self.routes["issues/25/comments?per_page=100&page=1"] = [
            {"id": 8, "user": {"login": "author"}, "body": "统一回复见本条评论"}
        ]
        self.routes["commits/abc/check-runs?per_page=100&page=1"] = {
            "total_count": 0,
            "check_runs": [],
        }
        report = snapshot(self.target, self.read)
        self.assertEqual(report["gaps"], [])
        self.assertEqual(report["threads"], [])
        self.assertEqual(report["conversation"][0]["author"], "author")
        self.assertEqual(report["checks"], [])

    def test_repeated_page_cannot_hide_truncation(self):
        page = [{"id": i} for i in range(100)]
        self.routes["pulls/25/reviews?per_page=100&page=1"] = page
        self.routes["pulls/25/reviews?per_page=100&page=2"] = page
        report = snapshot(self.target, self.read)
        self.assertEqual(len(report["reviews"]), 100)
        self.assertIn("pulls/25/reviews duplicate items on page 2", report["gaps"])

"""Read GitHub PR conversations and checks without inferring a merge decision."""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None  # Never forward an API token to another location.


def parse_url(value):
    url = value.strip().replace(r"\:", ":").rstrip("\\")
    match = re.fullmatch(
        r"https://github\.com/([\w.-]+)/([\w.-]+)/pull/([1-9][0-9]*)"
        r"(?:/(?:files|commits|checks)?)?(?:[?#].*)?",
        url,
        re.ASCII,
    )
    if not match or any(part in (".", "..") for part in match.groups()):
        raise argparse.ArgumentTypeError(
            "Expected https://github.com/OWNER/REPO/pull/N"
        )
    return match.groups()


def get_json(path):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "sglang-pr-review",
    }
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request("https://api.github.com/repos/" + path, headers=headers)
    with build_opener(NoRedirect).open(req, timeout=25) as response:
        return json.load(response)


def select(row, *keys):
    return {key: row[key] for key in keys if key in row}


def note(row):
    return {
        "author": (row.get("user") or {}).get("login"),
        **select(
            row,
            "id",
            "html_url",
            "body",
            "created_at",
            "submitted_at",
            "state",
            "commit_id",
            "original_commit_id",
            "path",
            "line",
            "original_line",
            "in_reply_to_id",
            "pull_request_review_id",
        ),
    }


def group_threads(comments, gaps):
    # REST replies refer to the root comment. Keep missing roots visible.
    groups = {}
    for item in comments:
        root = item.get("in_reply_to_id") or item["id"]
        thread = groups.setdefault(root, {"root_id": root, "root": None, "replies": []})
        if root == item["id"]:
            thread["root"] = note(item)
        else:
            thread["replies"].append(note(item))
    for root, thread in groups.items():
        if not thread["root"]:
            gaps.append(f"missing thread root {root}")
        thread["replies"].sort(key=lambda r: r.get("created_at", ""))
    return list(groups.values())


def snapshot(target, read=get_json):
    owner, repo, number = target
    pr = f"pulls/{number}"
    gaps = []
    result = {
        "url": f"https://github.com/{owner}/{repo}/pull/{number}",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "gaps": gaps,
    }

    def fetch(path):
        try:
            return read(f"{owner}/{repo}/{path}")
        except HTTPError as exc:
            gaps.append(f"{path} HTTP {exc.code}")
        except (OSError, ValueError, HTTPException) as exc:
            gaps.append(f"{path} {type(exc).__name__}")
        return None

    def pages(path, key=None, expected=None):
        items = {}
        page = 1
        while True:
            data = fetch(f"{path}?per_page=100&page={page}")
            if data is None:
                break
            if key and isinstance(data, dict):
                expected = data.get("total_count", expected)
                data = data.get(key)
            if not isinstance(data, list):
                gaps.append(f"{path} unexpected response on page {page}")
                break
            before = len(items)
            for row in data:
                ident = row.get("id", row.get("filename"))
                items[ident] = row
            if len(items) - before != len(data):
                gaps.append(f"{path} duplicate items on page {page}")
                break
            if len(data) < 100:
                break
            page += 1
        if expected is not None and len(items) != expected:
            gaps.append(f"{path} received {len(items)} of {expected}")
        return list(items.values())

    start = fetch(pr)
    if not start:
        if not gaps:
            gaps.append("no PR metadata")
        return result
    head = start["head"]["sha"]
    result.update(
        select(start, "title", "body", "state", "draft", "merged", "updated_at")
    )
    result["author"] = (start.get("user") or {}).get("login")
    for ref in ("base", "head"):
        result[ref] = select(start[ref], "ref", "sha", "label")
    result["files"] = [
        select(
            row,
            "filename",
            "previous_filename",
            "status",
            "additions",
            "deletions",
            "blob_url",
        )
        for row in pages(f"{pr}/files", expected=start["changed_files"])
    ]
    result["conversation"] = [
        note(row)
        for row in pages(f"issues/{number}/comments", expected=start["comments"])
    ]
    result["reviews"] = [note(row) for row in pages(f"{pr}/reviews")]
    result["threads"] = group_threads(
        pages(f"{pr}/comments", expected=start["review_comments"]), gaps
    )
    result["checks"] = [
        select(row, "name", "status", "conclusion", "head_sha", "html_url")
        for row in pages(f"commits/{head}/check-runs", "check_runs")
    ]
    result["statuses"] = [
        select(row, "context", "state", "target_url", "created_at")
        for row in pages(f"commits/{head}/status", "statuses")
    ]
    end = fetch(pr)
    if end:
        for ref in ("base", "head"):
            if end[ref]["sha"] != start[ref]["sha"]:
                gaps.append(f"{ref} changed to {end[ref]['sha']} during review")
        if start.get("updated_at") != end.get("updated_at"):
            gaps.append("PR updated during review")
    else:
        gaps.append("could not recheck PR version")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", type=parse_url, nargs="+")
    args = parser.parse_args()
    reports = [snapshot(target) for target in dict.fromkeys(args.url)]
    sys.stdout.buffer.write(
        (json.dumps(reports, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    )
    return int(any(report["gaps"] for report in reports))


if __name__ == "__main__":
    sys.exit(main())

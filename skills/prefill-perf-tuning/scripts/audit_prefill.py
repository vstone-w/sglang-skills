"""Audit single-token Prefill from AISBench summaries or normalized request events."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import statistics
import sys
from pathlib import Path


def number(value, name, unit="", *, count=False, zero=False):
    fields = str(value).split()
    if len(fields) != (2 if unit else 1) or (unit and fields[1] != unit):
        raise ValueError(f"unexpected unit for {name}, expected {unit or 'number'}")
    x = float(fields[0])
    if (
        not math.isfinite(x)
        or x < 0
        or (not zero and not x)
        or (count and not x.is_integer())
    ):
        raise ValueError(f"invalid {name}")
    return int(x) if count else x


def native(path, input_len=None, concurrency=None):
    """Use the total stage of one matched summary pair, never a per-request rate."""
    if path.suffix.lower() != ".json":
        raise ValueError("expected native performance JSON with sibling CSV")
    summary = json.loads(path.read_text(encoding="utf-8-sig"))

    def value(key, unit="", **kw):
        return number(summary[key]["total"], key, unit, **kw)

    rows = {}
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["Performance Parameters"]
            if row["Stage"] == "total" and name in {
                "TTFT",
                "OutputTokens",
                "InputTokens",
            }:
                if name in rows:
                    raise ValueError(f"duplicate total {name}")
                rows[name] = row

    def cell(key, col, unit="", **kw):
        return number(rows[key][col], f"{key}.{col}", unit, **kw)

    issues = []
    n = value("Total Requests", count=True)
    ok = value("Success Requests", count=True)
    fail = value("Failed Requests", count=True, zero=True)
    seconds = value("Benchmark Duration", "ms") / 1000
    tokens = value("Total Input Tokens", count=True)
    tps = value("Input Token Throughput", "token/s")
    if fail or n != ok + fail:
        issues.append("request_failures_or_inconsistent_counts")
    for name in ("TTFT", "InputTokens", "OutputTokens"):
        if cell(name, "N", count=True) != ok:
            issues.append(f"incomplete_{name}_samples")
    if value("Total Generated Tokens", count=True, zero=True) != ok or any(
        cell("OutputTokens", k, count=True, zero=True) != 1 for k in ("Min", "Max")
    ):
        issues.append("not_single_token_output")
    if not math.isclose(tokens / seconds, tps, rel_tol=1e-4, abs_tol=0.01):
        issues.append("input_rate_disagrees_with_duration")
    lengths = [cell("InputTokens", k, count=True) for k in ("Min", "Max")]
    if (
        not (lengths[0] <= tokens / ok <= lengths[1])
        or abs(cell("InputTokens", "Average") - tokens / ok) > 0.0001
    ):
        issues.append("inconsistent_input_lengths")
    cap = value("Max Concurrency", count=True)
    if concurrency is not None and cap != number(
        concurrency, "concurrency", count=True
    ):
        issues.append("unexpected_concurrency_cap")
    if (
        input_len is not None
        and lengths != [number(input_len, "input_len", count=True)] * 2
    ):
        issues.append("unexpected_input_length")
    return dict(
        source="aisbench_total",
        file=path.name,
        requests=n,
        failed=fail,
        seconds=seconds,
        input_tokens=tokens,
        input_length_range=lengths,
        input_tps=tps,
        issues=issues,
        ttft_ms=cell("TTFT", "Average", "ms", zero=True),
        p90_ttft_ms=cell("TTFT", "P90", "ms", zero=True),
        concurrency_cap=cap,
    )


def cache_evidence(result, cached=None, new=None, zero_cache=False):
    """Check independent counters. Never infer a zero hit count from a missing field."""
    tokens = result["input_tokens"]
    if cached is not None:
        cached = number(cached, "cached_tokens", count=True, zero=True)
    if new is not None:
        new = number(new, "new_tokens", count=True, zero=True)
    issues = result["issues"]
    if cached is None or new is None:
        state = "incomplete"
    elif cached + new != tokens:
        state = "inconsistent"
        issues.append("cache_counters_disagree_with_input")
    else:
        state = "consistent"
    if any(x is not None and x > tokens for x in (cached, new)):
        issues.append("counter_out_of_range")
    if zero_cache and (state != "consistent" or cached != 0):
        issues.append("zero_cache_unverified_or_hit")
    result.update(cache_evidence=state, cached_tokens=cached, new_tokens=new)
    if state == "consistent":
        result.update(
            hit_fraction=cached / tokens, new_input_tps=new / result["seconds"]
        )


def timeline(path, group_size=32, target=None):
    """Observed inflight immediately after sends; finish before send on timestamp ties."""
    size = number(group_size, "group_size", count=True)
    events = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = {"send_ms", "first_ms", "end_ms", "input_tokens", "output_tokens"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError("required columns " + ",".join(sorted(fields)))
        for line, r in enumerate(reader, 2):
            if str(r.get("success", "1")).strip().lower() not in ("1", "true"):
                raise ValueError(
                    f"failed or unknown request at line {line}, preserve failure evidence"
                )
            start, first, end = [
                number(r[k], k, zero=True) for k in ("send_ms", "first_ms", "end_ms")
            ]
            if not start <= first <= end or end == start:
                raise ValueError(f"invalid timestamps at line {line}")
            if number(r["output_tokens"], "output_tokens", count=True) != 1:
                raise ValueError(f"not single-token at line {line}")
            events.append(
                (
                    start,
                    first,
                    end,
                    number(r["input_tokens"], "input_tokens", count=True),
                )
            )
    if not events:
        raise ValueError("no requests")
    events.sort(key=lambda e: e[0])
    origin = events[0][0]
    seconds = (max(e[2] for e in events) - origin) / 1000
    span = (events[-1][0] - origin) / 1000
    tokens = sum(e[3] for e in events)
    ends = []
    peaks = []
    for start, _, end, _ in events:
        while ends and ends[0] <= start:
            heapq.heappop(ends)
        heapq.heappush(ends, end)
        peaks.append(len(ends))
    groups = []
    for i in range(0, len(events), size):
        group = events[i : i + size]
        groups.append(
            dict(
                first_index=i + 1,
                last_index=i + len(group),
                send_span_s=(group[-1][0] - group[0][0]) / 1000,
                mean_ttft_ms=statistics.fmean(e[1] - e[0] for e in group),
                peak_inflight=max(peaks[i : i + size]),
            )
        )
    result = dict(
        source="client_events",
        file=path.name,
        requests=len(events),
        input_tokens=tokens,
        seconds=seconds,
        input_tps=tokens / seconds,
        send_span_s=span,
        drain_s=seconds - span,
        peak_inflight=max(peaks),
        groups=groups,
        ttft_ms=statistics.fmean(e[1] - e[0] for e in events),
        issues=[],
    )
    if target is not None:
        result["drain_budget_s"] = tokens / number(target, "min_input_tps") - span
    return result


def thresholds(result, expected=None, max_ttft=None, min_input=None):
    if expected is not None and result["requests"] != number(
        expected, "expected", count=True
    ):
        result["issues"].append("unexpected_request_count")
    if max_ttft is not None and result["ttft_ms"] >= number(max_ttft, "max_ttft_ms"):
        result["issues"].append("mean_ttft_not_strictly_below_target")
    if min_input is not None and result["input_tps"] <= number(
        min_input, "min_input_tps"
    ):
        result["issues"].append("input_tps_not_strictly_above_target")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("native", help="one AISBench performance JSON and matching CSV")
    n.add_argument("--cached-tokens", type=int)
    n.add_argument("--new-tokens", type=int)
    n.add_argument(
        "--input-len", type=int, help="require this actual per-request input length"
    )
    n.add_argument(
        "--concurrency", type=int, help="require this configured maximum concurrency"
    )
    n.add_argument(
        "--zero-cache", action="store_true", help="require both independent counters"
    )
    t = sub.add_parser(
        "timeline", help="one normalized CSV of successful one-token requests"
    )
    t.add_argument("--group-size", type=int, default=32)
    for p in (n, t):
        p.add_argument("path", type=Path)
        p.add_argument("--expected-requests", type=int)
        p.add_argument("--max-ttft-ms", type=float, help="strict mean TTFT upper bound")
        p.add_argument(
            "--min-input-tps",
            type=float,
            help="strict logical input throughput lower bound",
        )
    args = parser.parse_args(argv)
    try:
        if args.cmd == "native":
            result = native(args.path, args.input_len, args.concurrency)
            cache_evidence(result, args.cached_tokens, args.new_tokens, args.zero_cache)
        else:
            result = timeline(args.path, args.group_size, args.min_input_tps)
        thresholds(result, args.expected_requests, args.max_ttft_ms, args.min_input_tps)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return int(bool(result["issues"]))
    except (KeyError, TypeError, OSError, csv.Error, ValueError) as exc:
        parser.error(f"check file, fields and units: {exc}")


if __name__ == "__main__":
    sys.exit(main())

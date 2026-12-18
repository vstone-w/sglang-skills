"""Audit one AISBench window per log, or decompose non-overlapping generation steps."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def number(value, label, *, integer=False, allow_zero=False):
    try:
        x = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid {label}") from exc
    if not math.isfinite(x) or x < 0 or (not allow_zero and x == 0):
        raise ValueError(f"out of range {label}")
    if integer and not x.is_integer():
        raise ValueError(f"non-integer {label}")
    return int(x) if integer else x


def metric(text, label, unit="", **kwargs):
    fields = text.split()
    if len(fields) != (2 if unit else 1) or (unit and fields[1] != unit):
        raise ValueError(f"unexpected unit for {label}, expected {unit or 'count'}")
    return number(fields[0], label, **kwargs)


def audit_window(
    path,
    stage,
    expected=None,
    min_output=None,
    max_tpot=None,
    table=None,
    output_len=None,
    input_len=None,
    concurrency=None,
):
    """Never default to the best or last table in an aggregate log."""
    required = {
        "Total Requests",
        "Success Requests",
        "Failed Requests",
        "Total Generated Tokens",
        "Benchmark Duration",
        "Output Token Throughput",
        "TPOT",
    }
    tables = []
    current = None
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            line = ANSI.sub("", line).strip().replace("│", "|")
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells[:3] == ["Performance Parameters", "Stage", "Average"]:
                current = {}
                tables.append(current)
            if current is None or len(cells) < 3 or cells[1] != stage:
                continue
            key = cells[0]
            if key in required or key in (
                "TTFT",
                "ITL",
                "Max Concurrency",
                "InputTokens",
                "OutputTokens",
            ):
                if key in current:
                    raise ValueError(f"duplicate {stage} metric {key}, split the log")
                current[key] = cells
    matches = [t for t in tables if t]
    if table is None and len(matches) != 1:
        raise ValueError(
            f"found {len(matches)} {stage} tables, specify --table (one-based) or supply one run"
        )
    index = number(table, "table", integer=True) if table is not None else 1
    if index > len(matches):
        raise ValueError(f"no {stage} table {index}")
    t = matches[index - 1]
    if missing := required.difference(t):
        raise ValueError(f"missing {sorted(missing)}")

    def read(key, unit="", **kw):
        return metric(t[key][2], key, unit, **kw)

    n = read("Total Requests", integer=True)
    failed = read("Failed Requests", integer=True, allow_zero=True)
    successes = read("Success Requests", integer=True, allow_zero=True)
    count = read("Total Generated Tokens", integer=True)
    seconds = read("Benchmark Duration", "ms") / 1000
    tps = read("Output Token Throughput", "token/s")
    tpot = read("TPOT", "ms")
    reasons = []
    if failed or n != successes + failed:
        reasons.append("request_failures_or_inconsistent_counts")
    if expected is not None and n != number(expected, "expected", integer=True):
        reasons.append("unexpected_window_count")
    for name, requested in (("Input", input_len), ("Output", output_len)):
        if requested is None:
            continue
        length = number(requested, name, integer=True)
        row = t.get(name + "Tokens", [])
        if (
            len(row) < 10
            or (name == "Output" and count != successes * length)
            or metric(row[-1], name + "Tokens N", integer=True) != successes
            or any(
                metric(v, name + "Tokens", integer=True, allow_zero=True) != length
                for v in row[3:5]
            )
        ):
            reasons.append(f"unexpected_or_unverified_{name.lower()}_length")
    if concurrency is not None and number(concurrency, "concurrency", integer=True) != (
        read("Max Concurrency", integer=True) if "Max Concurrency" in t else None
    ):
        reasons.append("unexpected_or_unverified_concurrency_cap")
    if (
        len(t["TPOT"]) >= 10
        and metric(t["TPOT"][-1], "TPOT N", integer=True) != successes
    ):
        reasons.append("incomplete_tpot_samples")
    if not math.isclose(count / seconds, tps, rel_tol=1e-4, abs_tol=0.01):
        reasons.append("output_rate_disagrees_with_duration")
    if min_output is not None and tps < number(min_output, "min_output"):
        reasons.append("below_min_output")
    if max_tpot is not None and tpot > number(max_tpot, "max_tpot"):
        reasons.append("above_max_tpot")
    result = dict(
        file=path.name,
        stage=stage,
        table=index,
        tables_in_stage=len(matches),
        requests=n,
        failed=failed,
        expected_requests=expected,
        seconds=seconds,
        generated=count,
        output_tps=tps,
        tpot_ms=tpot,
        issues=reasons,
        coverage="check_time_bounds_separately"
        if expected is not None
        else "count_not_checked",
    )
    for key, field in (
        ("InputTokens", "avg_input_tokens"),
        ("OutputTokens", "avg_output_tokens"),
        ("Max Concurrency", "concurrency_cap"),
    ):
        if key in t:
            result[field] = read(key)
    for name in ("TTFT", "ITL"):
        if name in t:
            result[name.lower() + "_ms"] = read(name, "ms", allow_zero=True)
    return result


def read_steps(path, target=None):
    """Use disjoint, global generation intervals and the full wall time, including gaps."""
    rows = active = committed = 0
    busy = 0.0
    last = 0.0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ("start_ms", "end_ms", "active", "committed", "window_ms")
        if not reader.fieldnames or not set(fields).issubset(reader.fieldnames):
            raise ValueError("required columns " + ",".join(fields))
        for i, row in enumerate(reader, 2):
            start = number(row["start_ms"], f"start_ms line {i}", allow_zero=True)
            end = number(row["end_ms"], f"end_ms line {i}")
            wall = number(row["window_ms"], f"window_ms line {i}")
            if rows and wall != window:
                raise ValueError(f"different windows at line {i}")
            window = wall
            if start < last or end <= start or end > window:
                raise ValueError(f"overlap, out-of-order or outside window at line {i}")
            active += number(row["active"], f"active line {i}", integer=True)
            committed += number(
                row["committed"], f"committed line {i}", integer=True, allow_zero=True
            )
            busy += end - start
            last = end
            rows += 1
    if not rows or not committed:
        raise ValueError("need generation steps and at least one committed token")
    out = dict(
        file=path.name,
        steps=rows,
        wall_ms=window,
        tokens=committed,
        B=active / rows,
        A=committed / active,
        T_ms=busy / rows,
        U=busy / window,
        committed_tps=1000 * committed / window,
    )
    if target is not None:
        out["step_budget_ms"] = (
            1000 * out["B"] * out["A"] * out["U"] / number(target, "target_tps")
        )
    return out


def decompose(base, candidate):
    factors = {key: candidate[key] / base[key] for key in ("B", "A", "U")}
    factors["inverse_T"] = base["T_ms"] / candidate["T_ms"]
    ratio = candidate["committed_tps"] / base["committed_tps"]
    if not math.isclose(math.prod(factors.values()), ratio, rel_tol=1e-9):
        raise ValueError("factorization failed")
    return dict(factors=factors, committed_rate_ratio=ratio)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser(
        "window", help="inspect an AISBench table, independently for each log"
    )
    w.add_argument("logs", nargs="+", type=Path)
    w.add_argument("--stage", choices=("total", "stable"), required=True)
    w.add_argument("--expected-requests", type=int)
    w.add_argument(
        "--input-len", type=int, help="require this actual per-request input length"
    )
    w.add_argument(
        "--concurrency", type=int, help="require this configured maximum concurrency"
    )
    w.add_argument(
        "--table",
        type=int,
        help="1-based index within this stage, e.g. 2 after a warmup",
    )
    w.add_argument(
        "--output-len", type=int, help="require fixed per-request output tokens"
    )
    w.add_argument("--min-output-tps", type=float)
    w.add_argument("--max-tpot-ms", type=float)
    s = sub.add_parser("steps", help="compare two CSV files of active generation steps")
    s.add_argument("baseline", type=Path)
    s.add_argument("candidate", nargs="?", type=Path)
    s.add_argument("--target-tps", type=float)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "window":
            result = [
                audit_window(
                    p,
                    args.stage,
                    args.expected_requests,
                    args.min_output_tps,
                    args.max_tpot_ms,
                    args.table,
                    args.output_len,
                    args.input_len,
                    args.concurrency,
                )
                for p in args.logs
            ]
            failed = any(x["issues"] for x in result)
        else:
            result = {"baseline": read_steps(args.baseline, args.target_tps)}
            if args.candidate:
                result["candidate"] = read_steps(args.candidate, args.target_tps)
                result.update(decompose(result["baseline"], result["candidate"]))
            failed = False
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return int(failed)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())

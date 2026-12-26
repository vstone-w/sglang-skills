"""Offline checks for EvalScope GPQA Diamond and one native SGLang GSP run."""

import argparse
import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from statistics import mean


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def gpqa(report, requests=None, prompts=None):
    require(report["dataset_name"] == "gpqa_diamond", "expected gpqa_diamond")
    run = report["execution_summary"]
    require(
        run["requested"] == run["succeeded"] == report["num"] == 198
        and run["errored"] == 0
        and run["incomplete"] is False,
        "expected 198 completed samples without errors",
    )
    metrics = [m for m in report["metrics"] if m["identity"]["name"] == "accuracy"]
    require(len(metrics) == 1, "select one unambiguous accuracy report")
    m = metrics[0]
    correct = m["num_correct"]
    require(
        m["num"] == 198
        and type(correct) is int
        and 0 <= correct <= 198
        and math.isclose(m["score"], correct / 198, abs_tol=0.000051),
        "accuracy numerator, denominator or reported score disagree",
    )
    result = dict(
        correct=correct,
        samples=198,
        accuracy=correct / 198,
        request_check="unverified",
        prompt_check="unverified",
    )
    if requests is not None:
        require(len(requests) == 198, "request count differs, inspect retries")
        for i, r in enumerate(requests, 1):
            limits = [
                r[k]
                for k in ("max_tokens", "max_completion_tokens")
                if r.get(k) is not None
            ]
            template = r.get("chat_template_kwargs") or {}
            require(
                r["model"] == report["model_name"]
                and limits
                and all(n == 240000 for n in limits)
                and r["temperature"] == r["top_p"] == 1
                and r.get("n") in (None, 1)
                and template.get("thinking") is True
                and template.get("reasoning_effort") == "high",
                f"generation settings differ at request {i}",
            )
        result["request_check"] = "198 matched"
    if prompts is not None:
        require(
            len(prompts) == len(set(prompts)) == 198
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in prompts),
            "expected 198 distinct SHA-256 digests",
        )
        result["prompt_check"] = "198 distinct"
        result["prompt_set_sha256"] = hashlib.sha256(
            "\n".join(sorted(prompts)).encode()
        ).hexdigest()
    return result


DECODE = re.compile(
    r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP(\d+) .*?Decode batch, "
    r"#running-req: (\d+),.*?accept len: ([.\d]+).*?npu graph: (\w+).*?"
    r"gen throughput \(token/s\): ([.\d]+), #queue-req: (\d+)"
)


def decode_window(lines, dp, batch):
    """One run only. Pair rank-local statistics by ordinal after the last prefill."""
    require(dp > 0, "invalid DP size")
    ranks = {i: [] for i in range(dp)}
    after_prefill = False
    for line in lines:
        if "Prefill batch" in line:
            after_prefill = True
            for rows in ranks.values():
                rows.clear()
        elif after_prefill and "Decode batch" in line:
            match = DECODE.search(line)
            require(match, "unrecognized decode line, check log format")
            ts, rank, active, accept, graph, tps, queue = match.groups()
            require(int(rank) in ranks, "unexpected DP rank")
            ranks[int(rank)].append(
                (
                    datetime.fromisoformat(ts),
                    int(active),
                    float(accept),
                    graph == "True",
                    float(tps),
                    int(queue),
                )
            )
    require(after_prefill and all(ranks.values()), "missing prefill or DP ranks")
    kept = []
    previous = False
    for rows in zip(*ranks.values()):
        times, counts, accepts, graphs, rates, queues = zip(*rows)
        full = (
            sum(counts) == batch
            and sum(queues) == 0
            and all(graphs)
            and (max(times) - min(times)).total_seconds() <= 1
        )
        if previous and full:
            kept.append(
                dict(
                    end=max(times).isoformat(),
                    tps=sum(rates),
                    accept=sum(n * a for n, a in zip(counts, accepts)) / batch,
                )
            )
        previous = full
    require(kept, "no consecutive full-load decode samples")
    return dict(
        intervals=kept,
        decode_tps=mean(x["tps"] for x in kept),
        decode_accept_length=mean(x["accept"] for x in kept),
    )


def benchmark(data, batch=64, length=131072, output=1024, cached=118016):
    require(
        batch > 0 and length > 0 and output > 0 and 0 <= cached <= length,
        "invalid workload",
    )
    require(
        data["backend"] == "sglang"
        and data["dataset_name"] == "generated-shared-prefix",
        "expected native SGLang generated-shared-prefix",
    )
    require(
        data["completed"] == data["max_concurrent_requests"] == batch
        and len(data["errors"]) == batch
        and not any(data["errors"]),
        "check completions, errors and peak concurrency",
    )
    for key, value in (
        ("input_lens", length),
        ("output_lens", output),
        ("cached_tokens", cached),
    ):
        require(data[key] == [value] * batch, f"unexpected {key}")
    seconds = data["duration"]
    require(
        math.isfinite(seconds)
        and seconds > 0
        and data["total_output_tokens"] == batch * output
        and data["total_input_tokens"] == batch * length
        and math.isclose(
            data["output_throughput"], batch * output / seconds, rel_tol=1e-4
        ),
        "duration, throughput or token totals disagree",
    )
    return dict(
        completed=batch,
        input_tokens=length,
        output_tokens=output,
        cached_tokens=cached,
        hit_ratio=cached / length,
        uncached_input_tps=batch * (length - cached) / seconds,
        output_tps=data["output_throughput"],
        ttft_ms=data["mean_ttft_ms"],
        tpot_ms=data["mean_tpot_ms"],
        e2e_ms=data["mean_e2e_latency_ms"],
        accept_length=data.get("accept_length"),
    )


def read_lines(path):
    return [
        line
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    g = modes.add_parser("gpqa", help="EvalScope 1.16.0 GPQA Diamond report")
    g.add_argument("report", type=Path)
    g.add_argument("--requests", type=Path, help="allowlisted request metadata JSONL")
    g.add_argument("--prompts", type=Path, help="one SHA-256 per prompt")
    b = modes.add_parser("benchmark", help="one --output-details JSONL record")
    b.add_argument("result", type=Path)
    b.add_argument(
        "--decode-log", type=Path, help="one run's full DSpark server log slice"
    )
    for key, value in dict(
        batch=64, length=131072, output=1024, cached=118016, dp=8
    ).items():
        b.add_argument("--" + key, type=int, default=value)
    args = cli.parse_args()
    try:
        if args.mode == "gpqa":
            result = gpqa(
                json.loads(args.report.read_text(encoding="utf-8-sig")),
                [json.loads(x) for x in read_lines(args.requests)]
                if args.requests
                else None,
                read_lines(args.prompts) if args.prompts else None,
            )
        else:
            rows = read_lines(args.result)
            require(len(rows) == 1, "expected one run per JSONL file")
            result = benchmark(
                json.loads(rows[0]), args.batch, args.length, args.output, args.cached
            )
            if args.decode_log:
                result.update(
                    decode_window(read_lines(args.decode_log), args.dp, args.batch)
                )
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as e:
        cli.error(str(e))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

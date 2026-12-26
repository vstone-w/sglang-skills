"""Audit one Ascend trace_view.json containing repeated prefill steps on one device."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def start(event):
    return Decimal(str(event["ts"]))


def finish(event):
    return start(event) + Decimal(str(event["dur"]))


def model(event):
    return event["args"]["Model Id"]


def stream(event):
    return event["args"]["Physic Stream Id"]


def analyze(data):
    events = data if isinstance(data, list) else data["traceEvents"]
    events = [e for e in events if e.get("ph") == "X"]
    steps = sorted((e for e in events if e["name"].startswith("step[")), key=start)
    stages = [e["name"][5:].split()[0] for e in steps]
    require(
        len(steps) >= 2
        and stages[0] in ("IDLE", "EXTEND")
        and all(s == "EXTEND" for s in stages[1:]),
        "need repeated EXTEND steps (only the omitted first step may be IDLE)",
    )
    launches = sorted((e for e in events if e["name"] == "MODEL_EXECUTE"), key=start)
    waits = sorted((e for e in events if e["name"] == "MODEL_WAIT_COMPLETE"), key=start)
    n = len(steps)
    require(
        launches and len(launches) == len(waits) and len(launches) % n == 0,
        "incomplete graph events or variable segment count",
    )
    pids = {e["pid"] for e in launches + waits}
    require(len(pids) == 1, "split traces by device first")
    devices = [e for e in events if e["pid"] in pids]
    size = len(launches) // n
    order = list(map(model, launches[:size]))
    require(
        len(set(order)) == size
        and list(map(model, launches)) == list(map(model, waits)) == order * n,
        "not a fixed repeated sequence of model IDs",
    )
    require(
        all(start(a) <= start(b) for a, b in zip(launches, waits)),
        "wait precedes model launch",
    )
    submit = {stream(e) for e in launches}
    require(len(submit) == 1, "multiple submission streams require manual attribution")
    by_id = {mid: [] for mid in order}
    for e in devices:
        if model(e) in by_id and stream(e) not in submit:
            by_id[model(e)].append(e)
    segments = []
    for index, mid in enumerate(order):
        rows = by_id[mid]
        attn = sum(
            "MqsmlaKernel" in e["name"] or e["name"] == "mixed_quant_sparse_flash_mla"
            for e in rows
        )
        commit = sum(e["name"] == "_commit_packed_rows" for e in rows)
        segments.append(
            dict(
                model_id=mid,
                streams=sorted({stream(e) for e in rows}),
                attention_per_step=attn / n,
                commit_per_step=commit / n,
                mean_span_ms=float(
                    mean(
                        finish(waits[i]) - start(launches[i])
                        for i in range(size + index, len(launches), size)
                    )
                    / 1000
                ),
            )
        )
    spans = [
        finish(waits[i + size - 1]) - start(launches[i])
        for i in range(size, len(launches), size)
    ]
    return dict(
        steps=n,
        first_stage=stages[0],
        timed_steps=n - 1,
        graphs_per_step=size,
        all_streams=len({stream(e) for e in devices}),
        graph_streams=len({s for b in segments for s in b["streams"]}),
        attention_per_step=sum(b["attention_per_step"] for b in segments),
        commit_per_step=sum(b["commit_per_step"] for b in segments),
        mean_step_span_ms=float(mean(spans) / 1000),
        segments=segments,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    args = cli.parse_args()
    try:
        result = analyze(json.loads(args.trace.read_bytes()))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as e:
        cli.error(str(e))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

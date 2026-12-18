"""汇总一组压测结果，在约束内选出最合适的配置，并标出波动过大的配置。

用法::

    python rank_runs.py runs.csv --max-tpot 20.0
    python rank_runs.py runs.csv --max-tpot 20.0 --min-tps 18700 --param-name c
    python rank_runs.py - --max-tpot 20.0 < runs.csv

runs.csv 的列::

    scenario,param,throughput_tps,tpot_ms[,accept_len][,note]

scenario 是场景名；param 是被扫描的数值参数（例如并发 c），同一取值的多行视为重复实验；
accept_len 可选，有投机解码时填接受长度。

tpot_ms 填压测工具给出的统计值（均值或 P99，全表统一），不要用 trace 里单个 decode 步的耗时代替：
prefill 交错会拉长步间隔，投机解码时一步产出多个 token，两者都和终端用户感受到的 TPOT 对不上。

判定规则：一个配置的每一次运行都满足约束才算通过，均值过线不算通过。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_COLUMNS = ("scenario", "param", "throughput_tps", "tpot_ms")


@dataclass
class Run:
    scenario: str
    param: float
    throughput: float
    tpot: float
    accept_len: float | None = None
    note: str = ""


@dataclass
class Group:
    """同一场景、同一参数取值的全部运行。"""

    param: float
    runs: list[Run] = field(default_factory=list)

    @property
    def mean_tps(self) -> float:
        return sum(run.throughput for run in self.runs) / len(self.runs)

    @property
    def min_tps(self) -> float:
        return min(run.throughput for run in self.runs)

    @property
    def max_tps(self) -> float:
        return max(run.throughput for run in self.runs)

    @property
    def mean_tpot(self) -> float:
        return sum(run.tpot for run in self.runs) / len(self.runs)

    @property
    def max_tpot(self) -> float:
        return max(run.tpot for run in self.runs)

    @property
    def mean_accept(self) -> float | None:
        values = [run.accept_len for run in self.runs if run.accept_len is not None]
        return sum(values) / len(values) if values else None

    @property
    def spread(self) -> float:
        """多次运行的吞吐极差占均值的比例；只跑了一次时为 0。"""
        return (self.max_tps - self.min_tps) / self.mean_tps

    def failures(
        self,
        max_tpot: float | None,
        min_tps: float | None,
        min_runs: int = 1,
        strict: bool = False,
    ) -> list[str]:
        """按最差的一次运行判定，返回不满足约束的原因；空列表表示通过。"""
        reasons = []
        if len(self.runs) < min_runs:
            reasons.append(f"复测不足 {len(self.runs)}/{min_runs}")
        if max_tpot is not None and (
            self.max_tpot > max_tpot or (strict and self.max_tpot == max_tpot)
        ):
            reasons.append(f"TPOT 超线，最差 {self.max_tpot:g} ms")
        if min_tps is not None and (
            self.min_tps < min_tps or (strict and self.min_tps == min_tps)
        ):
            reasons.append(f"吞吐未达标，最差 {self.min_tps:,.1f} tok/s")
        return reasons


def _number(row: dict, column: str, line: int) -> float:
    text = (row.get(column) or "").strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"第 {line} 行的 {column} 不是数字：{text!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"第 {line} 行的 {column} 需要有限数值")
    if column in ("throughput_tps", "tpot_ms") and value <= 0:
        raise ValueError(f"第 {line} 行的 {column} 需要正数")
    if column == "accept_len" and value < 0:
        raise ValueError(f"第 {line} 行的 {column} 不能为负")
    return value


def load(path: Path | None) -> list[Run]:
    """读取结果表；path 为 None 时读标准输入。"""
    source = path.open(encoding="utf-8-sig", newline="") if path else sys.stdin
    try:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("输入是空的")
        missing = [
            column for column in REQUIRED_COLUMNS if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError("缺少列：" + "、".join(missing))
        runs = []
        for line, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"第 {line} 行有多余的列")
            if not any((value or "").strip() for value in row.values()):
                continue
            scenario = (row["scenario"] or "").strip()
            if not scenario:
                raise ValueError(f"第 {line} 行的 scenario 为空")
            accept_text = (row.get("accept_len") or "").strip()
            runs.append(
                Run(
                    scenario=scenario,
                    param=_number(row, "param", line),
                    throughput=_number(row, "throughput_tps", line),
                    tpot=_number(row, "tpot_ms", line),
                    accept_len=_number(row, "accept_len", line)
                    if accept_text
                    else None,
                    note=(row.get("note") or "").strip(),
                )
            )
    finally:
        if path:
            source.close()
    if not runs:
        raise ValueError("没有可用的运行记录")
    return runs


def summarize(runs: list[Run]) -> dict[str, list[Group]]:
    """按场景分组，场景内再按参数取值分组并升序排列。场景保持首次出现的顺序。"""
    by_scenario: dict[str, dict[float, Group]] = {}
    for run in runs:
        groups = by_scenario.setdefault(run.scenario, {})
        groups.setdefault(run.param, Group(run.param)).runs.append(run)
    return {
        scenario: [groups[param] for param in sorted(groups)]
        for scenario, groups in by_scenario.items()
    }


def choose(
    groups: list[Group],
    max_tpot: float | None,
    min_tps: float | None,
    knee_fraction: float,
    min_runs: int = 1,
    strict: bool = False,
) -> tuple[Group | None, Group | None]:
    """约束内吞吐最高的配置，以及达到它一定比例的最小参数取值。"""
    feasible = [
        group
        for group in groups
        if not group.failures(max_tpot, min_tps, min_runs, strict)
    ]
    if not feasible:
        return None, None
    best = max(feasible, key=lambda group: group.mean_tps)
    knee = next(
        group for group in feasible if group.mean_tps >= knee_fraction * best.mean_tps
    )
    return best, knee


def noisy(groups: list[Group], max_spread: float) -> list[Group]:
    return [
        group for group in groups if len(group.runs) > 1 and group.spread > max_spread
    ]


def display_width(text: str) -> int:
    """终端显示宽度：全角字符按 2 列计。"""
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text: str, width: int) -> str:
    return text + " " * (width - display_width(text))


def print_report(by_scenario: dict[str, list[Group]], args: argparse.Namespace) -> int:
    status = 0
    for scenario, groups in by_scenario.items():
        print(f"== {scenario} ==")
        print(
            f"{args.param_name:>8}  {'次数':>4}  {pad('吞吐 tok/s 均值 [最小–最大]', 36)}"
            f"  {'波动':>6}  {pad('TPOT ms 均值/最差', 19)}  {'接受长度':>8}  判定"
        )
        for group in groups:
            if len(group.runs) > 1:
                throughput = (
                    f"{group.mean_tps:,.1f} [{group.min_tps:,.1f}–{group.max_tps:,.1f}]"
                )
            else:
                throughput = f"{group.mean_tps:,.1f}"
            tpot = f"{group.mean_tpot:g} / {group.max_tpot:g}"
            accept = (
                f"{group.mean_accept:.2f}" if group.mean_accept is not None else "-"
            )
            failures = group.failures(
                args.max_tpot, args.min_tps, args.min_runs, args.strict
            )
            verdict = "通过" if not failures else "不通过：" + "；".join(failures)
            print(
                f"{group.param:>8g}  {len(group.runs):>4}  {pad(throughput, 36)}"
                f"  {group.spread:>6.1%}  {pad(tpot, 19)}  {accept:>8}  {verdict}"
            )
        best, knee = choose(
            groups,
            args.max_tpot,
            args.min_tps,
            args.knee_fraction,
            args.min_runs,
            args.strict,
        )
        if best is None:
            print("约束内最佳：没有配置通过约束")
            status = 1
        else:
            print(
                f"约束内最佳：{args.param_name}={best.param:g}，吞吐 {best.mean_tps:,.1f} tok/s"
            )
            print(
                f"拐点：{args.param_name}={knee.param:g}，"
                f"达到约束内最佳吞吐 {args.knee_fraction:.0%} 所需的最小 {args.param_name}"
            )
        for group in noisy(groups, args.max_spread):
            print(
                f"波动过大：{args.param_name}={group.param:g} 的极差达 {group.spread:.1%}，"
                "先解决基线波动再下结论"
            )
        print()
    return status


def positive(value: str) -> float:
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("需要有限正数")
    return x


def ratio(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError(f"必须是 0 到 1 之间的比例：{value}")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="汇总压测结果，在约束内选出最合适的配置"
    )
    parser.add_argument(
        "csv", type=Path, nargs="?", help="结果表；省略或写成 - 时读标准输入"
    )
    parser.add_argument("--max-tpot", type=positive, help="TPOT 上限，ms")
    parser.add_argument("--min-tps", type=positive, help="吞吐下限，tok/s")
    parser.add_argument(
        "--min-runs", type=int, default=1, help="每个配置参与排名所需的最少独立轮数"
    )
    parser.add_argument(
        "--strict", action="store_true", help="所设的吞吐与 TPOT 门槛均不含等号"
    )
    parser.add_argument(
        "--knee-fraction",
        type=ratio,
        default=0.95,
        help="拐点判定：达到约束内最佳吞吐的多少就算够用（默认 0.95）",
    )
    parser.add_argument(
        "--max-spread",
        type=ratio,
        default=0.03,
        help="同一配置多次运行的吞吐极差超过这个比例时提示波动过大（默认 0.03）",
    )
    parser.add_argument(
        "--param-name", default="param", help="被扫描参数的名字，只用于显示"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.min_runs < 1:
        parser.error("--min-runs 必须为正整数")
    path = None if args.csv is None or str(args.csv) == "-" else args.csv
    try:
        runs = load(path)
    except (ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return print_report(summarize(runs), args)


if __name__ == "__main__":
    # 管道和重定向下固定用 UTF-8，否则 Windows 上会按本地代码页（如 GBK）输出
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())

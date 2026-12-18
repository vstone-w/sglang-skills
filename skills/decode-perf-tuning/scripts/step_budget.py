"""把性能调优里的几笔账算清楚：物理上限、差距、热点收益、接受长度的影响。

用法::

    python step_budget.py ceiling --params-b 32.8 --peak-tflops 7915 --input-len 32768 --output-len 512 --current 2100
    python step_budget.py floor --weight-gb 8.2 --bandwidth-tbs 3.35 --kv-bytes-per-token 32768 --resident-tokens 2000000
    python step_budget.py gap --target 18700 --current 18381.8 --requests 448 --output-len 1024
    python step_budget.py limit --batch 448 --accept-len 7.5 --max-tpot 20 --step-ms 148 --target 18700
    python step_budget.py hotspots --step-ms 61 --busy-ms 56 --csv hotspots.csv
    python step_budget.py hotspots --step-ms 145 --hotspot "Indexer:11.02:2.53" --hotspot "mHC:8.56:4.63"
    python step_budget.py accept --before 7.54 --after 6.15
    python step_budget.py prefill --step-ms 125 --accept-len 7.54 --round-ms 350 --interval 17 --max-tpot 20
    python step_budget.py prefill --step-ms 60.9 --accept-len 5.8 --round-ms 6000 --rate 0.09 --max-tpot 20 --output-len 1024

先跑 ceiling 和 floor：报数超过物理上限，或者下限已经越过约束，说明问题不在参数层面。
前缀命中、但 prefill 轮次会打断 decode 的负载，再跑 prefill：它算出约束允许的轮次频率。
hotspots 的输入是“毫秒每步”的热点表，列名 name、before_ms、after_ms；省略 --csv 时从标准输入读取。

换算假设：吞吐、TPOT、单步耗时之间的关系只在满 batch 的稳态段严格成立。
整段压测的平均值会因首尾不满 batch 和 prefill 交错而偏离，这里的结果当作量级估计。
容量单位用十进制：GB 是 10^9 字节，TB/s 是 10^12 字节每秒。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path


def positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"必须是正数：{value}")
    return number


def non_negative(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"不能是负数：{value}")
    return number


def ratio(value: str) -> float:
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError(f"必须是 0 到 1 之间的比例：{value}")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"必须是正整数：{value}")
    return number


# ---------- 物理上限 ----------


@dataclass
class Ceiling:
    flops_per_token: float  # 每个 token 的前向计算量
    output_ceiling_tps: float  # 算力利用率 100% 时的整机输出吞吐上限
    prefill_share: float  # prefill 占前向计算量的比例，按 token 数计


def ceiling(
    params_b: float, peak_tflops: float, input_len: float, output_len: float
) -> Ceiling:
    """按算力估输出吞吐上限。params_b 填每次前向实际参与的参数量，MoE 填激活参数量。"""
    flops_per_token = 2 * params_b * 1e9
    tokens = input_len + output_len
    min_time_s = tokens * flops_per_token / (peak_tflops * 1e12)
    return Ceiling(flops_per_token, output_len / min_time_s, input_len / tokens)


def print_ceiling(result: Ceiling, mfu: float, current: float | None) -> None:
    print(
        f"每个 token 的前向计算量：2 × 参数量 = {result.flops_per_token / 1e9:,.1f} GFLOP"
    )
    print(
        f"算力利用率 100% 时：整机输出吞吐上限 {result.output_ceiling_tps:,.0f} tok/s"
    )
    print(f"算力利用率 {mfu:.0%} 时：{result.output_ceiling_tps * mfu:,.0f} tok/s")
    if result.prefill_share > 0.5:
        print(
            f"prefill 占前向计算量的 {result.prefill_share:.1%}：这个负载由 prefill 主导，"
            "整机输出吞吐会严重低估设备的工作量"
        )
    if current is None:
        return
    multiple = current / result.output_ceiling_tps
    if multiple > 1:
        print(
            f"当前报数 {current:,.1f} tok/s，是 100% 上限的 {multiple:.2f} 倍：超过物理上限。"
            "先核对口径：输入长度用的是均值还是最大值、prefix cache 命中率、"
            "吞吐是否把输入 token 也算进去、统计的是整段还是稳态段。"
        )
    else:
        print(
            f"当前报数 {current:,.1f} tok/s，是 100% 上限的 {multiple:.2f} 倍：没有超过上限，口径可以继续查"
        )


@dataclass
class Floor:
    weight_gb: float
    kv_gb: float
    step_ms: float  # 每步必须读完这些数据所用的时间
    tpot_ms: float | None
    throughput_cap_tps: float | None
    tpot_within_limit: bool | None


def floor(
    weight_gb: float,
    bandwidth_tbs: float,
    kv_gb: float = 0.0,
    accept_len: float | None = None,
    batch: float | None = None,
    max_tpot_ms: float | None = None,
) -> Floor:
    """按访存带宽估 decode 单步耗时的下限。输入都是单个设备上的量。"""
    step_ms = (weight_gb + kv_gb) / bandwidth_tbs
    tpot_ms = step_ms / accept_len if accept_len else None
    cap = batch * accept_len / (step_ms / 1000) if batch and accept_len else None
    within = tpot_ms <= max_tpot_ms if tpot_ms is not None and max_tpot_ms else None
    return Floor(weight_gb, kv_gb, step_ms, tpot_ms, cap, within)


def print_floor(result: Floor, bandwidth_tbs: float, max_tpot_ms: float | None) -> None:
    total = result.weight_gb + result.kv_gb
    print(
        f"每步读取：权重 {result.weight_gb:,.2f} GB + KV {result.kv_gb:,.2f} GB = {total:,.2f} GB，"
        f"按带宽 {bandwidth_tbs:g} TB/s"
    )
    print(f"单步耗时下限：{result.step_ms:,.2f} ms")
    if result.tpot_ms is not None:
        line = f"对应的 TPOT 下限：{result.tpot_ms:,.2f} ms"
        if max_tpot_ms is not None:
            if result.tpot_within_limit:
                line += f"，在约束 {max_tpot_ms:g} ms 以内"
            else:
                line += (
                    f"，已经越过约束 {max_tpot_ms:g} ms。继续压单步耗时救不了，"
                    "只能减少每步读取量（量化权重或 KV、缩短驻留的上下文）或提高接受长度"
                )
        print(line)
    if result.throughput_cap_tps is not None:
        print(f"在这个下限下的稳态吞吐上限：{result.throughput_cap_tps:,.0f} tok/s")


# ---------- 差距与约束 ----------


@dataclass
class Gap:
    """目标与现状之间的差距，换算成几种可以直接比较的量。"""

    shortfall_tps: float  # 还差多少 tok/s
    needed: float  # 需要提升的比例
    step_factor: float  # batch 不变时，单步耗时要降到现在的多少
    batch_factor: float  # 单步耗时不变时，batch 要增到现在的多少
    time_saved_s: float | None  # 输出量不变时，整轮少用多少秒
    step_limit_ms: float | None  # TPOT 约束对应的稳态单步耗时上限


def gap(
    target: float,
    current: float,
    output_tokens: float | None = None,
    accept_len: float | None = None,
    max_tpot_ms: float | None = None,
) -> Gap:
    return Gap(
        shortfall_tps=target - current,
        needed=target / current - 1,
        step_factor=current / target,
        batch_factor=target / current,
        time_saved_s=output_tokens * (1 / current - 1 / target)
        if output_tokens
        else None,
        step_limit_ms=max_tpot_ms * accept_len if max_tpot_ms and accept_len else None,
    )


def print_gap(result: Gap) -> None:
    if result.shortfall_tps <= 0:
        print(
            f"已达标：超出目标 {-result.shortfall_tps:,.1f} tok/s（{-result.needed:.2%}）"
        )
        return
    print(f"差距：{result.shortfall_tps:,.1f} tok/s，需要提升 {result.needed:.2%}")
    print(
        f"batch 不变：单步耗时要降到现在的 {result.step_factor:.2%}"
        f"（再降 {1 - result.step_factor:.2%}）"
    )
    print(f"单步耗时不变：batch 要增到现在的 {result.batch_factor:.2%}")
    if result.time_saved_s is not None:
        print(f"整轮时间：输出量不变时少用约 {result.time_saved_s:.2f} s")
    if result.step_limit_ms is not None:
        print(
            f"稳态单步耗时上限：{result.step_limit_ms:,.1f} ms（TPOT 约束 × 接受长度）"
        )


@dataclass
class Limit:
    step_limit_ms: float  # TPOT 约束对应的单步耗时上限
    tpot_ms: float | None  # 当前单步耗时对应的稳态 TPOT
    throughput_at_limit_tps: float  # TPOT 恰好压线时的稳态吞吐
    min_batch: float | None  # 达到目标吞吐至少需要的平均 batch


def limit(
    batch: float,
    max_tpot_ms: float,
    accept_len: float,
    step_ms: float | None = None,
    target: float | None = None,
) -> Limit:
    """没有目标吞吐时用它：算约束内的单步耗时上限，以及目标吞吐对应的 batch 下限。"""
    step_limit = max_tpot_ms * accept_len
    return Limit(
        step_limit_ms=step_limit,
        tpot_ms=step_ms / accept_len if step_ms else None,
        # 稳态下吞吐 = batch × 接受长度 ÷ 单步耗时，TPOT = 单步耗时 ÷ 接受长度，接受长度被约掉
        throughput_at_limit_tps=batch * 1000 / max_tpot_ms,
        min_batch=target * max_tpot_ms / 1000 if target else None,
    )


def print_limit(
    result: Limit,
    batch: float,
    max_tpot_ms: float,
    accept_len: float,
    target: float | None,
) -> None:
    print(f"单步耗时上限：{result.step_limit_ms:,.2f} ms（TPOT 约束 × 接受长度）")
    if result.tpot_ms is not None:
        margin = 1 - result.tpot_ms / max_tpot_ms
        if margin >= 0:
            print(f"当前稳态 TPOT：{result.tpot_ms:,.2f} ms，余量 {margin:.1%}")
        else:
            print(
                f"当前稳态 TPOT：{result.tpot_ms:,.2f} ms，已经越线 {result.tpot_ms - max_tpot_ms:,.2f} ms。"
                f"单步耗时要降到 {result.step_limit_ms:,.2f} ms"
            )
    print(
        f"batch {batch:g} 且 TPOT 恰好 {max_tpot_ms:g} ms 时的稳态吞吐："
        f"{result.throughput_at_limit_tps:,.0f} tok/s。实测的稳态吞吐明显低于它，说明平均 batch 没有到 {batch:g}"
    )
    if result.min_batch is not None:
        print(
            f"达到 {target:,.0f} tok/s 至少需要：平均 batch ≥ {result.min_batch:,.0f}"
            f"（接受长度 {accept_len:g}，TPOT ≤ {max_tpot_ms:g} ms）"
        )


# ---------- 热点表 ----------


@dataclass
class Hotspot:
    name: str
    before_ms: float
    after_ms: float

    @property
    def saved_ms(self) -> float:
        return self.before_ms - self.after_ms


@dataclass
class Budget:
    hotspots: list[Hotspot]
    step_ms: float | None

    @property
    def before_ms(self) -> float:
        return sum(hotspot.before_ms for hotspot in self.hotspots)

    @property
    def after_ms(self) -> float:
        return sum(hotspot.after_ms for hotspot in self.hotspots)

    @property
    def saved_ms(self) -> float:
        return self.before_ms - self.after_ms

    @property
    def new_step_ms(self) -> float | None:
        if self.step_ms is None:
            return None
        remaining = self.step_ms - self.saved_ms
        if remaining <= 0:
            raise ValueError("节省的时间超过了整个单步耗时，检查热点表或 --step-ms")
        return remaining

    @property
    def floor_step_ms(self) -> float | None:
        """这些热点全部归零时的单步耗时，也就是这条路线的收益上限。"""
        if self.step_ms is None:
            return None
        return max(self.step_ms - self.before_ms, 0.0)


def _to_ms(text: str) -> float:
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"不是数字：{text}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"需要有限非负数，不能是负数：{text}")
    return number


HEADER = ("name", "before_ms", "after_ms")


def parse_hotspot_rows(rows: list[list[str]]) -> list[Hotspot]:
    """解析热点表的行。第一行恰好是表头 name,before_ms,after_ms 时跳过。"""
    hotspots: list[Hotspot] = []
    for number, row in enumerate(rows, 1):
        lowered = [cell.strip().lower() for cell in row]
        if number == 1 and tuple(lowered[:3]) == HEADER:
            continue
        cells = [cell.strip() for cell in row]
        if not cells or not cells[0] or cells[0].startswith("#"):
            continue
        try:
            before, after = _to_ms(cells[1]), _to_ms(cells[2])
        except IndexError as exc:
            raise ValueError(
                f"热点表第 {number} 行：需要 name,before_ms,after_ms 三列"
            ) from exc
        except ValueError as exc:
            raise ValueError(f"热点表第 {number} 行：{exc}") from exc
        hotspots.append(Hotspot(cells[0], before, after))
    return hotspots


def parse_hotspot_args(items: list[str]) -> list[Hotspot]:
    hotspots = []
    for item in items:
        name, _, rest = item.partition(":")
        before_text, separator, after_text = rest.rpartition(":")
        if not name.strip() or not separator:
            raise ValueError(f'--hotspot 要写成 "名称:之前:之后"：{item}')
        hotspots.append(Hotspot(name.strip(), _to_ms(before_text), _to_ms(after_text)))
    return hotspots


def display_width(text: str) -> int:
    """终端显示宽度：全角字符按 2 列计。"""
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def pad(text: str, width: int) -> str:
    return text + " " * (width - display_width(text))


def right(text: str, width: int) -> str:
    return " " * (width - display_width(text)) + text


def print_idle(
    step_ms: float | None, busy_ms: float | None, bucket_total_ms: float
) -> None:
    """设备忙碌时间小于单步壁钟时间时，把差额单独报出来。"""
    if step_ms is None or busy_ms is None:
        return
    idle = step_ms - busy_ms
    print(
        f"设备忙碌 {busy_ms:,.2f} ms，单步壁钟 {step_ms:,.2f} ms，空档 {idle:,.2f} ms（占单步 {idle / step_ms:.1%}）"
    )
    if bucket_total_ms > busy_ms:
        print(
            f"注意：热点合计 {bucket_total_ms:,.2f} ms 超过了设备忙碌时间 {busy_ms:,.2f} ms，"
            "分桶里有重复计算，先把表改对"
        )
    elif idle > 0.1 * step_ms:
        print("空档超过单步的 10%：按同步与调度气泡处理，见 playbook 第 2 类")


def print_budget(budget: Budget, busy_ms: float | None = None) -> None:
    name_width = max(
        display_width("热点"), *(display_width(h.name) for h in budget.hotspots)
    )
    header = f"{pad('热点', name_width)}  {right('之前 ms', 9)}  {right('之后 ms', 9)}  {right('节省 ms', 9)}"
    if budget.step_ms is not None:
        header += f"  {right('占单步', 7)}"
    print(header)
    for hotspot in budget.hotspots:
        line = (
            f"{pad(hotspot.name, name_width)}  {hotspot.before_ms:>9.2f}"
            f"  {hotspot.after_ms:>9.2f}  {hotspot.saved_ms:>9.2f}"
        )
        if budget.step_ms is not None:
            line += f"  {hotspot.before_ms / budget.step_ms:>7.1%}"
        print(line)
    total = (
        f"{pad('合计', name_width)}  {budget.before_ms:>9.2f}"
        f"  {budget.after_ms:>9.2f}  {budget.saved_ms:>9.2f}"
    )
    if budget.step_ms is not None:
        total += f"  {budget.before_ms / budget.step_ms:>7.1%}"
    print(total)
    if budget.step_ms is None:
        return
    new_step = budget.new_step_ms
    print()
    print(
        f"单步耗时：{budget.step_ms:,.2f} → {new_step:,.2f} ms，稳态吞吐 ×{budget.step_ms / new_step:.3f}"
    )
    floor_step = budget.floor_step_ms
    if floor_step > 0:
        print(
            f"收益上限：这些热点全部归零也只能到 {floor_step:,.2f} ms（×{budget.step_ms / floor_step:.3f}）"
        )
    print()
    print_idle(budget.step_ms, busy_ms, budget.before_ms)


# ---------- 接受长度 ----------


@dataclass
class AcceptImpact:
    tokens_factor: float  # 每步接受的 token 数变到原来的多少
    tpot_factor: float  # 单步耗时不变时，TPOT 变到原来的多少
    step_cut: float  # 要守住原来的 TPOT，单步耗时还要再降多少


def accept(before: float, after: float) -> AcceptImpact:
    return AcceptImpact(
        tokens_factor=after / before,
        tpot_factor=before / after,
        step_cut=1 - after / before,
    )


def print_accept(result: AcceptImpact, before: float, after: float) -> None:
    direction = "下降" if result.step_cut > 0 else "上升"
    print(
        f"接受长度 {before:g} → {after:g}，每步接受的 token 数{direction} {abs(result.step_cut):.1%}"
    )
    change = result.tpot_factor - 1
    print(
        f"单步耗时不变：吞吐 ×{result.tokens_factor:.3f}，"
        f"TPOT ×{result.tpot_factor:.3f}（{change:+.1%}）"
    )
    if result.step_cut > 0:
        print(f"要守住原来的 TPOT：单步耗时必须再降 {result.step_cut:.1%}")


# ---------- prefill 轮次 ----------


@dataclass
class Prefill:
    """prefill 轮次对 decode 的影响。时间单位是毫秒，速率单位是请求每秒。"""

    pure_tpot_ms: float  # 没有 prefill 打扰时的 TPOT
    rounds_per_s: float  # 每秒发生几个 prefill 轮次
    share: float  # prefill 轮次占用的时间比例
    tpot_ms: float | None  # 被轮次打断后的有效 TPOT；轮次占满全部时间时为 None
    share_limit: float | None  # TPOT 约束允许的最大时间比例；纯 decode 已越线时不为正
    min_interval: (
        int | None
    )  # 满足约束的最小间隔，按“每 N 个 decode 步一轮”估；按请求触发时为 None
    max_rounds_per_s: float | None  # 满足约束时每秒最多几个轮次
    max_rate: float | None  # 每个请求各占一轮时，满足约束的最大请求速率
    max_tps: float | None  # 上面的速率折成的输出吞吐
    wait_ms: float | None  # 一条请求最长等多久才轮到它的 prefill
    per_round: float | None  # 平均每个轮次带几条请求
    per_rank: float | None  # 平均每个 DP rank 的每个轮次带几条请求


def prefill(
    step_ms: float,
    accept_len: float,
    round_ms: float,
    interval: int | None = None,
    rounds_per_s: float | None = None,
    rate: float | None = None,
    max_tpot_ms: float | None = None,
    dp: int | None = None,
    output_len: float | None = None,
) -> Prefill:
    """估 prefill 轮次把 TPOT 抬高多少，以及约束允许的轮次频率。

    DP attention 下各个 rank 锁步执行：任一 rank 做 prefill，其余 rank 的 decode 都停。
    所以有效 TPOT ≈ 纯 decode 的 TPOT ÷（1 − prefill 时间占比）。每轮的耗时近似常数，
    占比只取决于每秒几个轮次。轮次频率有三种给法，对应三类负载：
    每 N 个 decode 步一轮（interval）；直接给实测的每秒轮数（rounds_per_s）；
    每个请求各占一轮（rate，不给前两个），比如开了主机缓存、要守 TTFT 的场景。
    """
    if interval and rounds_per_s is not None:
        raise ValueError("--interval 与 --rounds-per-s 只能给一个")
    if interval:
        frequency = 1000 / (interval * step_ms)
    elif rounds_per_s is not None:
        frequency = rounds_per_s
    elif rate is not None:
        frequency = rate
    else:
        raise ValueError("轮次频率要给 --interval、--rounds-per-s 或 --rate 之一")
    pure = step_ms / accept_len
    share = frequency * round_ms / 1000
    share_limit = 1 - pure / max_tpot_ms if max_tpot_ms else None
    feasible = share_limit is not None and share_limit > 0
    one_round_per_request = interval is None and rounds_per_s is None
    per_round = rate / frequency if rate and not one_round_per_request else None
    return Prefill(
        pure_tpot_ms=pure,
        rounds_per_s=frequency,
        share=share,
        tpot_ms=pure / (1 - share) if share < 1 else None,
        share_limit=share_limit,
        min_interval=(
            math.ceil(round_ms / (share_limit * step_ms))
            if feasible and not one_round_per_request
            else None
        ),
        max_rounds_per_s=share_limit * 1000 / round_ms if feasible else None,
        max_rate=(
            share_limit * 1000 / round_ms
            if feasible and one_round_per_request
            else None
        ),
        max_tps=(
            share_limit * 1000 / round_ms * output_len
            if feasible and one_round_per_request and output_len
            else None
        ),
        wait_ms=interval * step_ms if interval else None,
        per_round=per_round,
        per_rank=per_round / dp if per_round is not None and dp else None,
    )


def print_prefill(
    result: Prefill,
    step_ms: float,
    accept_len: float,
    round_ms: float,
    max_tpot_ms: float | None,
    rate: float | None,
) -> None:
    print(
        f"纯 decode：单步 {step_ms:g} ms ÷ 接受长度 {accept_len:g} = TPOT "
        f"{result.pure_tpot_ms:,.2f} ms"
    )
    print(
        f"prefill 轮次：每秒 {result.rounds_per_s:.3f} 轮，每轮 {round_ms:g} ms，"
        f"占用时间 {result.share:.1%}"
    )
    if result.tpot_ms is None:
        print(
            "有效 TPOT：算不出来，prefill 轮次占满了全部时间，decode 几乎没有机会推进。"
            "加大间隔、降低请求速率，或缩短每轮耗时"
        )
    else:
        line = f"被轮次打断后的有效 TPOT：{result.tpot_ms:,.2f} ms"
        if max_tpot_ms is not None:
            margin = 1 - result.tpot_ms / max_tpot_ms
            if margin >= 0:
                line += f"，约束 {max_tpot_ms:g} ms，余量 {margin:.1%}"
            else:
                line += f"，约束 {max_tpot_ms:g} ms，越线 {result.tpot_ms - max_tpot_ms:,.2f} ms"
        print(line)
    if result.share_limit is not None:
        if result.share_limit <= 0:
            print(
                f"纯 decode 的 TPOT 已经不满足约束 {max_tpot_ms:g} ms："
                "先降单步耗时或提高接受长度，再谈 prefill 轮次"
            )
        else:
            print(
                f"约束 {max_tpot_ms:g} ms 允许 prefill 最多占用 {result.share_limit:.1%} 的时间："
                f"每秒最多 {result.max_rounds_per_s:.3f} 轮"
            )
            if result.min_interval is not None:
                print(f"  按“每 N 个 decode 步一轮”估：N 至少 {result.min_interval}")
            if result.max_rate is not None:
                line = f"  每个请求各占一轮：请求速率最多 {result.max_rate:.4f} 条/s"
                if result.max_tps is not None:
                    line += f"，折合输出吞吐 {result.max_tps:,.0f} tok/s"
                print(line)
    if result.wait_ms is not None:
        print(
            f"一条请求最长等 {result.wait_ms / 1000:,.2f} s 才轮到它的 prefill，"
            "再加它自己的 prefill 时间"
        )
    if result.per_round is not None:
        line = f"请求速率 {rate:g} 条/s：平均每轮带 {result.per_round:.1f} 条请求"
        if result.per_rank is not None:
            line += f"，每个 DP rank {result.per_rank:.2f} 条"
        print(line)


# ---------- 命令行 ----------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="调优里的几笔账：物理上限、差距、热点收益、接受长度的影响、prefill 轮次"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ceiling_parser = commands.add_parser(
        "ceiling", help="按算力估整机输出吞吐的上限，核对报数口径"
    )
    ceiling_parser.add_argument(
        "--params-b",
        type=positive,
        required=True,
        help="每次前向实际参与的参数量，单位十亿；MoE 填激活参数量",
    )
    ceiling_parser.add_argument(
        "--peak-tflops",
        type=positive,
        required=True,
        help="整机峰值算力，TFLOPS，所有加速器合计",
    )
    ceiling_parser.add_argument(
        "--input-len",
        type=non_negative,
        required=True,
        help="每个请求未被 prefix cache 命中的输入 token 数，取均值",
    )
    ceiling_parser.add_argument(
        "--output-len",
        type=positive,
        required=True,
        help="每个请求的输出 token 数，取均值",
    )
    ceiling_parser.add_argument(
        "--current", type=positive, help="当前报的整机输出吞吐，tok/s"
    )
    ceiling_parser.add_argument(
        "--mfu",
        type=ratio,
        default=0.5,
        help="另报一个按此算力利用率折算的上限（默认 0.5）",
    )

    floor_parser = commands.add_parser(
        "floor", help="按访存带宽估 decode 单步耗时的下限"
    )
    floor_parser.add_argument(
        "--weight-gb", type=non_negative, required=True, help="单个设备上的权重，GB"
    )
    floor_parser.add_argument(
        "--bandwidth-tbs", type=positive, required=True, help="单个设备的显存带宽，TB/s"
    )
    floor_parser.add_argument(
        "--kv-gb", type=non_negative, default=0.0, help="单个设备上每步要读的 KV，GB"
    )
    floor_parser.add_argument(
        "--kv-bytes-per-token",
        type=non_negative,
        help="单个设备上每个驻留 token 的 KV 字节数，与 --resident-tokens 相乘",
    )
    floor_parser.add_argument(
        "--resident-tokens", type=non_negative, help="单个设备上驻留的 token 总数"
    )
    floor_parser.add_argument(
        "--accept-len", type=positive, help="每请求每步接受的 token 数"
    )
    floor_parser.add_argument("--batch", type=positive, help="稳态 batch")
    floor_parser.add_argument("--max-tpot", type=positive, help="TPOT 约束，ms")

    gap_parser = commands.add_parser("gap", help="目标与现状的差距")
    gap_parser.add_argument(
        "--target", type=positive, required=True, help="目标吞吐，tok/s"
    )
    gap_parser.add_argument(
        "--current", type=positive, required=True, help="当前吞吐，tok/s"
    )
    gap_parser.add_argument(
        "--output-tokens", type=positive, help="整轮的输出 token 总数，用来把差距折成秒"
    )
    gap_parser.add_argument(
        "--requests",
        type=positive,
        help="请求数，与 --output-len 相乘得到输出 token 总数",
    )
    gap_parser.add_argument("--output-len", type=positive, help="每个请求的输出长度")
    gap_parser.add_argument(
        "--accept-len", type=positive, help="每请求每步接受的 token 数"
    )
    gap_parser.add_argument("--max-tpot", type=positive, help="TPOT 约束，ms")

    limit_parser = commands.add_parser(
        "limit", help="没有目标吞吐时：约束内的单步耗时上限与 batch 下限"
    )
    limit_parser.add_argument(
        "--batch", type=positive, required=True, help="稳态 batch"
    )
    limit_parser.add_argument(
        "--max-tpot", type=positive, required=True, help="TPOT 约束，ms"
    )
    limit_parser.add_argument(
        "--accept-len",
        type=positive,
        required=True,
        help="每请求每步接受的 token 数，没有投机解码填 1",
    )
    limit_parser.add_argument("--step-ms", type=positive, help="当前的单步耗时，ms")
    limit_parser.add_argument("--target", type=positive, help="想达到的吞吐，tok/s")

    hotspots_parser = commands.add_parser("hotspots", help="热点表的收益与单步耗时预算")
    hotspots_parser.add_argument(
        "--step-ms", type=positive, help="优化前的单步壁钟耗时，ms"
    )
    hotspots_parser.add_argument(
        "--busy-ms",
        type=positive,
        help="同一 step 里设备的忙碌时间，ms；用来把空档单独拆出来",
    )
    hotspots_parser.add_argument(
        "--csv",
        type=Path,
        help="热点表文件，列名 name,before_ms,after_ms；省略时读标准输入",
    )
    hotspots_parser.add_argument(
        "--hotspot",
        action="append",
        default=[],
        metavar="名称:之前:之后",
        help="逐个给出热点，可重复",
    )

    accept_parser = commands.add_parser("accept", help="接受长度变化的影响")
    accept_parser.add_argument(
        "--before", type=positive, required=True, help="改动前的接受长度"
    )
    accept_parser.add_argument(
        "--after", type=positive, required=True, help="改动后的接受长度"
    )

    prefill_parser = commands.add_parser(
        "prefill", help="prefill 轮次占掉多少时间，约束允许的轮次频率"
    )
    prefill_parser.add_argument(
        "--step-ms",
        type=positive,
        required=True,
        help="没有被 prefill 打扰时的 decode 单步耗时，ms",
    )
    prefill_parser.add_argument(
        "--accept-len",
        type=positive,
        required=True,
        help="每请求每步接受的 token 数，没有投机解码填 1",
    )
    prefill_parser.add_argument(
        "--round-ms",
        type=positive,
        required=True,
        help="一个 prefill 轮次的耗时，ms；从调度日志或 profile 里量",
    )
    prefill_parser.add_argument(
        "--interval", type=positive_int, help="每 N 个 decode 步调度一次 prefill"
    )
    prefill_parser.add_argument(
        "--rounds-per-s",
        type=positive,
        help="实测的每秒 prefill 轮数，与 --interval 二选一",
    )
    prefill_parser.add_argument(
        "--rate",
        type=non_negative,
        help="请求到达速率，条/s；不给前两个时表示每个请求各占一轮",
    )
    prefill_parser.add_argument("--max-tpot", type=positive, help="TPOT 约束，ms")
    prefill_parser.add_argument("--dp", type=positive_int, help="注意力 DP 的 rank 数")
    prefill_parser.add_argument(
        "--output-len",
        type=positive,
        help="每个请求的输出 token 数，用来把速率折成吞吐",
    )
    return parser


def read_hotspots(args: argparse.Namespace) -> list[Hotspot]:
    """从 --hotspot 和 --csv（或标准输入）收集热点；两者都没给时读标准输入。"""
    hotspots = parse_hotspot_args(args.hotspot)
    if args.csv or not hotspots:
        source = (
            args.csv.open(encoding="utf-8-sig", newline="") if args.csv else sys.stdin
        )
        try:
            rows = list(csv.reader(source))
        finally:
            if args.csv:
                source.close()
        hotspots += parse_hotspot_rows(rows)
    if not hotspots:
        raise ValueError("热点表是空的")
    return hotspots


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ceiling":
            print_ceiling(
                ceiling(
                    args.params_b, args.peak_tflops, args.input_len, args.output_len
                ),
                args.mfu,
                args.current,
            )
        elif args.command == "floor":
            kv_gb = args.kv_gb
            if args.kv_bytes_per_token and args.resident_tokens:
                kv_gb = args.kv_bytes_per_token * args.resident_tokens / 1e9
            print_floor(
                floor(
                    args.weight_gb,
                    args.bandwidth_tbs,
                    kv_gb,
                    args.accept_len,
                    args.batch,
                    args.max_tpot,
                ),
                args.bandwidth_tbs,
                args.max_tpot,
            )
        elif args.command == "gap":
            output_tokens = args.output_tokens
            if args.requests and args.output_len:
                total = args.requests * args.output_len
                if output_tokens and abs(output_tokens - total) > 1:
                    raise ValueError(
                        "--output-tokens 与 --requests × --output-len 不一致"
                    )
                output_tokens = total
            print_gap(
                gap(
                    args.target,
                    args.current,
                    output_tokens,
                    args.accept_len,
                    args.max_tpot,
                )
            )
        elif args.command == "limit":
            result = limit(
                args.batch, args.max_tpot, args.accept_len, args.step_ms, args.target
            )
            print_limit(result, args.batch, args.max_tpot, args.accept_len, args.target)
        elif args.command == "hotspots":
            print_budget(Budget(read_hotspots(args), args.step_ms), args.busy_ms)
        elif args.command == "prefill":
            print_prefill(
                prefill(
                    args.step_ms,
                    args.accept_len,
                    args.round_ms,
                    args.interval,
                    args.rounds_per_s,
                    args.rate,
                    args.max_tpot,
                    args.dp,
                    args.output_len,
                ),
                args.step_ms,
                args.accept_len,
                args.round_ms,
                args.max_tpot,
                args.rate,
            )
        else:
            print_accept(accept(args.before, args.after), args.before, args.after)
    except (ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    # 管道和重定向下固定用 UTF-8，否则 Windows 上会按本地代码页（如 GBK）输出
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())

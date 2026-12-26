# 建立可比的性能实验

## 通用规范

从需求选择性能指标和负载。算子级对比固定输入布局、dtype、数值和同步方式，区分编译、预热与稳态。服务级对比固定模型、tokenizer、并行拓扑、调度参数、图规格、内存预算、输入、路由和缓存。记录能改变算子选择的环境变量和运行时版本。禁用模拟接受长度等测试注入。

| 问题 | 对照 | 应保留的量 |
| --- | --- | --- |
| 代码有无退化 | 相同配置和输入，切换 base/head | 各轮吞吐、TTFT、TPOT、端到端延迟、错误、输出质量 |
| 功能是否有效 | 同一 SHA 仅切一个开关 | 实际走图次数、资源峰值、阶段耗时、缓存命中和副作用 |
| 新功能与版本交互 | 支持时补齐 base/head × 关/开四组 | 各组结果及两种开关下的增量，未支持的格子留空 |
| 延迟或吞吐变化源于哪一阶段 | 固定并发并独立查看 prefill、稳态 decode、缩批 | 时间戳、每卡负载、排队、验证轮数、接受长度、单步时间 |

- 固定同一批 token ID 和有序输入摘要。每轮记录 seed 和服务端实际输入、命中、输出长度，不能只信压测参数。按目标区分冷缓存、预热后的共享前缀和完全热缓存。保护其他使用者的缓存。
- 多轮配对且尽量交错运行，报告逐轮差值、离散程度和聚合方法。历史协议用三个种子等权平均。对未完成、输入不匹配或缺少采样的轮次说明原因。不要选择性丢弃慢轮次。
- 总输出吞吐为总输出 token 除以客户端整轮时长。有效未命中输入吞吐为未命中 token 除以整轮时长。峰值、混部整轮和满载 decode 不可混用。定义时延单位，保留均值和尾分位。不同方向指标按 `(candidate/base - 1) × 100%` 给出带符号变化，基线为零时报告绝对值。
- 推测解码中，每次 target 验证是一次验证轮，接受长度衡量每轮提交量，需核实是否含 bonus token。改动导致输出序列变化时，后续 MoE 路由和负载也可能不同。少几个算子不能直接推断端到端更快。

## 按子系统选择负载与分母

- **路由和服务协议**固定到达过程、worker 数与真实请求混合。区分客户端排队、转发、服务时间、超时和重试。报告成功请求吞吐与尾延迟，重试不重复计入成功数。
- **模型加载和在线更新**分别测冷启动到可服务、热更新停顿、首次请求、峰值内存与更新失败率。标明文件系统缓存、权重大小和并行拓扑。
- **调度、通信和缓存**记录各 rank 等待、有效载荷、队列、抢占和命中层次。对比单请求、饱和与偏斜。PD 拆分要把传输和两端排队计入用户时延。
- **embedding、排序和多模态**可报告样本、文档、图像或帧每秒。固定长度、候选数、分辨率和预处理缓存。扩散模型另固定去噪步数、精度、并行与初始噪声，报告总耗时和分阶段耗时。

使用目标子系统的原生基准，先按 [正确性检查](accuracy.md) 确认同一工作量和质量。下面的 GSP 与投机解码协议仅覆盖文本服务的一类负载。

## 可选复现 · 原生 SGLang 混部与解码

历史示例为 8 卡混部、TP8 / attention DP8 / EP8、DSpark 6 个 draft token、block size 5、full decode graph、双侧 SWA replay、prefill BCG 128/256 与关闭对照。芯片、模型和部署组合改变时先检查兼容性。这些值不用于其他模型的默认配置。

使用当前分支的原生 CLI，先看 `python3 -m sglang.benchmark.server_traffic --help`。历史命令如下。准备私有的 `RUN` 目录、`HOST`、`PORT`、`MODEL` 和 `TOKENIZER`，每轮用新目录。需要服务启用 cache report。仅设置 GSP 参数不会自动保证实际命中率。

```bash
set -euo pipefail
seed=6079601
args=(--backend sglang --host "$HOST" --port "$PORT" --model "$MODEL"
  --tokenizer "$TOKENIZER" --dataset-name generated-shared-prefix
  --gsp-num-groups 1 --gsp-prompts-per-group 64
  --gsp-system-prompt-len 118016 --gsp-question-len 13056
  --gsp-output-len 1024 --gsp-range-ratio 1.0 --tokenize-prompt
  --num-prompts 64 --max-concurrency 64 --request-rate inf --seed "$seed"
  --warmup-requests 0 --temperature 0 --cache-report --output-details
  --output-file "$RUN/result.jsonl" --disable-tqdm)
```

**先准备和预热，后发压。** 每个种子使用独立的客户端数据缓存，A/B 共用该种子已验证的数据。以历史版本为例，可以用同一 Python 环境、同一缓存目录和相同的 `args` 提前生成数据。以下程序只准备输入，不访问服务。

```bash
python3 - "$RUN" "${args[@]}" <<'PY'
import hashlib, json, random, sys
from pathlib import Path
import numpy as np
from sglang.benchmark import server_traffic as st
from sglang.benchmark.datasets import get_dataset

out = Path(sys.argv.pop(1))
args = st.parse_cli_args()
random.seed(args.seed)
np.random.seed(args.seed)
rows = get_dataset(args, st.get_tokenizer(args.tokenizer), args.model)
assert len(rows) == 64
prefix = list(rows[0].prompt[:118016])
digest = hashlib.sha256()
for row in rows:
    assert row.prompt_len == len(row.prompt) == 131072 and row.output_len == 1024
    assert list(row.prompt[:118016]) == prefix
    digest.update(np.asarray(row.prompt, dtype="<u4").tobytes())
(out/"prefix.private.json").write_text(json.dumps(prefix))
(out/"inputs.sha256").write_text(digest.hexdigest()+"\n")
PY
```

1. 在授权的专用服务上准备一致的空缓存状态，确认没有并行请求。若比较冷缓存，跳过下一步并调整验收期望。不要在共享实例擅自调用 flush。
2. 对每个 DP rank 分别向 `/generate` 发一条 `input_ids = prefix + [不同的有效后缀 ID]`，指定 `routed_dp_rank`，`sampling_params` 取 `temperature=0, max_new_tokens=1, ignore_eos=true`。查看实际路由、命中和成功状态。确认所有卡完成后再计时。前缀为 922 个 128-token 页，约占 90.0391%。
3. 记录服务日志起始字节与指标快照。运行以下原生命令，确认使用同一份缓存的输入数据。结束后再记录偏移和指标，仅截取本轮日志到 `server-span.log`，保留完整原件。种子 6079602、6079603 同法重复。

```bash
python3 -u -m sglang.benchmark.server_traffic "${args[@]}" 2>&1 | tee "$RUN/benchmark.log"
```

从本技能目录运行以下命令。每行结果需带 `--output-details` 和缓存计数。只检查混部时省略 `--decode-log`。

```bash
python3 scripts/audit_run.py benchmark "$RUN/result.jsonl" \
  --decode-log "$RUN/server-span.log" --dp 8 > "$RUN/summary.json"
```

历史严格口径为 64/64 完成、逐条输入 131072、命中 118016、输出 1024、总输出 65536。其他等长负载显式传 `--batch --length --cached --output` 各自的数值。脚本检查单轮原生 JSONL，不能用于任意长度分布。

满载统计仅适用于提供时间戳、DP 编号、accept len、npu graph 和 gen throughput 的 DSpark 日志。最后一次 prefill 之后按各 DP 的第 k 条日志对齐。相邻两次都要覆盖所有 DP、总在跑 64、排队 0、均走图、卡间时间差不超过 1 秒。只取后一点的各卡吞吐之和，按在跑请求数加权接受长度，先轮内均值再按轮等权。日志缺行、采样频率变化或缩批导致无法对齐时，改用 step ID 或完整时间线。没有有效区间就报告缺失，不以峰值代替。

# 服务核验与精度

## 按风险确定验收层次

按变更风险选择层次。纯算子先做同一输入下的参考对齐，模型行为变化再做任务精度。服务可用、输出复现和任务精度是三个结论。记录 baseline、candidate 的实际 SHA 和样本范围，不能把不同 SHA 的分数移用到新版本。

| 层次 | 何时使用 | 验收重点 |
| --- | --- | --- |
| 算子或纯逻辑 | 本地可隔离验证的布局、数学、搬运与参数变更 | 对齐已知正确的参考，记录容差、最大误差、NaN/Inf、输入副作用和回退。不要求为单算子启动服务 |
| 模型集成 | 涉及层间语义、量化、缓存、路由、图和并行 | 对齐固定输入的中间结果、输出与状态。覆盖实际后端、关闭路径和多次调用。离线验证不足以证明设备执行 |
| 服务及任务 | 用户要求端到端验证，或变动可能影响调度和最终生成 | 按下面的流程验证服务，必要时做任务级评测和成对质量对照 |

## 用正确的参照物

| 组件 | 对齐方法 | 要主动制造的失败 |
| --- | --- | --- |
| API、工具调用与多语言实现 | 对相同输入比较规范化参数、token、增量拼接、结束原因、用量和错误类型 | 字段缺失、无效请求、停止串跨片、断连或超时 |
| 权重、量化与并行 | 先核对名称映射、分片和 scale，再对同一层输出及合并结果按既有容差比较 | 尾组、空分片、版本不匹配、更新部分失败 |
| 调度、缓存与分离部署 | 按每个请求对齐输入、提交位置、token、引用和最终可用容量。对比分离与混部 | 抢占、取消、传输失败、重复前缀和槽复用 |
| embedding、排序与生成 | embedding 核对维度、归一化和相似度，排序核对分值及并列，生成核对 token 或分布和任务分数 | 空输入、截断、全掩码、并列以及随机性导致的波动 |
| 多模态与扩散 | 固定媒体字节、预处理和采样器，比较位置、特征或中间 latent，按任务选择质量指标 | 多媒体顺序、分辨率切换、损坏文件及读取失败 |

使用目标仓库约定的质量工具和数据集。对照版本的 SGLang 指南优先使用 `sgl-eval`，具体子项目按对应规则执行。下面的 EvalScope 配方仅用于明确约定该历史口径的对照。

## 需要端到端验证时

1. 固定芯片、驱动、CANN、PyTorch、torch_npu、算子包、模型和 tokenizer 修订。优先读当前模型 cookbook、服务参数帮助和评测器版本。遵循用户明确选定的评测器。上游要求的评测结果单列，不能将不同框架分数直接横比。
2. 先用 `npu-smi info`、进程和容器映射核对卡归属，确认只使用获准的空闲资源。容器内核对 `pwd`、`git rev-parse HEAD` 及 `python3 -c 'import sglang; print(sglang.__file__)'`，避免加载旧安装包。用不同的编译缓存目录隔离版本，记录并保持预热条件一致。
3. 服务脚本只负责启动，评测和 benchmark 用独立进程。保存脱敏后的启动参数、白名单环境变量和原生标准输出与错误。确认端口对应该实例，核对 `/health`、`/get_server_info` 和服务日志中的实际特性。通过服务指标增量或 trace 验证执行路径。
4. 用可判定答案的请求确认模型服务和场景。至少检查 HTTP 状态、模型名、最终回答、结束原因。思考模型允许足够的输出预算。涉及缓存再用共同前缀请求确认命中。需要固定输出对齐时约束采样、请求顺序、路由、批次和前缀，比较 token ID、首处分歧及 logits。浮点误差和并列 top-k 应按模型契约分析。
5. 全量评测先固定题集和哈希、模板、seed、few-shot、并发、采样、截断和评分版本。保留原始控制台、逐题预测、评审与汇总，核对失败、重试、重复、提前停止、截断和无法解析项。若抽样具有随机性，按任务约定重复试验并说明不确定性。

下例用于已授权、无需认证的本地 OpenAI 兼容实例。`API` 取服务根地址，`MODEL` 为服务别名，`RUN` 为本轮新建的私有结果目录。需要认证时走当前环境的安全凭据渠道。

```bash
set -euo pipefail
umask 077
curl -fsS "$API/health"
curl -fsS "$API/get_server_info" > "$RUN/server-info.private.json"
jq -n --arg m "$MODEL" '{model:$m,messages:[{role:"user",content:"What is 17 + 25? Reply with the integer."}],temperature:0,max_tokens:2048}' |
  curl -fsS "$API/v1/chat/completions" -H 'Content-Type: application/json' --data-binary @- |
  tee "$RUN/smoke.json" | jq '.choices[0] | {finish_reason,answer:.message.content}'
```

## 复现实例 · DeepSeek V4.1 与 EvalScope GPQA Diamond

适用于明确选择这套历史口径的实验。使用 EvalScope 1.16.0，0-shot，seed 42，198 道独立题目，要求上下文容纳输入和 240000 输出，历史服务上下文 262144。检查服务端推理解析器及真实请求，尤其是 `chat_template_kwargs` 中的 `thinking=true` 和 `reasoning_effort=high`。历史参考约 91%，不把它当作任意模型的统一门槛。

保存下例为实验目录的 `gpqa.py`，准备已获准的数据目录 `GPQA_DIR`，设置 `MODEL`、`API`、`RUN`。服务和评测器分开运行。批量按环境容量设置并记录，复现时两侧相同。

```python
import os
from pathlib import Path

from evalscope import TaskConfig, run_task

out = Path(os.environ["RUN"]) / "evalscope"
out.mkdir(exist_ok=False)
generation = {
    "temperature": 1, "top_p": 1, "max_tokens": 240000, "n": 1,
    "extra_body": {"chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"}},
    "stream": True, "timeout": 60000, "retries": 1,
}
task = TaskConfig(
    model=os.environ["MODEL"], api_url=os.environ["API"].rstrip("/") + "/v1/chat/completions",
    api_key="EMPTY", eval_type="openai_api", datasets=["gpqa_diamond"],
    dataset_args={"gpqa_diamond": {"dataset_id": os.environ["GPQA_DIR"], "few_shot_num": 0}},
    eval_batch_size=int(os.getenv("EVAL_BATCH_SIZE", "198")), limit=198, seed=42,
    generation_config=generation, work_dir=str(out), no_timestamp=True,
    enable_progress_tracker=True,
)
run_task(task_cfg=task)
```

```bash
set -o pipefail
python3 -u gpqa.py 2>&1 | tee "$RUN/evalscope.log"
python3 "$SKILL/scripts/audit_run.py" gpqa "$RUN/evalscope/reports/$MODEL/gpqa_diamond.json"
```

`SKILL` 是本技能的绝对路径。不要预先覆盖旧报告。区分客户端构造配置与实际发出的请求。若有授权的客户端请求记录器，在发送前只取 `model`、`max_tokens` / `max_completion_tokens`、`temperature`、`top_p`、`n`、`chat_template_kwargs` 等白名单字段，每次发送写一行 JSON。另存每次 `messages` 的规范 JSON 的 SHA-256，每行一个小写十六进制摘要。按样本核对重试，保留所有原始尝试。

在上面的审核命令后追加 `--requests "$RUN/requests.jsonl" --prompts "$RUN/prompts.sha256"` 可做严格的 198 次参数和摘要核对。这两个文件由记录器提供，上面的基础示例不会生成它们。摘要唯一不证明题集身份，仍要比对来源与两侧题集哈希。脚本不检查推理内容和 finish_reason，需另查逐题输出。没有原始请求时明确标注参数未做线上核验。

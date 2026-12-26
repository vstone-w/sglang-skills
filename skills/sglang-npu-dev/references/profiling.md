# Profiling 抓取与原始证据归档

## 先定义要验证的假设

- 问题落在首 token 前时分离客户端排队、调度、命中重算、prefill 前向与采样。问题落在解码时固定每卡在跑请求、cache 长度、投机配置、实际图桶和输出位置。算子局部问题可先做最小输入对照。
- 使用独立采样轮。基线和候选设置同样的活动、采样步数、shape、stack、版本和触发时刻。保存压测命令与起止时间。先确认磁盘空间、容器路径映射、服务进程和授权。不要对共享实例启动 profiler。
- 分清“启动时捕获了图”“本次请求重放了图”“某段算子在图里”。分别用启动日志、服务指标增量和 trace 中的模型 ID/设备事件核实。比较关、开时要同时记录服务配置和实际调度。

先选可归因的观测点。网关或 API 变更按同一请求对齐入口、路由、首包、取消与上游完成。模型加载记录读取、反序列化、分片、传输、编译、预热与就绪。MoE 对齐各 rank 同一步的 token 分布、通信与计算重叠。多模态分开记录媒体读取、预处理、编码、传输与生成，扩散任务按阶段和采样步记录。组件不涉及设备时可只采主机和请求证据。

涉及设备等待时先读 [主机同步与数据搬运](host-sync.md)。

## Ascend 服务抓取示例

先阅读当前 checkout 的 `/start_profile` 路由和请求体、NPU profiler 适配及停止方式。示例沿用已验证版本的 SGLang API，活动名 `GPU` 由该版本的 NPU 适配映射。若版本不同，按本地定义选择。不能仅看 HTTP 成功就认定有 NPU 数据。

**Prefill。** 在独立轮次先准备好指定缓存，发压前设置采样。以下命令在有权限的客户端执行，`TRACE_DIR` 是服务端可写且本次独占的绝对路径，`RUN` 是本轮记录目录。

```bash
set -euo pipefail
jq -n --arg out "$TRACE_DIR" '{
  activities:["CPU","GPU"],output_dir:$out,start_step:1,num_steps:8,
  with_stack:false,record_shapes:true,profile_by_stage:false,
  detailed_annotations:true
}' > "$RUN/profile-request.json"
curl -fsS -X POST "$API/start_profile" -H 'Content-Type: application/json' \
  --data-binary @"$RUN/profile-request.json" | tee "$RUN/profile-response.log"
```

紧接着发相同负载并等待采样结束。该示例按步数抓取，**没有自动过滤阶段**。逐卡确认 `step[EXTEND ...]`、真实 token 数、前缀和模型事件。若进入 decode、缺卡或步骤不完整，重新选窗口，不拼接不相干的样本。

**Decode。** 另开一轮，使用新的输出目录。从服务日志本轮起始偏移监视，遇到新 prefill 重新收集各 rank 的状态。历史 8 DP 例子在全部 rank 的近期统计都为 8 个活跃请求、无排队且走图时触发。将上例请求去掉 `start_step`，设置 `profile_by_stage=true`、`num_steps=16`。仅在目标版本支持时，在服务启动前配置 `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=8`。保存触发日志并设置等待上限，未达到条件就说明未采到。对其他并行度和负载改用实际每卡值。

确认自动停止与导出完成。若版本要求显式停止，只结束本次启动的采样。检查每卡的 `ASCEND_PROFILER_OUTPUT/trace_view.json`、`kernel_details.csv` 及可用的通信、内存、硬件计数和元数据。保留整个原始输出树。文件稳定、JSON 可解析、CSV 非空、设备和时间范围齐全、起止事件闭合后再统计。保留 profiler 警告并说明是否丢失尾段。

## 分析原则

1. 从 `step`、forward ID、rank 和时间窗定位阶段。核对设备与主机时间单位。按设备进程和 `Physic Stream Id` 去重。MindStudio 的 Stream Merged 行与物理流不一一对应。分开列出提交流、图内计算/通信流与设备总流。
2. 对齐 `MODEL_EXECUTE` 和 `MODEL_WAIT_COMPLETE` 的 Model Id 和次序。用设备 trace 确认图归属，CSV 中的特殊 ID 需交叉验证。图段跨度含等待。存在重叠时，不把并行流的算子耗时相加当作端到端时延。
3. DSpark 分清 DRAFT、VERIFY、两段间隙和相邻两次 DRAFT 开始时间之差。核对每卡配对步数、batch、图桶和接受长度，分拆计算、通信、同步、Host 发射和小算子。对比算子顺序、shape、dtype、调用数与时长。判断 MoE 路由变化需要实际分发量等证据。
4. 对每条假设给出反例和下一次单变量实验。若特性只改 prefill，却看到 decode 变化，先查缓存状态、辅助隐藏态、请求输出、缩批和图资源。保持已捕获图不变，仅切回放路径的诊断实验可区分常驻资源与实际执行，诊断补丁单独存放。

在技能目录用以下命令检查单卡预填充记录。

```bash
python3 scripts/audit_graph.py "$EXPORT_DIR/trace_view.json" > "$RUN/graph-summary.json"
```

将 `EXPORT_DIR` 指向本地单卡导出目录。脚本要求单设备、每步同一组不重复的 Model Id、单提交流、有阶段注释。支持首步 IDLE，均值排除首步，计数覆盖全部步。遇到混合阶段或不同拓扑需手工分窗。脚本按一份 JSON 载入内存，大文件先估算内存并逐卡处理。attention 和 commit 名称只覆盖案例内核，未知版本结果为零时先核对名称。

## 归档和分享

使用独立的受控结果目录，避免把运行结果写进 Git 仓库。推荐 `<experiment>/<sha>/<variant>/<phase>/<seed>-<attempt>/`。首次启动即告诉协作者原始日志路径。每轮保存以下文件或等价记录。

| 文件 | 记录内容 |
| --- | --- |
| `manifest.json` | 时间及时区、提交和本地补丁摘要、基线、硬件与依赖版本、模型和数据版本、开关、并行度、缓存、采样参数、seed、退出码 |
| `commands.sh`、`settings.json` | 脱敏后的服务和客户端实参、白名单环境、实际生效配置、输入摘要、指标前后快照 |
| `server.log`、`evalscope.log`、`benchmark.log` | 未改写的 stdout 与 stderr。使用新文件和 pipefail，保留失败轮与重试轮，不能只给截图 |
| 原生结果目录 | 报告、逐题预测和评审、原生 JSONL、请求摘要、预热证据、日志偏移及切片、逐卡原始 trace 和采样请求 |
| `summary.json`、`comparison.csv`、`analysis.md` | 派生统计、逐轮差值、聚合方法、证据索引、未知项、复现与回退方法 |

结束写入后在 Linux 结果根目录计算校验和。复制完成后在目的地复核。

```bash
set -euo pipefail
cd "$RUN"
find . -type f ! -path './SHA256SUMS' -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS
sha256sum -c SHA256SUMS
```

结果按权限保留。公开 PR 仅放脱敏参数、相对路径、汇总、可共享的最小复现与维护者可访问的链接。原件和脱敏副本分开保存。未授权不能上传数据、外发日志或删除他人目录。

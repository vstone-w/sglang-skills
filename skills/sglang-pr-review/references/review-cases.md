# 按改动选检视案例

这些是从历史变更提炼的复现方法。选能区分正确与错误实现的对照，按当前分支确认实际调用链、版本和默认值。链接只用于追溯案例。

## 混合请求的状态交接

适用于 Mamba2、GDN、chunked prefill、Radix Cache。参见 [Nemotron 后端讨论](https://github.com/sgl-project/sglang/pull/54333#discussion_r4940578269) 和 [GigaChat 测试路径讨论](https://github.com/sgl-project/sglang/pull/54061#discussion_r4940582915)。

1. 从模型注册和运行参数定位真正执行的 `forward_extend`、卷积、chunk kernel 及下一步 decode。一个模型通过专用 Ascend 后端，不能证明另一个模型调用的通用 `TritonGDNKernel.extend` 正确。用实际入口或直接调用变更的内核，带上非对称初始状态。
2. 将续写和全新请求分别运行，再放到同一轮 prefill 执行。确认实际同批，可查调度记录或直接构造 `has_initial_state=[True, False]`。一次批量 API 调用可能被调度器拆开。关掉 Radix 后也要考虑分块续写。
3. 对比 prefill 输出、写回槽位和至少一步 decode。宽度 4、权重全 1、无偏置、无激活时，新输入 `[1,2,3,4]` 应保存 `[2,3,4]`，追加 `5` 得 `14`。若整批补了历史却又对新行减去 3，可能保存 `[0,0,1]`，下一步只得 `6`。单看 prefill 输出会漏掉它。
4. 查 CI 脚本所装 wheel、实际算子选择和对应标签的源码。若 [上游修复](https://github.com/sgl-project/sgl-kernel-npu/pull/1215) 只存在于开发分支，报告谁还会触发、是否有可靠的隔离措施，并要求在目标依赖上复测。

布局检查用不同的通道数、窗口宽度、K/V 维度和非单位 stride。核对元数据和执行用同一物理布局，转置视图的写入能回到原池。检查高级索引和非连续张量的 `contiguous()` 是否产生副本。异构 TP 迁移时检查分片轴和分组，比较重组结果。涉及 verify 时检查实装算子的参数和拒绝 token 后的回滚，未支持的组合应尽早报错。

## 缓存策略与共享后端

- [多模态缓存](https://github.com/sgl-project/sglang/pull/57520#discussion_r4959824233)。根据架构白名单确认默认行为变化。分别固定 `page_size=1` 切换 overlap，再测目标 NPU 页大小。检查最终生效的 buffer 策略、显式覆盖和相邻架构。对同一图片重放、多轮追问、热冷混批做贪心解码。独立冷跑前清缓存并确认 `cached_tokens == 0`，热跑确认 `> 0`，逐请求比对输出 token。若现有日志已证明这一点，不重复索要。
- [Dots 混合注意力](https://github.com/sgl-project/sglang/pull/57743#discussion_r4942216237)。从参数到实际 Q/KV 张量追踪 dtype，检查 SWA 和全注意力的层号、页映射、跨窗口边界和空行。验证允许配置能运算，不支持的量化配置在分配或启动时明确拒绝。改到公共包装器时，选同模型 CUDA 路径对照 MTP 开关，按涉及范围覆盖 DP padding 或图重放。长上下文回退实现另查峰值显存和吞吐。
- [流管理](https://github.com/sgl-project/sglang/pull/36072#pullrequestreview-6346595134)。搜索旧入口的调用方和导出，确认描述里的兼容承诺。检查运行上下文隔离、惰性复用和等待方向。消费前应等待生产流。mock 掉设备模块并断言等待对象，避免真实设备等待模拟事件。共享代码关注非 NPU 导入和每层重复开销。

## 测试是否真的测到了模型

- [手动测试](https://github.com/sgl-project/sglang/pull/54341#discussion_r4926862028)。先查权重是否已在 CI 部署、维护者有无明确要求。只有测试文件和权重路径改动时，核对实际可执行命令、阈值与重复波动即可。不要把缺少额外平台上的全模型跑分一律列为阻塞。
- [评分失真](https://github.com/sgl-project/sglang/pull/57520#discussion_r4959823387)。检查环境变量补丁是否覆盖整个测试、鉴权是否有效、HTTP 错误和空答案数量、评分器是否有兜底值。若全是 401，任何非零得分都不能证明精度。复测时用有效响应和原始日志替换旧数字。

## Profiler 与自动化压测

- [Profiler 报表](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/pull/25#pullrequestreview-6346594678)。用同单位的 `A=4, B=6, A=4, C=2` 检查按名称聚合和 Top-1 分母。应显示 `A=8`、`50%`。先查 CSV 是逐次记录还是汇总行。区分设备、主机与墙钟时间，按约定处理 `0`、空值、`N/A`、单位和开始时间戳。并发算子耗时之和不代表端到端时延。检查相对链接在发布仓库是否存在。
- [扫描与重试](https://github.com/LinyuanLi0046/Ascend-SGLang-Skills/pull/24#pullrequestreview-6346594939)。构造两张卡上重复的 Chip 编号，核对子设备物理标识。缺失吞吐不能排第一，同一配置失败后重试成功只保留最后终态。用模拟时钟、进程和 HBM 读数检查宽限期和进程归属，探测失败不能触发全机清理。只用模拟调用验证清理，不在共享主机试杀进程。

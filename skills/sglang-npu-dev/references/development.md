# 从检视到 PR

## 先确认改的是哪一版

```bash
git remote -v
git status --short --branch
git worktree list
git log -5 --oneline --decorate
gh pr view "$PR" --repo "$UPSTREAM" --json url,baseRefName,baseRefOid,headRefName,headRefOid,headRepositoryOwner,headRepository,state
git diff --stat "$BASE"...HEAD
```

在本地查看 remote，不把可能带认证信息的 URL 贴进日志。将 `BASE` 设为本轮明确的比较对象。要清理一笔历史合入时先看那笔提交与其父提交的差异，再看后续上游变化。要解释性能变化时先定位本次 diff 如何改变实际执行路径，原来就存在的代码需证明调用条件、形状或调度发生了变化。

更新已有 PR 时核对 fork 和 head 分支。若当前分支有其他窗口的修改，基于确认过的 SHA 在独立 worktree 操作，不能直接 stash、reset 或混入改动。新特性依赖未合入 PR 时说明直接向主线发起 PR 将包含哪些提交，按用户指定的分支处理。

## 最小改动的判断顺序

- 先找现有钩子、类属性、Spec、布局描述和已有算子参数。只有数据或设备调用确实不同时才覆写。给真正覆写父类的方法加 `@override` 并核对签名。模块函数不能这样标注。
- 能从 `spec.kv_layout` 取得的 dtype、行字节和页大小只保留一份来源。维度来自模型配置。保留对齐、保留页、tags、workspace 和 draft 的实际开销，逐项对比预算与分配后才能删除保守上界。
- 先尝试通过布局、输入参数或后端选择解决差异。新增 `is_npu`、架构分支、硬编码维度、算子特化或配置限制前，给出会出错的最小输入。放宽限制前也要检查消费者。不可把一个 A5 结果外推到 A3、其他模型、CUDA 或 HIP。
- 热路径检查隐式同步和重复工作。注意设备张量的 `.item()`、`.tolist()`、布尔判断、重复 H2D、无必要的 cast、清零、临时分配和逐层小算子。先分清图捕获与回放，固定地址需要的原地刷新不能仅凭看见 `copy_` 就删。
- 公共代码只保留必要语义，平台实现放在 `hardware_backend/npu` 或对应后端。检查 CUDA、HIP 和其他模型的默认行为、导入和未开启特性路径。只动当前问题。注释解释原因和约束。本协作流程建议每处不超过两行，较长的设计依据放在方案中。
- 先用已有用例。遵守目标仓库的测试准入规则。用户明确不要新增测试文件时用仓库外可复现实验，不能把设备依赖放进 CPU CI。区分原生测试、兼容入口、算子参考实现和设备实测。

## 提交与核验

涉及公共代码和设备后端时按 [公共代码评审](shared-code-review.md) 检查完整 diff。用 [补丁自检工具](../scripts/check_npu_patch.py) 筛查 Python 中的同步、分支、导入与公共文件，逐条核实。其他语言按对应子项目的构建、兼容性和测试要求验证。

1. 明确每个修改文件的归属和必要性。检查 `git diff`、`git diff --cached` 和 `git diff --check`，只 stage 自己的文件或代码块。已暂存的他人内容也不能进入本次提交。
2. 按目标仓库规定执行检查。SGLang 在仓库根用 `pre-commit run --files <本次文件列表>`，包含新增文件。钩子改写后看 diff、重新暂存并复跑到通过。用户指定先 commit 再检查时，push 前确认最终提交与通过检查的树一致。记录适用的 CPU 测试命令、通过数、跳过项和环境限制。
3. 核对提交者和远端均属当前贡献者授权的身份。沿用已配置身份，不全局改写 Git 配置。本协作流程建议每笔 commit 消息最多两行，按目标仓库保留必需的签署信息。SGLang PR 按仓库模板采用如 `[Perf] [NPU] deepseek-v4.1: Capture bounded prefill attention` 的标题。提交历史收敛、rebase 或改写已发布提交只在任务要求时做，保护其他作者的提交。
4. 已授权推送时先复核远端 head。普通更新用 `git push <fork> HEAD:refs/heads/<head>`。只有已授权改写历史且核对完远端增量才用绑定旧 SHA 的 `--force-with-lease=refs/heads/<head>:<old-sha>`。远端有意外变化就停下核对。推送后回读 PR 的 head SHA、目标与实际文件列表。已有 PR 复用原分支。
5. PR 正文列出动机、修改、平台影响、验证环境和版本、精度与性能对照、证据路径、已知差异。注明哪些结论只基于静态分析。优先用目标仓库模板。公开前检查日志、链接权限和敏感数据。
6. 审查意见逐条核实并记录处理依据。CI 先看首个真实错误并对比同基线同用例。仅在用户授权且有环境失败证据时按当前仓库支持的命令重试，如 `/rerun-failed-ci`。同一 SHA 同一故障先重试一次，重复失败转定位或报告。未授权不发外部评论、不合并。

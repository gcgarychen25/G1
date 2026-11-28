# 双 adapter LoRA SFT 实验计划

**收到 `go` 后，Chrome 的交付包括训练完成和五道新 held-out 题的配对评估。** 将 Chrome step 7 与同一 Qwen3.5-4B 基座在同一组题上对比。Chrome 训练验收后，再按剩余 NERSC GPU 时间推进视觉 adapter。当前两组训练包均已通过 CPU 校验，训练和评估尚未提交。

## 数据与训练配置

| Adapter | 冻结数据 | 本轮目标 |
|---|---|---|
| Chrome | 25 条，169 个动作样本 | 完整一轮，交付 step 7 |
| 视觉处理 | GIMP 10、VLC 10、跨应用 5，合计 317 个动作样本 | Chrome 验收后启动，交付预算内最高完整 step |

两组各自在同一固定 Qwen3.5-4B 基座上训练新 LoRA。50 条轨迹都有至少两轮 GPT-5.5 teacher reasoning，且源 episode reward 均为 1。使用 BF16、LoRA rank 32 / alpha 64、seed 44、按轨迹长度配对、**microbatch 2 × accumulation 2**。每 4 条做一次 update，尾批 1 条单独做第 7 次 update。AdamW，零 warmup，cosine LR 从 `1e-4` 向 `2e-5` 衰减，续跑保留完整七步 scheduler。

[50 条任务清单](../../artifacts/scalecua-chrome25-media25-20261121/task-catalog.md) · [Chrome 训练包 receipt](../../artifacts/scalecua-chrome25-media25-20261121/chrome/worker-bundle-batch4-seed44.receipt.json) · [视觉训练包 receipt](../../artifacts/scalecua-chrome25-media25-20261121/media/worker-bundle-batch4-seed44.receipt.json)

## NERSC 执行

NERSC 训练累计上限 **360 单卡 GPU 分钟**，使用 Perlmutter A100 80 GB、`shared` QoS。开跑前核对 allocation、镜像、基座和 bundle 哈希。依次提交，运行中用 `squeue` 跟踪，结束用 `sacct` 对账。GPU 启动、写 checkpoint、失败与重试都算入训练预算。排队时间、Iris 计费 node-hours 和 Modal 评估用量单列。 [NERSC GPU 申请](https://docs.nersc.gov/systems/perlmutter/running-jobs/#memory) · [NERSC 计费](https://docs.nersc.gov/jobs/policy/#calculating-charges)

| 顺序 | 本段目标 | 初始申请 |
|---|---|---|
| 1 | Chrome fresh 到 step 2，覆盖 8 条。验收 loss、梯度、显存和 checkpoint，再续跑。 | **55 分钟**。按历史吞吐估算纯计算约 37 分钟。 |
| 2 | Chrome 从 step 2 续跑到 step 7，覆盖全部 25 条。立即下载并验证 adapter 和全状态 checkpoint。 | **约 1 小时 50 分钟**。纯计算约 88 分钟，按首段实测速率调整。 |
| 3 | 视觉 fresh 到 step 2，覆盖 GIMP 3、VLC 4、跨应用 1。随后按剩余预算推进。 | 首段参考 **1 小时 35 分钟**。纯计算约 75 分钟，最终请求按可用预算和实测决定。 |

以完整 update 为停点。每段按实际吞吐重算目标和 walltime，给启动、验收和写盘留余量。Chrome 完成后，如果只够视觉 step 1，先验收并下载 step 1。若预算不足以完成下一个 update 并写盘，结束训练。按历史吞吐两组全量约 386 分钟纯计算，视觉组的最终 step 由实际用量决定。

每次 update 写完整 checkpoint。中断时下载最新写完的 checkpoint，并核对 adapter 权重、optimizer、scheduler、RNG、trainer state、配方身份和目录哈希。下次从该 update 恢复。在每个 job 保留 Slurm 日志、逐 update loss/LR、逐 microbatch 轨迹和 token 数、GPU 利用率与显存、配置和 checkpoint 哈希。使用 [Perlmutter runbook](../runbooks/scalecua50-pilot.md#train-and-retrieve-the-pilot) 的手动传输和分段提交命令，采用上表的目标和时限以及 80 GB constraint。现有工作站 launcher 默认首段为两小时。

## Chrome 配对评估

| # | 新 held-out 任务 |
|---:|---|
| 1 | 恢复刚关闭的 Chrome 标签页 |
| 2 | 把 Chrome 外观从深色切换到浅色 |
| 3 | 启用 Chrome Safe Browsing |
| 4 | 在美国司法部网站找到民事司表格列表 |
| 5 | 打开 United Airlines 的行李费计算器 |

五题来自固定 Lite.OSWorld catalog，任务 ID 和父任务家族与本轮 50 条训练轨迹及原十题无交集。两项网页导航使用不同于训练集的站点。开跑前验证任务 reset、初始状态和 verifier，并确认网页能在 sandbox 打开。若某题基础设施预检失败，在查看任一模型分数之前处理并重新锁定同一份清单。 [五题 manifest](../../configs/eval/lite-osworld-chrome-heldout-5.json)

在 Modal 上运行 **Base 和 Chrome step 7 各五题**。Base 可以在 Chrome 训练期间先跑。两边使用同一基座版本、环境镜像、任务 reset、种子、thinking-on、推理配置与 30 步上限。每题每边保留一次有效结果，基础设施失败按相同设置重试并保留日志。对比逐题 verifier reward、完全解决数（reward = 1）、平均 reward 和差值。评估前将五题 manifest 接入固定 harness 的任务选择入口，并 dry-run 确认两边解析出相同的五个 task ID。现有 runbook 的入口固定为十题。 [Modal 评估 runbook](../runbooks/scalecua50-pilot.md#ten-task-evaluation)

## Success criteria

**本轮成功**需要同时满足以下四项。

1. **训练完成。** Chrome 到达 step 7，累计 25 条唯一轨迹、169 个动作样本。训练 loss 和梯度有限，至少观察到一次非零梯度。LoRA 权重已更新，冻结基座哈希一致。
2. **本地可用。** 下载 Chrome adapter 与 step 7 全状态 checkpoint，远端与本地哈希一致。通过 adapter 精确 reload，完整 checkpoint 具备恢复所需状态。交付本地路径、job ID、实际 GPU 分钟和日志。
3. **配对评估完成。** Base 和 Chrome step 7 在同一组五题上各取得 **5/5 有效结果**。交付逐题对照、两边的完全解决数与平均 reward、可追踪的运行日志。若 adapter 未提升，照实报告；缺少有效配对时，评估标记为未完成。
4. **预算合规。** 两组 NERSC 训练及失败尝试合计不超过 360 分钟。视觉组如果有可用结果，同时交付最高完整 step 的 checkpoint 和通过加载校验的 adapter，记录已见轨迹与三类任务的覆盖。视觉组达到 step 7 才记作完成一轮。

期望隔天早上拿到 Chrome adapter 和五题结果。若遇到排队或故障，交付最新已验证 checkpoint、当前 Slurm 状态、剩余预算及已取得的评估结果。

## 后续视觉评估

视觉侧沿用 **2 GIMP、2 VLC、1 跨应用** 的五题设计。实际任务、素材与 verifier 在视觉评估前冻结，届时用同一套题比较视觉 adapter 和基座。

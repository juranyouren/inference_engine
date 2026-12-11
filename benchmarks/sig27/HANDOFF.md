# SIG27 推理实验交接 · 2026-12-11

**Tree 已按约定收敛。** 分支 `codex/tree-agent-fixed-split-eval`，验收代码 `0a13eba`。bjascend 重新运行 LLM Selector 后，Dataset新 Top‑1 为 **454/600（75.67%）**，验收线 450。以下指标来自用户回传的服务器报告。

## 验收结果

三份数据均覆盖四类告警，每类测试 150 条，执行失败均为 0。

| 数据集 | Top‑1 | Top‑3 | Top‑5 | MRR |
|---|---:|---:|---:|---:|
| Dataset | 358/600 | 81.00% | 91.50% | 0.723366 |
| Dataset新 | 454/600 | 91.33% | 94.00% | 0.836524 |
| RCA_Units（人工） | 494/600 | 92.00% | 94.00% | 0.873328 |

下表各行按 Top‑1 / Top‑3 / Top‑5 / MRR 排列，前三项为百分数。Tree 使用本次 Dataset新 验收值。Competition 沿用“先走 SOP 再排序”全量 verifier 回放值。Cooperation 沿用第二轮字段解释结果，掉线场景采用 uptime 对齐后补跑值。后两种方法的指标来自此前实验。

| 场景 | competition | cooperation | tree |
|---|---|---|---|
| BGP 邻接状态改变 | 63.33 / 76.00 / 86.00 / .730328 | 24.67 / 53.33 / 67.33 / .435812 | 57.33 / 84.67 / 92.67 / .728317 |
| 入方向带宽利用率过高 | 60.67 / 83.33 / 99.33 / .739222 | 27.33 / 48.00 / 100 / .475333 | 78.00 / 88.00 / 89.33 / .830000 |
| 接口状态DOWN | 50.00 / 84.00 / 93.33 / .677540 | 48.00 / 68.00 / 83.33 / .621913 | 80.00 / 95.33 / 96.67 / .868889 |
| 网络设备掉线 | 66.00 / 86.00 / 100 / .780556 | 63.33 / 89.33 / 100 / .783889 | 87.33 / 97.33 / 97.33 / .918889 |
| 四类等权平均 | 60.00 / 82.33 / 94.67 / .731911 | 40.83 / 64.67 / 87.67 / .579237 | 75.67 / 91.33 / 94.00 / .836524 |

## 数据与实现

- `tools/run_sig27_selector.py` 在每次运行目录下生成三组输入。Dataset 已按 CSN 对齐人工 sys_running_time；RCA_Units 读取 SIG27/data/manual；Dataset新 从 Dataset 派生。每类 index 为 0～199，输入按 index、CSN、真值核对。
- BGP 补 BGP_protocol_status 和用于重排的对端资源状态。接口 DOWN 补双端接口状态，并从 raw_data.log.local.logContent 逐行按同名 syslog_brief 重建 local_flash。事件键取首轮 50 条人工训练输入的键名，计数来自原始日志；没有可读事件时保留原字段。
- 网络设备掉线仅在选中相应特征且原始窗口峰值有效时，替换告警前后各 60 秒的丢包峰值特征。带宽读取告警现有使用率，超过 110% 时按规则提升已有 R5。
- `run_tree_agent_evaluation.py --sig27-profile` 启用验收策略。`inference/tree.py` 中接口 DOWN 最大深度为 4；`inference/tree_snapshot.py` 使用每轮训练支持做状态重排。输出里的 tree_ranking 和 pred_rc 分别用于看纯树与重排后的完整排名。
- `tree_snapshot_20261211.csv` 记录此前固定 selection 回放（424、462、468 命中）。本次 454 使用三轮重新选特征、仅重排已有候选的口径。

## 服务器定位与复跑

用户通过 GitHub 手动下载 ZIP。云端负责改代码，真实数据、模型和八张 NPU 在 bjascend。服务器工作根目录为 /home/sbp/SIG27，Python 为 /home/sbp/miniconda3/envs/kb/bin/python。保留 Dataset、data/{manual,auto,raw} 和 runs/uptime_v5zzw_3q/inputs/tree，准备阶段会读取这些目录。

在 bjascend 定位已完成的验收报告（最近启动指针会随后续启动更新）：

```bash
cd /home/sbp/SIG27
JOB=$(cat runs/Tree_全量验收_最近启动.txt)
OUT=$(head -n 1 "$JOB/driver.log")
cat "$OUT/summary.csv"
```

如需复现，在八卡空闲时从验收版本的代码目录执行：

```bash
/home/sbp/miniconda3/envs/kb/bin/python -u tools/run_sig27_selector.py --root /home/sbp/SIG27
```

四类告警各用两张卡，同一场景依次跑三套数据。每组独立使用 selector，三轮训练前 50、100、150 条，各预测紧随其后的 50 条。第一行输出时间戳运行目录。该目录的 inputs、results 和 summary.csv 分别保存输入、逐轮 selection/预测、汇总指标。

## 后续工作边界

接口 DOWN 在自动训练与测试、沿用已有 selection 时从 103 提到 123；全量重新选择后为 120，人工为 121。BGP 自动为 86，人工为 118，贡献剩余 40 条净差距中的 32 条。若后续重新开启 BGP 优化，可从 runs/Tree_BGP与接口DOWN_人工与自动输入交叉回放_20261211_161739_x4yCca 的四组逐例与分叉记录入手。BGP 全时段原始计数替换六列的实验曾改对 25、变错 21，已回退。

交接时云端工作树另有历史未提交修改：llm_interfaces 下的 agent_runner、competition、cooperation、evaluate、merge_agent_evaluation、result_parser，以及 run_rca_labels_all.sh、tests/test_llm_interfaces.py 和未跟踪的 llm_interfaces/rca_unit_candidates.json。接手这部分前先核对 git status 和 diff；已验收 tree 可从上述提交独立检出。

## 公司 Windows API 接续（实验分支）

仅替换 Tree Selector 的推理后端；保留已验收的 Dataset新、固定切分、树训练、重排与指标。公司 API 模式见根目录 WINDOWS_COMPANY_API.md。模拟 SSE 与合成数据已通过单条和全量流程，真实评测待在公司 Windows 上运行。公司配置和标签不得提交。Competition / Cooperation 仍未接 API。

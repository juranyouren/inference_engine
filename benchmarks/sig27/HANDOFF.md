# SIG27 推理实验交接 · 2026-12-14

**Tree 已按约定收敛。** 分支 `codex/tree-agent-fixed-split-eval`，验收代码 `475285a`。bjascend 重新运行 LLM Selector 后，Dataset新 Top‑1 为 **480/600（80.00%）**，验收线 480。以下指标来自用户回传的服务器报告。

## 验收结果

三份数据均覆盖四类告警，每类测试 150 条，执行失败均为 0。

| 数据集 | Top‑1 | Top‑3 | Top‑5 | MRR |
|---|---:|---:|---:|---:|
| Dataset | 358/600 | 81.00% | 91.50% | 0.723366 |
| Dataset新 | 480/600 | 92.33% | 94.33% | 0.861361 |
| RCA_Units（人工） | 494/600 | 92.00% | 94.00% | 0.873328 |

下表各行按 Top‑1 / Top‑3 / Top‑5 / MRR 排列，前三项为百分数。Tree 使用本次 Dataset新 验收值。Competition 沿用“先走 SOP 再排序”全量 verifier 回放值。Cooperation 沿用第二轮字段解释结果，掉线场景采用 uptime 对齐后补跑值。后两种方法的指标来自此前实验。

| 场景 | competition | cooperation | tree |
|---|---|---|---|
| BGP 邻接状态改变 | 63.33 / 76.00 / 86.00 / .730328 | 24.67 / 53.33 / 67.33 / .435812 | 74.67 / 88.67 / 94.00 / .827667 |
| 入方向带宽利用率过高 | 60.67 / 83.33 / 99.33 / .739222 | 27.33 / 48.00 / 100 / .475333 | 78.00 / 88.00 / 89.33 / .830000 |
| 接口状态DOWN | 50.00 / 84.00 / 93.33 / .677540 | 48.00 / 68.00 / 83.33 / .621913 | 80.00 / 95.33 / 96.67 / .868889 |
| 网络设备掉线 | 66.00 / 86.00 / 100 / .780556 | 63.33 / 89.33 / 100 / .783889 | 87.33 / 97.33 / 97.33 / .918889 |
| 四类等权平均 | 60.00 / 82.33 / 94.67 / .731911 | 40.83 / 64.67 / 87.67 / .579237 | 80.00 / 92.33 / 94.33 / .861361 |

## 数据与实现

- `tools/run_sig27_selector.py` 在每次运行目录下生成三组输入。Dataset 已按 CSN 对齐人工 sys_running_time；RCA_Units 读取 SIG27/data/manual；Dataset新 从 Dataset 派生。每类 index 为 0～199，输入按 index、CSN、真值核对。
- Dataset新 的 BGP 启用 D2，从本端原始日志重建 local_flash，使用 FLASH_EVENTS 九个键。每轮通过 --complete-bgp-flash 补齐九个事件和 flash_count，分别保存 selection_before_completion.json 与 selection.json。
- BGP 补 BGP_protocol_status 和用于重排的对端资源状态。接口 DOWN 补双端接口状态，并从 raw_data.log.local.logContent 逐行按同名 syslog_brief 重建 local_flash。事件键取首轮 50 条人工训练输入的键名，计数来自原始日志；没有可读事件时保留原字段。
- 网络设备掉线仅在选中相应特征且原始窗口峰值有效时，替换告警前后各 60 秒的丢包峰值特征。带宽读取告警现有使用率，超过 110% 时按规则提升已有 R5。
- `run_tree_agent_evaluation.py --sig27-profile` 启用验收策略。`inference/tree.py` 中接口 DOWN 最大深度为 4；`inference/tree_snapshot.py` 使用每轮训练支持做状态重排。输出里的 tree_ranking 和 pred_rc 分别用于看纯树与重排后的完整排名。
- `tree_snapshot_20261211.csv` 记录此前固定 selection 回放（424、462、468 命中）。本次 480 使用三轮重新选特征、仅重排已有候选的口径。

## 服务器定位与复跑

用户通过 GitHub 手动下载 ZIP。云端负责改代码，真实数据、模型和八张 NPU 在 bjascend。服务器工作根目录为 /home/sbp/SIG27，Python 为 /home/sbp/miniconda3/envs/kb/bin/python。保留 Dataset、data/{manual,auto,raw} 和 runs/uptime_v5zzw_3q/inputs/tree，准备阶段会读取这些目录。

在 bjascend 定位已完成的验收报告（最近启动指针会随后续启动更新）：

```bash
cd /home/sbp/SIG27
JOB=$(cat runs/Tree_D2全量验收_最近启动.txt)
OUT=$(head -n 1 "$JOB/driver.log")
cat "$OUT/summary.csv"
```

如需复现，在八卡空闲时从验收版本的代码目录执行：

```bash
/home/sbp/miniconda3/envs/kb/bin/python -u tools/run_sig27_selector.py --root /home/sbp/SIG27
```

四类告警各用两张卡，同一场景依次跑三套数据。每组独立使用 selector，三轮训练前 50、100、150 条，各预测紧随其后的 50 条。第一行输出时间戳运行目录。该目录的 inputs、results 和 summary.csv 分别保存输入、逐轮 selection/预测、汇总指标。

## 后续工作边界

接口 DOWN 在自动训练与测试、沿用已有 selection 时从 103 提到 123；全量重新选择后为 120，人工为 121。D2 将 BGP 从 86 提到 112，人工为 118。四场景相对人工的 Top‑1 命中差依次为 BGP −6、带宽 −9、接口 −1、掉线 +2。若后续重新开启 BGP 优化，可从 runs/Tree_BGP与接口DOWN_人工与自动输入交叉回放_20261211_161739_x4yCca 的四组逐例与分叉记录入手。BGP 全时段原始计数替换六列的实验曾改对 25、变错 21，已回退。

交接时云端工作树另有历史未提交修改：llm_interfaces 下的 agent_runner、competition、cooperation、evaluate、merge_agent_evaluation、result_parser，以及 run_rca_labels_all.sh、tests/test_llm_interfaces.py 和未跟踪的 llm_interfaces/rca_unit_candidates.json。接手这部分前先核对 git status 和 diff；已验收 tree 可从上述提交独立检出。

## D2 封板后的两种 Agent 验收

Tree 冻结在 475285a，三数据集报告由服务器保存。运行 tools/run_sig27_agents.py 可重新生成输入、核对 Dataset新 的 800 份标签、运行 competition 和 cooperation 各 600 条。使用 --tree-run 指定 D2 目录，默认从最近启动指针读取。--prepare-only 可单独完成数据处理和校验。

competition 用本次代码，cooperation 复用 SIG27/archive/runs 中的第二轮 worker、字段注释及首轮定义。两者将 D2 额外证据映射到语义字段，掉线测试窗口按 CSN 从历史输入补齐。cooperation 使用其存档候选描述并移除 SOP。每个场景独占两张卡，先竞争再合作。输出 manifest.json、逐例 traces、run.log、summary.csv。汇总中的 tree 来自 D2 全量报告。仅在驱动输出完成、八组报告全部核验后采用新表，核对每组失败数。新 Agent 分数待 bjascend 回传。

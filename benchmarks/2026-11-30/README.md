# RCA 评测基线 · 2026-11-30

自动提取表收录固定测试窗口每组 150 条的结果。每类前 50 条留出，随后 150 条测试，失败样本计入分母，末行按场景等权。所有指标包括 MRR 均以百分数表示。competition 和 tree 使用人工 SOP，不追加实验版候选描述或字段说明。自动提取数据的 tree 结果待补。

competition 四行取自 afbd18d 基线，依表中场景顺序 Top-1 命中数为 76、82、78、80。cooperation 四行取自第二轮字段解释实验，命中数为 37、41、72、65。BGP 和设备掉线还使用第一轮增强的候选描述；带宽和接口 DOWN 沿用原候选描述。设备掉线保留窗口 KPI 到时序专家的传递。

人工标注表采用 RCA_Unit 基线截图及接口 DOWN cooperation 的服务器补跑报告。该组评测 150 条，失败、跳过和未解析均为 0；Top-1、Top-3、Top-5 分别命中 80、111、123 条，MRR 为 0.665674603174603。四类平均按场景等权计算。BGP competition 历史运行有 100/150 条因 SOP 格式解析失败。

## Ascend 服务器保留清单

以下路径均相对于 /home/sbp。复核时以实际落盘的 evaluation.json、逐例 trace 及输入文件为准。

| 目录 | 用途 |
|---|---|
| rca_all_afbd18d_20261125_204347_xArxky | competition 正式结果、基础代码、人工真值配对输入 |
| rca_cause_desc_round1_20261127_152327_oxe7au | 第二轮运行时导入的第一轮代码，以及三个场景/模式组合的输入 |
| rca_round2_fields_20261127_191309_ZmewYF | cooperation 正式结果、字段说明、启动器和配置；summary.csv 中只有 cooperation 四行入选 |
| RCA_Units、anomalydetect_label_loss_ratio | 人工原始资料和自动提取输入 |
| inference_engine-codex-tree-agent-fixed-split-eval/res/legacy_cooperation_tree_8cards | 人工基线及接口 DOWN 中断现场；同时保留后续 legacy_ifdown_coop_rerun_* |
| 早期 competition_8cards 等人标实验目录 | 人工表来源；在原报告完成映射前保留 |

中间描述版本、窗口 KPI 与传递实验、证据审计均属于历史实验。归档这些目录时应保存运行脚本、输入、清单、报告和可用于 CSN 配对的逐例结果。旧脚本依赖绝对路径，移走目录可能使原复现命令失效。删除前应先验证独立备份能读回，并检查正式目录、活动任务和历史报告的引用。

本快照收录用户提供的汇总数值和来源索引；服务器原始目录和运行时脚本仍是实验复现所需的资料。

## 在 SIG27 复跑表一

迁移完成后，在 SIG27/code/inference_engine 执行 `python tools/replay_sig27.py`。也可用 `--root /home/sbp/SIG27` 指定工作区，`--check-only` 只执行预检。默认四组双卡；例如 `--pairs '0,1;2,3'` 只用两组双卡。

入口从 SIG27/archive/runs 选用冻结代码、模板、输入及历史报告。它按 index.csv 对齐索引，在独立的 runs/replay_20261130_* 目录准备输入，核对每分片测试 CSN、真值和表一的四项历史指标。设备掉线合作复用当时的四片窗口。manifest.json 保存配置来源、关键脚本校验和与启动参数；comparison.csv 给出每组及平均值的存档、复跑和差值，指标用 0 到 1 表示。推理仍需服务器原模型及 Ascend 环境。

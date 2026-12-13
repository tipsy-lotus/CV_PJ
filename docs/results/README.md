# 最新运行与预算说明（2026-12-11）

用户随后取消三轮无改善停止条件，追加本机2轮、服务器2轮；C7完成后生成并提交一次，C6保留已有提交不重传。见 [双机阶段与提交流程](../operations/dual_host_stage_20261211.md)。下面保留各报告产生时的历史状态。

2026-12-12更新：[C7完整结果及官方提交](c7_local_20261211/README.md)已归档，40轮Dice0.96091477、small-region F10.80935341，独立复评101项数值完全一致。恢复连接后完成文件核验和唯一提交：ref59711215，Private **0.49523** / Public **0.45212**。新增首轮为本机C8、服务器C9，第二对待结果后决定。

# 已有 Baseline 结果登记

C 方向的新实验与本历史记录分开登记，入口为 [C 阶段报告](../c_stage_report.md)、[完整汇总](c_stage/results.md) 和 [正式实验原始记录](c_formal/final_results.json)。

来源：用户于 2026-12-09 确认上级 `metrics (1).csv` 是小组 Baseline 的结果。本目录 `baseline_metrics.csv` 为逐字节归档副本，未重新训练。

最新确认（2026-12-10）：用户明确更正先前误发的 DeepLabV3+ 截图，真正的项目 Baseline 为本次提供的 `submission.csv`：Private=0.57960、Public=0.51605。按用户确认，将其作为统一 ResNet34-U-Net Baseline；旧 DeepLabV3+ 分数仅保留为另一模型参考，不再代表 Baseline。

用户确认 Baseline 使用默认公共参数：四十轮、batch 8、seed 42、学习率 3e-4、warmup 3、AMP、CE+Dice。原始 pj.zip 的 defaults 仅包含公共参数，模型由实验 YAML 选择；这与用户已确认的 U-Net 身份不冲突。C3 与该 Baseline 架构一致，主要研究差异为尺度采样，另有 workers 4→0。不能再以“模型架构不同”解释这次分数下降；历史权重、运行环境及推理流程仍需对应文件直接核验。

本次 C3 为 Private=0.49337、Public=0.43494，差值分别为 -0.08623/-0.08111。截图来源与更正记录见 `kaggle_comparison.json`。历史 CSV 与截图提交的 checkpoint 对应关系仍未直接核验，不回填未知元数据。

权重与原提交后续核验已完成：用户提供 E01_unet 第 40 轮 checkpoint 与原 submission.csv，配置/清单哈希已读取；重评 Dice 0.96133082 与历史值高度一致，重建测试预测与原提交有 99.9837% 像素一致。上述“未直接核验”是此前状态，当前证据见 [Baseline/C3 资产核验](../baseline_c3_audit.md) 与 `baseline_verified/`。原始配置明确可读，不再以“完整配置缺失”解释 C3 退步。

原文件 SHA-256：`5f8b7a736cdaf6ba2af2657435734fc81ce75f8cf3ea32310c167523668cdcc1`。

共 40 轮，epoch 连续且无重复，字段均为有限数值。按 CSV 的 mean_dice 选择最佳轮：40。

| CSV 指标 | 最佳轮数值 |
|---|---:|
| mean_dice | 0.96133057 |
| miou | 0.92621397 |
| pixel_accuracy | 0.95198922 |
| boundary_f1 | 0.93753267 |
| train_loss | 0.18168254 |
| val_loss | 0.17726357 |

| 类别 | IoU（原记录） | Dice（由 IoU 推导） |
|---|---:|---:|
| other | 0.89592928 | 0.94510833 |
| buildings | 0.94887241 | 0.97376555 |
| water | 0.97328879 | 0.98646361 |
| trees | 0.88676540 | 0.93998480 |

四类 Dice 并非 CSV 原始字段，使用同一全局混淆矩阵下的 `Dice=2*IoU/(1+IoU)` 推导。
全部 40 轮推导出的四类 Dice 均值与 mean_dice 的最大绝对误差为 2.22e-16，数值一致。

来源边界：CSV 本身不含模型名、初始化或配置；上述模型与配置由用户补充确认。历史数据清单哈希、运行 Git commit、设备和 Kaggle 提交分数仍未随 CSV 归档。本表按训练日志中的验证指标登记，不能当作真实航拍 Kaggle 分数，也不能宣称是本次迁移后代码重跑的结果。

后续实验保留该记录作历史参考；严格消融比较仍需对齐数据划分、输入尺度、batch、训练预算和评价实现。

2026-12-11新增的[本机已有Baseline对照](local_baseline_20261211/README.md)独立归档，不覆盖上述历史CSV。其40轮验证Dice为0.96134428；用户后续截图报告Private0.52883/Public0.49821，未通过API核对提交ref与哈希，单独保存来源，不修改生成时评分null的原始快照。启动与结束Git字段的差异及修复说明保留在该对照审计中。

当前自动科研阶段的C1b、C5结果与从12轮恢复的C6见[服务器阶段记录](c_server_stage/README.md)。用户恢复Goal后于2026-12-11 14:24北京时间继续同一C6运行，配置和预算未改变，正式结果仍待完成；详见[恢复门禁](../c6_resume_20261211.md)。本机对照不是自动C候选，不占用该阶段四轮方法预算。连续负结果与下一步调整见[研究方向复盘](../c_direction_review_20261211.md)。

后续更新：C6已完成40轮及唯一提交，Private0.50979/Public0.51511，ref59699332；完整指标、checkpoint/CSV身份和独立复核见 [C6正式报告](c_server_stage/C6/README.md)。阶段连续三次未超过历史最佳，已停止新增自动服务器实验；用户既有本机C7仍由其手动控制，尚不在本表回填成绩。


Latest 2026-12-12: [C9 complete report](c_server_stage/C9/README.md), 40 epochs, Private **0.51439** / Public **0.47306**, unique ref59724574. Full independent6020 evaluation and checkpoint/CSV identities verified. Relative to same-server C6: Private +0.00460, Public -0.04205; no clear real-domain improvement. Latest user scope: finish C8 and its existing submission, then no new local training; local second allowance frozen, remaining server allowance one round. New server training uses tmux and first check after six hours.


2026-12-14: [Final C1/C2/C4/C10 server phase](server_four_rounds_20261214/README.md): four complete40-epoch methods, four unique scored submissions, verified artifacts and negative-result/sampling analysis. Best phase Private0.51224 (C2), historical baseline0.57960, target0.65 not reached; budget exhausted, no automatic extra experiments.

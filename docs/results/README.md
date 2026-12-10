# 已有 Baseline 结果登记

C 方向的新实验与本历史记录分开登记，入口为 [C 阶段报告](../c_stage_report.md)、[完整汇总](c_stage/results.md) 和 [正式实验原始记录](c_formal/final_results.json)。

来源：用户于 2026-12-09 确认上级 `metrics (1).csv` 是小组 Baseline 的结果。本目录 `baseline_metrics.csv` 为逐字节归档副本，未重新训练。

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

来源边界：CSV 不含模型名、权重初始化、完整配置、数据清单哈希、Git commit、设备或 Kaggle 提交分数。Baseline 身份来自用户确认；这些缺失的运行元数据仍待对应 config/checkpoint 补充。本表按训练日志中的验证指标登记，不能当作真实航拍 Kaggle 分数，也不能宣称是本次迁移后代码重跑的结果。

后续实验保留该记录作历史参考；严格消融比较仍需对齐数据划分、输入尺度、batch、训练预算和评价实现。

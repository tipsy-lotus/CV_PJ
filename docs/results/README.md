# 已有 Baseline 结果登记

C 方向的新实验与本历史记录分开登记，入口为 [C 阶段报告](../c_stage_report.md)、[完整汇总](c_stage/results.md) 和 [正式实验原始记录](c_formal/final_results.json)。

来源：用户于 2026-12-09 确认上级 `metrics (1).csv` 是小组 Baseline 的结果。本目录 `baseline_metrics.csv` 为逐字节归档副本，未重新训练。

补充确认（2026-12-10）：用户确认 Baseline 使用默认配置，并提供了其 Kaggle 截图，提交标注为 `E02 DeepLabV3+ ResNet34 epoch 40`。重新检查原始 `archive/original/pj.zip` 后确认：旧 `pj/configs/defaults.yaml` 仅保存公共参数，模型另由 `pj/configs/deeplabv3plus.yaml` 指定为 DeepLabV3+、ResNet34。旧模型实现使用 encoder_weights=None。不能把旧公共 defaults 与当前仓库加入 U-Net 设置的 defaults 直接等同。

已知公共参数：四十轮、batch 8、seed 42、学习率 3e-4、warmup 3、AMP、CE+Dice。与 C3 正式实验比较，Kaggle 基准标注的模型是 DeepLabV3+，本次是 U-Net+C3，另有 workers 4→0；这不是只改变采样的同架构消融。截图分数见 `kaggle_comparison.json`。历史 CSV 与该次提交的权重对应关系未通过 checkpoint 直接核验，仍保留其原始来源边界。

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

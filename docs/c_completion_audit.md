# C 阶段交付核对

| 要求 | 当前证据 |
|---|---|
| 在 C 分支复用公共流程，保留 main | `feature/class-scale`；main 仍为 `20cd504`；Dataset/模型/训练框架原地扩展，未建立另一套框架 |
| 固定 ResNet34-U-Net、随机初始化、四类和 255 | `models/unet.py` 中 encoder_weights=None/classes=4；`datasets/data.py` 类别映射；已保存有效配置与对应测试 |
| C 实验关闭 A/B | 五次运行 config 与 `scripts.audit_c_results` 的开关检查；全部通过 |
| 仅使用训练统计，缓存失效可检查 | `datasets/statistics.py`；train 汇总、per-image 本地缓存；`tests/test_statistics.py`；指纹见阶段报告 |
| 像素、出现频率、每图数量、八连通面积、尺度阈值 | `docs/c_data_diagnosis.md`、`docs/results/c_train_statistics.json`、本地 `logs/c_train_statistics_v2_per_image.json` |
| 旧采样器诊断及前后分布、覆盖、重复 | `c_data_diagnosis.md`、`results/c_sampling_diagnostics.json`、`results/c_stage/sampling_report.json`；实际每轮日志保留在 outputs |
| C1 有效像素分母与 Dice 不变 | `losses/segmentation.py`、`datasets/class_scale.py`、`tests/test_core.py`、`tests/test_class_scale.py` |
| C2/C3/C4 独立开关、回退、公式与边界 | `configs/class_scale/`、`docs/c_protocol.md`、`tests/test_class_scale.py`；C3 使用区域引导的图像采样，无新增裁剪 |
| 关闭 C 保持原 Baseline | 模型逐值等价与公共流程测试；未重跑真实 Baseline |
| 模拟 Forward/Backward、checkpoint，真实少批次 | 最终测试 20 通过；`results/c_stage/real_batch_preflight.json` 保存两批 AMP 真实数据检查 |
| 4×5 短实验与 1×40 正式实验 | 五份完整 metrics/config/final_results；汇总见 `results/c_stage/results.json`，无额外真实训练 |
| 正式训练前提交、唯一目录、配置/种子/Git/数据/显存 | 起始提交 `0633592`，`results/c_formal/`；数据指纹与 manifest SHA 在有效配置；资源在 metrics 和采样报告 |
| 暂停、恢复及完整 checkpoint | 第 9、15 轮按用户指令安全停止后恢复；模拟 epoch 恢复逐值一致；本地 last 包含 optimizer/scaler/history，十个 checkpoint 审计通过 |
| 主指标、四类 Dice、mIoU 与含误报的尺度指标 | `results/c_formal/final_results.json`；协议明确 ignore、空目标、完整并集与跨尺度匹配；独立 6020 图复核逐项一致 |
| 类别/尺度失败案例与负结果 | `c_failure_analysis.md`；五组固定 32 图派生指标归档；面板保存在本地；C4 没有超过 C3 如实记录 |
| 耗时、显存、采样开销 | `results/c_stage/results.json`、`sampling_report.json`；区分墙钟中断、启动准备和孤立索引抽样成本 |
| 历史可比性不确定，不伪造元数据 | 历史 CSV SHA-256 不变；来源说明与阶段报告分别列历史、短、正式；不作严格 Baseline 收益或真实域收益声明 |
| 推荐/淘汰、A/B 接口、下一问题 | `c_stage_report.md`、`c_integration.md`；候选 C3，暂不默认 C1/C4，保留 C2；下一轮优先严格预算匹配的多种子对照 |
| 不提交数据、权重和凭据 | .gitignore 与 Git 跟踪清单核查；只归档配置、环境、派生指标和哈希；不合并 main 或 PR |

独立验证与本地 checkpoint 审计均使用真实保存文件执行，未根据计划或文件名推断完成。用户后来更正误发的 DeepLabV3+ 截图，最终以 U-Net Baseline 的 Private 0.57960/Public 0.51605 与 C3 比较，真实域负结果已更新；旧运行环境及截图提交与历史 CSV 的 checkpoint 对应关系仍未直接核验。测试和 checkpoint 核验入口见 `c_stage_report.md`。

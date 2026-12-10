# 成员 C 阶段报告

本轮完成类别不平衡与尺度增强的实现、数据诊断、四个五轮候选实验和一个四十轮正式实验。合成初筛选择 C3 进入正式训练，但用户补充的真实域评分低于 U-Net Baseline；当前结论是 **本次 C3 为真实域负结果，暂不默认采用或叠加组合**。代码与合成候选排名仍保留，不作为涨分证据。

补充结论：用户更正 Baseline 截图后，C3 的实际提交低于统一 U-Net Baseline，应保留为负结果，不默认推进 C3 组合实验。合成初筛的推荐已被这项真实域负结果更新；先核对 Baseline 权重及推理流程，不能再用“架构不同”解释差距。

后续资产核验已完成：原 E01_unet 权重重评 Dice=0.96133082，原提交与重建预测像素一致率 99.9837%；C3 与原提交有约 22.50% 像素类别变化。兼容副本权重及 CPU 前向逐值不变，未重新训练。最新对照证据与结论见 [Baseline/C3 核验报告](baseline_c3_audit.md)，下文“待取得权重/待核对推理”的步骤状态由该报告更新。

## 研究设置与证据边界

统一模型为随机初始化的 ResNet34-U-Net，24,436,804 个参数，复用公共 Dataset、训练和评价实现。Other/Buildings/Water/Trees 为 0/1/2/3，ignore_index=255；C 实验中 A/B 全部关闭。模型构造明确使用 `encoder_weights=None`。全部候选使用 seed 42、512×512、batch 8、AMP、AdamW、学习率 3e-4、weight decay 1e-4、workers 0。训练/验证分别为 24,080/6,020 张；验证不采样。短实验各五轮、warmup 1；正式实验四十轮、warmup 3，从新的随机初始化开始。

用户于 2026-12-10 确认 Baseline 使用默认公共配置，并更正误发的 DeepLabV3+ 截图，最终以 `submission.csv` 的 0.57960/0.51605 作为统一 U-Net Baseline 结果。原始 defaults 不单独选择模型，U-Net 身份来自用户对项目 Baseline 的确认。C3 与该 Baseline 架构一致，主要研究差异是采样方式，另有 workers 4→0；本轮没有重跑 Baseline，历史权重和推理流程尚未直接对齐核验，详见 [来源说明](results/README.md)。

## 用户补充的 Kaggle 实测结果

| 提交 | Private | Public |
|---|---:|---:|
| 用户更正后的 U-Net Baseline，submission.csv | 0.57960 | 0.51605 |
| 本次 C3_scale_epoch40_submission.csv | 0.49337 | 0.43494 |
| 本次减去 Baseline | -0.08623 | -0.08111 |

这是真实域负结果。本次 C3 训练得到的模型在两个测试划分上均低于用户确认的 U-Net Baseline，不能称为优化成功。合成验证的高 Dice 没有转化为更高的 Kaggle 分数。架构不同的旧解释已撤回；在直接对齐历史 checkpoint、预处理与推理流程之前，也不能把全部降幅精确归因于采样。下一步优先核对已有 Baseline 权重与同一预测流程，不自动新增训练或反复调 Kaggle 测试集。来源为用户更正后的评分截图，见 `docs/results/kaggle_comparison.json`。

主指标是全验证集混淆矩阵计算的四类 Macro Global Dice，非逐图 Dice 的均值。完整参数、四类指标和环境见 [机器可读汇总](results/c_stage/results.json)，方法及区域指标定义见 [实验协议](c_protocol.md)。

## 数据诊断与方法

训练像素比例依次为 41.13%、27.55%、1.51%、29.81%；仅 Water 没有出现在全部图像中，出现于 10,185 张。旧出现频率采样器不是均匀采样，概率最大/最小约 1.79；其区分能力主要来自是否含水体，不能描述图内比例与区域尺度。完整像素数、每图缓存、连通区域和复现命令见 [数据诊断](c_data_diagnosis.md)。

区域定义为八邻域语义连通区域，不是物体实例。原始 Q25 为单像素，因此预先将低于 16/512² 的归一化面积单列 micro；其他区域按训练 Q25/Q75 划 small/medium/large。Other 不进入小区域采样依据。缓存绑定训练清单、标签内容 SHA-256、配置与实现摘要；本轮指纹为 `474c395a43e94fec83d756b237d88f21ae6e117aff2a5e9b77d463365c8a34ba`。

- C1：逆平方根频率 CE 权重，相对比值上限 3，归一化使训练像素分布下权重期望为 1。有效权重为 `[0.87456, 1.06857, 2.62369, 1.02732]`。CE 仍除以有效像素数，Dice 不变。
- C2：前景类别图内像素占比相对全局占比归一化，图像得分截断后与均匀分布等权混合。不开 Weighted CE。
- C3：依据训练标签内 small Buildings/Water/Trees 区域数量，取 log1p 并按类别均值归一化，截断后与均匀分布等权混合。使用区域引导的图像级采样，保留公共同步几何增强，不新增裁剪，也不保证采样目标在随机裁剪后一定保留。
- C4：类别与尺度采样分布等权混合，再保留约定的均匀分支。联合模块在 C2/C3 完成后运行；本轮没有搜索额外混合系数，也不作原创性声明。

所有采样每轮仍抽取 24,080 张图像，优化步数与尺寸保持一致。概率截断控制倾斜程度，但有放回采样不能保证每图重复次数存在硬上限。无区域得分时回退均匀分布；无标签图像不作为有效采样对象。关闭全部 C 开关时保持原 Baseline 行为，模拟测试检查前向输出逐值一致。

## 实验结果

| 记录 | 预算 | Macro Global Dice | mIoU | Small-region F1 |
|---|---:|---:|---:|---:|
| 历史 Baseline，用户确认默认配置 | 40 轮 | 0.96133057 | 0.92621397 | 未记录 |
| C1 Weighted CE | 5 轮 | 0.93439149 | 0.87800462 | 0.62944263 |
| C2 类别采样 | 5 轮 | 0.93665920 | 0.88195520 | 0.64048200 |
| C3 尺度采样 | 5 轮 | 0.93743201 | 0.88332722 | 0.64660175 |
| C4 CSAS | 5 轮 | 0.93659917 | 0.88189208 | 0.64483630 |
| C3 正式实验，最佳第 40 轮 | 40 轮 | **0.96217191** | **0.92777407** | **0.82255183** |

C3 五轮排名最高，但相对 C2 Dice 差仅 0.00077，低于预设 0.001 工程阈值，不构成明确或显著优势。本轮按排名选一个候选正式训练，未扩大实验数量。C4 没有带来超过 C3 的收益，暂不默认采用联合采样；C1 排名最低，暂不采用；C2 保留为后续多种子复核的简单候选。短实验原始记录见 [筛选报告](results/c_short/README.md)。

| 方法 | Other Dice | Buildings Dice | Water Dice | Trees Dice |
|---|---:|---:|---:|---:|
| C1 五轮 | 0.90838 | 0.94537 | 0.97215 | 0.91167 |
| C2 五轮 | 0.91174 | 0.94784 | 0.97318 | 0.91388 |
| C3 五轮 | 0.91292 | 0.94912 | 0.97372 | 0.91397 |
| C4 五轮 | 0.91156 | 0.94836 | 0.97364 | 0.91283 |
| C3 正式 | **0.94620** | **0.97448** | **0.98731** | **0.94070** |

正式模型 small F1 分别为 Buildings 0.83354、Water 0.85536、Trees 0.77876。它使用完整区域 IoU>=0.5 的同类一对一匹配，包含预测误报；无真值但出现预测时计错误，全部忽略像素不参与。该指标是尺度区域诊断 F1，不是只统计真值内部像素的 IoU。micro F1 仅为 0.02960/0.02771/0.02420，碎片化极小区域仍是弱项。

正式模型最后五轮（35→40）的 Dice 增量约 0.000161，主指标进入平台附近。小尺度 F1 有波动，最佳主指标和最佳专项指标并不总在同一轮，模型选择始终遵守主指标规则。四十轮结果高于五轮结果包含训练预算及学习率计划变化，不能归因于新的方法因素；历史 CSV 与正式结果也不能构成严格收益证明。

## 采样效果与资源

实际抽样日志记录增强前的曝光量。C3 正式实验中，Water 像素占比由原始 1.5123% 变为逐轮平均 1.7620%；Buildings/Water/Trees 的 small 区域平均曝光数量分别约为原始遍历的 1.106/1.799/1.076 倍。每轮独立样本覆盖率 60.735%–61.478%，四十轮中单图单轮最大重复 11 次。重复与覆盖下降是有放回采样的成本，不能用曝光量变化直接证明预测提升。C1 不启用加权采样，没有同类逐轮抽样日志，不能把它登记成缺失成绩或模拟抽样。

四个短实验记录耗时约 1.68/1.59/1.64/1.63 小时；正式实验逐轮计时合计约 17.32 小时、中位数每轮 1308 秒。期间暂停/宿主停顿影响过轮内墙钟计时，最长一轮约 12,924 秒，合计不等于纯 GPU 计算时间，也不含所有暂停后等待。不同轮的外部负载变化不能当作方法加速证据。显存峰值 allocated 约 2168.25 MiB，适合本机 8GB；它不含驱动及其他进程占用。

最后一次正式恢复的启动准备约 116.12 秒，包含标签指纹核验、缓存访问与采样准备，并非每轮成本。训练结束后单线程 CPU 隔离测量：读取已有 per-image JSON 2.145 秒，C3 概率计算 0.400 秒，20 次各抽取 24,080 个索引的中位数 0.00124 秒、最大 0.00187 秒。这不含图像 IO、增强、曝光日志序列化或模型运行，不应冒充完整训练吞吐。原始数据见 [采样报告](results/c_stage/sampling_report.json)。

## 验证、失败案例与可复现交付

最终 20 项测试通过（79.81 秒），覆盖缓存失效与训练集边界、权重定义、采样退化和回退、误报/忽略标签、C1–C4 Forward/Backward、公共流程与完整 epoch 断点恢复。独立载入第 40 轮最佳权重，重算全部 6,020 张验证图像，除未请求的 loss 外所有评价字段与训练记录逐项一致。五次实验十个 checkpoint 的配置、epoch、模型有限值均核验通过，last checkpoint 包含 optimizer/scaler/history；哈希见 [checkpoint 审计](results/c_stage/checkpoint_audit.json)。

错误案例使用固定 32 图验证子集，记录逐图分数和七类面板。正式模型仍存在小建筑边缘错误、小树木区域匹配失败，以及主体水体正确但附带小水体误报的情况；详见 [案例分析](c_failure_analysis.md)。报告保留负结果，不根据少数成功图断言整体改进。

正式实验起始及恢复的代码提交为 `0633592`，工作区干净；训练完成时 `final_results.json` 记录的 HEAD 为 `4f1adcd`。中间提交只增加文档和报告脚本，`datasets/models/losses/metrics/experiments/configs` 的训练实现未变化。两种 Git 字段的时间含义不同，均保留原始记录，不改写历史元数据。

完整 checkpoint 保留在本地 `outputs/c_stage_20261209/`；仅代码、YAML、汇总、环境和派生指标归档进 Git，数据与权重不上传。工作在 `feature/class-scale`，不合并 main，不自动合并 PR。最终复现入口：

```bash
# 汇总已有实验，不重新训练。
python -m scripts.summarize_c --root outputs/c_stage_20261209 --output logs/c_stage_status
python -m scripts.report_c_sampling --root outputs/c_stage_20261209 --output logs/c_sampling_report.json --records logs/c_train_statistics_v2_per_image.json
python -m scripts.audit_c_results --root outputs/c_stage_20261209 --output logs/c_checkpoint_audit.json
python -m experiments.evaluate --checkpoint outputs/c_stage_20261209/C3_scale_formal/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --workers 0 --output logs/c_verified_evaluation.json
python -m scripts.error_analysis --checkpoint outputs/c_stage_20261209/C3_scale_formal/best_checkpoint.pth --data-root ../data/syntheworld --limit 32 --device cuda --output outputs/c_formal_errors_reproduced
python -m pytest -q
```

每次错误分析使用新的输出目录。Windows 下 Python 可替换为 `..\.venv\Scripts\python.exe`；Ubuntu 应新建环境安装相应依赖，不能复制 Windows venv。需要重新复现实验时使用各独立 YAML 和新的 `--output`；本阶段已经用满四个短实验和一个正式实验，不再自动启动训练。

与 A/B 的接口、开关和协作说明见 [C 集成文档](c_integration.md)。**下一轮最值得验证的问题：在配置与预算严格匹配、初始化可追溯的对照下，C3 的小尺度表现能否跨随机种子复现？** 先取得这一证据，再考虑 A/B 组合或独立真实验证；历史 CSV 和当前单种子结果无法替代该对照。

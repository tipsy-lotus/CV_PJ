# ABC2 实验记录

ABC2 就是 ABC1 + EMA。两次训练均使用 seed 42、随机初始化的 ResNet34 U-Net、相同的 AB 增强和 C8 尺度一致性。ABC2 在 AdamW 成功更新后平滑模型参数和浮点缓冲区，第一次直接复制，此后衰减系数为 0.999。AMP 跳过的优化步不计入 EMA。训练使用在线模型，验证、最佳权重与定期快照使用 EMA；末轮恢复文件另存在线模型、优化器、AMP 和 EMA 步数。

## 复现

建议使用训练时的 Python 3.12。原模型使用 zip(strict=True)，要求 Python 3.10 及以上。请从仓库根目录执行。ABC1 的训练提交为 416df69，ABC2 为 8bddaf8。以 [环境记录](environment.json) 和 [运行配置](resolved.yaml) 为准，数据根目录已改为相对路径。数据准备见 [ABC1 说明](../../abc_fusion.md)。VAL100 仅用于评价。两个目录均需在本机提供。

~~~bash
export DATA=../data/syntheworld
export VAL=../VAL100
python -m pytest -q tests/test_abc.py
python check_ema.py
python -m experiments.train_v2 --config configs/ABC2.yaml --data-root "$DATA" --val100 "$VAL" --device cuda
~~~

ROCm 环境同样使用 cuda 设备参数。断点恢复时在训练命令后追加 --resume。复现对照组时将配置换成 configs/ABC1.yaml。可选的 python smoke_abc2.py 使用小样本并临时调整尺度增强以测试恢复，不能用作正式结果。

## 按 VAL100 选择的结果

S1 为 Other、Buildings 和 Trees 的全局 Dice 均值。VAL100 中没有水体正样本，合成验证集另记四类 Dice。每轮计算 S1，在 40 轮内取最大值。每 5 轮保留的 8 个检查点也分别提交，供回顾分析。

| 模型 | 轮次 | S1 | Kaggle Private | Kaggle Public |
|---|---:|---:|---:|---:|
| ABC1 | 16 | 0.69309 | 0.50303 | 0.49305 |
| ABC2 | 14 | 0.72161 | 0.60817 | 0.57240 |

在各自 9 份提交中，ABC1 的最高 Private 为第 35 轮 0.58140，ABC2 为第 14 轮 0.60817。两者相差 0.02677。这是事后统计。相同的 S1 选择规则在 ABC1 上漏掉了更好的检查点。单个种子不足以证明 EMA 带来稳定提升。

| 实验 | 40 轮日志 | 9 次提交及编号 |
|---|---|---|
| ABC1 | [训练指标](ABC1_metrics.csv) | [分数](ABC1_scores.csv) |
| ABC2 | [训练指标](ABC2_metrics.csv) | [分数](ABC2_scores.csv) |

[最佳权重摘要及复验](final_results.json) 中的 SHA256 对应训练时保存的最佳文件。此仓库不含模型权重、原始数据或测试预测。

## ABC2 的验证与测试相关性

![三项分数与两两相关性](ABC2_relationships.png)

9 个检查点中，S1 与 Private 的 Pearson 相关系数为 0.7269，Spearman 为 0.7833。只看第 15 至 40 轮的 6 个定期快照，Pearson 为 0.9818。后者是事后敏感性分析。检查点来自同一训练过程，彼此相关，且第 14 轮是按 S1 额外选入的。不能据此认定其他模型应排除早期轮次。

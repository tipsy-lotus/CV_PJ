# ABC1 实验说明

## 研究问题

在 AB 的外观增强和边界监督保持一致时，增加跨尺度一致性约束，能否提高原图尺寸上的三类 Dice，并减轻建筑分数的逐轮波动？

本分支以 [AB 提交 ed01dd3](https://github.com/tipsy-lotus/CV_PJ/commit/ed01dd31205a2d8b872901694845c75d76d4afc4) 为起点。ABC1 训练一个共享参数的 ResNet34 U-Net，随机初始化，24,437,333 个参数。它不依赖已训练的 AB、C8 权重。两组都不使用 EMA、额外全局换色、推理增强或后处理。

| 组别 | 配置 | 唯一方法差异 | 默认输出目录 |
|---|---|---|---|
| AB 对照 | [AB_control.yaml](../configs/AB_control.yaml) | 关闭跨尺度 KL | `outputs/AB_control_s42` |
| ABC1 | [ABC1.yaml](../configs/ABC1.yaml) | 开启跨尺度 KL | `outputs/ABC1_AB_C8_s42` |

两个配置均叠加在 [defaults.yaml](../configs/defaults.yaml) 上。固定 seed 42、512×512 输入、batch 8、40 轮、AdamW、学习率峰值 0.0003、权重衰减 0.0001、3 轮学习率预热和余弦衰减。使用相同的训练集、验证集和选轮规则。

## 联合训练

1. **A，外观增强。** 训练图像经过原 AB 几何增强和 ColorJitter。每批以 0.5 概率在批内不同训练样本之间混合傅里叶幅度，保留原相位，混合权重上限为 0.3。
2. **B，边界信息。** 编码器浅层特征产生边界提示，调制跳连特征。512 主视图执行像素交叉熵、Dice 损失和边界辅助监督。
3. **C，跨尺度一致性。** 直接将同一份已增强图像缩至 384。主分割预测停止梯度，辅助视图的分割 logits 双线性插值回 512。在标签一致的 5×5 邻域计算 KL，跳过类别边界及含忽略标签 255 的邻域。辅助前向使用批统计，避免第二次更新 BN 运行统计。只有主视图监督边界头。

总损失为 `CE + DiceLoss + 0.1 × BoundaryBCE + λ × KL(P512 || P384↑)`。第 1–3 轮 λ 为零，第 4–6 轮线性增至 0.1，之后保持 0.1。预热后每批独立以 25% 概率触发辅助前向，未触发时 KL 项为零。两次反向累积后只更新一次参数。私有随机数发生器按种子和轮次初始化，避免改变 AB 的增强抽样。推理关闭辅助视图和边界头，计算开销与原 AB 单次推理相同。

实现见 [共享训练步骤](../experiments/train.py)、[尺度与采样](../experiments/scale_consistency.py)、[掩码和 KL](../losses/scale_consistency.py) 及 [双验证训练入口](../experiments/train_v2.py)。

## 环境和数据

从仓库根目录执行。建议使用 Python 3.11 或更高版本与匹配设备的 PyTorch 和 torchvision。下列相对路径仅为目录布局示例，可传入绝对路径。

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_abc.py
```

| 参数 | 内容 |
|---|---|
| `--data-root` | SyntheWorld 目录，含原始 `pairs.csv` 及清单引用的文件。训练 24,080 张，验证 6,020 张 |
| `--val100` | 2026-12-16 版 VAL100 目录，含 `counts.csv`、`images/` 和 `masks/<id>_mask.png`，必须保留前导零 |

训练入口校验 [SyntheWorld 清单哈希](../experiments/selection.py) 和 [VAL100 清单、图像、标签哈希](../experiments/real_validation.py)。需保留原清单字节和换行。发现不符时先检查数据版本和路径。数据、标签、权重和凭据均不随分支提供。只有合成训练划分参与梯度、BN 更新和傅里叶混合。两套验证数据仅做冻结评估。比赛测试图只在模型和规则确定后用于最终预测与格式检查。

## 开始和恢复

只跑一次时使用第一条。第二条可独立重跑同口径的 AB 对照。

```bash
python -m experiments.train_v2 --config configs/ABC1.yaml --data-root ../data/syntheworld --val100 ../exports/VAL100_team_check_20261216/VAL100 --device cuda
python -m experiments.train_v2 --config configs/AB_control.yaml --data-root ../data/syntheworld --val100 ../exports/VAL100_team_check_20261216/VAL100 --device cuda
```

初次短跑可在命令后加 `--stop-after-epoch 6` 以覆盖预热和 KL 生效阶段。恢复时移除该参数，使用原命令并加 `--resume`，保持配置、路径、输出目录和 AMP 模式相同。训练不自动覆盖旧目录，若要单独重复实验，传入新的 `--output`。长任务建议将控制台保存到日志文件。

## 指标与选轮

两套验证集均先汇总有效像素的混淆矩阵，再按类别计算 `2TP / (2TP + FP + FN)`。忽略 255。VAL100 以 batch 4 前向，将 FP32 logits 双线性插值到原图，固定 `align_corners=False`，再取 argmax。保留四类预测。O、B、T 为 VAL100 的 Other、建筑和树木 Dice，S 为完整合成验证集四类宏 Dice。

| 名称 | 公式 | 用途 |
|---|---|---|
| S1 | (O + B + T) / 3 | 唯一选轮依据 |
| S2 | 0.4 O + 0.2 B + 0.4 T | 观察降低建筑权重后的差异 |
| S3 | 0.8 S1 + 0.2 S | 观察纳入合成验证集后的差异 |

比较第 1–40 轮未舍入的 S1，完全同分取最早轮。辅助指标不打破平局，不参与训练损失或调权。VAL100 无水体正标注，记录水体预测像素数和合成水体 Dice。VAL100 同时用于选轮，不能当作独立盲测集。旧 AB 日志在 512 网格评估，原图复评可能改变排序。比较两组时建议重跑 AB 对照，并列出相同整五轮快照的变化。

| 文件 | 内容 |
|---|---|
| `config.yaml`、`environment.json` | 解析后的配置、数据指纹、代码版本和设备信息 |
| `metrics.csv` | 每轮 S1/S2/S3、各类 Dice。ABC1 另有触发批数、KL 权重和按整轮样本平均的加权 KL |
| `last_checkpoint.pth` | 恢复模型、优化器、AMP 和历史 |
| `epoch_checkpoints/epoch_005.pth` 至 `epoch_040.pth` | 每五轮保存，共八份 |
| `best_val100.pth` | 当前 S1 最优权重，完整训练及复核通过后用于正式报告 |
| `final_results.json` | 选中轮次、对应三项分数、辅助峰值、权重 SHA-256 和复评 S1 |

## 核验

训练结束会重新加载主选权重，核对轮次和配置，在 VAL100 上复评，要求 S1 绝对差小于 0.0001。异常时保留原记录并排查，不能改用其他轮次。第一条命令只读完整日志。第二条重新评估两套验证集，输出 `evaluation.json`，可与正式报告的哈希和三项分数核对。

```bash
python -m experiments.selection outputs/ABC1_AB_C8_s42/metrics.csv
python -m experiments.evaluate --checkpoint outputs/ABC1_AB_C8_s42/best_val100.pth --data-root ../data/syntheworld --val100 ../exports/VAL100_team_check_20261216/VAL100 --device cuda
```

**仅工程验证。** 已检查双尺度前后向、BN 更新、教师分支停止梯度、边界和忽略区域、模拟数据上的续训及选轮。尚未完成 ABC1 正式训练，不据此宣称分数提升。

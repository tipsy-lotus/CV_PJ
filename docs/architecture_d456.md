# D4、D5、D6 架构实验

沿用 [D1–D3](architecture.md) 的训练、验证、预测和恢复接口。所有模型从随机初始化开始，无需安装新依赖。配置只改变模型和实验名，继承 [defaults.yaml](../configs/defaults.yaml) 中的 512 输入、batch 8、40 轮、seed 42、AdamW 和 CE + Dice。训练只使用 SyntheWorld train，validation 只做验证与模型选择。禁止用 Kaggle 测试数据训练、统计、适配或调参。

| 配置 | 模型 | 参数量 | 默认目录（相对于 outputs） |
|---|---|---:|---|
| [D4](../configs/architecture/D4.yaml) | HRNetV2-W18，Other 四原型 | 9,597,716 | `D4_hrnet_w18_multi_prototype` |
| [D4_single](../configs/architecture/D4_single.yaml) | HRNetV2-W18，每类单原型 | 9,597,332 | `D4_single_hrnet_w18_single_prototype` |
| [D5](../configs/architecture/D5.yaml) | SegNeXt-T | 4,225,892 | `D5_segnext_t` |
| [D6](../configs/architecture/D6.yaml) | SegFormer-B1 | 13,678,276 | `D6_segformer_b1` |

## 运行

从 CV_PJ 仓库根目录用 PowerShell 执行。每行可独立运行，按需选择。中断后在相同命令后加 `--resume`。重新开始一组实验时用 `--output` 指定新目录。

```powershell
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D4.yaml --data-root ../data/syntheworld --device cuda
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D5.yaml --data-root ../data/syntheworld --device cuda
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D6.yaml --data-root ../data/syntheworld --device cuda
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D4_single.yaml --data-root ../data/syntheworld --device cuda
```

复评示例如下。其他模型替换检查点所在目录即可。

```powershell
& ..\.venv\Scripts\python.exe -m experiments.evaluate --checkpoint outputs/D4_hrnet_w18_multi_prototype/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --robust
```

## D4 的对照与诊断

[分类头](../models/hrnet.py) 将 D1 的 270 通道融合特征投影为 128 维单位向量，与可学习原型计算余弦相似度并乘以 16。Other 的四个分数按 log-mean-exp 聚合，其他三类各一个原型，最终仍输出四类 logits。灵感来自 [Rethinking Semantic Segmentation: A Prototype View](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhou_Rethinking_Semantic_Segmentation_A_Prototype_View_CVPR_2022_paper.pdf)，本实现直接通过梯度学习原型。

- D4_single 对比 D1，检验投影和余弦分类带来的变化。
- D4 对比 D4_single，检验增加三个 Other 原型的作用。同一种子下骨干、投影和四个公共原型的初始权重一致。
- 每轮在验证集中，将原型分数双线性插值到标签尺寸，只对真值为 Other 的像素统计分数最高的原型。各列 `other_prototype_*_hits` 写入 metrics.csv，除以各列之和得到使用比例。命中数集中在一个原型时应检查原型是否退化。它们不代表已知地表子类，统计不参与训练。

## D5 和 D6

[D5](../models/segnext.py) 采用 [SegNeXt-T](https://arxiv.org/abs/2209.08575) 的 MSCAN-T 编码器，四阶段深度为 3、3、5、2，使用 7、11、21 的条带卷积。[LightHam](https://github.com/Visual-Attention-Network/SegNeXt/blob/main/local_configs/segnext/tiny/segnext.tiny.512x512.ade.160k.py) 融合最后三层，使用秩 16 的非负矩阵分解。分解在 FP32 下逐图进行，训练 6 步，推理 7 步。训练时随机初始化分解基，推理时从检查点内的固定随机基开始。各图的临时分解结果在前向结束后丢弃，不跨图更新参数或缓存。

[D6](../models/__init__.py) 调用 SMP 0.5.0 的 [SegFormer](https://arxiv.org/abs/2105.15203)，使用 MiT-B1、256 通道解码器及 `encoder_weights=None`。D5 与 D6 属于整网比较，参数规模、解码方式和计算开销都不同。

## 验证范围

在 RTX 4070 Laptop、PyTorch 2.5.1 上，用 512×512 随机输入、batch 8、AMP 完成每组至少 3 次 AdamW 参数更新和重复推理。D4、D4_single、D5、D6 的 PyTorch 峰值 allocated 分别约为 3003、3000、2669、4057 MiB。另用模拟数据检查 CPU 训练、中断恢复及最佳检查点重载。数值仅供资源估算，尚无正式训练成绩。

```powershell
$env:PYTHONUTF8 = "1"
& ..\.venv\Scripts\python.exe -m pytest -q
```

# D7–D11 架构实验

五个方向、六份配置，可独立训练。D8_skip4 是 D8 的附加对照。当前只完成工程验证，尚无正式训练成绩。

| 配置 | 改动 | 参数量 | GPU 峰值 MiB | 默认目录（位于 outputs 下） |
|---|---|---:|---:|---|
| [D7](../configs/architecture/D7.yaml) | ResNet34-U-Net 浅层 IBN | 24,436,804 | 2,149 | D7_resnet34_ibn |
| [D8](../configs/architecture/D8.yaml) | MSCAN-T + U-Net 逐级解码 | 6,115,684 | 3,197 | D8_mscan_t_progressive |
| [D8_skip4](../configs/architecture/D8_skip4.yaml) | D8 增加 1/4 尺度跳跃连接 | 6,117,732 | 3,205 | D8_skip4_mscan_t_progressive_skip4 |
| [D9](../configs/architecture/D9.yaml) | ResNet34-U-Net 金字塔池化 | 24,633,796 | 2,158 | D9_resnet34_pyramid |
| [D10](../configs/architecture/D10.yaml) | ResNet34-U-Net 梯度分支 | 24,471,764 | 2,311 | D10_resnet34_sobel |
| [D11](../configs/architecture/D11.yaml) | ResNet34-U-Net 距离图辅助监督 | 24,436,821 | 2,159 | D11_resnet34_shape |

## 训练与恢复

从 CV_PJ 根目录运行。PowerShell 示例使用本机 D5 的环境。原有的上级 .venv 也可运行。换环境做对照时请记录差异。每行训练命令独立执行，按需选取。

```powershell
$python = "..\.venv_bgsf_py314_cu126\Scripts\python.exe"
& $python -m experiments.train --config configs/architecture/D7.yaml --data-root ../data/syntheworld --device cuda
& $python -m experiments.train --config configs/architecture/D8.yaml --data-root ../data/syntheworld --device cuda
& $python -m experiments.train --config configs/architecture/D8_skip4.yaml --data-root ../data/syntheworld --device cuda
& $python -m experiments.train --config configs/architecture/D9.yaml --data-root ../data/syntheworld --device cuda
& $python -m experiments.train --config configs/architecture/D10.yaml --data-root ../data/syntheworld --device cuda
& $python -m experiments.train --config configs/architecture/D11.yaml --data-root ../data/syntheworld --device cuda
```

中断后在原命令末尾加 `--resume`，从最后一个完整 epoch 恢复。另开一次训练用新的 `--output`。复评时把下方路径换成对应目录。

```powershell
& $python -m experiments.evaluate --checkpoint outputs/D7_resnet34_ibn/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --robust
```

所有模型随机初始化，仅使用 SyntheWorld train 学习。验证集按完整 Macro Global Dice 选择检查点。测试集只在最终冻结推理使用，不做适配、统计拟合或调参。沿用 [默认配置](../configs/defaults.yaml) 的 seed 42、512 输入、batch 8、40 轮、AdamW、CE + Dice 和 ignore 255，关闭 A/B/C 开关。D11 单独增加辅助损失。

## 如何比较

[模型实现](../models/unet_variants.py) 和 [构建入口](../models/__init__.py) 共用现有训练与检查点格式。对照时尽可能使用相同环境、随机种子和运行预算。所有 D 组独立从零训练，不跨实验读取权重。

- **D7 对比原始 U-Net**。ResNet34 的 layer1、layer2 共 7 个残差块只替换第一个 BN。前半通道用带仿射参数的 IN，后半用 BN。其余归一化不变。用相同的验证样本检查颜色、对比度、模糊和尺度扰动。
- **D8 对比 D5**。保持 MSCAN-T 和 1/8、1/16、1/32 三层特征输入，使用五级 U-Net 解码块逐步恢复原图。D8 只使用 1/4 特征的空间尺寸，不向解码器传递该层像素特征。解码器容量和计算成本会随结构改变。**D8_skip4 对比 D8** 仅在第三级解码后加入 1×1 投影的 1/4 特征，参数增加 2,048。两组所有公共参数在同一种子下初始值相同。
- **D9 对比原始 U-Net**。将最深层特征分别池化到 1×1、2×2、4×4，经过卷积、GroupNorm 和 ReLU 后双线性插值、拼接和投影，再加回原特征。跳跃连接保持原样。
- **D10 对比原始 U-Net**。从输入图像亮度计算 Sobel 水平、垂直梯度和幅值，浅层 CNN 输出三个尺度的特征，分别投影后加到 1/2、1/4、1/8 跳跃连接。固定滤波器随检查点保存。可对照 Boundary F1、分类 Dice 与噪声扰动。
- **D11 对比原始 U-Net**。仅训练时从最后的解码特征预测单通道距离图。[监督目标](../losses/shape.py) 来自当前增强后的训练掩码。八邻域类别交界两侧距离为 0，按棋盘距离向区域内部逐像素增加，在 8 像素截断并归一到 [0,1]。半径内存在 255 标签时排除该像素的辅助损失。总损失为 CE + Dice + 0.1 × Smooth L1，辅助项对 sigmoid 输出计算，beta 为 0.1。metrics.csv 的 train_shape_loss 记录未加权辅助项，train_loss 包含加权辅助项，val_loss 仅含分割损失。推理仅输出四类 logits。

## 验证范围

上表为 RTX 4070 Laptop、PyTorch 2.11.0+cu126 下 8 张 512×512 随机输入、模拟标签、混合精度和 3 次 AdamW 更新的峰值 allocated 显存。完整训练和验证的显存需求可能不同。六份配置均在模拟数据上完成两轮 CPU 训练（第一轮后中断并恢复）、独立验证和非正方形原尺寸掩码导出。

```powershell
$env:PYTHONUTF8 = "1"
& ..\.venv\Scripts\python.exe -m pytest -q
```

[流程测试](../tests/test_architecture.py) 覆盖前向、反向、权重重载和配置约束。[结构测试](../tests/test_unet_variants.py) 核对共享参数、梯度方向、距离监督和无效像素屏蔽。

# D1、D2、D3 架构实验

后续实验见 [D4、D5、D6](architecture_d456.md)。

三组实验共享 [模型实现](../models/hrnet.py)，各自有独立配置、输出目录和检查点。代码已完成工程验证，尚无正式训练结果。

| 实验 | 配置 | 中间交换 | 浅层归一化 | 参数量 | 默认输出目录 |
|---|---|---|---|---:|---|
| D1 | [D1.yaml](../configs/architecture/D1.yaml) | 保留 | BN | 9,563,344 | `outputs/D1_hrnet_w18_standard` |
| D2 | [D2.yaml](../configs/architecture/D2.yaml) | 移除 | BN | 8,614,456 | `outputs/D2_hrnet_w18_no_exchange` |
| D3 | [D3.yaml](../configs/architecture/D3.yaml) | 保留 | IBN | 9,563,344 | `outputs/D3_hrnet_w18_shallow_ibn` |

## 如何运行

在仓库根目录运行，每行训练命令都可以单独执行。以下 PowerShell 示例使用项目上级的虚拟环境和数据目录。其他环境可把解释器改为 `python`。

```powershell
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D1.yaml --data-root ../data/syntheworld --device cuda
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D2.yaml --data-root ../data/syntheworld --device cuda
& ..\.venv\Scripts\python.exe -m experiments.train --config configs/architecture/D3.yaml --data-root ../data/syntheworld --device cuda
```

中断后在原命令末尾添加 `--resume`，从最后一个完整 epoch 继续。保持数据路径、配置及 AMP 模式一致。另做实验时用 `--output` 指定新目录。以下示例在合成验证集上复评 D1，D2、D3 换用表中相应目录。

```powershell
& ..\.venv\Scripts\python.exe -m experiments.evaluate --checkpoint outputs/D1_hrnet_w18_standard/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --robust
```

## 对照设计

- **D1** 使用 timm 的 `hrnet_w18`，设置 `pretrained=False`。取步长 4、8、16、32 的原生特征，通道数依次为 18、36、72、144。对齐至 1/4 尺度后拼接，用 1×1 卷积将 270 通道映射为四类 logits，双线性插值恢复输入尺寸。参考 [HRNet](https://arxiv.org/abs/1908.07919)。
- **D2 对比 D1**。移除 stage2、stage3、stage4 中全部 8 个多分辨率模块的交换层，保留分支内部残差块、新分支的下采样和最终多尺度拼接。参数量同步减少 948,888，解读差异时需考虑容量变化。
- **D3 对比 D1**。将 layer1 的 4 个瓶颈块和 stage2 两路共 8 个残差块的首个 BN 改为 IBN。前半通道用带仿射参数的 IN，后半通道用 BN。输入卷积、过渡层、交换层和后续阶段保持原样。参考 [IBN-Net](https://arxiv.org/abs/1807.09441)。

三组在同一种子下共享卷积的初始值一致。仅训练 SyntheWorld train，validation 用于评价和选择最佳 Macro Global Dice。不得利用 Kaggle 测试集训练、统计、适配或选择超参数。沿用 [默认配置](../configs/defaults.yaml) 的 seed 42、512×512、batch 8、40 轮、AdamW、CE + Dice、ignore 255，关闭所有 A/B/C 开关。

## 工程验证

```powershell
$env:PYTHONUTF8 = "1"
& ..\.venv\Scripts\python.exe -m pytest -q
```

[结构测试](../tests/test_hrnet.py) 检查结构差异、共享卷积初始化和配置约束。[训练流程测试](../tests/test_architecture.py) 检查所有可训练参数的有限梯度和检查点重载。另用模拟数据逐组完成两轮 CPU 训练，在第 1 轮后停止并恢复。

在 RTX 4070 Laptop、PyTorch 2.5.1、timm 1.0.30 上，用 8 张 512×512 随机输入和模拟标签执行 AMP 训练。各组均完成至少 3 次 AdamW 更新，并通过单图推理检查。D1、D2、D3 的 PyTorch 峰值 allocated 分别约 2835、2563、2835 MiB。初始 GradScaler 自动下调时会跳过部分更新。该测量不包含完整训练和验证开销。

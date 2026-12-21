# Aerial Segmentation Research

## ABC2 联合训练与 EMA

[复现命令、成绩与分析](docs/results/abc2/README.md) · [ABC2 配置](configs/ABC2.yaml) · [完整训练记录](docs/results/abc2/ABC2_metrics.csv)

按 VAL100 S1 选中第 14 轮，Kaggle Private 0.60817，Public 0.57240。此分支保留实际训练版本，基于 ABC1 提交 416df69。

## ABC1 联合训练

本分支从 `experiment/domain-boundary` 的 `ed01dd3` 出发，在 AB 的外观增强和边界监督上加入 C8 跨尺度一致性。推理仍为单模型单次前向。训练结果见上方实验记录。

* [ABC1 配置](configs/ABC1.yaml) · [AB 对照配置](configs/AB_control.yaml) · [数据要求、原理、续训、复评及测试](docs/abc_fusion.md)
* 两组均使用 `experiments.train_v2`。下方原有 `experiments.train` 命令仅供其他实验使用。训练从随机初始化开始。

从仓库根目录运行，按实际位置替换两个数据目录。

```bash
python -m experiments.train_v2 --config configs/ABC1.yaml --data-root ../data/syntheworld --val100 ../exports/VAL100_team_check_20261216/VAL100 --device cuda
```

主选权重为 `outputs/ABC1_AB_C8_s42/best_val100.pth`。S1 唯一决定轮次，S2 和 S3 仅用于诊断。

SyntheWorld → real aerial imagery 的四分类语义分割研究仓库。统一基线为 **SMP 0.5.0 ResNet34–U-Net，随机初始化**，不使用预训练权重。代码从小组已有 `pj.zip` 基线模块化迁移；原数据和 UNetFormer 实验仍保留在上级目录，未导入本仓库。

## D1–D11 架构实验

见 [HRNetV2-W18 实验说明与独立运行命令](docs/architecture.md)。D1 使用标准多尺度交换，D2 去除中间交换，D3 在 D1 浅层加入 IBN。三组均从零训练，默认基线保持不变。

[D4、D5、D6 的配置与运行命令](docs/architecture_d456.md) 分别对应 HRNet 多原型分类头、SegNeXt-T 和 SegFormer-B1。另附 D4_single 单原型对照。所有模型均随机初始化。

[D7–D11 的配置与运行命令](docs/architecture_d7_d11.md) 包括浅层 IBN、MSCAN-T 逐级解码、金字塔池化、Sobel 梯度分支和形状辅助监督。D8_skip4 独立检验 1/4 尺度跳跃连接。

## 结构

已登记用户提供的 40 轮 Baseline 记录，见 [已有结果及来源说明](docs/results/README.md)。本次只搭建与测试工程，没有重跑真实数据 Baseline。工程验证见 [验证记录](docs/validation.md)。

```text
configs/       公共默认配置、baseline、本地资源配置、A/B/C 组合
datasets/      数据读取、几何/颜色增强、训练集采样
models/        ResNet34-U-Net、MixStyle、边界辅助头
losses/        CE+Dice、加权 CE、边界 BCE
metrics/       全局 Dice、IoU、Boundary F1
experiments/   train/evaluate/predict、恢复训练、鲁棒性评测
scripts/       下载、数据分布统计、模拟数据、Kaggle RLE 导出
tests/         模型等价性、前反向、检查点、指标、忽略标签
docs/          实验规范、模块接口、研究计划、迁移核查
checkpoints/   可选权重存储（忽略）
logs/          可选分析结果（忽略）
outputs/       每次实验的统一日志和权重目录（忽略）
```

## 环境

Python 3.9+，建议团队固定同一环境。本机已存在上级 `.venv`，复用 GPU PyTorch 2.5.1/CUDA 12.1。以下命令均从本仓库根目录执行；本机可将 `python` 换成 `..\.venv\Scripts\python.exe`。

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest -q
```

PyTorch 与 torchvision 须使用兼容版本；本机已验证的组合为 2.5.1/0.20.1。GPU 环境不要在不了解 wheel 来源时替换成 CPU 包。

## FOSMix

在仓库根目录运行，按实际位置调整数据路径。三次分割前向和一个掩码网络会增加显存开销，建议先用 batch size 2 检查显存。

```bash
python -m experiments.train --config configs/ablations/A_fosmix.yaml --data-root data/syntheworld --device cuda --batch-size 2
```

参考 [FOSMix 作者实现](https://github.com/Reo-I/FOSMix)。仅从训练批次选取不同参考图，按 RGB 通道对二维正交 DCT 系数做秩匹配。Full Mix 使用匹配结果，Optimal Mix 用图像生成的掩码逐频率保留源系数。Optimal Mix 分支旋转 90° 后送入分割网络，输出旋回。三个分支各自计算 CE + Dice 并求和，掩码损失为均值与带保护项的方差倒数的加权和。两个混合分支之间的有效像素 logits L1 一致性仅更新分割网络。训练总损失与单分支实验量级不同。

本项目使用随机初始化的 ResNet18 U-Net 掩码网络、批内配对和共享 AdamW 的独立参数组，不额外启用颜色增强。每轮验证与预测只用原分割网络。最新和每五轮的完整检查点含掩码网络，可用原命令加 `--resume` 从最新进度继续。最佳权重只含推理所需的分割网络及配置、轮次。

## 数据

将团队标注包的 `VAL100/` 放在仓库的 `data/` 下（含 `pairs.csv`、`images/`、`masks/`），也可在训练命令中指定 `--val100-root 路径`。默认目录不存在时会警告并仅做本地验证。显式指定的目录缺失时会报错。数据目录由 Git 忽略，换机器需另行复制。

每轮在本地验证后独立评测 VAL100，沿用本地验证分辨率、最近邻缩放标签和 255 忽略规则。结果写入 `metrics.csv` 的 `val100_*` 列。常规 Mean Dice 包含有预测或真值的类别，`val100_present_mean_dice` 仅对有真值的类别取平均。20261216 版标注待复核，水体真值为空。

本地 Mean Dice 决定 `best_checkpoint.pth`。启用 VAL100 时，`val100_present_mean_dice` 严格提升就另存 `best_val100_checkpoint.pth`，同分保留较早轮次。两者均可用于预测。`final_results.json` 记录 `best_val100_epoch`、`best_val100_present_mean_dice` 及本地最佳轮次的 `val100_at_local_best`。旧实验续训时只从有 VAL100 记录且仍有权重的轮次选取，历史缺失指标留空。

`pairs.csv` 必含 `id,split,image,mask`，图片和标签路径相对于 `--data-root`。沿用官方 train/val 划分：24,080/6,020 对。类别 ID：0 Other、1 Buildings、2 Water、3 Trees；255 忽略。图像输入 RGB `[0,1]`，标签最近邻缩放，几何增强同步。数据目录在仓库之外，通过参数指定：

```bash
python -m scripts.analyze_data --data-root ../data/syntheworld --output logs/train_statistics.json
```

统计仅访问训练集，包括像素占比及八邻域连通区域面积分位数。连通区域是语义区域，不等于物体实例。样本采样也仅计算训练集统计。

## A 方向训练集风格分析

在训练风格增强模型前，可以单独运行 RGB 外观统计。脚本从 `pairs.csv` 的 `train` 划分读取图像，统一转换为 RGB 并双线性缩放到 256×256。分析在 CPU 上运行，安装以下依赖即可。

```bash
python -m pip install -r requirements-domain.txt
python -m scripts.analyze_domain --data-root ../data/syntheworld
```

快速检查可追加 `--limit 200 --output logs/domain_smoke`。正式分析默认使用全部训练图像。可用 `--size`、`--clusters`、`--representatives`、`--seed` 调整分辨率、簇数、每簇示例数和抽样/聚类种子。比较不同数据子集时应使用相同的分析分辨率。

默认结果保存在 `logs/domain_analysis`。

| 结果 | 内容 |
| --- | --- |
| `01_color_distributions.png` | 逐图 RGB 均值与标准差、亮度与 HSV 饱和度、局部对比度与梯度，以及 RGB、亮度、饱和度的像素直方图 |
| `02_frequency_distributions.png` | 平均归一化 FFT 幅度谱、低频/中频/高频能量占比。频段边界为 0.10 和 0.25 cycles/pixel |
| `03_style_clusters.png` | 标准化外观特征上的 K-means 聚类，用二维 PCA 展示 |
| `04_cluster_representatives.png` | 每个簇中距聚类中心最近的训练图像 |
| `style_features.csv`、`style_histograms.npz` | 逐图特征、聚类和 PCA 坐标，以及按图像 ID 对齐的 32 档像素计数 |
| `summary.json` | 分析参数、训练清单哈希、特征的 5%、50%、95% 分位数、簇大小及代表图像 ID |

FFT 对亮度去均值并加 Hann 窗，使用幅度平方计算频段能量，排除直流分量。零频谱能量的图片保留在逐图统计里，频段占比记 0，频段箱线图仅使用有频谱能量的样本。簇表示合成训练集内部的潜在外观子群，Kaggle 真实航拍表现需要通过目标评测确认。

从已有的风格统计继续计算簇中心距离与类别构成：

```bash
python -m scripts.analyze_cluster_profiles
python -m scripts.analyze_cluster_profiles --data-root ../data/syntheworld
```

输出目录默认为 `outputs/cluster_profiles`。脚本使用原分析的 10 维特征，在风格 CSV 的全部记录上做标准化，再按保存的簇编号求中心和欧氏距离。两条命令均生成距离矩阵 CSV 和热力图。提供数据根目录时，脚本还按训练清单的图像 ID 匹配原分辨率 Mask，导出各簇类别像素数与百分比。百分比的分母为该簇所有有效像素，标签 255 单独计数。可用 `--features` 指向其他分析生成的 CSV。

## 训练与恢复

公共基线保留原设置：512×512、batch 8、40 epochs、AdamW 3e-4、warmup 3 epochs＋cosine、CE＋Dice、AMP、seed 42。

```bash
python -m experiments.train --config configs/baseline.yaml --data-root ../data/syntheworld --device cuda
```

8GB 显存建议先做 batch 2 的资源检查；这属于明确标记的本地配置，不能冒充 batch 8 的相同实验：

```bash
python -m experiments.train --config configs/local_8gb.yaml --data-root ../data/syntheworld --device cuda
python -m experiments.train --config configs/local_8gb.yaml --data-root ../data/syntheworld --device cuda --resume
```

每轮更新 `last_checkpoint.pth`，验证集 Mean Dice 提升时更新 `best_checkpoint.pth`。每 5 轮额外保存完整训练状态（`checkpoint_epoch_005.pth`、`checkpoint_epoch_010.pth` 等），可直接用于评估和预测。

恢复使用原输出目录的 `last_checkpoint.pth`，要求相同的有效配置与 AMP 模式，在完整 epoch 边界恢复。未完成的一轮重跑。默认每次实验目录必须不存在，以防覆盖；恢复时目录须存在。

保存 `config.yaml`、`environment.json`、`metrics.csv`、`train.log`、`last_checkpoint.pth`、`best_checkpoint.pth` 和完成后的 `final_results.json`。启动即记录 Git commit/dirty 状态、Python/PyTorch/CUDA/GPU；逐轮记录四类 Dice/IoU、Macro Global Dice、Boundary F1、耗时与峰值 CUDA allocated 显存。显存数值不含其他进程和驱动占用。

## 独立及组合实验

```bash
python -m experiments.train --config configs/ablations/A.yaml --data-root ../data/syntheworld --device cuda --batch-size 2 --workers 0
python -m experiments.train --config configs/ablations/ABC.yaml --data-root ../data/syntheworld --device cuda --batch-size 2 --workers 0
```

A 当前为 Color Jitter＋MixStyle；B 为边界辅助监督；C 为基于类别出现频率的样本采样。AB/AC/BC/ABC 均已配置。A 内部两项可使用 `A_color_jitter.yaml`、`A_mixstyle.yaml` 分别消融，组合模板不代表已证明有效。Weighted CE 已提供接口，需显式开启并提供仅从训练标签得到的四类权重。高级模块见 [模块状态](docs/modules.md)。

C2–C3 MixStyle 消融使用按训练图像 ID 对齐的 `logs/domain_analysis/style_features.csv`。两组沿用原训练集和 batch 抽样，只在同一个 batch 同时出现 C2、C3 时对两簇的样本应用 MixStyle。跨簇组只从对方簇挑供体，随机对照从 batch 中 C2、C3 样本里任选另一张。可以用 `--cluster-csv` 指定其他簇 CSV。

```bash
python -m experiments.train --config configs/ablations/A_mixstyle_c2_c3_cross.yaml --data-root data/syntheworld --device cuda
python -m experiments.train --config configs/ablations/A_mixstyle_c2_c3_random.yaml --data-root data/syntheworld --device cuda
```

## 评价与提交

批量实验可先打印统一预算下的命令，再按需执行。默认只列 A/B/C 及组合，不重跑已有 Baseline：

```bash
python -m scripts.run_ablations --data-root ../data/syntheworld --batch-size 2
# 确认运行安排后加 --execute；可用 --variants A B C 限定实验。
```

```bash
python -m experiments.evaluate --checkpoint outputs/baseline_unet_local8gb/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --workers 0 --robust
python -m experiments.predict --checkpoint outputs/baseline_unet_local8gb/best_checkpoint.pth --test-dir ../data/kaggle/archive/testing_images/Color_Images --output outputs/baseline_unet_local8gb/test_masks --device cuda
python -m scripts.submit_kaggle --masks outputs/baseline_unet_local8gb/test_masks --output outputs/baseline_unet_local8gb/submission.csv
```

有官方 sample submission 时追加 `--sample-submission` 校验 ID 与顺序。生成 CSV 不等于已经提交或获得评分。

## 模拟数据快速运行

```bash
python -m scripts.make_mock_data
python -m experiments.train --config configs/baseline.yaml --data-root .smoke/data --size 64 --epochs 1 --warmup-epochs 0 --batch-size 2 --workers 0 --device cpu --output .smoke/run
```

模拟数据指标仅检查工程流程，不能作为科研结果。真实全量训练需另行运行，仓库搭建不会自动启动耗时实验。

## 协作

远程仓库：[tipsy-lotus/CV_PJ](https://github.com/tipsy-lotus/CV_PJ)（公开）。分支：`main`、`feature/domain-generalization`、`feature/boundary-enhancement`、`feature/class-scale`。公共 Dataset/指标/训练接口的变更必须在 PR 中明确说明。PR 模板和 CPU 测试 CI 已提供。开发规则见 [CONTRIBUTING.md](CONTRIBUTING.md)。

```bash
git clone https://github.com/tipsy-lotus/CV_PJ.git
cd CV_PJ
# 按自己的研究方向选择分支，以下以成员 A 为例
git switch feature/domain-generalization
```

克隆后各成员需自行配置 Python 环境及数据路径；数据和模型权重不在 Git 仓库中。远程分支保护尚未配置。

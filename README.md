# Aerial Segmentation Research

SyntheWorld → real aerial imagery 的四分类语义分割研究仓库。统一基线为 **SMP 0.5.0 ResNet34–U-Net，随机初始化**，不使用预训练权重。代码从小组已有 `pj.zip` 基线模块化迁移；原数据和 UNetFormer 实验仍保留在上级目录，未导入本仓库。

## 结构

已登记用户提供的 40 轮 Baseline 记录，见 [已有结果及来源说明](docs/results/README.md)，没有重跑真实数据 Baseline。C 分支已完成四个候选五轮实验和一个四十轮正式实验，见 [C 阶段报告](docs/c_stage_report.md)。初始工程验证见 [验证记录](docs/validation.md)。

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

## 数据

`pairs.csv` 必含 `id,split,image,mask`，图片和标签路径相对于 `--data-root`。沿用官方 train/val 划分：24,080/6,020 对。类别 ID：0 Other、1 Buildings、2 Water、3 Trees；255 忽略。图像输入 RGB `[0,1]`，标签最近邻缩放，几何增强同步。数据目录在仓库之外，通过参数指定：

```bash
python -m scripts.analyze_data --data-root ../data/syntheworld --output logs/train_statistics.json
```

统计仅访问训练集，包括像素占比及八邻域连通区域面积分位数。连通区域是语义区域，不等于物体实例。样本采样也仅计算训练集统计。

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

恢复使用原输出目录的 `last_checkpoint.pth`，要求相同的有效配置与 AMP 模式，在完整 epoch 边界恢复。未完成的一轮重跑。默认每次实验目录必须不存在，以防覆盖；恢复时目录须存在。

保存 `config.yaml`、`environment.json`、`metrics.csv`、`train.log`、`last_checkpoint.pth`、`best_checkpoint.pth` 和完成后的 `final_results.json`。启动即记录 Git commit/dirty 状态、Python/PyTorch/CUDA/GPU；逐轮记录四类 Dice/IoU、Macro Global Dice、Boundary F1、耗时与峰值 CUDA allocated 显存。显存数值不含其他进程和驱动占用。

## 独立及组合实验

```bash
python -m experiments.train --config configs/ablations/A.yaml --data-root ../data/syntheworld --device cuda --batch-size 2 --workers 0
python -m experiments.train --config configs/ablations/ABC.yaml --data-root ../data/syntheworld --device cuda --batch-size 2 --workers 0
```

A 当前为 Color Jitter＋MixStyle；B 为边界辅助监督；C 为基于类别出现频率的样本采样。AB/AC/BC/ABC 均已配置。A 内部两项可使用 `A_color_jitter.yaml`、`A_mixstyle.yaml` 分别消融，组合模板不代表已证明有效。Weighted CE 已提供接口，需显式开启并提供仅从训练标签得到的四类权重。高级模块见 [模块状态](docs/modules.md)。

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

## C 方向研究记录

A/B/C跨域泛化的正式论文来源、可迁移模块与实验建议见 [文献调研](docs/abc_literature_review_20261211.md)，包括MixStyle、DSU、Gated-SCNN、DAFormer/HRDA及TPAMI扩展，并区分原论文结果与本项目待验证假设。

用户本地手动实验已准备 [C7视图缩小增强](docs/c7_local_manual_plan.md)：25%概率将当前视图缩小到0.7–0.9倍，保留既有Baseline裁剪、CE+Dice与网络，padding标签255。已完成模拟及训练标签几何检查，未启动正式训练；配置为 `configs/class_scale/C7_context_scale_local.yaml`。服务器C6继续原冻结配置，不自动切换到C7。

C1 Weighted CE、C2 类别采样、C3 尺度采样和 C4 CSAS 的独立配置位于 `configs/class_scale/`。旧的 `configs/ablations/C.yaml` 保留为类别出现频率采样兼容模板；新研究不应混用两个配置体系。方法定义见 [C 实验协议](docs/c_protocol.md)，数据诊断见 [训练数据报告](docs/c_data_diagnosis.md)，五轮筛选见 [短实验结果](docs/results/c_short/README.md)，组合接口见 [C 集成说明](docs/c_integration.md)。四十轮正式结果与限制见 [C 阶段报告](docs/c_stage_report.md)：合成验证 Macro Global Dice 0.96217191，尚无严格 Baseline 收益或真实域改善证据。

以下命令只汇总已有文件，不启动训练；未完成实验的最终分数标记为 pending：

```bash
python -m scripts.summarize_c --root outputs/c_stage_20261209 --output logs/c_stage_status
# 绘图额外需要 matplotlib，仅读取缓存摘要，不扫描标签。
python -m scripts.plot_c_diagnosis --output outputs/c_stage_20261209/data_figures
```

每项实验使用新目录；恢复现有实验使用相同配置与 `--resume`。8GB 本机已用 batch 8、AMP 通过真实批次检查，峰值 allocated 约 2.12 GiB；其他 GPU、实现或输入尺寸仍应先检查。历史 CSV 不包含完整配置，不能据此断言新方法优于或劣于历史 Baseline。

## 协作

远程仓库：[tipsy-lotus/CV_PJ](https://github.com/tipsy-lotus/CV_PJ)（公开）。分支：`main`、`feature/domain-generalization`、`feature/boundary-enhancement`、`feature/class-scale`。公共 Dataset/指标/训练接口的变更必须在 PR 中明确说明。PR 模板和 CPU 测试 CI 已提供。开发规则见 [CONTRIBUTING.md](CONTRIBUTING.md)。

```bash
git clone https://github.com/tipsy-lotus/CV_PJ.git
cd CV_PJ
# 按自己的研究方向选择分支，以下以成员 A 为例
git switch feature/domain-generalization
```

克隆后各成员需自行配置 Python 环境及数据路径；数据和模型权重不在 Git 仓库中。远程分支保护尚未配置。

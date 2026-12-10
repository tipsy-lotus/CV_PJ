# C 第二轮：C1b 温和加权 CE

用户于 2026-12-10 要求进入下一轮实验方案与启动命令。本轮安排一个候选、最多 40 轮，用户在已完成工程验证的 RX 7800 XT/ROCm 台式机运行。不追加短实验，不重跑 Baseline，不续训已完成的 C3，不自动开启多种子或 A/B 组合。

## 假设与配置

C3 在合成验证略升而真实域下降；其图像重采样改变了曝光分布。下一轮检验一个不同的训练策略：保持原 Baseline 的均匀图像 shuffle，每轮完整遍历训练集，只对 CE 做温和类别加权，不增加区域采样。它不能单独证明 C3 下降的原因，也不承诺更高 Kaggle 分数。

权重仅由既有训练集像素统计得到：p 为四类有效像素比例，r=min(sqrt(max(p)/p),1.5)，w=r/sum(p*r)。最终 Other/Buildings/Water/Trees 权重为 0.8922654243/1.0901997219/1.3383981364/1.0481179602，像素期望为 1、最大与最小之比为 1.5。CE 仍按有效像素数归一化，Dice 部分不变。上轮 C1 的相对上限为 3，本轮属于 C1b 新候选，不把上轮五轮结果冒充其验证。

保持 ResNet34-U-Net、encoder_weights=None、seed 42、512、batch 8、workers 4、AdamW 3e-4、weight decay 1e-4、warmup 3、40 epochs、AMP。workers 与原 Baseline 的保存配置对齐。A/B、类别采样、尺度采样和 CSAS 全部关闭。与历史 NVIDIA 环境相比，ROCm/PyTorch/硬件仍不同，不能声称跨机器的严格单因素因果证明。

配置为 `configs/class_scale/C1b_mild_weighted_ce_formal.yaml`。权重及区域评价阈值已从训练统计固定，因此不启用 class_scale 运行时连通域扫描。source_statistics_fingerprint 是已有统计的来源标识，不声称本轮重新读取全部标签做了内容指纹核验；数据清单 SHA 仍由原训练入口记录。

启动前工程验证：配置通过公共校验，固定权重与 ce_weights(train_pixels, cap=1.5) 逐值一致，像素期望为 1，全部采样及 A/B 开关关闭，带 ignore 标签的损失与反向梯度均为有限值；Bash 启动脚本语法检查通过。它们不是本轮训练成绩。台式机此前已完成真实 AMP 前反向与 checkpoint 保存/恢复检查，不重复这些门槛。

## 启动与恢复

在 tmux 中激活现有 ROCm 环境并进入仓库：

```bash
source ~/venvs/rocm102/bin/activate
cd ~/cv_pj_workspace/CV_PJ
bash scripts/run_round2_rocm.sh start
```

唯一运行目录写入 `logs/round2_active_run.txt`。启动器要求代码已提交、当前用户没有第二个同框架训练进程；只启动登记的一个实验。保存 config/environment/metrics、每轮 last、按主指标选择的 best 和完成结果，沿用公共训练入口。环境记录增加 HIP 与操作系统字段，不改变训练计算。

```bash
# 在另一 SSH 终端运行。
cd ~/cv_pj_workspace/CV_PJ
bash scripts/run_round2_rocm.sh status
bash scripts/run_round2_rocm.sh pause
# 等本轮 checkpoint 保存且训练进程退出之后才能关机。
```

恢复时进入原 tmux 会话、激活同一环境：

```bash
bash scripts/run_round2_rocm.sh resume
```

已登记的实验禁止重复 start，未完成轮从最近完整 checkpoint 重跑。SSH 断开用 tmux detach，台式机不能休眠。代码同步使用 Git bundle 也可以保留正式启动所需提交身份，不依赖 GitHub 网络畅通。

## 选择与停止

固定 Macro Global Dice 选择最佳 checkpoint，记录四类 Dice、mIoU、同一定义的尺度指标、耗时和显存。不能仅因分数暂时波动就改权重或叠加模块。出现非有限损失、读取错误或 checkpoint 错误时停止排查，不自动启动替代实验。40 轮后再统一分析与 Baseline/C3 的差异，负结果照实记录。Kaggle 测试集不用于搜索权重、阈值或选择 epoch；不从当前测试预测占比反推本轮权重。

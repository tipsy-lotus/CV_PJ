# 原始配置参考

两份 YAML 逐字节读取自本地保留的 `archive/original/pj.zip` 中 `pj/configs/`，用于解释用户补充的默认参数及 E02 DeepLabV3+ 截图。

用户随后明确 E02 截图误发；真正的项目 Baseline 是其新提供的 U-Net submission.csv（Private 0.57960/Public 0.51605）。本目录中的 DeepLabV3+ YAML 仅作为旧代码与另一模型参考，不再用于指认 Baseline。

`defaults.yaml` 只定义公共训练、数据和评价参数，`deeplabv3plus.yaml` 指定模型架构。当前仓库 `configs/defaults.yaml` 加入了统一 U-Net 的设置，不能据此回填旧实验的模型身份。

这些文件不是从 E02 checkpoint 反向导出的运行快照。截图分数与当前 C3 的比较见 `../kaggle_comparison.json`；历史 CSV 来源边界见 `../README.md`。

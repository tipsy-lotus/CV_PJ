# 本机已有 Baseline 对照与提交文件

已有运行 `baseline_local_20261211_022854` 已完成40轮，最佳为第40轮。本目录仅归档已有资产，不是本次自动科研循环新发起的Baseline训练，也不计为C方法候选。保留历史Baseline的Private0.57960/Public0.51605为原记录；本机新对照尚无已关联的Kaggle评分，不能沿用旧分数。

验证Macro Global Dice为 **0.96134428**，mIoU为0.92624745，Boundary F1为0.93706330。与历史权重重评Dice0.96133082仅相差+0.00001346，支持当前Baseline实现的近似复现，不能推断新的真实域成绩或跨硬件逐位等价。默认评价没有区域阈值，因此此运行没有small-region指标，不能从其他实验补填。

配置为随机初始化ResNet34-U-Net、seed42、512、batch8、workers4、AMP、40轮、warmup3、AdamW3e-4、weight decay1e-4、标准CE+Dice，crop_min_scale0.8，A/B/C开关关闭。训练清单SHA与服务器相同。环境为Windows、RTX4070 Laptop、PyTorch2.5.1/CUDA12.1、SMP0.5.0；训练计时合计26428.24秒（约7.34小时），峰值allocated2168.25MiB，不能把与AMD/ROCm的耗时差简单归因于算法。

## 来源核查

启动环境记录commit为 `aef40553fdf13ec9df6d6c659373e35bac59820b`、dirty=false；原始最终结果记录为 `dbb3274319cabc3da95718727efc83dd4c04a692`。旧代码在结束时重新读取工作区HEAD，后者不能当作整个训练所加载源码的身份。四个核心路径datasets/data.py、experiments/runtime.py、models/unet.py、losses/segmentation.py在这两个HEAD间没有变化，但仍不能据此证明所有加载源码始终不可变。

本目录保留原始配置、环境、指标和最终结果，未修正或覆盖其Git字段；[审计](audit.json)并列保存启动/结束身份及原文件SHA。Git可能规范化CSV换行，SHA指向忽略目录内保留的原始运行文件。后续训练已修复版本字段含义，详情见[实验规范](../../experiment_protocol.md)。

## 提交文件

已按用户请求使用已有best权重生成 `baseline_local_epoch40_submission.csv`，946张测试图、3784行，原始尺寸及全部RLE回环校验通过。CSV约70.25MB，SHA256为 `7fe38dba47b63ddeaf9ace3ed7d1ac5b2a89bc7953ef2488ea1911c787db7711`，模型SHA为 `9c5b0a40e86af012b4a0a8d5b1a0638a281c6b443eaac37238da58d5e9036a77`。文件位于本机忽略目录 `outputs/baseline_local_20261211_022854/kaggle_submission/attempt_20261211_102137/`。

这是文件生成与工程校验，没有网站提交；评分为null。没有上传CSV、预测图、原始图像、权重或凭据到Git。公开的[校验记录](submission_validation.json)不能代替Kaggle评分回执。

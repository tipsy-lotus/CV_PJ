# 本机已有 Baseline 对照与提交文件

已有运行 `baseline_local_20261211_022854` 已完成40轮，最佳为第40轮。本目录仅归档已有资产，不是本次自动科研循环新发起的Baseline训练，也不计为C方法候选。历史Baseline为Private0.57960/Public0.51605；用户随后提供本机提交截图，Private为 **0.52883**、Public为 **0.49821**。截图文件名与本机生成文件相同，但尚未通过官方API核对提交ref和CSV哈希，来源见 [后续评分记录](user_reported_score.json)。

验证Macro Global Dice为 **0.96134428**，mIoU为0.92624745，Boundary F1为0.93706330。与历史权重重评Dice0.96133082仅相差+0.00001346，只说明最终合成域指标接近；后续核查发现两个模型在946张测试图上有17.8409%的预测像素不同，不能称为原模型或真实域表现已复现。默认评价没有区域阈值，因此此运行没有small-region指标，不能从其他实验补填。

配置为随机初始化ResNet34-U-Net、seed42、512、batch8、workers4、AMP、40轮、warmup3、AdamW3e-4、weight decay1e-4、标准CE+Dice，crop_min_scale0.8，A/B/C开关关闭。训练清单SHA与服务器相同。环境为Windows、RTX4070 Laptop、PyTorch2.5.1/CUDA12.1、SMP0.5.0；训练计时合计26428.24秒（约7.34小时），峰值allocated2168.25MiB，不能把与AMD/ROCm的耗时差简单归因于算法。

## 来源核查

启动环境记录commit为 `aef40553fdf13ec9df6d6c659373e35bac59820b`、dirty=false；原始最终结果记录为 `dbb3274319cabc3da95718727efc83dd4c04a692`。旧代码在结束时重新读取工作区HEAD，后者不能当作整个训练所加载源码的身份。四个核心路径datasets/data.py、experiments/runtime.py、models/unet.py、losses/segmentation.py在这两个HEAD间没有变化，但仍不能据此证明所有加载源码始终不可变。

本目录保留原始配置、环境、指标和最终结果，未修正或覆盖其Git字段；[审计](audit.json)并列保存启动/结束身份及原文件SHA。Git可能规范化CSV换行，SHA指向忽略目录内保留的原始运行文件。后续训练已修复版本字段含义，详情见[实验规范](../../experiment_protocol.md)。

## 提交文件

已按用户请求使用已有best权重生成 `baseline_local_epoch40_submission.csv`，946张测试图、3784行，原始尺寸及全部RLE回环校验通过。CSV约70.25MB，SHA256为 `7fe38dba47b63ddeaf9ace3ed7d1ac5b2a89bc7953ef2488ea1911c787db7711`，模型SHA为 `9c5b0a40e86af012b4a0a8d5b1a0638a281c6b443eaac37238da58d5e9036a77`。文件位于本机忽略目录 `outputs/baseline_local_20261211_022854/kaggle_submission/attempt_20261211_102137/`。

生成文件时本助手没有执行网站提交，因此原始 [审计](audit.json) 和 [校验记录](submission_validation.json) 中的 uploaded=false、评分null保留不改；用户后续自行提交并提供评分截图，另行追加记录。没有上传CSV、预测图、原始图像、权重或凭据到Git。

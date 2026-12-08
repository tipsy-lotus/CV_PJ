# 迁移核查

源为上级工作区的小组 `pj.zip` 已解压代码。复用 Dataset、CE＋Dice、全局指标、warmup/cosine 训练循环、AMP、epoch 检查点恢复、鲁棒性评价、PNG 预测与 RLE 导出。移除多模型选择，统一 ResNet34-U-Net；未采用旧 UNetFormer 权重。

本地 class_map.json 已确认：0 other、1 buildings、2 water、3 trees、255 ignore；pairs.csv 路径相对数据根目录。官方清单为 24,080 train / 6,020 val。此次未重新执行全量像素校验或重复图像检测；Dataset 会在读取时检查标签值、尺寸和文件存在性。

用户随后确认 `metrics (1).csv` 是小组 Baseline 结果，已原样归档至 [历史结果](results/README.md)，共 40 轮。该 CSV 未包含模型配置与环境，不能据此补填缺失元数据。

不确定事项：课程 Kaggle 入口是否等于原比赛、原比赛外部数据限制与课程政策是否一致、官方 VAL-only 图片是否另有标签，以及历史 Baseline 对应配置和环境。均不得补造。

全关闭模型保留 SMP 默认 decoder 和 ResNet34；测试使用相同随机种子与直接构造的原 SMP U-Net 比较前向结果。新模块只在显式启用时生效。资源配置单独文件，默认公共训练超参数保持原值。

代码版权：小组既有代码由项目成员提供，SMP/timm 等仍遵循各自上游许可。暂不擅自指定整个仓库开源许可证，公开前由团队确定。

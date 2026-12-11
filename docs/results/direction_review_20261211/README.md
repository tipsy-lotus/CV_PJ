# 冻结模型诊断归档（2026-12-11）

结论及下一阶段优先级见 [C方向复盘](../../c_direction_review_20261211.md)。本次没有训练、网站提交或恢复暂停任务，原始数据和checkpoint均未进入此目录。

- [frozen_stress.json](frozen_stress.json)：五个已有40轮模型、固定seed42的128张源域验证图、七种条件，共35次累计混淆矩阵评价。包含所选图像/标签SHA、清单SHA、实际checkpoint SHA、脚本SHA、源码HEAD与dirty状态、计时和显存。脚本当时尚未提交，所以dirty=true；源码身份由脚本SHA补充绑定，不能只报HEAD。
- [frozen_stress.svg](frozen_stress.svg)：由上述JSON生成的图，不含数据图像。
- [manifest_split_audit.json](manifest_split_audit.json)：train24080/validation6020，图像/标签路径均无交集。未执行全量内容去重，缺少权威场景分组，不能证明场景独立或断言有泄漏。
- [local_baseline_prediction_agreement.json](local_baseline_prediction_agreement.json)：已有原CSV与本机Baseline预测的一致性，17.8409%像素不同；不是真实准确率。只读使用了既有预测，未据此拟合类别先验。
- [local_baseline_weight_comparison.json](local_baseline_weight_comparison.json)：两个40轮模型278个state张量中232个不同，不能用于判定差异的起因。
- [reproduction_models.json](reproduction_models.json)：本机已有权重的相对路径，文件本身不含权重。历史权重使用兼容配置副本，模型state与原权重相同，原权重来源SHA见 [既有审计](../../baseline_c3_audit.md)；本次记录的是兼容副本自身SHA，二者不要混淆。
- [artifact_sha256.json](artifact_sha256.json)：生成时归档文件的原始字节指纹；Git在其他系统checkout时可能规范化文本换行，核对时需区分字节变化与内容变化。

指标由现有 `SegmentationMetrics` 的全局混淆矩阵计算，0/1/2/3为Other/Buildings/Water/Trees，255忽略。每一模型/条件四类真值支持一致：13985378、8870872、554542、10139306像素。亮度/色偏等直接复用 `SyntheWorld`，无增强训练、无权重更新、无目标域标签。每次只加载一个模型，batch4/AMP/512、workers0，峰值PyTorch allocated约571.22MiB。

各模型七个条件的记录计时合计18.01/19.95/40.08/57.45/39.20秒，顺序为历史Baseline、本机Baseline、C3、C1b、C5。这些计时包含数据加载和首次算子开销，未控制磁盘缓存/温度/系统并行负载，不能据此比较模型速度；不含checkpoint读取/hash和全流程准备开销。

从仓库根目录使用原GPU环境复现，数据及这些权重须已存在：

```powershell
& '..\.venv\Scripts\python.exe' -m scripts.diagnose_generalization --models docs/results/direction_review_20261211/reproduction_models.json --output logs/analysis/frozen_stress_new_unique_run.json
& '..\.venv\Scripts\python.exe' -m scripts.plot_generalization_diagnostic --input logs/analysis/frozen_stress_new_unique_run.json --output logs/analysis/frozen_stress_new_unique_run.svg
```

输出JSON必须使用新的文件名，脚本拒绝覆盖已有诊断；内部按条件原子保存进度，只有35次全部完成后complete=true。缩小条件同时包含插值与均值色画布，评价全部原始GT支持，计入误报，不冒充完整小目标IoU。它不是未来缩小增强的训练实现。压力条件和subset均已固定，不能针对Kaggle成绩改参数。

验证：`tests/test_generalization_diagnostic.py` 三项通过，检查全图缩小/均值画布、恢复几何、255忽略和背景误报计入，以及非法尺度；35次真实数据评价通过相同GT支持断言。没有重跑Baseline，也没有改变任何训练配置。

# 原 Baseline 与 C3 权重、提交核验

2026-12-10，用户提供 `PJ/best_checkpoint.pth` 和 `PJ/submission.csv`，分别核验权重、合成验证指标及原提交预测。全程仅评价和推理，没有更新模型参数或重跑 Baseline 训练。

## 资产身份

权重包含 `model/config/epoch`，实验名 E01_unet，第 40 轮，模型为 ResNet34-U-Net。内部配置为 seed 42、512×512、batch 8、40 轮、warmup 3、lr 3e-4、weight decay 1e-4、AMP、CE+Dice，workers=4。数据清单 SHA-256 与 C3 完全相同：`15ea8103792d9399242d8c1434c85a46e92aeb342fc4696aeee127853a8926d7`。

原权重 SHA-256：`915ef5f0c856775e2a98febe30290bdb063816190bc2ab1a108c1e144ff7339f`。

原提交 SHA-256：`c9f94b1166e6311e1aee714abdbf8f9894e14eba7ee6962ebefdd8e437cfdc37`，3784 行，表头 `id,class,predicted`。它与 `docs/results/baseline_metrics.csv` 的四十轮训练日志是不同文件。

旧 checkpoint 没有新框架的 modules 字段，因此另建兼容副本：补齐关闭的模块开关，并加入与 C3 相同、仅从训练集确定的区域评价阈值。原文件保持不变；所有 state_dict 张量逐值一致，直接 SMP U-Net 与加载兼容副本的固定输入 CPU FP32 输出逐值一致。原始配置与变更清单见 `results/baseline_verified/preparation_audit.json`。此副本仅用于评价，不包含完整优化器状态，不是续训 checkpoint。

## 合成验证复核

同一 Windows GPU 环境重新评价全部 6020 张验证图像：

| 模型/记录 | Macro Global Dice | mIoU | Small-region F1 |
|---|---:|---:|---:|
| Baseline 历史 CSV，第 40 轮 | 0.9613305733 | 0.9262139691 | 未记录 |
| 本次加载原 Baseline 权重 | 0.9613308196 | 0.9262144334 | 0.8180714257 |
| C3，第 40 轮 | 0.9621719114 | 0.9277740720 | 0.8225518283 |

Baseline 新旧 Dice 仅差约 2.46e-7，与历史记录高度吻合，但不声称逐位一致。C3 相对重评 Baseline 的合成 Dice 差为 +0.00084109、small F1 差为 +0.00448040；这些改善没有迁移成更好的 Kaggle 结果。

## 原提交复现

对相同 946 张测试图像，以兼容副本重新执行公共预测和 RLE 导出，并按原提交的 ID/类别顺序排列。原提交的全部 RLE 均检查范围、顺序、类别覆盖和互斥性。

重建 CSV 有 2270/3784 行的 RLE 字符串不同；解码后，仅 41389/254270274 个像素不同，即 **0.0162776%**，像素一致率 **99.9837224%**。逐图变化中位数 39 像素、最多 193 像素。四类预测间 agreement Dice 都超过 0.9993。这里的 agreement 是两份预测之间的一致性，不是对真值的 Dice，也不是 Kaggle 分数。

因此该权重与原提交预测高度吻合，当前兼容加载、尺寸还原、类别编码和 RLE 路径没有显示大规模错误。仍不把重建文件冒充原提交，也不声称差异原因已确定；硬件、依赖及数值细节仍可能造成小范围边界变化。旧 pj.zip 的 predict.py 与当前预测流程的主要步骤相同：RGB 转 [0,1]、512 缩放、原尺寸双线性 logit 插值后 argmax、C-order RLE。

## C3 的真实域负结果

用户提供的 Kaggle 分数：Baseline Private/Public 为 0.57960/0.51605，C3 为 0.49337/0.43494，差值 -0.08623/-0.08111。

与原 Baseline 提交相比，C3 有 **22.4959%** 的像素类别变化。预测像素分布为：

| 类别 | 原 Baseline 提交 | C3 提交 |
|---|---:|---:|
| Other | 55.0375% | 39.8980% |
| Buildings | 1.1486% | 4.6937% |
| Water | 0.4275% | 0.0704% |
| Trees | 43.3863% | 55.3379% |

这表明模型决策明显改变，尤其是建筑和水体；缺少测试真值，不能把占比变化直接叫作误报/漏报，也不能按测试分布重新调整采样、损失权重或阈值。当前结果支持把本次 C3 训练列为真实域负结果，不默认叠加模块。workers=4→0 及训练随机轨迹差异仍在，因此不是对全部差值的单一因果证明。

下一项有价值的问题是在明确授权新的对照预算后，固定 workers、初始化和全部公共设置，仅切换采样器，是否仍出现相同方向的泛化损失。本轮不自动增加训练。

## 复现

```bash
python -m scripts.prepare_baseline_reference --checkpoint ../best_checkpoint.pth --output outputs/baseline_reference_new
python -m experiments.evaluate --checkpoint outputs/baseline_reference_new/compatible_checkpoint.pth --data-root ../data/syntheworld --device cuda --workers 0 --output outputs/baseline_reference_new/evaluation_verified.json
python -m experiments.predict --checkpoint outputs/baseline_reference_new/compatible_checkpoint.pth --test-dir ../data/kaggle/archive/testing_images/Color_Images --output outputs/baseline_reference_new/rebuilt_masks --batch-size 4 --workers 0 --device cuda
python -m scripts.submit_kaggle --masks outputs/baseline_reference_new/rebuilt_masks --sample-submission ../submission.csv --output outputs/baseline_reference_new/rebuilt_submission.csv
python -m scripts.compare_submission_masks --submission ../submission.csv --masks outputs/baseline_reference_new/rebuilt_masks --output outputs/baseline_reference_new/pixel_agreement.json
```

每次使用新目录。权重、原/重建提交 CSV 和图像均不进入 Git；仅归档配置、派生统计与哈希。上述 Kaggle 分数来自用户截图，没有自动提交新文件或用测试分数继续调参。

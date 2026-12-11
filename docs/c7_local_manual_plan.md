# C方向本地手动实验：C7视图缩小增强

本方案按用户最新安排准备，由用户在本地手动启动；台式机C6继续原实验，本方案不部署到其正在训练的checkout。C7目前只有实现与工程检查，没有正式训练或Kaggle成绩。不能使用C6上传授权替它自动提交，也不重置原Goal的阶段预算和停止条件。

## 要回答的问题

在模型、损失、输入输出尺寸和图像覆盖率保持不变的条件下，增加温和的缩小视图，能否提高小语义区域分割及尺度变化下的稳定性？对照使用本机已有40轮Baseline，Private0.52883/Public0.49821来自用户截图；同学原0.57960保留为历史参考，不能混成同一个对照。

参考HRDA及其TPAMI扩展对全局上下文/局部细节的分析，详见 [文献调研](abc_literature_review_20261211.md)。本方案只借鉴尺度与上下文思路，不是复现双分支HRDA，不使用目标域训练数据、预训练或teacher。

## 这次只加一个增强策略

- Baseline原几何增强保持：50%概率进行min0.8裁剪，以及既有同步翻转/旋转。随后在当前512视图上以25%概率追加缩小，边长比例均匀采样0.7–0.9；其余75%不加该操作。这些参数是训练前固定的温和起点，不是Kaggle搜索结果。
- 缩小后的RGB居中放到512画布，空白以该输入视图各通道均值填充；标签使用相同几何，最近邻精确采样，画布标签设255。没有新增局部截断，但原Baseline的裁剪仍存在：保留的是**当前视图的全部内容**，不能声称始终保留原始整图。
- 如果缩小让全部有效标签消失，则回退到原输入，避免新增全ignore样本而改变优化步骤。普通无前景图不特殊过采样，Other碎片不当作小物体。
- 模型仍为从零训练ResNet34-U-Net，标准CE+Dice、batch8、workers4、AMP、40轮、seed42；A/B、CE加权、图像重采样、C6目标裁剪均关闭。当前配置禁止同时叠加其他C因素。
- 每轮仍无放回覆盖24080张训练图，3010步；但padding会减少监督像素、改变单图在batch中按有效像素计的相对贡献，不能称为“监督像素预算完全一致”。CE继续除以有效像素数，Dice定义不改。
- 缩小插值可能丢失细碎区域，均值色边框也可能引入人工线索；原图分支只是缓解措施，不保证消除域差异。暂不同时改边界损失、类别权重或加入尺度一致性。

实现为 `datasets/context_scale.py` 的Dataset包装，复用已有Dataset工厂与训练/验证流程。C7关闭、缺省或probability=0时返回原Dataset类型，不额外消耗Baseline全局随机流。开启时使用依赖现有epoch/worker seed的私有随机流，保持原增强随机流可追溯，恢复沿用每轮seed机制。训练中不扫描连通区域，也不新增统计缓存。

验证记录：110项完整测试通过，含C7两轮模拟训练的中断/连续训练权重与优化器逐值一致、Windows多worker重复性、关闭时Dataset/RNG一致、模型等价及检查点；随后新增的手动CSV校验相关7项通过。所有训练测试使用模拟数据和CPU，真实训练集只做几何检查，未自动执行真实AMP两批检查或正式训练。见 [工程验证](results/c7_preparation/validation.json)。

## 已做的训练集诊断

固定128张训练图、按ID确定性抽样，35张触发缩小。诊断只针对未随机裁剪的完整512视图，说明几何影响，不是实际epoch曝光或模型评价。

| 原始语义区域类别 | 被缩小图中的small区域数 | 消失数 | micro区域消失比例 |
|---|---:|---:|---:|
| Buildings | 395 | 0 | 24.50%（317/1294） |
| Water | 4 | 0 | 37.25%（19/51） |
| Trees | 380 | 0 | 24.02%（203/845） |

small沿用训练统计阈值，排除512²中少于16像素的micro；按原始八邻域区域ID经过同一最近邻采样后是否还有像素统计。它不是实例、小目标IoU或预测正确率。Water支持仅4个，不能保证全量small不消失。micro损失较高必须在正式实验中继续记录，不能只报告small=0消失。

有效像素内部的Water比例由1.2096%到1.1973%，其他类别变化较小；输出总像素中ignore约9.15%。128张几何诊断约2.87秒，不代表训练开销。记录见 [几何汇总](results/c7_preparation/geometry_summary.json) 与 [Baseline参数对齐](results/c7_preparation/baseline_settings_comparison.json)。原始逐图指纹留在本机忽略目录 `logs/analysis/C7_context_scale_geometry_20261211.json`。

## 本地运行

使用PowerShell，先进入仓库，不需要重装现有GPU环境：

```powershell
cd 'C:\Users\33137\Desktop\计算机视觉\PJ\CV_PJ'
$py = '..\.venv\Scripts\python.exe'
```

先在本地GPU空闲时手动做两批AMP工程检查。它用临时随机模型，不保存正式权重、不评价验证集；检查通过后再启动40轮：

```powershell
$check = "logs/C7_check_$(Get-Date -Format yyyyMMdd_HHmmss).json"
& $py -m scripts.check_context_scale --config configs/class_scale/C7_context_scale_local.yaml --data-root ../data/syntheworld --samples 128 --engineering --output $check
if ($LASTEXITCODE -ne 0) { throw 'C7工程检查未通过，请先检查报错' }

$run = "outputs/C7_context_scale_local_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py -m experiments.train --config configs/class_scale/C7_context_scale_local.yaml --data-root ../data/syntheworld --device cuda --output $run
```

不要用 `--epochs 5` 初筛后再将同一运行改成40轮恢复，这会改变学习率计划和有效配置。完整计划保持40；若只想先停在5轮，可追加 `--stop-after-epoch 5`，以后仍用同一配置和目录恢复到40。正式实验途中不要更新代码/更换环境，只开一个本地训练进程。

需要关机时，在另一个PowerShell窗口向**实际运行目录**创建标记，等当前轮完成保存且进程退出后再关机：

```powershell
New-Item -ItemType File -Path "$run/STOP_AFTER_EPOCH"
```

新窗口没有原$run变量时，先手动将$run赋值为训练时打印的真实路径，不要猜测最新目录。恢复前将标记移入该目录的独立归档子目录，不要覆盖旧标记，然后使用原路径：

```powershell
$pauseArchive = "$run/pause_markers/$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $pauseArchive
Move-Item -LiteralPath "$run/STOP_AFTER_EPOCH" -Destination "$pauseArchive/STOP_AFTER_EPOCH"
& $py -m experiments.train --config configs/class_scale/C7_context_scale_local.yaml --data-root ../data/syntheworld --device cuda --output $run --resume
```

意外中断且不存在STOP标记时，跳过标记归档，直接从最近完整checkpoint恢复。已经做完40轮则不需要恢复。

## 补齐已有Baseline的小区域指标，不重训

原本机Baseline未记录区域阈值。新增的可选 `--region-reference` 只在内存覆盖评价阈值，沿用已有模型/评价函数，不改checkpoint和训练设置。可在C7启动前或训练完成后、本机GPU空闲时运行：

```powershell
& $py -m experiments.evaluate --checkpoint outputs/baseline_local_20261211_022854/best_checkpoint.pth --data-root ../data/syntheworld --device cuda --workers 4 --region-reference configs/class_scale/C7_context_scale_local.yaml --output "outputs/C7_baseline_frozen_eval_$(Get-Date -Format yyyyMMdd_HHmmss).json"
```

C7训练完成后同样评价，$run必须是刚才的实际目录：

```powershell
& $py -m experiments.evaluate --checkpoint "$run/best_checkpoint.pth" --data-root ../data/syntheworld --device cuda --workers 4 --output "$run/evaluation.json"
```

比较完整6020图的Macro Global Dice、四类Dice/mIoU、Boundary F1与micro/small区域F1，同时记录耗时显存、实际ignore比例风险和错误图。以固定合成验证Dice选best，不按Kaggle挑epoch或搜索阈值。单种子结论只能作探索。

## 生成提交CSV

训练完成后从best权重生成一份预测和CSV，输出目录使用唯一时间戳；这两个命令不会上传网站：

```powershell
$submission = "$run/kaggle_manual_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $py -m experiments.predict --checkpoint "$run/best_checkpoint.pth" --test-dir ../data/kaggle/archive/testing_images/Color_Images --output "$submission/masks" --device cuda --batch-size 4 --workers 0
if ($LASTEXITCODE -ne 0) { throw '预测失败，先检查输出' }
& $py -m scripts.submit_kaggle --masks "$submission/masks" --output "$submission/C7_context_scale_submission.csv"
if ($LASTEXITCODE -ne 0) { throw 'CSV编码失败' }
& $py -m scripts.validate_manual_submission --csv "$submission/C7_context_scale_submission.csv" --masks "$submission/masks" --test-dir ../data/kaggle/archive/testing_images/Color_Images --checkpoint "$run/best_checkpoint.pth" --output "$submission/submission_validation.json"
```

手动提交前仍需核对946图、3784行、原图尺寸、RLE回环、CSV SHA和对应checkpoint；每轮只提交一次。不使用C6的自动上传授权或尝试覆盖它的记录。最终保存用户提交ref与Public/Private分数，不能把旧Baseline或C6分数套到本次。

校验命令复用服务器的既有RLE回环函数并拒绝多余mask；它记录所选checkpoint哈希，但不会单独证明该checkpoint就是此前预测的来源，因此应保留完整预测命令、运行目录和版本。校验失败时不要上传。

## 后续迭代优先级

先完成C7单模块记录，再决定保留/淘汰。若有一致证据支持，再讨论共享U-Net的全局/细节双视图；该方案会增加计算，尚未实现。类别引导或CSAS继续靠后，不默认叠加Weighted CE。当前没有C7正式分数，也不承诺达到0.65。

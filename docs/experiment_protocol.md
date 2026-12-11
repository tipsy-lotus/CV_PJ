# 实验规范

Macro Global Dice：整个验证集累计四分类混淆矩阵，每类计算 `2TP/(2TP+FP+FN)` 后宏平均。真值与预测均缺失的类不参与宏平均，逐类指标记 null；不是逐图 Dice 平均。mIoU 同样先累计混淆矩阵。255 不参与损失和指标。Boundary F1 使用有效标签邻接类别变化，固定 2 像素 Chebyshev 容差；评价分辨率固定。

RGB 输入 `[0,1]`，默认 512；训练包括同步翻转、90 度旋转、随机裁剪，验证仅固定 resize。原始预处理保持不变。训练与验证数据使用原清单，验证不是从测试集抽取。训练增强和类别统计不得使用验证/测试图片。

每次运行应记录 Git commit、dirty 状态、配置、seed、清单哈希、运行环境、训练预算。所有提交源代码应先 commit 再正式训练。不要单凭固定 seed 声称跨硬件逐位复现；CUDA 算子与环境变化可能影响结果。

后续训练的 `final_results.git_commit` 固定为当前训练进程启动时环境快照中的版本，`initial_git_commit` 保留首次运行版本，恢复进程使用自己的启动版本并另存 `resume_environment.json`。结束时工作区HEAD另存为 `completion_git_commit`，同时记录dirty状态及已知情况下HEAD是否变化；启动信息缺失时保留null，不能用结束版本倒填。这个快照不证明全部加载源码始终不可变，正式训练仍须冻结checkout。

旧实现会在结束时重新读取HEAD。本机已有对照出现 `environment.json` 为aef4055、`final_results.json` 为dbb3274的差异；原始文件保留不改，审计中明确区分两者。记录修复不追溯改写旧结果。当前服务器C6保持冻结的8e637bb，未部署运行中源码更新。

同一消融表保持 batch、epochs、optimizer、split、size、模型编码器一致。若设备要求改变 batch，所有对照一起改变，并使用新实验名；不能把较小 batch 当成与原始 baseline 等价。新增辅助 loss 后 train loss 不能直接横向比较。复核策略：固定种子初筛，最终基线与最佳组合至少多个种子，并报告均值/波动。

Kaggle score 与合成验证集表现分别记录。不得依据测试集反复搜索参数。原比赛外部数据条款与课程提供 SyntheWorld 的安排是否一致仍需教师确认；当前仓库不假定课程授权覆盖原比赛排名资格。

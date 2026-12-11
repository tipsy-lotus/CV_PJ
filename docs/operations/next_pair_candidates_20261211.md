# 双机候选的方法依据与选择门槛

本记录最初形成于C7训练期间；2026-12-12 C7已提交，Private0.49523/Public0.45212。以下是候选库；具体方法、系数和主机分配在C7完整评价/唯一提交结果出来后登记，再开发、测试、提交代码、训练。新增预算为本机2轮、服务器2轮，不能因为有候选库就自动逐项运行。

## 已核实的论文依据

| 正式来源 | 原工作内容 | 本项目借鉴范围 |
|---|---|---|
| Hoyer、Dai、Van Gool，**HRDA: Context-Aware High-Resolution Domain-Adaptive Semantic Segmentation**，ECCV 2022，[ECVA全文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136900370.pdf) | 将低分辨率大视野与高分辨率细节裁剪结合，用尺度注意力融合，研究UDA。 | 把视野和分辨率分开诊断；先用共享U-Net的训练视图研究，不直接替换成其MiT-B5/DAFormer架构。 |
| Hoyer等，**MIC: Masked Image Consistency for Context-Enhanced Domain Adaptation**，CVPR 2023，[CVF全文](https://openaccess.thecvf.com/content/CVPR2023/papers/Hoyer_MIC_Masked_Image_Consistency_for_Context-Enhanced_Domain_Adaptation_CVPR_2023_paper.pdf) | 对遮挡目标域图像与EMA教师伪标签做一致性，学习上下文；其分割骨干使用ImageNet预训练。 | 借鉴上下文缺失诊断。当前源域监督设置不能沿用其目标域训练或预训练，更不能把论文涨幅套到本项目。 |
| Singh、Davis，**An Analysis of Scale Invariance in Object Detection – SNIP**，CVPR 2018，[CVF全文](https://openaccess.thecvf.com/content_cvpr_2018/papers/Singh_An_Analysis_of_CVPR_2018_paper.pdf) | 检测任务中分析尺度变化，并在图像金字塔上按区域尺度选择训练梯度，使用预训练检测骨干。 | 检查缩小后的目标信息是否还在，区分尺度增加与实际可识别性；不能把检测实例阈值直接用于语义连通区域。 |
| Hendrycks等，**AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty**，ICLR 2020，[录用论文](https://openreview.net/pdf?id=S1gmrxHFvB)、[官方实现说明](https://github.com/google-research/augmix) | 图像分类中结合增强混合与多视图Jensen–Shannon一致性。 | 借鉴预测一致性的训练目标；分割需要几何对齐、忽略掩膜及细边界保护，不能直接套分类代码或宣称复现AugMix。 |

检索采用正式会议记录、论文及作者仓库交叉核验。学术检索MCP未挂载；首次网页检索网络失败，重试后取得ECVA/CVF记录。OpenReview附件直连遇浏览器验证，录用版检索正文与作者官方实现相互核对；不使用第三方摘要补造实验细节。未新增论文引用量、未核实的DOI或本项目实验成绩。

## 先从C7回答什么

C7将当前视图缩小后放到均值色画布：它同时带来目标缩小、插值、可监督像素减少和人工边框，不能把评分变化归因于单一机制。128张几何检查中，small未消失，但Water仅4个；micro约24%–37%消失。这提示后续应保护原分辨率监督，而非只增加缩小强度。

完成后先看同一本机环境下完整6020图的C7/已有Baseline评价：全局Dice、四类Dice/IoU、Boundary F1、micro/small F1；随后对照一次Kaggle评分和固定错误案例。原云端Baseline与ROCm不构成同环境对照，单种子/试榜筛选不能声称显著性或独立最终测试。

## 三个候选假设，暂不启动

**候选一：原分辨率监督加尺度一致性。** 保留原图主分支的CE+Dice及所有细碎标签，仅对少量训练样本增加低分辨率共享U-Net视图。将概率映射回同一坐标，增加有效像素上的一致性约束。它检验“尺度稳定性是否需要直接约束”，而不强制丢掉主监督中的micro标签。需要单独验证teacher分布是否detach、早期错误强化、ignore掩膜、BN统计更新次数、FP32概率运算和额外显存/算力。尚未实现；不是HRDA或AugMix复现。

**候选二：相同双视图下的真实标签辅助监督。** 保持与候选一相同视图和前向预算，但用训练真值监督低分辨率分支，作为与一致性目标的直接比较。必须明确标签投影、细碎区域消失和辅助损失归一化。主分支CE/Dice定义不变；额外目标的系数在训练前固定，不按Kaggle密集扫描。两者若分别部署在不同主机，不能先据跨平台差值宣称某种损失更好。

**保留候选：源域上下文遮挡。** 仅遮挡训练图像的局部RGB，保留原图分支和真实监督，用来检验局部纹理依赖。完全遮住小区域会诱导场景先验，可能放大合成布局偏差；需要先做训练集可见性检查。原MIC依赖目标域/EMA的部分不引入。该候选靠后，不默认叠加到尺度方法。

这些是独立训练策略，而非单一超参数变化；都要单独计入预算、保持关闭时Baseline行为，并记录相对既有方法改变了哪些前向/监督因素。不能把不同辅助目标和不同几何同时换掉后称为纯损失消融。

## 分配两台主机的原则

1. C7评分、数据正确性和资源检查通过后，确定第一对候选，分别登记唯一实验ID、配置、种子、训练源码commit、主机和对应参考运行。
2. 先做模拟检查与少量真实批次检查；资源检查不保存正式实验权重、不冒充正式结果。原Baseline不重训；每轮样本数、优化步数和学习率预算固定，额外前向开销另报。
3. 第二对可考虑交换两种方法的主机，以补齐同主机的方法比较；也可依据失败机制淘汰方案后提出新的单因素假设。具体选择等第一对完成再定，不预先承诺交叉复验或组合。
4. 本机/服务器各最多2个新增正式候选、每次每主机1个训练。运行与提交都保留哈希和回执，不因失败、主机变化或方法改名重置预算；第二对结束后报告，未达0.65如实说明。

相关记录：[新阶段预算与提交队列](dual_host_stage_20261211.md)、[既有ABC文献调研](../abc_literature_review_20261211.md)、[C6负结果](../results/c_server_stage/C6/README.md)。


## 2026-12-12首轮选择

C7真实评分为负，native-half源域改善未迁移到真实域。选择候选一作为C8，并以C9检查C6过强裁剪。候选二和遮挡仍待选，未训练、不预占第二对预算。见 [C8/C9冻结计划](c8_c9_first_pair_20261212.md)。

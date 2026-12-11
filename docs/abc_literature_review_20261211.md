# ABC跨域泛化文献调研与可迁移实验

检索与核对日期：2026-12-11。范围覆盖通用域泛化、街景合成到真实语义分割和医学分割，不限于航拍。以下区分原论文事实、当前代码状态和本项目待验证假设；本次没有运行训练或网站提交。

## 阅读结论与优先级

建议三条主线保持互补：A研究外观变化下的语义稳定性，B研究形状与语义的联合监督，C研究保留场景覆盖和上下文的尺度学习。优先阅读MixStyle、Gated-SCNN、HRDA及其TPAMI扩展；用DomainBed指导共同实验规范。

主依据采用正式会议论文集、期刊DOI、OpenReview录用版本及作者官方代码。arXiv用于读取同一已发表工作的作者全文，不将仅有预印本的工作标为已发表，不使用博客或第三方复现分数作核心证据。选文依据是问题匹配和改造成本，不是穷尽最新方法或按引用量排名。

当前约束：随机初始化ResNet34-U-Net、四类、ignore=255、训练统计只用训练集、Kaggle仅作评价。原论文的ImageNet初始化、目标域自训练、额外真实数据和大型backbone都不能默认为允许条件。轻量模块可以从零训练验证，但不能将论文的预训练成绩外推到本项目。

## 1. A：风格不变与域随机化

| 论文与正式来源 | 原工作验证了什么 | 可迁移部分与边界 |
|---|---|---|
| Zhou等，**Domain Generalization with MixStyle**，ICLR 2021。[录用版](https://openreview.net/pdf?id=6xHJ37MVxxp)；[官方代码](https://github.com/KaiyangZhou/mixstyle-release) | 在浅层混合不同样本的通道均值与标准差，研究分类、重识别等跨域任务。 | 与现有layer1/layer2 MixStyle接口匹配，先独立验证；原论文不是四类航拍分割的直接证据。单源数据可随机配对，但不能虚构多个真实源域。 |
| Xu等，**A Fourier-Based Framework for Domain Generalization**，CVPR 2021（FACT）。[会议论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.pdf)；[官方代码](https://github.com/MediaBrain-SJTU/FACT) | 幅度混合与co-teacher一致性；实验包含Digits-DG、PACS、OfficeHome。Digits从零训练，PACS/OfficeHome使用ImageNet预训练。 | 只在训练图像间混合幅度，保留内容图相位和标签；先测增强本身，不同时加入teacher。迁移到密集分割属于我们的假设，相位保留也不保证每个边缘/细节完全不变。 |
| Li等，**Uncertainty Modeling for Out-of-Distribution Generalization**，ICLR 2022（DSU）。[录用版](https://openreview.net/pdf?id=6HN7LHyzGgC)；[官方代码](https://github.com/lixiaotong97/DSU) | 将特征统计量视为具有不确定性的分布，包含分类、语义分割、检索实验。 | 作为MixStyle的独立替代：依据batch统计扰动特征均值/方差，不需要目标域样本。小batch下估计可能不稳；需明确方差下限和强度上限。未在本仓库实现。 |
| Udupa等，**MRFP: Learning Generalizable Semantic Segmentation from Sim-2-Real with Multi-Resolution Feature Perturbation**，CVPR 2024。[会议论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Udupa_MRFP_Learning_Generalizable_Semantic_Segmentation_from_Sim-2-Real_with_Multi-Resolution_Feature_CVPR_2024_paper.pdf)；[作者全文](https://arxiv.org/html/2311.18331v2)；[官方代码](https://github.com/airl-iisc/MRFP) | 将粗尺度风格扰动与细粒度特征扰动分开消融；语义分割使用ImageNet预训练DeepLabV3+。 | 启发A分别检查颜色/统计与纹理依赖，作为后续候选。随机扰动支路不等于整个网络从零训练；不能引用其成绩证明随机初始化U-Net会获益。训练期额外计算仍需测量。 |

**最小研究顺序（建议，未启动）：** 保留无额外A增强的对照 → 单独Color Jitter → 单独MixStyle → 选择一个风格方法后，才考虑独立的Fourier增强或DSU。不是把四项一起打开，也不自动增加既定预算。

MixStyle可先沿用作者示例的p=0.5、Beta参数0.1作为预先声明的工程起点，并保持当前浅层位置；这不是本项目最优参数。Fourier增强仅使用另一张训练图作为风格来源，FFT路径采用FP32并检查还原误差、输出范围和细边界可见性。对颜色、模糊、噪声的评价分别报告，不能用某一种扰动提高代替整体跨域收益。

MRFP提供了一个有用的反例：其作者全文表1中，GTAV训练后Cityscapes mIoU从Baseline的34.66到MRFP+的42.40；补充表7中，GTAV源域mIoU却从76.57降到74.85。两项来自原文不同评价，不是本项目实验；说明源域指标不一定与跨域收益同向，不能据此放弃源域质量检查。[作者全文表1、表7](https://arxiv.org/html/2311.18331v2)

## 2. B：边界监督、形状信息与细节

| 论文与正式来源 | 原工作验证了什么 | 可迁移部分与边界 |
|---|---|---|
| Takikawa等，**Gated-SCNN: Gated Shape CNNs for Semantic Segmentation**，ICCV 2019。[会议论文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Takikawa_Gated-SCNN_Gated_Shape_CNNs_for_Semantic_Segmentation_ICCV_2019_paper.pdf)；[NVIDIA作者页](https://research.nvidia.com/labs/toronto-ai/GSCNN/)；[官方代码](https://github.com/nv-tlabs/GSCNN) | 语义流引导浅层形状流，联合改善Cityscapes区域和边界质量。 | 先验证现有轻量边界辅助头，再考虑一层skip的门控；不替换整套U-Net。原实验主要是同域分割，不能把边界变清晰直接等同于跨域更好。 |
| Kervadec等，**Boundary loss for highly unbalanced segmentation**，MIDL 2019，PMLR 102:285–296。[正式论文页](https://proceedings.mlr.press/v102/kervadec19a.html)；[作者代码](https://github.com/LIVIAETS/boundary-loss) | 将轮廓距离转写成可与区域损失组合的项，实验是ISLES/WMH医学分割。 | 作为B的第二个独立损失候选；本项目需要定义多类距离图、255孔洞、无前景图和距离尺度，不能直接假定医学结果适用于地表覆盖。 |
| Cheng等，**Boundary IoU: Improving Object-Centric Image Segmentation Evaluation**，CVPR 2021。[会议论文](https://openaccess.thecvf.com/content/CVPR2021/papers/Cheng_Boundary_IoU_Improving_Object-Centric_Image_Segmentation_Evaluation_CVPR_2021_paper.pdf)；[作者项目页](https://bowenc0221.github.io/boundary-iou/) | 研究区域IoU对边界错误不够敏感的问题，提出边界评价；原应用涉及实例/全景分割。 | 辅助解释B的变化，可考虑四类one-vs-rest的语义版本；须明示是适配指标，不替换Macro Global Dice，也不把它当成训练损失。 |

**代码核对：** 当前 `losses/boundary.py` 是类别转换边缘上的正负平衡BCE，`models/unet.py` 是一个1通道辅助头；这不是Kervadec论文的距离场Boundary Loss，也不是完整Gated-SCNN。不能在实验表中把它们标为已复现论文方法。

**建议B先做：** 固定CE+Dice，单独启用现有边界辅助头与BCE，检查边缘正例比例、损失量级和训练前后边界误差。若有效，再做skip门控或独立的距离场损失，首次不要三者一起加。统一排除255及其不可靠邻域；边界宽度固定，使用Buildings/Trees的细边缘和Water轮廓进行案例分析。细碎预测、误报和小区域召回也必须记录，防止只提高轮廓视觉效果。

## 3. C：类别、尺度与上下文

| 论文与正式来源 | 原工作验证了什么 | 可迁移部分与边界 |
|---|---|---|
| Hoyer等，**DAFormer: Improving Network Architectures and Training Strategies for Domain-Adaptive Semantic Segmentation**，CVPR 2022。[会议论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Hoyer_DAFormer_Improving_Network_Architectures_and_Training_Strategies_for_Domain-Adaptive_Semantic_CVPR_2022_paper.pdf)；[官方代码](https://github.com/lhoyer/DAFormer) | 原始UDA工作提出Rare Class Sampling等策略，结合Transformer、预训练和目标域自训练。 | 借鉴“稀有类在图像中共现，不能等同于分类式重采样”，先核查实际曝光，不默认采用其替换采样或整套架构。 |
| Hoyer等，**HRDA: Context-Aware High-Resolution Domain-Adaptive Semantic Segmentation**，ECCV 2022。[论文](https://arxiv.org/abs/2204.13132)；[官方代码](https://github.com/lhoyer/HRDA) | 结合低分辨率大视野与高分辨率局部细节，原工作属于UDA。 | 直接启发“上下文与细节要兼顾”。整图缩小、双视图训练与原HRDA是三个不同方案，不能混称为复现HRDA。 |
| Hoyer、Dai、Van Gool，**Domain Adaptive and Generalizable Network Architectures and Training Strategies for Semantic Image Segmentation**，IEEE TPAMI **46(1):220–235，2024**（2023在线发表）。[正式DOI](https://doi.org/10.1109/TPAMI.2023.3320613)；[作者全文](https://arxiv.org/html/2304.13615v2) | 将DAFormer/HRDA扩展到DG，提供DG/UDA的组件消融。 | 这是更贴近本任务的依据：不能笼统说HRDA只能UDA。但文中全部encoder使用ImageNet预训练，FD本身依赖预训练，不符合本项目约束。 |
| Cui等，**Class-Balanced Loss Based on Effective Number of Samples**，CVPR 2019。[会议论文](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_Class-Balanced_Loss_Based_on_Effective_Number_of_Samples_CVPR_2019_paper.pdf)；[官方代码](https://github.com/richardaecn/class-balanced-loss) | 基于有效样本数重加权，在长尾CIFAR、ImageNet、iNaturalist分类上验证。 | 可借鉴温和重加权的思路，但相邻像素高度相关，不能把数十亿像素直接当独立样本照抄超参。结合已有Weighted CE负结果，当前优先级低于尺度/上下文诊断。 |

TPAMI扩展表III的GTA→Cityscapes三种子实验中，加入RCS的DG分支由45.6到50.0 mIoU；进一步在相应组合上加入HRDA由51.6到55.5。它支持分别消融类别曝光与多分辨率信息的必要性，不证明本项目也有同样收益。两组不是任意更换一个采样器即可复现的设置，论文使用预训练并包含其他策略。[全文表III及实现条件](https://arxiv.org/html/2304.13615v2)

**建议C优先回答：** 在无放回完整遍历的条件下，保留完整视野的温和缩小增强，是否能改善既定小区域指标且维持整体质量？原min0.5裁剪会放大目标并损失视野，不应继续称为模拟更小目标。图像和标签同步，padding标签255，检查缩小导致的小区域消失率，保留原图分支。

若单视图尺度候选有依据，再考虑共享同一个U-Net的“全局视图+局部细节视图”，先用监督，不引入目标域pseudo-label或预训练teacher。这是借鉴HRDA的独立适配方案。多一次forward会增加计算和显存，仅保持优化步数相同不等于计算预算相同，必须记录实际处理像素数、耗时和显存。

后续若回到类别引导，优先研究在当前均匀遍历图像内选择合适区域，而不是首先增加整图重复次数；没有对应区域时回退。它与原RCS或已有C6都不能默认视为同一方法。训练区域是八邻域语义区域，不是物体实例；Other碎片不作为小物体依据。CSAS仍应等类别/尺度模块各自验证后设计。

## 4. 共同规范：先保证研究结论可解释

Gulrajani与Lopez-Paz，**In Search of Lost Domain Generalization**，ICLR 2021，提出DomainBed统一比较，并强调模型选择也是DG问题的一部分。[录用版](https://openreview.net/pdf?id=lQdXeXDoWtI)；[官方代码](https://github.com/facebookresearch/DomainBed)。原工作主要是多源图像分类，借鉴的是对照与选择规范，不是声称能给本项目带来某个涨幅；不需要迁入整个框架。

本项目对应动作：固定初始化规则、训练环境、源码身份、数据清单、训练长度和checkpoint选择准则；不以5轮候选与历史40轮排名。现有同学云端、本机CUDA、服务器ROCm不能组成严格单因素消融。不能为了研究调整自动重训Baseline，需要匹配对照时先说明理由并单列预算。

主指标继续采用完整合成验证Macro Global Dice，记录四类Dice、mIoU、现有Boundary F1和区域F1。固定扰动/尺度压力评价仅为辅助，不保证是真实域代理，不临时改成择优指标。论文在多个独立目标域、多随机种子下验证的做法值得学习；缺少真实开发集时不要反复用Kaggle分数调参。现有128张压力子集可复用，但还需保留未用于选择参数的压力/样本检验，不能称为新的真实域测试。

## 5. 可执行的候选清单（不是新增运行授权）

| 方向 | 首选问题 | 后续独立候选 | 专项证据 | 实现入口 |
|---|---|---|---|---|
| A | 单独MixStyle是否有助于风格变化下的语义稳定？需和单独Color Jitter区分 | 训练集内Fourier幅度混合；DSU；最后才考虑MRFP式纹理扰动 | 各扰动结果、四类Dice、缩小条件及失败案例 | datasets/data.py、models/domain.py |
| B | 现有边界辅助BCE能否改善完整轮廓且不增加碎片误报？ | 一层skip门控或距离场Boundary Loss，分别消融 | Boundary F1、区域误报/漏检、细边缘案例 | models/unet.py、losses/boundary.py |
| C | 保留全视野的缩小能否改善尺度泛化？ | 全局/细节双视图；再考虑图内类别—尺度引导 | 全局Dice、既定区域匹配F1、覆盖率、区域消失率 | datasets/、现有训练接口 |

先从现有模块做最小改动，A/B/C各只改变一个主要因素，A实验关闭B/C，依此类推。所有新增方法均为待验证，不因论文已发表就宣称有效或原创。先做单模块后才A+B、A+C、B+C、ABC；跨模块时A只改变风格、B读取对应变换后的边界、C负责同步几何与采样，255/标签坐标必须一致。

候选清单不自动增加Goal预算，不自动开启其他成员模块。C6仍只完成12轮，当前未将其判为第三次负结果；是否恢复、终止或替换须纳入既定阶段安排。调研本身没有启动后台训练或提交比赛。

## 6. 与本项目直接相关的背景补读

- Song等，**SyntheWorld: A Large-Scale Synthetic Dataset for Land Cover Mapping and Building Change Detection**，WACV 2024。[正式会议论文](https://openaccess.thecvf.com/content/WACV2024/papers/Song_SyntheWorld_A_Large-Scale_Synthetic_Dataset_for_Land_Cover_Mapping_and_WACV_2024_paper.pdf)。用于理解数据来源和合成/真实差异；原始八类与当前四类映射须区分。
- Song等，**SynRS3D: A Synthetic Dataset for Global 3D Semantic Understanding from Monocular Remote Sensing Imagery**，NeurIPS 2024 Datasets and Benchmarks Track。[正式论文集](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d4f3da38b491b44d40a0d5a5b37134ba-Abstract-Datasets_and_Benchmarks_Track.html)；[官方代码](https://github.com/JTRNEO/SynRS3D)。同样研究合成到真实，但RS3DAda为多任务UDA，不直接采用其目标域数据、额外高度监督或权重。
- FDA（CVPR 2020）的低频迁移是目标域适应方法；不能读取Kaggle测试图作风格来源再宣称训练只用源域。仅训练集内做频谱混合应如实称为源域增强，并用FACT等DG文献作参考。[原论文](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yang_FDA_Fourier_Domain_Adaptation_for_Semantic_Segmentation_CVPR_2020_paper.pdf)

## 核验与访问记录

主要元数据核对正式会议/PMLR/NeurIPS页面、作者论文全文与官方仓库的对应关系。OpenAlex备用接口返回HTTP429，GitHub连接器返回传输错误，已改用公开会议网页及作者官方仓库网页；部分CVF正文直连失败，使用检索到的会议记录和作者全文补核。OpenReview部分页面要求浏览器验证，录用版PDF及作者仓库可交叉确认。IEEE DOI落地页未能直连，TPAMI卷期年份由书目记录与作者版本交叉核对；正文读取作者公开版本。未验证所有第三方复现分数，也没有安装这些仓库、运行其代码或宣称完成逐行复现。

当前本项目依据另见 [连续负结果诊断](c_direction_review_20261211.md) 和 [冻结模型压力评价](results/direction_review_20261211/README.md)。

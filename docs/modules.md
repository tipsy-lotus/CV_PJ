# 模块接口与状态

配置使用 defaults 加实验 YAML 的分节覆盖，模块字段在同一 `modules` 节中逐字段合并。未知开关、错误类型或 TODO 功能启用时立即报错。

| 模块 | 状态 | 负责人/接口 |
|---|---|---|
| Color Jitter | 已实现，仅训练 RGB | A，datasets/data.py |
| MixStyle | 已实现，浅层 layer1/layer2，eval 恒等 | A，models/domain.py |
| Fourier Style Mix | TODO，开启报错 | A；只能与训练样本混合，固定幅度/相位定义 |
| 自适应风格扰动 | TODO，开启报错 | A；先明确适应信号和强度约束 |
| Boundary Auxiliary Head | 已实现，解码特征→1 通道 | B，models/unet.py |
| Boundary Loss | 已实现，类别平衡 BCE，排除 255 邻域 | B，losses/boundary.py |
| Boundary-Guided Skip Fusion | TODO，开启报错 | B；逐级输入/输出形状须保持兼容 |
| Weighted CE | 已实现，四个正有限权重 | C，losses/segmentation.py |
| Class-aware Sampling | C2 以图内像素占比相对全局占比采样；兼容模式保留旧出现频率实现 | C，datasets/class_scale.py、datasets/sampling.py；五轮验证完成 |
| Scale-aware Sampling | C3 区域信息引导图像级采样，五轮筛选及四十轮正式实验完成 | C；需启用 class_scale.enabled，详见 c_protocol.md |
| CSAS | C4 类别/尺度分布等权混合，五轮验证未超过 C3，暂不默认采用 | C；保留独立接口，不宣称稳定收益 |
| 目标保留裁剪 | C6 已通过模拟/真实工程检查，40轮及唯一提交完成，Private0.50979 | C，`target_crop.enabled`，训练 Dataset 接口；[规则与门禁](c6_target_retention_plan.md) |
| 当前视图缩小增强 | C7已实现；模拟/恢复及训练标签几何检查通过，40轮及唯一提交完成，Private0.49523；不默认推荐 | C，`context_scale.enabled`；保持Baseline原裁剪，再低概率整视图缩小并以255填充标签；[本地手动指南](c7_local_manual_plan.md) |

统一模型：eval 返回 `[B,4,H,W]` logits；开启边界训练时返回 `{'logits':..., 'boundary':[B,1,H,W]}`。边界损失额外系数默认 0.1，未经过效果验证。当前边界头通道 16 对应原 SMP 默认 U-Net decoder；若更改 decoder 通道必须同步修改。

Weighted CE 的归一化沿用原有效像素数量，而非权重总和。C1 按训练像素分布将权重期望归一化为 1，保留 Dice 定义。启用 class_scale.enabled 后，统计缓存绑定清单、标签内容和实现，启动时核验，每轮不再扫描全部训练标签；旧出现频率兼容模式仍可能扫描标签。结果与适用范围见 [C 阶段报告](c_stage_report.md)。

专项评价：A 使用五种固定扰动的独立结果及平均 mIoU；B 使用 Boundary F1；C 分支新增 micro/small/medium/large 语义区域检测精确率、召回率与 F1，完整定义见 [C 协议](c_protocol.md)。不是尺度像素 IoU。

C8仅源域共享U-Net低分辨率辅助视图，原512主监督不变。通过模拟前反向/恢复、关闭等价性和两个真实AMP批次检查，尚无正式效果。与A/B及其他C策略互斥；见 [首轮计划](operations/c8_c9_first_pair_20261212.md)。C9复用目标保留裁剪，仅将C6最小尺度改为0.8。

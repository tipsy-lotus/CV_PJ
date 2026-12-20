# 模块接口与状态

配置使用 defaults 加实验 YAML 的分节覆盖，模块字段在同一 `modules` 节中逐字段合并。未知开关、错误类型或 TODO 功能启用时立即报错。

| 模块 | 状态 | 负责人/接口 |
|---|---|---|
| Color Jitter | 已实现，仅训练 RGB | A，datasets/data.py |
| MixStyle | 已实现，浅层 layer1/layer2，eval 恒等 | A，models/domain.py |
| Fourier Style Mix | 已实现，见 configs/ablations/A_fourier.yaml | 训练批次按 probability 触发，批内随机循环配对。逐图抽取 w ~ U(0, max_weight)，RGB 共用 w。全频幅度取 (1-w)A源 + wA参考，保留源相位，逆变换后截到 [0,1]，标签不变。 |
| 自适应风格扰动 | TODO，开启报错 | A；先明确适应信号和强度约束 |
| Boundary Auxiliary Head | 已实现，解码特征→1 通道 | B，models/unet.py |
| Boundary Loss | 已实现，类别平衡 BCE，排除 255 邻域 | B，losses/boundary.py |
| Boundary-Guided Skip Fusion | Implemented (opt-in) | B: [implementation and ablation](bgsf.md) |
| Weighted CE | 已实现，四个正有限权重 | C，losses/segmentation.py |
| Class-aware Sampling | 已实现，按训练图片类别出现频率逆频率求和，有放回 | C，datasets/sampling.py |
| Scale-aware Sampling | TODO，开启报错 | C；定义面积阈值、裁剪概率与无目标回退 |
| CSAS | TODO，开启报错 | C；在类别/尺度两个单模块验证后实现 |

统一模型：eval 返回 `[B,4,H,W]` logits；开启边界训练时返回 `{'logits':..., 'boundary':[B,1,H,W]}`。边界损失额外系数默认 0.1，未经过效果验证。当前边界头通道 16 对应原 SMP 默认 U-Net decoder；若更改 decoder 通道必须同步修改。

Weighted CE 的归一化沿用原有效像素数量，而非权重总和；实验报告应说明该定义。权重绝对尺度会影响 CE 与 Dice 的相对强度，建议预先规范权重均值。采样器每轮重新扫描训练标签的实现便于审计但有额外 IO，缓存优化属于后续任务，缓存必须绑定训练清单哈希。

专项评价：A 使用五种固定扰动的独立结果及平均 mIoU；B 使用 Boundary F1；C 已有四类别 Dice/IoU 和训练区域统计，尺度分层召回/IoU 指标 TODO，需先定义语义区域匹配准则。不要把未实现专项指标写入论文。

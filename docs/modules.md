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
| Class-aware Sampling | 已实现，按训练图片类别出现频率逆频率求和，有放回 | C，datasets/sampling.py |
| Scale-aware Sampling | C 分支已实现图像级采样，工程验证中 | C；需启用 class_scale.enabled，详见 c_protocol.md |
| CSAS | C 分支已实现类别/尺度分布混合，工程验证中 | C；不预设有效，需独立实验筛选 |

统一模型：eval 返回 `[B,4,H,W]` logits；开启边界训练时返回 `{'logits':..., 'boundary':[B,1,H,W]}`。边界损失额外系数默认 0.1，未经过效果验证。当前边界头通道 16 对应原 SMP 默认 U-Net decoder；若更改 decoder 通道必须同步修改。

Weighted CE 的归一化沿用原有效像素数量，而非权重总和；实验报告应说明该定义。权重绝对尺度会影响 CE 与 Dice 的相对强度，建议预先规范权重均值。采样器每轮重新扫描训练标签的实现便于审计但有额外 IO，缓存优化属于后续任务，缓存必须绑定训练清单哈希。

专项评价：A 使用五种固定扰动的独立结果及平均 mIoU；B 使用 Boundary F1；C 分支新增 micro/small/medium/large 语义区域检测精确率、召回率与 F1，完整定义见 [C 协议](c_protocol.md)。不是尺度像素 IoU。

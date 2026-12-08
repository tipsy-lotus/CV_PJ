# 工程验证记录

日期：2026-12-09。本次仅模拟数据测试，没有重跑真实数据 Baseline，没有产生新的 Kaggle 成绩。

## 环境

Windows；Python 3.9.25；PyTorch 2.5.1 / torchvision 0.20.1 / CUDA 12.1；SMP 0.5.0；timm 1.0.30；NumPy 2.0.2；Pillow 11.3.0；PyYAML 6.0.2；SciPy 1.13.1；RTX 4070 Laptop GPU（8GB）。

## 自动测试

`python -m pytest -q`：11 passed，24.95 秒。

- 模块全关闭时，同随机种子下与原 SMP ResNet34-U-Net 前向逐值一致。
- Baseline、A、B、C、组合开关：模拟图像前向、反向、权重保存和加载。
- 四类全局混淆矩阵指标，255 标签忽略，全忽略目标损失有限且可反向。
- 类别采样相同种子可复现，加权 CE 可反向。
- CPU 两轮模拟训练：一轮后保存退出，再恢复，与连续两轮的模型张量和优化器状态逐值一致；epoch 记录不重复。
- TODO 模块显式开启时报错。

## 命令行与 GPU

- A+B+C：4 个训练样本、4 个验证样本，512×512、batch 2、1 epoch、AMP，训练和保存完成。峰值 PyTorch allocated 显存 800.13 MiB；这是模拟数据工程检查，未覆盖真实数据 IO、长期训练或所有 CUDA 内存开销。
- 上述权重的 clean 和五种固定扰动评价正常输出。
- CPU 预测 4 张模拟图像，输出与原图同尺寸的四类 PNG。
- RLE 导出 16 行；逐行解码回原始二值 mask，16/16 一致。
- 训练集统计脚本：每类 3968 像素、ignore 512 像素，与构造值一致。
- 批量实验脚本已验证打印命令；未执行真实实验。

模拟输出保存在本地 `.smoke/` 并被 Git 忽略。测试发生在首次 Git commit 前，模拟运行的环境文件中 commit 为 null；提交后新实验会记录真实 commit。

GitHub Actions CPU 工作流已配置，尚未在 GitHub 执行。历史 Baseline 记录和缺失元数据见 [已有结果](results/README.md)。

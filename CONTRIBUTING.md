# 协作规则

- main：可运行的公共 Dataset、Baseline、指标和训练接口。
- feature/domain-generalization：A，数据风格增强与 MixStyle 等。
- feature/boundary-enhancement：B，边界监督与跳跃融合。
- feature/class-scale：C，统计、损失权重和类别/尺度采样。

从 main 创建/更新功能分支；每次 PR 聚焦一种方法。同步公共接口后先运行 `python -m pytest -q`。PR 附配置差异、测试证据、消融指标和资源成本；未经真实训练的功能明确写“仅工程验证”。共享接口改动需至少一名其他成员 review。

数据、模型、API key 不进入 Git。权重通过外部存储共享，记录哈希与配置；不要向公开 PR 粘贴敏感下载凭据。logs/checkpoints 仅保留空目录标记，实际运行统一保存 outputs/<experiment>。

本地首次初始化不自动创建远程或推送。确认仓库名及公开/私有后才创建 GitHub 仓库，并在远程配置 main 分支保护与 PR 检查。

# 协作规则

- main：可运行的公共 Dataset、Baseline、指标和训练接口。
- feature/domain-generalization：A，数据风格增强与 MixStyle 等。
- feature/boundary-enhancement：B，边界监督与跳跃融合。
- feature/class-scale：C，统计、损失权重和类别/尺度采样。

从 main 创建/更新功能分支；每次 PR 聚焦一种方法。同步公共接口后先运行 `python -m pytest -q`。PR 附配置差异、测试证据、消融指标和资源成本；未经真实训练的功能明确写“仅工程验证”。共享接口改动需至少一名其他成员 review。

数据、模型、API key 不进入 Git。权重通过外部存储共享，记录哈希与配置；不要向公开 PR 粘贴敏感下载凭据。logs/checkpoints 仅保留空目录标记，实际运行统一保存 outputs/<experiment>。

远程为用户创建的公开仓库 [tipsy-lotus/CV_PJ](https://github.com/tipsy-lotus/CV_PJ)。成员从对应功能分支提交，通过 Pull Request 合并到 main。main 分支保护和强制 PR 检查尚未在远程配置；当前评审要求属于团队协作规范。

同步公共代码示例（先提交或妥善保存自己的修改）：

```bash
git fetch origin
git switch feature/domain-generalization
git merge origin/main
python -m pytest -q
git push -u origin feature/domain-generalization
```

首次克隆后请安装依赖，并通过 `--data-root` 指定本机数据目录。不要将个人路径、账号或密钥写入公共配置。

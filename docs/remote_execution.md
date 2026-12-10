# 服务器实验与自动提交文件流程

2026-12-10 新授权与部署更新：当前 C1b 的提交已迁移到服务器，本地旧上传队列已撤销并停止。用户扩展为包含 C1b 的最多四轮研究预算，目标 Private >= 0.65，详见 [服务器迭代阶段](server_iteration.md)。下文“凭据不传服务器”“上传仅在本机执行”“不自动启动下一轮”的表述描述迁移前的授权范围，由上述新授权更新；服务器 AI 研究代理已安装 CLI、尚待本人登录认证，不能将训练/提交守护进程视为完整研究循环。

用户已授权后续实验优先在 Ubuntu/ROCm 服务器运行，并通过 SSH 密钥进行文件传输。密码和私钥不进入仓库。实际主机、当前运行目录与本地同步位置记录在本机忽略目录 `logs/remote_control/`，公共文档不固定私人地址。

## 本次已接管的范围

接管正在运行的 C1b、最多 40 epoch，不启动第二份训练、不重启或修改其训练源代码，不自动增加候选或延长预算。已有主训练进程及其四个 DataLoader 子进程正常保留。

固定的 946 张 Kaggle 输入已传至服务器并逐文件验证 SHA-256。它们只用于最终预测，不进入训练、统计、调参或模型选择。当前训练结束前，后台任务不加载 GPU 模型。

## 完成后的自动流程

`scripts/watch_submission.py` 监测单个明确的输出目录：

1. 读取训练进程及已保存的 epoch 状态；暂停或中断时等待，不擅自恢复训练。
2. 只有 final_results 已存在、epoch 数符合配置且训练进程退出，才开始后处理。
3. 核对最佳验证 Dice 与历史记录、best checkpoint 的 epoch/config；不根据 Kaggle 分数选权重。
4. 调用现有 predict 和 submit_kaggle 入口，生成原图尺寸的四类 mask 与 CSV。
5. 检查全部 ID、每图四行、原尺寸、类别 ID、RLE 范围与全部解码回环。
6. 写入 `submission_ready.json`，包括 CSV、验证报告、最佳/最近 checkpoint、配置、环境、指标、日志的 SHA-256 清单。

每次后处理使用独立 attempt 目录，不覆盖旧预测。单实例锁避免重复任务。后处理失败会记录 failed 和错误日志，不自动更改推理参数或启动新训练。当前服务器的副本部署在 logs/automation 下，避免切换正在训练的 Git HEAD。

`scripts/pull_remote_submission.py` 在本机后台运行，每分钟读取该实验状态；ready 后下载清单中的文件，先写 partial、检查字节数和 SHA-256，再转为正式文件。断网可重试，已校验的文件跳过，完成后退出。每个实验目录有跨进程锁，Windows 客户端隐藏运行，不弹出 SSH 窗口。

本地下载目录为 `outputs/remote_runs/<实验目录名>/`，不会覆盖用户在 PJ 根目录的 Baseline 权重和 CSV。源权重与服务器文件均保留，不自动删除。

## 状态与恢复

- 服务器：实验目录中的 `postprocess_status.json`、`submission_ready.json`；后台日志在 logs/automation。
- 本机：对应下载目录中的 `sync_status.json`、`remote_status_latest.json`；完成后有 download_manifest.json。
- 本机关闭或休眠时无法继续下载；服务器训练和生成 CSV 不受 SSH 断开影响。本机再次可用后可重新启动同步客户端，已完成文件会校验后跳过。
- 台式机停机或训练进程退出时，后台仅报告 training_not_running 并等待。用户要求暂停时仍通过公共 STOP_AFTER_EPOCH 边界机制处理。
- 默认流程只生成和回传提交文件；上传 Kaggle 必须有对应实验的明确授权，不自动启动下一轮研究实验。

## 本轮新增的单次 Kaggle 提交授权

用户于 2026-12-10 明确授权当前 C1b 的最终文件生成后提交一次，并在本机保存了 API 凭据。只读提交历史核验已通过，能够找到此前 C3 的实际评分。官方 CLI 安装在 logs 下独立的 Python 环境，不修改训练依赖；凭据保存在本机忽略目录，不进入 Git、不传服务器。

`scripts/upload_finished_submission.py` 只接受授权中指定的单个实验，等待完整下载清单和校验状态完成；再次检查 CSV SHA-256、946 图/3784 行、原图 RLE 校验报告、模型与实验配置。按最佳验证轮次命名上传副本，字节保持不变，然后使用官方 CLI 上传。

上传前先持久化一次尝试记录，描述中带唯一运行名和 CSV 摘要；恢复时先查已有提交，不重复上传。响应不明确时停止并要求核对，不盲目重试非幂等提交。GET 查询可重试；提交后只读轮询评分并保存回执、提交 ref 和 public/private score。

本轮授权不延伸到其他候选。可撤销本机忽略目录中的授权标志。上传由本机客户端执行，本机需开机联网；关机后需重新启动同步和提交客户端，服务器训练及文件生成不受影响。

通用同步重启示例（替换主机和目录）：

```bash
python -u -m scripts.pull_remote_submission --host user@server --remote-run /home/user/workspace/CV_PJ/outputs/run --output outputs/remote_runs/run
```

## 验证证据

提交验证器的正常回环、越界、重复 ID、像素不一致和缺行共 5 项测试通过。实际 SSH 下载工程小文件、字节数与 SHA-256 校验、自动退出已验证。当前服务器任务和本机单实例客户端均通过进程与心跳核验；真实 C1b 的最终提交仍需等训练完成后生成，不把工程验证冒充已完成的研究结果。

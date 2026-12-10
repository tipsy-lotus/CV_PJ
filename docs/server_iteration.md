# 服务器研究迭代阶段

最新状态：C1b 已完成并取得负结果，C5 为第 2/4 轮、正在训练。C5 的本机 uploader 已在零次尝试时撤销并停止，现使用通过官方存储会话预检的唯一服务器上传队列；本机只读回传。当前记录见 [阶段汇总](results/c_server_stage/README.md) 和 [存储端点适配](storage_transport.md)。下文接管 C1b 时的中途进度及网络故障属于历史证据。

用户于 2026-12-10 授权本阶段最多四个正式实验（包含已经运行的 C1b），每个最多 40 epoch、一次 Kaggle 提交。目标 Private >= 0.65，历史 U-Net 为 Private 0.57960 / Public 0.51605。目标不代表预期收益，也不是已取得的结果。

## 固定设置

随机初始化 ResNet34-U-Net、四类别、ignore_index=255；默认仅研究 C，A/B 关闭。复用训练、评价与推理入口。统计只使用训练集，固定验证 Macro Global Dice 选择最佳权重。每轮改变一个主要因素，正式启动前提交代码，使用唯一输出目录。单次一个 AMP 训练进程，不重跑 Baseline、不修改 main、不删除旧资产。

每轮结束生成并校验一次 CSV，提交一次并记录 SHA-256、提交 ref、回执和评分。不根据测试阈值搜索或试交多个 epoch；榜单反馈作为探索证据，不能当作独立最终测试。四轮预算用尽或连续三轮未改善时停止新增实验并报告，不为达到目标自行追加预算。未达到 0.65 不宣称评分目标完成。

## 接管证据

- C1b 的原训练进程与预测 watcher 已通过 `/proc/<pid>/cmdline` 核验，未重复启动或修改其运行源码及 Git HEAD。
- 本次检查时完成 28/40 epoch：验证 Dice 0.96002424、mIoU 0.92381834、small-region F1 0.80987910、峰值 allocated 2114.38 MiB。这是中途合成验证结果，不是 Kaggle 成绩。
- 服务器独立 Kaggle CLI 环境只读认证成功，既有提交历史两条，无当前 C1b 提交。训练 ROCm 环境未改变。
- 本地单次上传授权已撤销，两个 Windows Python launcher/worker 进程已停止；随后才启动服务器 uploader。
- 服务器 uploader 已核验真实进程，处于 `waiting_for_validated_server_artifacts`。训练、预测、提交通过独立会话运行，不依赖笔记本 SSH 连接。
- 本机针对既有及服务器提交路径的 16 项测试通过：授权、SHA、文件路径约束、去重、响应不明确禁止重传、946 图 / 3784 行和 RLE 回环。

## 部署与记录

`scripts/upload_finished_submission.py` 保留原本下载后提交模式，同时支持授权文件 `execution_location: server`。服务器直接读取同一运行的 `submission_ready.json`，验证全部 artifact 的路径、大小和 SHA，并校验已授权配置 SHA，然后复用单次比赛提交和只读评分轮询逻辑。后续候选使用新配置授权，必须显式提供 `research_method`、`submission_prefix` 和完整配置 SHA。通用路径强制 C-only、固定模型/训练公共设置，拒绝重跑未加 C 因素的 Baseline。提交文件按方法前缀命名，不冒用 C1b 身份。

实际地址、私有授权、四轮预算、凭据和后台 PID 均存于忽略目录 `logs/automation/`，不写入公共配置。凭据经 SSH 加密传输，目录 0700、文件 0600。CLI 使用隔离环境，提交代码副本部署在忽略目录，不切换正在训练的仓库 HEAD。

实验目录保存 `postprocess_status.json`、`submission_ready.json`、`kaggle_upload_status.json`、`kaggle_submit_receipt.txt` 和 `kaggle_score.json`；后两项只有实际发生后才存在。训练本身保留完整 best/last checkpoint、配置、环境、历史指标和日志。单实例锁与上传前持久化 ledger 共同防止重启后重复提交；未知响应要求只读核对，不自动重传。

现有本地同步客户端继续下载并验证训练/预测资产。独立的 `scripts.sync_remote_score` 客户端通过只读 SSH 同步上传 ledger、回执和评分，验证逐文件 SHA-256 和提交 ref 一致性；没有任何上传权限或 POST 逻辑。笔记本关机后客户端需要重新启动，已通过 SHA 校验的训练资产会跳过。服务器停机后不能假定任务仍在运行，须先检查真实进程，再使用原配置从完整 checkpoint 恢复。

```bash
python -m scripts.sync_remote_score --host user@server --remote-run /home/user/workspace/CV_PJ/outputs/run --output outputs/remote_runs/run
```

只读评分回传另外四项测试通过，涵盖成功同步、错误 ref、摘要篡改和越界文件名；加上提交验证共 20 项针对性测试通过。

## AI 研究代理状态

接管时服务器有 tmux，但没有 codex、node、npm，也没有 Codex 登录文件。后续已从 OpenAI 官方发布包安装 Codex CLI 0.175.0 到服务器用户目录，下载与迁移后均验证官方 SHA-256；没有修改 ROCm 环境或启用付费 API。`codex login status` 实际返回 `Not logged in`。当前训练、预测和上传已经独立部署；“读取结果后自主改代码”的代理仍缺少本人登录，不能将 shell watcher 或 tmux 描述成已运行的研究代理。已通知用户在服务器执行 `~/.local/bin/codex login --device-auth` 并本人完成浏览器登录，不收集密码、验证码或令牌。认证完成后仍需按四轮预算交接，防止本地和服务器同时启动下一轮。

后续本人登录返回 403。一次无凭据、无效 client ID 的官方认证端点诊断返回 JSON 403，并明确包含地区不受支持错误；未创建实际设备登录码。当前未认证原因已登记为网络访问条件受限，需要用户解决服务器访问条件。未启动研究代理，也不重复申请设备码；本机研究控制及服务器 GPU 训练/预测/Kaggle 上传不依赖该认证。

后续候选在 C1b 完成后依据训练/验证诊断及其一次探索性提交确定；当前不预先宣称某模块有效，不直接重复已在真实域退步的 C3 组合。

## 有限预算的研究调度器

`scripts.research_controller` 读取真实实验目录中的完成记录、上传 ledger 和评分，核对提交 ref；预算中手填的 `state` 或分数不能替代实际记录。只有当前轮已评分、无训练进程、代码分支正确且工作区干净、本人登录有效时，才调用一次 `codex exec`，要求代理分析并登记最多一个新实验。每次调用先持久化调度记录；响应异常或前次调用结果不明时停止核对，不自动重放。

调度器检查四轮上限、连续三轮未改善、用户停止标记及 `STOP_AFTER_EPOCH`。它使用 workspace-write 和自动审批，不使用 sandbox/审批绕过参数，不指定额外模型或付费 API。每次代理返回后，检查阶段授权字段及既有实验登记未改变，且只新增一轮。观察到 0.65 只触发停止新增实验和报告要求，不把评分条件冒充整个科研交付已完成。

## C1b 文件传输的 IPv6 修复

C1b 完成后，原官方 CLI 卡在 IPv6 SYN_SENT 连接。冻结该 CLI 后检查：仍打开的提交 CSV 偏移为 0，进程总读取字节数小于 CSV 大小；官方 2.2.5 同步调用源码明确在 `upload_complete` 成功返回后才调用 `create_submission`。因此可证明当前尚未进入比赛提交调用。保留该证据及源码 SHA 后，只终止该上传客户端；训练此前已完成，权重和 CSV 未变。

网络修复只影响 Kaggle CLI 进程：`scripts.kaggle_ipv4_cli` 将 urllib3 地址族限制为 IPv4，不修改 Ubuntu 全局网络或 ROCm。恢复必须再确认原客户端和 uploader 都已退出、只读历史没有本轮记录、IPv4 预检通过，并用授权绑定的证据 SHA 放行。原尝试 ledger 与回执保留，传输尝试次数累计；比赛提交限额仍为一次。该特例最多允许一次传输恢复，已读文件、缺少证明、有提交 ref 或响应不明时仍拒绝重发。当前恢复门禁及其他提交测试共 45 项通过；实际成功与否以保存的 Kaggle ref/评分为准。

服务器 IPv4 公共存储连接预检仍超时，因而没有在服务器进行第二次传输。本机既有网络对公共 Google API 预检返回 HTTP 404（成功连接）。本轮采用有条件的本机回退：先撤销服务器上传授权、确认原进程退出，保存证据；本机恢复门禁会实时通过只读 SSH 再核查远程队列已撤销且原进程不存在，然后才允许同一 CSV 的一次传输恢复。跨主机门禁等 48 项针对性测试通过。旧的本机评分同步客户端需要停止，避免把服务器旧状态覆盖回本机上传 ledger。该回退不代表服务器网络已修复；笔记本关机后的独立上传仍需要解决服务器存储端点访问。

`--inspect-only` 只读输出当前决策，不启动模型、训练或代理。实际服务器部署后先用该模式核查；本人登录及所有权交接前，调度器保持未启动。32 项针对性测试通过，其中 12 项覆盖当前轮未完成、伪造登记状态、提交 ref 不匹配、预算耗尽、连续无改善、暂停和重复运行身份等调度条件。

# Kaggle 存储传输端点适配

服务器能访问 Kaggle API 和 `storage.googleapis.com`，但连接 `www.googleapis.com` 超时。Google 的 [官方端点文档](https://cloud.google.com/storage/docs/request-endpoints) 明确同时支持两种 JSON API 主机，并推荐 `storage.googleapis.com`；上传推荐路径为 `/upload/storage/v1/b/<bucket>/o`。

`scripts.kaggle_ipv4_cli` 仍运行官方 Kaggle CLI，仅在当前进程使用 IPv4，并将旧主机的标准 JSON 可续传会话 URI 改为官方推荐主机。路径和 query 原样保留。只有 HTTPS、标准端口、无 userinfo、无 fragment、恰好一个非空 upload_id、无主机绑定签名的 URI 可以改写；已使用推荐主机的 URI 保持不变。签名 URI 不能擅自修改主机，未知 URI 不作适配。未关闭 TLS 验证，也未把请求转发到第三方服务。

实际服务器验证使用一个 64 字节容量的临时上传会话，只发送 `Content-Length: 0`、`Content-Range: bytes */64` 查询续传状态，未发送文件内容、未调用比赛提交接口。HTTP 返回 308 且无已存储 Range，确认查询成功、已存储零字节。[验证记录](results/c_server_stage/storage_endpoint_probe.json)不含会话 URI 或令牌。这是传输协议验证，不是新的模型实验、比赛提交或评分；大文件的实际完成仍以对应实验的回执和评分为准。

客户端异常日志还会清除 API key、upload_id 和签名等敏感查询参数。59 项针对性测试通过，包括 URL allowlist、拒绝签名 URI、query 不变、重复/空 upload_id，以及回执脱敏。

迁回服务器前必须撤销并停止当前本机 uploader，确认尚无上传尝试和提交 ref；随后登记服务器的唯一授权队列，绑定运行名、配置 SHA 和一次比赛提交限额。下载客户端可以继续保留；只读评分同步在本机 uploader 停止后再启动，避免两个进程写同一上传 ledger。迁移不修改正在训练的代码 checkout、模型、数据或 checkpoint。Codex 认证的地区限制是另一项问题，此适配没有解决服务器研究代理登录。

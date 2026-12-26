# VideoMind

VideoMind 是一个命令行视频分析助手。输入本地文件路径或在线视频链接，即可查询内容、按时间回看、对比多个视频、生成摘要、Markdown 笔记和交互式 HTML 演示。

当前版本为 v24。单 Agent 通过 LangChain 调用五个工具，后台 Worker 通过 RabbitMQ 接收任务，用 yt-dlp、FFmpeg 和百炼 Fun-ASR 获取资料。PostgreSQL 保存任务和证据。检索使用 BM25 和本地 multilingual-e5-small（384 维）+ pgvector，经过 RRF 融合和特征重排序返回可追溯片段。

## 首次安装或升级

在项目根目录使用 uv 和 Python 3.12。确保 FFmpeg 和 FFprobe 可用，PostgreSQL 已启动且启用 pgvector。项目的 Compose 文件只启动 RabbitMQ。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

在 `.env` 配置模型和数据库。使用本地 Compose 时填写 `RABBITMQ_DEFAULT_USER` 和 `RABBITMQ_DEFAULT_PASS`，已有实例沿用其实际凭据。外部服务可直接设置 `RABBITMQ_URL`。没有可用字幕时，音频会发给百炼转写。首次安装或升级后执行一次以下命令，保留已有 v24 数据。

~~~powershell
uv run main.py --init-db
uv run main.py --reindex
~~~

新视频由 Worker 自动建索引。已有视频用 `--reindex` 补建缺失或过期的向量。模型位于 `.videomind/models/multilingual-e5-small/`，缺少时仅用 BM25。可在根目录运行 `uv run python -c "from videomind.rag.embedding import ensure_model; ensure_model(download=True, multilingual=True)"` 安装。加 `--trace` 查看各阶段排名。详见[短视频系统评测](docs/reports/short-v24.md)。

## 日常启动

第一个终端启动队列和 Worker。已有同名容器时可在 Docker Desktop 中启动。

~~~powershell
docker compose up -d rabbitmq
uv run worker.py
~~~

第二个终端启动对话。下次使用相同的会话名可以恢复视频列表和当前选择。

~~~powershell
uv run main.py --session demo
~~~

依次输入以下内容。可以在解析期间请求全片总结。

~~~text
帮我分析这个视频 "agent/tests/fixtures/demo.mp4"
/progress
视频里空值缓存多久？
概括这个视频
把刚才的内容整理成 Markdown 笔记
/videos
/exit
~~~

输入 `/` 查看命令。`/history` 按视频标注最近 10 轮，`/history 2` 回看上一页。`/compact` 按视频分组压缩早期对话，原文保留。`/clear` 仅在交互终端输入“确认清空”后删除整个当前会话的记忆，保留视频、解析任务和文件。

`.env` 中的 `VIDEOMIND_COMPRESSION_MODE` 可选 `auto`、`manual`、`off`，自动阈值默认 0.8。项目预算上限为 1M tokens，请把 `VIDEOMIND_MODEL_CONTEXT_TOKENS` 设为所用模型实际总窗口，系统会扣除输出预留和估算余量。修改后重启 CLI。

加入其他视频后可以说“切回第一个视频”或“比较前两个视频”。笔记和演示保存在 `outputs/notes/` 和 `outputs/demos/`。允许向支持图片的模型发送截图时加 `--vision`，查看工具名时加 `--trace`。

退出对话不停止独立 Worker。已解析区间可直接提问。需要后续片段或全片资料时，看到“问题已保存”即可继续聊天或退出。Worker 会在资料就绪后执行续答，可能产生模型费用。重新进入同一会话可查看结果，`/progress` 可查看当前视频待答问题。详见[架构说明](docs/architecture.md)和[实施计划](建议.md)。

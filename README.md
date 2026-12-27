# VideoMind

VideoMind 是一个面向简体中文和英文视频的命令行助手。输入本地视频路径或在线链接，就能按时间提问、总结全片、比较多段视频，也能生成 Markdown 笔记和交互式 HTML 演示。

视频在后台分段处理。已经解析的部分可以立即提问，需要等待的问题会自动续答。重新打开同名会话可继续对话。

## 快速开始

准备 uv、Python 3.12、FFmpeg 和 FFprobe。先在 PostgreSQL 目标库中启用 pgvector（`CREATE EXTENSION IF NOT EXISTS vector;`）。仓库的 Docker Compose 只启动 RabbitMQ。

在项目根目录用 PowerShell 执行以下命令。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

参照 [.env.example](.env.example) 填写 `.env`，配置主模型的 `API_KEY`、`BASE_URL`、`MODEL`，数据库连接 `VIDEOMIND_POSTGRES_DSN` 和 RabbitMQ 账号密码。语音转写和画面分析还需 `DASHSCOPE_API_KEY`。

首次运行或升级时，先停止旧 Worker，再初始化数据库并准备本地向量模型。

~~~powershell
docker compose up -d rabbitmq
uv run main.py --init-db
uv run python -c "from videomind.rag.embedding import ensure_model; ensure_model(download=True)"
uv run main.py --reindex
~~~

日常使用时保持数据库和 RabbitMQ 运行，打开两个终端。

| 终端 | 启动命令 |
| --- | --- |
| 后台视频处理 | `uv run worker.py` |
| 交互问答 | `uv run main.py --session demo` |

## 试一试

在问答终端依次输入以下内容。仓库自带短视频和字幕，也可以替换为自己的视频路径或可访问链接。

~~~text
帮我分析这个视频 "agent/tests/fixtures/demo.mp4"
/progress
视频中空值缓存多久？
把刚才的内容整理成笔记
/videos
/exit
~~~

输入 `/` 查看命令。加 `--trace` 查看工具和 Token 用量。画面问答需要设置 `DASHSCOPE_VISION_ENABLED=true` 并加 `--vision`。模型服务会接收相关文本，缺少字幕时百炼会接收音频，按需分析画面时会发送截图，均可能产生费用。

## 技术与文档

Python 和 LangChain 负责 Agent 决策。RabbitMQ 将视频任务交给 Worker，使用 yt-dlp、FFmpeg 和 Fun-ASR 处理媒体。PostgreSQL 与 pgvector 保存资料和记忆，BM25 与 E5 向量检索经 RRF 融合和重排序返回证据。主模型使用 DeepSeek，视觉与 OCR 使用阿里云 Qwen。

[使用与维护](docs/usage.md) · [架构说明](docs/architecture.md) · [自动评测](evaluation/README.md) · [开发问题复盘](docs/问题复盘/README.md)

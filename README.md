# VideoMind

VideoMind 是一个支持简体中文和英文的长视频分析助手。上传本地视频或粘贴 B 站、YouTube、抖音的单视频链接，就能在同一会话里提问、总结全片、比较多段视频。

- **边解析边问**。已完成的片段可以立即查询。需要等待的问题会在资料就绪后自动续答。
- **回看证据**。展开回答下的时间戳，可定位本地播放器，或打开在线视频原站。在线解析和跳转能力受平台限制。
- **保存成果**。在工作台预览和下载 Markdown 笔记与交互式 HTML 演示，重新登录可继续对话。

## 快速开始

准备 Python 3.12、uv、Node.js 22.12+、npm、FFmpeg、FFprobe 和 Docker。先在 PostgreSQL 15+ 的目标库中启用 pgvector（`CREATE EXTENSION IF NOT EXISTS vector;`）。仓库的 Docker Compose 只启动 RabbitMQ。

**1. 初始化环境**。在项目根目录打开 PowerShell。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run python -c "import secrets; from dotenv import dotenv_values,set_key; dotenv_values('.env').get('VIDEOMIND_JWT_SECRET') or set_key('.env','VIDEOMIND_JWT_SECRET',secrets.token_urlsafe(48))"
~~~

参照 [.env.example](.env.example) 填写 `.env`。配置主模型的 `API_KEY`、`BASE_URL`、`MODEL`，数据库连接 `VIDEOMIND_POSTGRES_DSN` 和 RabbitMQ 用户名、密码。语音转写和画面分析还需 `DASHSCOPE_API_KEY`。提问会向模型服务发送相关文本，转写和画面分析会分别发送音频和截图，可能产生费用。

**2. 准备数据库和工作台**。首次安装或从旧版升级时，先停止旧服务。已有 RabbitMQ 实例可跳过第一行。

~~~powershell
docker compose up -d rabbitmq
uv run main.py --init-db
uv run python -c "from videomind.rag.embedding import ensure_model; ensure_model(download=True)"
uv run main.py --reindex
npm --prefix frontend ci
npm --prefix frontend run build
~~~

**3. 启动**。以后保持数据库和 RabbitMQ 在线，只需执行以下命令。

~~~powershell
uv run --locked python -m scripts.serve
~~~

打开 [VideoMind](http://127.0.0.1:8000/)，注册登录并新建会话。添加视频后，试着问“能用三句话概括这段视频吗？”或“这两个视频对同一问题的解释有什么不同？”

启动器同时运行 FastAPI 和 Worker。加 `--workers 2` 可启用两个 Worker 进程。[就绪检查](http://127.0.0.1:8000/ready) 可以查看消费者数量和协调状态。按 Ctrl+C 或另开终端执行 `uv run python -m scripts.serve --stop` 停止。

## 命令行

只使用 CLI 时可以跳过前端构建和 JWT 配置。先运行 `uv run worker.py`，再在另一终端执行 `uv run main.py --session demo`。如果工作台的 Worker 已在运行，可直接启动 CLI。Web 账户和 CLI 会话相互隔离。

~~~text
帮我分析这个视频 "agent/tests/fixtures/demo.mp4"
视频中空值缓存多久？
把刚才的内容整理成笔记
/exit
~~~

输入 `/` 查看命令。启动时加 `--trace` 查看工具调用和 Token 用量。画面分析需配置 `DASHSCOPE_VISION_ENABLED=true`，再开启网页中的「画面分析」或使用 CLI 的 `--vision`。

## 技术与文档

Vue 3 + TypeScript 提供工作台，FastAPI 通过 SSE 推送进度和回答。LangChain 与 DeepSeek 负责工具调用，RabbitMQ 分发视频任务，Worker 使用 yt-dlp、FFmpeg、Fun-ASR 和 Qwen 处理视频。PostgreSQL 与 pgvector 保存资料和记忆，检索使用 BM25、E5、RRF 和重排序。

[架构](docs/architecture.md) · [前端](frontend/README.md) · [后端 API](backend/README.md) · [使用与维护](docs/usage.md) · [自动评测](evaluation/README.md) · [并发与恢复测试](docs/reports/web-load.md) · [开发复盘](docs/问题复盘/README.md)

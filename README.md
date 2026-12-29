# VideoMind

VideoMind 是一个支持简体中文和英文的长视频分析助手。上传本地视频或粘贴 B 站、YouTube、抖音的单视频链接，就能在同一会话里提问、总结全片、比较多段视频。

- **边解析边问**。已完成的片段可以立即查询。需要等待的问题会在资料就绪后自动续答。
- **会话视频**。请在对话框中发送链接和问题，或拖入视频后发送。右侧可切换视频、查看各自的解析进度。
- **总结与笔记**。在网页中直接用自然语言请求概括视频或生成 Markdown 笔记。视频列表和解析进度统一显示在右侧面板。
- **动态演示**。可以问“用动画演示视频里的滑动窗口”或“逐步演示 TCP 三次握手”。在回复中播放、暂停、调速或单步查看，自拟示例与原片画面分开展示。

询问时长、比较时间点或推荐视频时，可以直接在对话中提问。连续追问默认跟随上一轮单独引用的视频。网页默认开启「画面分析」，Agent 按问题需要抽帧并向阿里云发送截图，可能产生费用。

同一账户重复上传内容和扩展名相同的视频时，支持复用上传文件和转写缓存。仅同一会话复用原任务。每个本地视频默认并行转写 2 段，按时间顺序写入。可在 `.env` 设置 `VIDEOMIND_ASR_CONCURRENCY=1` 改为串行，最大并发为 4。在线视频仍按顺序转写。

删除网页会话需二次确认，聊天记录和笔记将被删除。删除最后一个引用视频的会话后，系统自动清理服务端上传副本、转写、向量和画面缓存，保留电脑上的原始文件。正在使用的文件由 Worker 稍后重试清理。

转写按 30 秒保存临时断点。启用画面分析后，Worker 使用 Silero VAD 在本地检测人声，首次使用会下载并校验 ONNX 权重。有人声或判断不确定时交给百炼转写。未检测到人声的音频块跳过转写。

视频中没有字幕或转写覆盖的 30 秒窗口会自动采样一帧，每个 90 秒分段最多三帧，分别调用阿里云 VLM 和 OCR，可能产生费用。结果可用于检索和总结。画面描述是采样帧的模型推断，不能证明整段的动作。设置 `DASHSCOPE_VISION_ENABLED=false` 可关闭视觉服务。

## 可观测性

每个请求都有 Trace ID。网页响应和 SSE 结果会返回追踪编号，容器日志使用 JSON 格式记录 API、Worker、Agent、模型、检索和工具阶段，不记录问题正文、字幕和密钥。使用下面的命令查看完整链路。

~~~powershell
uv run --locked python -m scripts.trace_report <TraceID> --project videomind-stack
~~~

详细说明见 [阶段 8.2 报告](docs/reports/phase82-observability.md)。

## Docker 一键启动

首次部署先将 `.env.example` 复制为 `.env`，填写主模型、百炼、JWT 密钥、RabbitMQ 账号密码和独立的 `VIDEOMIND_DOCKER_DB_PASSWORD`。已有本地配置时保留原文件，只补缺项。

~~~powershell
docker compose -f compose.stack.yaml up -d --build --wait
~~~

打开 [VideoMind 容器版](http://127.0.0.1:8088/)。容器版使用独立的数据库、队列和文件卷，首次需要注册新账号。本地原有账号和视频仍由本地开发环境使用。[部署、停止与数据保留说明](deploy/README.md)

## 本地开发

准备 Python 3.12、uv、Node.js 22.12+、npm、FFmpeg、FFprobe 和 Docker。先在 PostgreSQL 15+ 的目标库中启用 pgvector（`CREATE EXTENSION IF NOT EXISTS vector;`）。本地开发沿用 `docker-compose.yml` 单独管理 RabbitMQ。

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

输入 `/` 查看命令。启动时加 `--trace` 查看工具调用和 Token 用量。画面分析需配置 `DASHSCOPE_VISION_ENABLED=true`，网页默认按需使用，CLI 使用 `--vision` 开启。

## 技术与文档

Vue 3 + TypeScript 提供工作台，FastAPI 通过 SSE 推送进度和回答。LangChain 与 DeepSeek 负责工具调用，RabbitMQ 分发视频任务，Worker 使用 yt-dlp、FFmpeg、Fun-ASR 和 Qwen 处理视频。PostgreSQL 与 pgvector 保存资料和记忆，检索使用 BM25、E5、RRF 和重排序。

[架构](docs/architecture.md) · [前端](frontend/README.md) · [后端 API](backend/README.md) · [使用与维护](docs/usage.md) · [自动评测](evaluation/README.md) · [并发与恢复测试](docs/reports/web-load.md) · [开发复盘](docs/问题复盘/README.md)

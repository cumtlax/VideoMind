# VideoMind 使用与维护

## 首次安装或升级

在项目根目录使用 uv 和 Python 3.12。确保 FFmpeg 和 FFprobe 可用，PostgreSQL 已启动且启用 pgvector。项目的 Compose 文件只启动 RabbitMQ。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

在 `.env` 配置模型和数据库。使用本地 Compose 时填写 `RABBITMQ_DEFAULT_USER` 和 `RABBITMQ_DEFAULT_PASS`，已有实例沿用其实际凭据。外部服务可直接设置 `RABBITMQ_URL`。没有可用字幕时，音频会发给百炼转写。设置 `DASHSCOPE_VISION_ENABLED=true` 后，`get_frames` 会调用 `DASHSCOPE_VLM_MODEL` 生成画面描述，并调用 `DASHSCOPE_OCR_MODEL` 识别画面文字。首次安装或升级后执行一次以下命令，保留已有视频资料。

~~~powershell
uv run main.py --init-db
uv run main.py --reindex
~~~

从旧版升级时先退出旧 CLI 和 Worker。新版 Worker 首次启动时会在独占锁下将片段正文索引替换为 SHA-256 摘要索引，保留原文、片段编号和向量。也可在 Worker 停止时执行 `uv run main.py --init-db` 完成升级。

新视频由 Worker 自动建索引。已有视频用 `--reindex` 补建缺失或过期的向量。模型位于 `.videomind/models/multilingual-e5-small/`，缺少时仅用 BM25。可在根目录运行 `uv run python -c "from videomind.rag.embedding import ensure_model; ensure_model(download=True)"` 安装。加 --trace 查看工具名称、检索排名、上下文估算和本轮主模型 Token 用量。接口未返回用量时会明确标注统计不完整。详见[短视频系统评测](reports/short-video.md)。

## Web 工作台

按[根目录 README](../README.md) 构建前端后，运行 `uv run --locked python -m scripts.serve`。该命令同时启动 Web 服务与 Worker。多进程与恢复行为见[并发测试报告](reports/web-load.md)。

## CLI 日常启动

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

长视频总结按可用 Token 预算读取字幕，超出窗口时分批汇总。中断后在同一会话重新提出相同问题，可复用已完成的摘要草稿。问答、摘要和笔记的复核也计入本轮调用预算。

输入 `/` 查看命令。`/history` 按视频标注最近 10 轮，`/history 2` 回看上一页。`/compact` 按视频分组压缩早期对话，原文保留。加入摘要时会排除对应原始轮次。使用 `--trace` 可查看本轮组装的历史 Token 估算、摘要覆盖轮数和原文回查轮数。`/clear` 仅在交互终端输入“确认清空”后删除整个当前会话的记忆，保留视频、解析任务和文件。

`.env` 中的 `VIDEOMIND_COMPRESSION_MODE` 可选 `auto`、`manual`、`off`，自动阈值默认 0.8。项目预算上限为 1M tokens，请把 `VIDEOMIND_MODEL_CONTEXT_TOKENS` 设为所用模型实际总窗口，系统会扣除输出预留和估算余量。修改后重启 CLI。

加入其他视频后可以说“切回第一个视频”或“比较前两个视频”。笔记和演示保存在 `outputs/notes/` 和 `outputs/demos/`。设置 `DASHSCOPE_VISION_ENABLED=true` 并加 `--vision` 才会向阿里云发送截图，DeepSeek 只接收文字结果，查看工具名时加 `--trace`。

退出对话不停止独立 Worker。已解析区间可直接提问。需要后续片段或全片资料时，看到“问题已保存”即可继续聊天或退出。Worker 会在资料就绪后执行续答，可能产生模型费用。重新进入同一会话可查看结果，`/progress` 可查看当前视频待答问题。详见[架构说明](architecture.md)和[实施计划](../建议.md)。

## 管理本地缓存

截图、画面描述和 OCR 结果保存在 `.videomind/frames/`。同一视频内按图片内容、接口、模型和提示词分别复用描述和 OCR，无文字结果也会缓存。清理磁盘缓存保留已入库的检索资料。

在对话框输入 `/cache` 查看本机缓存文件数、大小和累计复用率。先用 `/videos` 确认本会话的视频编号。清理会影响共用同一来源缓存的其他会话，后续重新解析可能产生转写费用。

| 命令 | 用途 |
| --- | --- |
| `/cache 1` | 查看第一个视频的磁盘用量和复用统计 |
| `/cache clean 1` | 预览将清理的目录和大小 |
| `/cache clean 1 --apply` | 清理第一个视频的可再生成缓存 |
| `/cache expired` | 预览过期缓存 |
| `/cache expired --apply` | 执行过期清理 |

根目录 `.env` 中 `VIDEOMIND_CACHE_TTL_DAYS=30` 表示保留 30 天，按记录的最近使用和缓存文件修改时间中较新的时间计算。`VIDEOMIND_CACHE_AUTO_CLEAN=0` 默认仅手动清理。设为 `1` 并重启 Worker 后，其消费循环启动时执行一次，此后每天检查一次。跳过正在使用、等待处理、含链接或无法识别文件的目录。清理不删除原视频、模型、数据库资料、生成的笔记和演示。

CLI 和 Worker 启动时会把旧哈希目录移入 `.videomind/videos/`。也可在项目根目录单独运行 `uv run main.py --cache migrate`，已有同名目录时保留双方。运行 `uv run main.py --cache stats` 可离线查看统计。

## 自动评测

在项目根目录运行 `uv run --locked python -m evaluation.generate --check` 检查本地素材。运行 `uv run --locked python -m evaluation.runner --dataset 题库ID --vision` 自动答题并记录工具、检索、用量和耗时。使用 `uv run --locked python -m evaluation.grade --run 答题目录` 生成评测报告。出题、答题、阅卷与断点续跑见[评测模块说明](../evaluation/README.md)。

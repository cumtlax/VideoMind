# VideoMind 使用与维护

## 首次安装或升级

在项目根目录使用 uv 和 Python 3.12。确保 FFmpeg 和 FFprobe 可用，PostgreSQL 已启动且启用 pgvector。项目的 Compose 文件只启动 RabbitMQ。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

在 `.env` 配置模型和数据库。使用本地 Compose 时填写 `RABBITMQ_DEFAULT_USER` 和 `RABBITMQ_DEFAULT_PASS`，已有实例沿用其实际凭据。外部服务可直接设置 `RABBITMQ_URL`。没有可用字幕时，音频会发给百炼转写。设置 `DASHSCOPE_VISION_ENABLED=true` 后，`get_frames` 会调用 `DASHSCOPE_VLM_MODEL` 生成画面描述，并调用 `DASHSCOPE_OCR_MODEL` 识别画面文字。首次安装或升级后执行一次以下命令，保留已有视频资料。

~~~powershell
uv run --locked python -m scripts.manage --init-db
uv run --locked python -m scripts.manage --reindex
~~~

从旧版升级时先退出旧 Worker。新版 Worker 首次启动时会在独占锁下将片段正文索引替换为 SHA-256 摘要索引，保留原文、片段编号和向量。也可在 Worker 停止时执行 `uv run --locked python -m scripts.manage --init-db` 完成升级。

新视频由 Worker 自动建索引。已有视频用 `--reindex` 补建缺失或过期的向量。升级时先运行 `uv run --locked python -m scripts.manage --init-db` 放宽旧记忆向量的维度限制。百炼向量接口不可用时保留 BM25，重排失败时使用特征排序。网页执行记录中可查看工具和用量。接口未返回用量时会明确标注统计不完整。详见[短视频系统评测](reports/short-video.md)。

## Web 工作台

按[根目录 README](../README.md) 构建前端后，运行 `uv run --locked python -m scripts.serve`。该命令同时启动 Web 服务与 Worker。多进程与恢复行为见[并发测试报告](reports/web-load.md)。

在聊天框拖入本地文件或粘贴链接，可以同时附上问题。右侧展示解析进度。已解析的区间可直接提问，需要完整资料的问题会等待 Worker 自动续答。关闭网页不会停止后台任务。重新打开会话可以查看结果。

## 管理本地缓存

截图、画面描述和 OCR 结果保存在 `.videomind/frames/`。同一视频内按图片内容、接口、模型和提示词分别复用描述和 OCR，无文字结果也会缓存。清理磁盘缓存保留已入库的检索资料。

以下维护操作在项目根目录执行。将 VIDEO_UUID 换成视频的实际 UUID。清理默认仅预览，确认范围后可在 clean 或 expired 命令末尾加 `--apply`。相同来源可能共用磁盘缓存，清理后重新解析可能产生费用。

~~~powershell
uv run --locked python -m scripts.manage --cache stats
uv run --locked python -m scripts.manage --cache stats --video-id VIDEO_UUID
uv run --locked python -m scripts.manage --cache clean --video-id VIDEO_UUID
uv run --locked python -m scripts.manage --cache expired
uv run --locked python -m scripts.manage --cache index-asr
~~~

根目录 `.env` 中 `VIDEOMIND_CACHE_TTL_DAYS=30` 表示保留 30 天，按记录的最近使用和缓存文件修改时间中较新的时间计算。`VIDEOMIND_CACHE_AUTO_CLEAN=0` 默认仅手动清理。设为 `1` 并重启 Worker 后，其消费循环启动时执行一次，此后每天检查一次。跳过正在使用、等待处理、含链接或无法识别文件的目录。清理不删除原视频、模型、数据库资料。

Worker 启动时会把旧哈希目录移入 `.videomind/videos/`。也可在项目根目录单独运行 `uv run --locked python -m scripts.manage --cache migrate`，已有同名目录时保留双方。运行 `uv run --locked python -m scripts.manage --cache stats` 可离线查看统计。

## 自动评测

在项目根目录运行 `uv run --locked python -m evaluation.generate --check` 检查本地素材。运行 `uv run --locked python -m evaluation.runner --dataset 题库ID --vision` 自动答题并记录工具、检索、用量和耗时。使用 `uv run --locked python -m evaluation.grade --run 答题目录` 生成评测报告。出题、答题、阅卷与断点续跑见[评测模块说明](../evaluation/README.md)。

# VideoMind 容器版

在仓库根目录执行命令。使用 Docker Desktop 的 Linux 容器和 Docker Compose v2 或更新版本。容器内已经安装 Python、uv、Node.js、FFmpeg 和 FFprobe。首次构建要能访问镜像仓库、Debian、PyPI 和 npm。首次缺少 E5 时还需要访问 Hugging Face。

## 启动

新机器上先复制配置模板。已有 .env 时不要覆盖。

~~~powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

编辑 .env，配置以下字段。带美元符号的值请用单引号包裹，避免 Compose 插值。不要提交 .env，也不要公开未脱敏的 docker compose config 输出。

|字段|用途|
|---|---|
|API_KEY、BASE_URL、MODEL|主模型。容器中的 localhost 指向容器自己，宿主机上的兼容接口可使用 host.docker.internal|
|DASHSCOPE_API_KEY|百炼 ASR、视觉与 OCR，按实际调用计费|
|VIDEOMIND_JWT_SECRET|独立随机密钥，至少 32 字节|
|RABBITMQ_DEFAULT_USER、RABBITMQ_DEFAULT_PASS|容器内新队列的初始账号和密码，用户名不要用 guest|
|VIDEOMIND_DOCKER_DB_PASSWORD|容器版 PostgreSQL 应用角色的初始密码，与本地数据库分开|
|VIDEOMIND_DOCKER_PORT|可选，默认在本机 8088 提供服务|

需要新密码时，可用密码管理器生成，或在本地终端运行下面一行。每个字段分别生成，不要共用。

~~~powershell
docker run --rm python:3.12-slim-bookworm python -c "import secrets; print(secrets.token_urlsafe(36))"
~~~

~~~powershell
docker compose -f compose.stack.yaml up -d --build --wait
~~~

打开 [容器版](http://127.0.0.1:8088/)。[健康检查](http://127.0.0.1:8088/health) 验证 API 和 PostgreSQL，[就绪检查](http://127.0.0.1:8088/ready) 还检查协调进程和 RabbitMQ 消费者。前端只通过同源的 Nginx 访问 API，支持 SSE 和视频范围请求。网关默认请求体上限 2049m，若调高 VIDEOMIND_UPLOAD_MAX_MB，也要调高 VIDEOMIND_DOCKER_BODY_LIMIT 并为 multipart 留出空间。

## 服务与存储

整套部署使用独立项目 videomind-stack。Vue 由 Nginx 提供静态文件，FastAPI 和 Worker 复用同一个应用镜像，以非 root 用户运行。只有网关映射到 127.0.0.1。bootstrap 负责建表、校验模型及预热分词表，正常完成后显示 Exited (0)。仅 bootstrap 以只读方式挂载本地 .videomind/models，已校验的 E5 和 VAD 权重可复用，不读取旧视频缓存。

|项目卷|内容|
|---|---|
|db|PostgreSQL 17、pgvector、账号、会话、解析状态、向量|
|broker|RabbitMQ 持久化队列及消息|
|runtime|共享缓存、模型、上传文件和跨进程锁|
|notes|API 与 Worker 共享的输出目录，含 Markdown 笔记|

数据库管理员只在新卷初始化时用于安装扩展和创建普通应用角色。可用容器内本地套接字管理。数据库和队列的初始密码只在空卷创建时生效。修改已有密码时先在对应服务内完成轮换，再同步 .env。直接改 .env 不会改掉卷内密码。

本地开发继续使用原来的 VIDEOMIND_POSTGRES_DSN、RABBITMQ_URL 和上传路径。容器版覆盖这些路径和地址，分别连接 db 和 rabbitmq，不接管现有数据库或旧 Worker。两套部署不共享登录记录。容器内不能直接读取本机 Windows 文件路径，请在浏览器拖入文件。

## 日常操作

~~~powershell
docker compose -f compose.stack.yaml ps -a
docker compose -f compose.stack.yaml logs --tail 80 bootstrap api worker
docker compose -f compose.stack.yaml exec -T api python entry.py resources
docker compose -f compose.stack.yaml down
~~~

最后一条停止并移除容器和项目网络，保留四个数据卷。不要给 down 加 -v。再次执行启动命令即可恢复。更新代码时建议先等待活动任务完成，再执行 down 和启动命令。已有安装升级前请备份数据库、runtime 和 notes。只想运行原本的本地开发环境时，仍使用根目录的 docker compose up -d rabbitmq 和 uv run --locked python -m scripts.serve。

若 bootstrap 下载模型失败，可将 E5 的 tokenizer.json 和 model_quantized.onnx 放在宿主机 .videomind/models/multilingual-e5-small 下重试，启动时会检查固定哈希。若网关提示未就绪，请先检查 bootstrap 的退出码，再核对 API 和 Worker 日志。默认配置面向本机使用，公网发布前另行配置 TLS 和访问策略。

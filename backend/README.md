# VideoMind 后端

本阶段提供账户认证、会话管理、视频上传、在线视频链接提交、解析进度查询、Agent 问答和 SSE 事件推送。现有 CLI 与 Worker 可继续使用。

## 本地启动

在项目根目录执行。使用 PostgreSQL 15 或更高版本，目标库需已启用 pgvector。配置沿用根目录的 `.env`。升级时先停止旧版 CLI 和 Worker，完成初始化后再启动新版本。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

设置 `VIDEOMIND_POSTGRES_DSN`、`VIDEOMIND_JWT_SECRET` 和 `VIDEOMIND_JWT_TTL_MINUTES=30`。密钥需独立随机生成，至少 32 字节。首次配置可用下面的命令填充模板中的空值，已设置的密钥保持不变。

~~~powershell
uv run python -c "import secrets; from dotenv import dotenv_values,set_key; dotenv_values('.env').get('VIDEOMIND_JWT_SECRET') or set_key('.env','VIDEOMIND_JWT_SECRET',secrets.token_urlsafe(48))"
uv run main.py --init-db
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
~~~

初始化会补充用户凭据字段和视频所有者索引，保留原 CLI 身份和历史。Web 启动时检查配置和表结构，不会自动迁移。

## 在浏览器验证

1. 打开 [Swagger UI](http://127.0.0.1:8000/docs)，在 `POST /api/auth/register` 点击 Try it out，填写 JSON 字段 `username` 和 `password`。用户名限 3 至 32 个汉字、英文字母、数字、下划线或短横线，英文统一转小写。密码为 10 至 128 个字符，不能全为空白。
2. 用同样的内容调用 `POST /api/auth/login`。复制响应的 `access_token`，点击页面上方 Authorize，仅粘贴令牌。其他 HTTP 客户端需自行发送 `Authorization: Bearer <access_token>`。
3. 调用 `GET /api/auth/me` 核对身份。通过 `POST /api/conversations` 提交 `{"title":"Redis 讨论"}`，保存返回的会话 ID。
4. 切换到另一个账号的令牌，按原 ID 查询、重命名或删除会话均应返回 404。令牌无效或过期时返回 401，需重新登录。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/api/auth/register` | 创建账号，重复用户名返回 409 |
| POST | `/api/auth/login` | 获取访问令牌及有效秒数 |
| GET | `/api/auth/me` | 获取本人 ID 和用户名 |
| GET、POST | `/api/conversations` | 列出或新建会话 |
| GET、PATCH、DELETE | `/api/conversations/{id}` | 查看、重命名或删除本人会话 |
| GET | `/api/conversations/{id}/messages` | 分页读取用户和助手消息 |
| GET | `/api/conversations/{id}/videos` | 查看视频标题、时长、状态及选中标记 |
| POST | `/api/conversations/{id}/messages` | 向当前会话提问 |
| GET | `/api/conversations/{id}/events` | 订阅回答和视频进度 SSE 事件 |

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/api/videos/upload` | 上传本地视频并创建解析任务 |
| POST | `/api/videos/url` | 提交在线视频链接并创建解析任务 |
| GET | `/api/videos` | 查询当前用户的视频任务 |
| GET | `/api/videos/{id}` | 查询视频和任务状态 |
| GET | `/api/videos/{id}/progress` | 查询解析进度 |
| DELETE | `/api/videos/{id}` | 取消排队中、等待重试或部分完成的任务 |

查询视频、查询进度和取消任务都可传 `?task_id=<提交返回的任务 UUID>`。同一账户把相同链接加入多个会话时，视频 ID 相同，解析任务各自独立。指定任务可避免误查或取消其他会话的任务。省略时使用该视频最新的任务。

上传接口使用 `multipart/form-data`。

~~~text
conversation_id=<当前账户的会话 UUID>
file=<mp4、mkv、webm、avi、mov、m4v、mts 或 ts 文件>
~~~

在线视频接口使用 JSON。

~~~json
{"conversation_id":"会话 UUID","url":"https://www.bilibili.com/video/BV..."}
~~~

提交成功后，后端先写入 PostgreSQL，再尝试将任务投递到 RabbitMQ。RabbitMQ 暂时不可用时，接口仍会返回任务，Worker 后续扫描待投递任务。视频解析仍由现有 `uv run worker.py` 执行。`progress` 是已完成分段数除以总分段数。视频刚创建时总分段数尚未探测，因此进度为 `0.0`。

本地上传每次独立登记。上传文件使用随机文件名保存到 `VIDEOMIND_UPLOAD_DIR`，默认是 `.videomind/uploads`。扩展名和大小在写入过程中校验，默认单文件上限为 2048 MB。文件路径、链接中的凭据和内部缓存路径不会通过 API 返回。同一会话重复提交相同规范链接时复用有效任务，不同账户会生成独立的视频和解析任务。

## 对话和实时事件

发送问题使用 JSON。

~~~json
{"content":"这个视频讲了什么？","vision":false}
~~~

资料已经就绪时返回 `COMPLETED` 和回答。资料尚未覆盖问题范围时返回 `WAITING_FOR_VIDEO`，视频解析完成后由 Worker 自动续答。前端可以保持 `GET /api/conversations/{id}/events?timeout=30` 连接，接收 `connected`、`message.waiting`、`message.processing`、`message.completed`、`message.failed` 和 `video.progress` 事件。

事件使用数据库消息游标。客户端保存 SSE 的 `id`，重连时发送 `Last-Event-ID`，可以继续读取消息事件。SSE 是通知通道，完整历史仍通过 `/messages` 查询。Worker 必须保持运行，后台续答才会执行。

会话和消息可传 `limit`（1 至 100）及 `offset`。消息从最近一页开始，页内按时间正序展示。删除会话会一并删除其消息及记忆，保留媒体与解析数据。Web 账号不能认领同名 CLI 会话。

密码使用 Argon2id 哈希。令牌使用固定 HS256 算法，校验签发方、受众、主体和时间声明。默认有效期为 30 分钟，目前没有刷新令牌或单独吊销接口。服务默认只用于本机开发，公网部署前还需配置 HTTPS 和认证限流。实现参考 [FastAPI 身份认证](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/) 和 [PyJWT 解码参数](https://pyjwt.readthedocs.io/en/stable/api.html#jwt.decode)。

## 播放与产物

- 用 `POST /api/media/{conversation_id}/{video_id}/select` 切换提问目标。对应的 `/play` 接口为本地上传视频签发限于媒体读取的 HttpOnly Cookie，为线上视频返回平台链接。网页端支持 B 站、YouTube、抖音规范单视频地址，平台访问限制仍然适用。
- 本地播放器以 `GET /api/media/{conversation_id}/{video_id}/stream` 请求 Range。后端每次检查所属账户、会话、上传路径，返回实际媒体。网页与 API 通过同源部署或 Vite 代理配合。
- 回答与历史接口中的 `evidence` 提供视频 ID 和毫秒范围，`files` 只提供文件名。通过 `GET /api/media/{conversation_id}/files/{turn_id}/{name}` 读取本人该轮已生成文件。网页端以纯文本打开 Markdown，交互演示使用仅允许脚本运行的沙盒 iframe。
- `GET /health` 检查 API 和 PostgreSQL 连接。RabbitMQ 与外部模型不包含在该检查中。

- `GET /ready` 同时核对 PostgreSQL 协调锁和 RabbitMQ 队列消费者数量，缺少协调者或消费者返回 503。它不检查云模型额度、外站或实际解析耗时。

## 本地部署与恢复

完成前端构建后从根目录启动 `uv run --locked python -m scripts.serve --workers 2 --grace 30`。进程数范围为 1–8，默认 1。每个进程的并发数由根目录 `.env` 的 `VIDEOMIND_WORKER_CONCURRENCY` 设置，默认 2。两进程各两线程最多同时处理四个不同来源，内存及模型请求也会增加。

另开终端执行 `uv run --locked python -m scripts.serve --stop`。启动器先通知所有子进程停止，等待在途任务，超过宽限期才强制结束。尚未确认的 RabbitMQ 消息由后续消费者处理。需在同一主机运行并共用工作目录，避免将多个独立数据库连接到同一消息队列。

## 测试

在环境变量 `VIDEOMIND_TEST_DSN` 中指定独立 PostgreSQL 测试库后，执行 `uv run python -m unittest discover -s backend/tests -t . -v`。未配置时数据库用例会跳过。集成测试使用独立随机 schema 和临时密钥，避免读入应用的 `.env`。视频上传测试使用临时目录和模拟 RabbitMQ 发布，不会上传真实视频。

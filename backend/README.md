# VideoMind 后端

本阶段提供账户认证、会话管理、视频上传、在线视频链接提交、解析进度查询、Agent 问答和 SSE 事件推送。

## 后端分层

入口为 [main.py](main.py)，负责应用装配、启动检查、健康探针和前端静态文件。

| 目录 | 职责 |
|---|---|
| [api](api/) | FastAPI 路由、HTTP 参数、响应头、Cookie 和流式响应 |
| [services](services/) | 认证、会话、视频任务、问答及文件访问的业务逻辑 |
| [schemas](schemas/) | Pydantic 请求和响应模型，校验输入并限定输出字段 |
| [core](core/) | JWT、依赖注入、异常映射、SSE 编解码和上传文件落盘 |

数据访问复用 [videomind.storage](../agent/src/videomind/storage/)。依赖函数从登录身份构造 Workspace，服务通过它访问当前用户的数据。视频提交复用 Workflow，问答复用 Agent 的 ChatService。

以发送消息为例，[聊天路由](api/chat.py) 校验会话归属后，普通 HTTP 和 SSE 共用 [问答服务](services/chat.py) 的 `run_answer`。服务负责会话互斥和调用 Agent，[SSE 模块](core/sse.py) 负责把进度、结果和错误编码成前端事件。

## 本地启动

在项目根目录执行。使用 PostgreSQL 15 或更高版本，目标库需已启用 pgvector。配置沿用根目录的 `.env`。升级时先停止旧版后端 和 Worker，完成初始化后再启动新版本。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

设置 `VIDEOMIND_POSTGRES_DSN`、`VIDEOMIND_JWT_SECRET` 和 `VIDEOMIND_JWT_TTL_MINUTES=30`。密钥需独立随机生成，至少 32 字节。首次配置可用下面的命令填充模板中的空值，已设置的密钥保持不变。

~~~powershell
uv run python -c "import secrets; from dotenv import dotenv_values,set_key; dotenv_values('.env').get('VIDEOMIND_JWT_SECRET') or set_key('.env','VIDEOMIND_JWT_SECRET',secrets.token_urlsafe(48))"
uv run --locked python -m scripts.manage --init-db
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
~~~

初始化会补充用户凭据字段和视频所有者索引，保留原有身份和历史；检测到旧的分段结构时自动执行 `database/migrations/20270102_single_pass_pipeline.sql` 升级（wheel 与 Docker 镜像均已包含迁移脚本）。Web 启动时只检查配置和表结构。

## 在浏览器验证

1. 打开 [Swagger UI](http://127.0.0.1:8000/docs)，在 `POST /api/auth/register` 点击 Try it out，填写 JSON 字段 `username` 和 `password`。用户名限 3 至 32 个汉字、英文字母、数字、下划线或短横线，英文统一转小写。本地测试时密码只需非空且不能全为空白。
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

提交成功后，后端先写入 PostgreSQL，再尝试将任务投递到 RabbitMQ。RabbitMQ 暂时不可用时，接口仍会返回任务，Worker 后续扫描待投递任务。视频解析仍由现有 `uv run worker.py` 执行。`progress` 在解析完成时为 `1.0`，其余状态为 `0.0`。

本地上传每次独立登记。上传文件使用随机文件名保存到 `VIDEOMIND_UPLOAD_DIR`，默认是 `.videomind/uploads`。扩展名和大小在写入过程中校验，默认单文件上限为 2048 MB。文件路径、链接中的凭据和内部缓存路径不会通过 API 返回。同一会话重复提交相同规范链接时复用有效任务，不同账户会生成独立的视频和解析任务。

## 对话和实时事件

发送问题使用 JSON。

~~~json
{"content":"这个视频讲了什么？","vision":false}
~~~

网页还会发送三个可选 UUID 字段。

- `video_id` 固定发送时选中的视频，只允许使用当前会话的视频。问题可明确指定会话中的另一个视频，每轮只分析一个视频。
- `submitted_task_id` 用于随视频提交的问题，须与 `video_id` 的当前解析任务匹配。新任务还没有可用片段时，先保存问题，等全片就绪后由 Worker 续答。
- `request_id` 标识一次提问。网络中断后使用相同编号和相同请求体重试，已保存的问答直接回放，待答问题返回当前状态。在途并发请求返回 409，同一编号改换问题或视频也返回 409。主动再次提问使用新编号。
- 可选对象字段 `visualization_context` 用于引用暂停演示的某一步（`visualization_id`、`step`、`method?`、`example?`）；`problem` 用于切题或补生成（`visualization_id`、`index`、`method?`，与 `visualization_context`、`submitted_task_id` 互斥）。字段含义与校验见下文“学习产物接口”。

普通请求保留 JSON 返回格式。网页发送消息时指定 `Accept: text/event-stream`，在本次 POST 响应内接收 `agent.progress`、`agent.result` 或 `agent.error`。进度仅包含执行阶段、工具名称、产物类型及摘要批次，不包含原始参数或模型草稿。已保存的消息通过 `tools` 返回工具名称和产物类型。切换会话会断开本轮前台进度显示，最终结果仍可从历史读取。

资料已经就绪时返回 `COMPLETED` 和回答。资料尚未覆盖问题范围时返回 `WAITING_FOR_VIDEO`，视频解析完成后由 Worker 自动续答。前端可以保持 `GET /api/conversations/{id}/events?timeout=30` 连接，接收 `connected`、`message.waiting`、`message.processing`、`message.completed`、`message.failed` 和 `video.progress` 事件。

事件使用数据库消息游标。客户端保存 SSE 的 `id`，重连时发送 `Last-Event-ID`，可以继续读取消息事件。网页收到已核验的回答时立即展示，后台续答按轮次更新原消息。重连时完整历史仍通过 `/messages` 查询。Worker 必须保持运行，后台续答才会执行。

会话和消息可传 `limit`（1 至 100）及 `offset`。消息从最近一页开始，页内按时间正序展示。删除会话会一并删除其消息、记忆和解析任务。已被其他会话引用的视频仍保留；最后一个引用删除后，清理上传副本、索引和缓存。正在生成回答时返回 409，请等待回答完成。Web 账号不能认领同名内部会话。

密码使用 Argon2id 哈希。令牌使用固定 HS256 算法，校验签发方、受众、主体和时间声明。默认有效期为 30 分钟，目前没有刷新令牌或单独吊销接口。服务默认只用于本机开发，公网部署前还需配置 HTTPS 和认证限流。实现参考 [FastAPI 身份认证](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/) 和 [PyJWT 解码参数](https://pyjwt.readthedocs.io/en/stable/api.html#jwt.decode)。

## 播放与产物

- 用 `POST /api/media/{conversation_id}/{video_id}/select` 切换提问目标。对应的 `/play` 接口为本地上传视频签发限于媒体读取的 HttpOnly Cookie，为线上视频返回 B 站单视频链接（历史其他来源只读，不提供外部播放）。仅支持 B 站规范单视频地址，平台访问限制仍然适用。
- 本地播放器以 `GET /api/media/{conversation_id}/{video_id}/stream` 请求 Range。后端每次检查所属账户、会话、上传路径，返回实际媒体。网页与 API 通过同源部署或 Vite 代理配合。
- 回答与历史接口中的 `evidence` 提供视频 ID 和毫秒范围；学习产物引用位于 `learning_artifacts`（每项含 `type`、`id`、`title`、`source_label`、`video_id`），旧字段 `visualizations` 已不再返回。
- `GET /health` 检查 API 和 PostgreSQL 连接。RabbitMQ 与外部模型不包含在该检查中。

- `GET /ready` 同时核对 PostgreSQL 协调锁和 RabbitMQ 队列消费者数量，缺少协调者或消费者返回 503。它不检查云模型额度、外站或实际解析耗时。

## 本地部署与恢复

完成前端构建后从根目录启动 `uv run --locked python -m scripts.serve --workers 2 --grace 30`。进程数范围为 1–8，默认 1。每个进程的并发数由根目录 `.env` 的 `VIDEOMIND_WORKER_CONCURRENCY` 设置，默认 2。两进程各两线程最多同时处理四个不同来源，内存及模型请求也会增加。

另开终端执行 `uv run --locked python -m scripts.serve --stop`。启动器先通知所有子进程停止，等待在途任务，超过宽限期才强制结束。尚未确认的 RabbitMQ 消息由后续消费者处理。需在同一主机运行并共用工作目录，避免将多个独立数据库连接到同一消息队列。

## 测试

在环境变量 `VIDEOMIND_TEST_DSN` 中指定独立 PostgreSQL 测试库后，执行 `uv run python -m unittest discover -s backend/tests -t . -v`。未配置时数据库用例会跳过。集成测试使用独立随机 schema 和临时密钥，避免读入应用的 `.env`。视频上传测试使用临时目录和模拟 RabbitMQ 发布，不会上传真实视频。

## 多用户限流与模型容量

默认配置适用于一个 API 进程和同机 Worker。可在根目录 .env 覆盖以下设置，更新后重启 API 和 Worker。启动器使用相同工作目录。多台主机没有共享文件锁时，各机配额会相加。

|环境变量|默认值|作用范围|
|---|---:|---|
|VIDEOMIND_USER_CHAT_CONCURRENCY|2|每账户同时生成的前台回答数，同会话仍有独占锁|
|VIDEOMIND_USER_CHAT_RPM|30|每账户最近 60 秒内提交的前台提问|
|VIDEOMIND_USER_VIDEO_CONCURRENCY|2|每账户正在处理的视频提交请求，文件和链接合计|
|VIDEOMIND_USER_VIDEO_RPM|12|每账户最近 60 秒内的视频提交数|
|VIDEOMIND_USER_ACTIVE_TASKS|1|同一 Web 用户处于投递中、已入队或解析中的任务数|
|VIDEOMIND_LLM_CONCURRENCY|8|共用缓存目录的主模型调用并发上限|
|VIDEOMIND_ASR_GLOBAL_CONCURRENCY|4|同机 ASR 总并发|
|VIDEOMIND_VISION_CONCURRENCY|6|同机 VLM 和 OCR 合计并发|
|VIDEOMIND_MODEL_WAIT_SECONDS|15|等待模型空位的秒数，不含模型本身的服务时间|
|VIDEOMIND_MODEL_METRICS|0|设为 1 后记录模型角色、状态、等待和总耗时、可用的 Token 用量|

请求次数和并发按 API 实例内的登录用户统计。多 API 进程需在入口额外统一限流。上传配额从 FastAPI 完成 multipart 解析后开始计算，外部部署应在反向代理限制请求体和上传带宽。进度查询和取消任务不消耗上述次数。JSON 超限返回 429 和 Retry-After，已建立的 SSE 使用 agent.error 事件传递状态。断开 SSE 后，实际生成任务结束才归还名额。相同任务复用、同一代重复投递保护仍然有效，独立提交的两轮相同聊天内容仍按两次提问处理。

在仓库根目录执行以下命令，只读查看当前任务状态、等待投递的任务数及消息队列深度：

~~~powershell
uv run --locked python -m scripts.resources
~~~

早先用于压测的临时数据库脚本已移除，队列与任务快照只读取生产表状态，不包含消息正文。

模型并发值取 1 至 32。应根据实际服务容量设置，和每分钟 Token 配额分别核算。队列快照中的 ready_messages 只含待领取的 RabbitMQ 消息，awaiting_dispatch 来自数据库，包含正在发布和等待公平调度的任务。两个计数可能重叠。

## 学习产物接口

- `POST /api/conversations/{id}/messages` 的 `visualization_context` 可包含 `visualization_id`、`step`、`method`（默认 0）和临时输入 `example`；服务端在当前会话内核验演示归属、方法下标与步骤范围（越界/越权返回 422/404），并以该步骤作为冻结引用。
- `problem` 字段为 `{visualization_id, index, method?}`：`method` 省略时切换到同组第 `index` 道题（该题已有演示则直接复用，否则按该题生成新演示）；`method` 指定时请求补生成该演示 `pending_methods` 中下标为 `method` 的缺失解法。`problem` 不能与 `visualization_context` 或 `submitted_task_id` 同时使用；演示不存在/越权返回 404，题目不存在返回 422，题目已生成、缺失解法下标越界、任务不符或视频未就绪返回 409。
- `GET /api/visualizations/{id}` 读取原例（无权访问或不存在返回 404）。响应中的 `spec.problems` 会在同组内补齐 `ids`（题目下标 → 对应演示 ID），`spec.pending_methods` 列出尚未生成的解法，`spec.stages` 为复核阶段划分（按代码行归属）；`spec.programs` 与 `method_options` 在返回前移除。传入查询参数不会修改原记录。
- `POST /api/visualizations/{id}/run` 接收 `{"example":"新案例原文"}`，用存档程序运行全部解法并返回临时轨迹，不写入数据库、不调用模型；无效输入或运行/结果冲突返回 422。
- `GET /api/notes/{id}`：返回笔记正文、引用（视频时间与演示案例）与版本。
- 历史消息接口与 SSE `message.completed` 的每条消息包含 `learning_artifacts` 字段；执行 `uv run --locked python -m scripts.manage --init-db` 时会在同一事务内自动升级旧结构（幂等），也可手动执行 `database/migrations/` 下的迁移脚本。

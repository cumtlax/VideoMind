# VideoMind

VideoMind 是一个支持简体中文和英文的长视频分析助手。上传本地视频或粘贴 B 站、YouTube、抖音的单视频链接，就能在同一会话里提问、总结全片、比较多段视频。

将文件拖入对话框，或直接发送链接。B 站支持完整视频链接及可直接跳转到视频页的 `b23.tv` 短链。多 P 视频只解析所选分集，省略 `p` 时默认 P1。要分析其他分集，请另发带 `?p=2` 等分集编号的链接。可以附上问题，也可以等解析后再问。右侧显示每个视频的进度，点击视频即可切换。已解析的片段可以立即查询，需要等待的问题会在资料就绪后自动续答。

| 想做什么 | 可以这样问 |
| --- | --- |
| 视频总结 | 用三句话概括视频，用 Markdown 分条呈现。 |
| 按主题回看 | 闭区间、左闭右开区间、开区间分别从哪里开始讲？请标出分秒。 |
| 查看画面 | 02:23 的图里，红色和蓝色各代表什么？ |
| 评价片中行为 | 你怎么看博主的露营选择？哪些细节还不能确定？ |
| 获取实用建议 | 我也想做这道菜。请把博主说过的步骤和你的建议分开写。 |
| 跨视频比较 | 这两个视频的观点有什么不同？分别标明来源。 |
| 动态演示 | 用动画逐步演示视频里的二分查找。 |

连续追问默认跟随上一轮单独引用的视频。回看时间取自核实过的字幕或语音片段，供近似定位。动态演示支持播放、暂停、调速和单步查看。

**想复核原片时**，可以说“只说视频里明确提到的内容”。想自己尝试时，可以请助手补充通用做法。涉及视频的建议会尽量分成“视频依据”和“我的建议”。如果回答偏题，直接指出漏了哪一步。助手识别到你在反馈上一条回复时，会回到对话澄清或补答，无需重新上传视频。[查看 11 轮追问复盘](docs/问题复盘/16-连续追问与回答核验.md)

## 解析与数据保留

语音识别每次最多提交 30 秒音频，有可靠词级时间时按句切分。检索时补充相邻语句，尽量让问题、条件和答案一起出现。升级后可以直接用已有资料继续问答。旧字幕和分段缓存继续可用。新转写会保留百炼返回的最终句和词级时间，切句规则变化时可以本地重算。旧缓存没有原始词表，重新切句仍可能产生费用。已有回答保持原样。[查看二分查找视频复测](docs/问题复盘/15-句级转写与多主题定位.md)

同一账户重复上传相同内容和扩展名的文件时，可复用上传副本和兼容的转写缓存。仅同一会话复用原任务。本地视频默认并行转写 2 段，可在 `.env` 设置 `VIDEOMIND_ASR_CONCURRENCY` 为 1 至 4。在线视频按顺序转写。

删除网页会话需二次确认，聊天记录将被删除。删除最后一个引用视频的会话后，系统自动清理服务端上传副本、转写、向量和画面缓存，保留电脑上的原始文件。正在使用的文件由 Worker 稍后重试清理。

网页默认开启画面分析。纯静音直接跳过，其余音频启用 Fun-ASR 云端人声检测。遇到空白 400 响应时，再由千问音频模型复核。对于连续至少 12 秒没有字幕或转写的区间，系统用 FFmpeg 预览画面变化、去除近似帧。整段静音的短片也会采样。每 90 秒默认最多送审 4 帧，可通过 `VIDEOMIND_VISUAL_FRAMES_PER_PART` 调整（1 至 8）。在线视频可能需要下载对应的视频片段，预览失败时按时间中点采样。Agent 也可按问题单独抽帧。截图会发送给阿里云 VLM 和 OCR，可能产生费用。画面描述仅代表采样时刻。设置 `DASHSCOPE_VISION_ENABLED=false` 可关闭视觉服务。

### 转写防重复与费用

[查看 ASR 重复提交问题复盘与模拟测试结果](docs/问题复盘/17-ASR重复提交与费用核对.md)

首次跨来源查找时会为旧的原始句缓存建立哈希索引。手工恢复缓存目录后，可用 `uv run --locked python -m scripts.manage --cache index-asr` 补建索引，不会调用模型。

同一缓存目录下，工作空间和模型相同、解码后 PCM 完全一致的音频块可跨来源复用。整轨和分段都按块保存，解码或分块边界变化会影响命中。各来源独立保存缓存副本，随来源清理。

同一块在连续失败期间最多提交 3 次，含换编码。连续 3 次服务异常会暂停该工作空间和模型的新请求 60 秒。读取超时、响应不完整或提交中断时，Worker 停止自动重放。结果未知或用尽预算后，请等 10 分钟再手动重试。上游是否已收费需查百炼账单。

运行 `uv run --locked python -m scripts.manage --cache stats` 查看本月提交次数、时长、重复尝试、拦截和原始句复用。本地和 Docker 部署使用独立缓存卷，请在对应环境查看。统计从升级后开始，按本机缓存目录汇总，保存在 `.videomind/asr-usage.json`。估算包含失败尝试，按 `VIDEOMIND_ASR_PRICE_PER_SECOND`（默认 0.00033 元/秒）计算，不含千问人声复核、其他模型、优惠或抵扣。

### 回答格式与画面文字

可以指定“15 字以内”“给两个回看时间点”或同时询问“在哪一段、实际持续多久”。回看坐标取自已核验的原片资料，实际持续时间由字幕或画面中的内容支持。可核实的回看点不足时不补造时间。

询问菜单或工具栏时，画面理解仍使用整帧，OCR 优先读取顶部区域。要核对工作表或右键菜单，请明确说明目标。OCR 默认输出上限为 4096 Token，可用 `VIDEOMIND_OCR_MAX_TOKENS` 调低。调低后仅在输出达到长度上限时允许一次扩大至 4096 的补读，可能产生额外费用。截断的文字不会写入成功缓存。

## 可观测性

每个请求都有 Trace ID。网页响应和 SSE 结果会返回追踪编号，容器日志使用 JSON 格式记录 API、Worker、Agent、模型、检索和工具阶段，不记录问题正文、字幕和密钥。使用下面的命令查看完整链路。

~~~powershell
uv run --locked python -m scripts.trace_report <TraceID> --project videomind-stack
~~~

详细说明见 [阶段 8.2 报告](docs/reports/phase82-observability.md)。

## Docker 一键启动

首次部署先将 `.env.example` 复制为 `.env`，填写百炼 API Key、JWT 密钥、RabbitMQ 账号密码和独立的 `VIDEOMIND_DOCKER_DB_PASSWORD`。已有本地配置时保留原文件，只补缺项。

~~~powershell
docker compose -f compose.stack.yaml up -d --build --wait
~~~

打开 [VideoMind 容器版](http://127.0.0.1:8088/)。容器版使用独立的数据库、队列和文件卷，首次需要注册新账号。本地原有账号和视频仍由本地开发环境使用。[部署、停止与数据保留说明](deploy/README.md)

## 本地开发

准备 Python 3.12、uv、Node.js 22.12+、npm、FFmpeg、FFprobe 和 Docker。PostgreSQL 15+ 服务器需安装 pgvector。初始化命令会执行 [database/init.sql](database/init.sql)，创建扩展和 9 张表。若账号无权创建扩展，请管理员先在目标库的 public 下启用 vector。本地开发沿用 `docker-compose.yml` 单独管理 RabbitMQ。

**1. 初始化环境**。在项目根目录打开 PowerShell。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run python -c "import secrets; from dotenv import dotenv_values,set_key; dotenv_values('.env').get('VIDEOMIND_JWT_SECRET') or set_key('.env','VIDEOMIND_JWT_SECRET',secrets.token_urlsafe(48))"
~~~

参照 [.env.example](.env.example) 填写 `.env`。配置北京地域的 `DASHSCOPE_API_KEY`，数据库连接 `VIDEOMIND_POSTGRES_DSN` 和 RabbitMQ 用户名、密码。所有模型使用阿里云百炼。问答、向量化和重排会发送相关文本（包括历史问答），转写和画面分析会发送音频和截图，按调用计费。升级后用 `--reindex` 补建视频向量，旧会话记忆按需向量化。

**2. 准备数据库和工作台**。首次部署或重新初始化前先停止旧服务。重复初始化会保留当前版本的数据并移除重复的向量普通索引。更早版本缺失字段的数据库需要单独迁移。已有 RabbitMQ 实例可跳过第一行。

~~~powershell
docker compose up -d rabbitmq
uv run --locked python -m scripts.manage --init-db
uv run --locked python -m scripts.manage --reindex
npm --prefix frontend ci
npm --prefix frontend run build
~~~

**3. 启动**。以后保持数据库和 RabbitMQ 在线，只需执行以下命令。

~~~powershell
uv run --locked python -m scripts.serve
~~~

打开 [VideoMind](http://127.0.0.1:8000/)，注册登录并新建会话。添加视频后，试着问“能用三句话概括这段视频吗？”或“这两个视频对同一问题的解释有什么不同？”

启动器同时运行 FastAPI 和 Worker。加 `--workers 2` 可启用两个 Worker 进程。[就绪检查](http://127.0.0.1:8000/ready) 可以查看消费者数量和协调状态。按 Ctrl+C 或另开终端执行 `uv run python -m scripts.serve --stop` 停止。

## 端到端测试

在项目根目录运行 `uv run --locked python -m evaluation.e2e`。默认使用临时 PostgreSQL 数据库和模拟模型，覆盖视频上传、Worker 重复投递、自动续答和 SSE。需要创建临时库和启用 pgvector 的权限。结果写入 `outputs/e2e/`。[真实问答评测与费用口径](evaluation/README.md#http-e2e)

## 技术与文档

Vue 3 + TypeScript 提供工作台，FastAPI 通过 SSE 推送进度和回答。LangChain 与百炼 DeepSeek V4.1 Flash 负责问答和工具调用，Qwen3-VL-Plus 负责画面理解，Qwen-VL-OCR 提取画面文字，RabbitMQ 分发视频任务，Worker 使用 yt-dlp、FFmpeg、Fun-ASR 和 Qwen 处理视频。PostgreSQL 与 pgvector 保存资料和记忆，检索使用 BM25、Qwen3.7 Text Embedding（2560 维）、RRF 和 Qwen3.7 Text Rerank。重排暂不可用时保留特征排序。

[架构](docs/architecture.md) · [前端](frontend/README.md) · [后端 API](backend/README.md) · [使用与维护](docs/usage.md) · [自动评测](evaluation/README.md) · [并发与恢复测试](docs/reports/web-load.md) · [开发复盘](docs/问题复盘/README.md)

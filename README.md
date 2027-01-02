# VideoMind

VideoMind 是一个支持简体中文和英文的算法视频学习助手。上传本地视频或粘贴 B 站单视频链接，可在同一会话里管理多个视频，每次围绕一个视频提问、总结、生成学习笔记或交互演示。同一条消息里的多个问题共享视频资料，由同一个 Agent 逐项作答。

将文件拖入对话框，或直接发送链接。网页仅支持 B 站单视频链接及本地视频上传，其他站点链接不会抓取。视频页和可直接跳转到视频页的 `b23.tv` 短链均可省略协议，例如 `bilibili.com/video/BV1qqHKetETN`。多 P 视频只解析所选分集，省略 `p` 时默认 P1。要分析其他分集，请另发带 `?p=2` 等分集编号的链接。可以附上问题，也可以等解析后再问。学习面板中显示每个视频的解析进度，点击视频即可切换。已解析的片段可以立即查询，需要等待的问题会在资料就绪后自动续答。历史记录中的非 B 站来源只保留原消息和已有资料，不能重新解析、播放或抽帧。

| 想做什么 | 可以这样问 |
| --- | --- |
| 视频总结 | 用三句话概括视频，用 Markdown 分条呈现。 |
| 按主题回看 | 闭区间、左闭右开区间、开区间分别从哪里开始讲？请标出分秒。 |
| 查看画面 | 02:23 的图里，红色和蓝色各代表什么？ |
| 评价片中行为 | 你怎么看博主的露营选择？哪些细节还不能确定？ |
| 获取实用建议 | 我也想做这道菜。请把博主说过的步骤和你的建议分开写。 |
| 单视频对比 | 视频里闭区间和左闭右开的写法有什么不同？ |
| 动态演示 | 用动画逐步演示视频里的二分查找。 |

连续追问默认跟随上一轮单独引用的视频。回看时间取自核实过的字幕或语音片段，供近似定位。动态演示支持播放、暂停、调速和单步查看。

**想复核原片时**，可以说“只说视频里明确提到的内容”。想自己尝试时，可以请助手补充通用做法。涉及视频的建议会尽量分成“视频依据”和“我的建议”。如果回答偏题，直接指出漏了哪一步。助手识别到你在反馈上一条回复时，会回到对话澄清或补答，无需重新上传视频。[查看 11 轮追问复盘](docs/问题复盘/16-连续追问与回答核验.md)

## 解析与数据保留

语音识别每次最多提交 30 秒音频，有可靠词级时间时按句切分。检索时补充相邻语句，尽量让问题、条件和答案一起出现。新转写会保留百炼返回的最终句和词级时间，切句规则变化时可以本地重算。已有回答保持原样。[查看二分查找视频复测](docs/问题复盘/15-句级转写与多主题定位.md)

同一账户重复上传相同内容和扩展名的文件时，可复用上传副本和兼容的转写缓存。仅同一会话复用原任务。本地和在线视频都整片转写，较长音频按 30 秒请求块顺序提交。

删除网页会话需二次确认，聊天记录将被删除。删除最后一个引用视频的会话后，系统自动清理服务端上传副本、转写、向量和画面缓存，保留电脑上的原始文件。正在使用的文件由 Worker 稍后重试清理。

网页默认开启画面分析。纯静音直接跳过，其余音频启用 Fun-ASR 云端人声检测。遇到空白 400 响应时，再由千问音频模型复核。对于连续至少 12 秒没有字幕或转写的区间，系统按时间中点稀疏采样，整段静音的短片也会采样。整片默认最多送审 4 帧，可通过 `VIDEOMIND_VISUAL_FRAMES` 调整（1 至 8）。在线视频可能需要下载对应的视频片段。短暂变化可能未被采到，Agent 可用 get_frames 按问题补查。截图会发送给阿里云 VLM 和 OCR，可能产生费用。画面描述仅代表采样时刻。设置 `DASHSCOPE_VISION_ENABLED=false` 可关闭视觉服务。

### 转写防重复与费用

百炼明确拒绝音频且未发现鉴权、模型、配额等错误时，系统会将至少 15 秒的失败块对半拆分，最多拆两层。子块会单独提交，可能产生额外费用。仍失败的区间累计不超过 30 秒且不超过全轨的 25% 时，系统保留可用资料，标注缺失时间，并在启用视觉服务时优先补查对应画面。部分转写不会写入整轨字幕缓存。缺失超过上述范围或没有可用资料时，任务会报错。

[查看 ASR 重复提交问题复盘与模拟测试结果](docs/问题复盘/17-ASR重复提交与费用核对.md)

首次跨来源查找时会为旧的原始句缓存建立哈希索引。手工恢复缓存目录后，可用 `uv run --locked python -m scripts.manage --cache index-asr` 补建索引，不会调用模型。

同一缓存目录下，工作空间和模型相同、解码后 PCM 完全一致的音频块可跨来源复用。整轨按 30 秒块保存，解码或分块边界变化会影响命中。各来源独立保存缓存副本，随来源清理。

同一块在连续失败期间最多提交 3 次，含换编码。连续 3 次服务异常会暂停该工作空间和模型的新请求 60 秒。读取超时、响应不完整或提交中断时，Worker 停止自动重放。结果未知或用尽预算后，请等 10 分钟再手动重试。上游是否已收费需查百炼账单。

运行 `uv run --locked python -m scripts.manage --cache stats` 查看本月提交次数、时长、重复尝试、拦截和原始句复用。本地和 Docker 部署使用独立缓存卷，请在对应环境查看。统计从升级后开始，按本机缓存目录汇总，保存在 `.videomind/asr-usage.json`。估算包含失败尝试，按 `VIDEOMIND_ASR_PRICE_PER_SECOND`（默认 0.00033 元/秒）计算，不含千问人声复核、其他模型、优惠或抵扣。

### 回答格式与画面文字

可以指定“15 字以内”“给两个回看时间点”或同时询问“在哪一段、实际持续多久”。回看坐标取自已核验的原片资料，实际持续时间由字幕或画面中的内容支持。可核实的回看点不足时不补造时间。

视觉理解与 OCR 均读取完整画面，优先保留代码、输入输出与算法图示。OCR 默认输出上限为 4096 Token，可用 `VIDEOMIND_OCR_MAX_TOKENS` 调低。调低后仅在输出达到长度上限时允许一次扩大至 4096 的补读，可能产生额外费用。截断的文字不会写入成功缓存。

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

准备 Python 3.12、uv、Node.js 22.12+、npm、FFmpeg、FFprobe 和 Docker。PostgreSQL 15+ 服务器需安装 pgvector。初始化命令会执行 [database/init.sql](database/init.sql)，创建扩展和 10 张表。若账号无权创建扩展，请管理员先在目标库的 public 下启用 vector。本地开发沿用 `docker-compose.yml` 单独管理 RabbitMQ。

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

打开 [VideoMind](http://127.0.0.1:8000/)，注册登录并新建会话。添加视频后，试着问“能用三句话概括这段视频吗？”或“用视频里的例子演示这里的算法。”

启动器同时运行 FastAPI 和 Worker。加 `--workers 2` 可启用两个 Worker 进程。[就绪检查](http://127.0.0.1:8000/ready) 可以查看消费者数量和协调状态。按 Ctrl+C 或另开终端执行 `uv run python -m scripts.serve --stop` 停止。

## 端到端测试

在项目根目录运行 `uv run --locked python -m evaluation.e2e`。默认使用临时 PostgreSQL 数据库和模拟模型，覆盖视频上传、Worker 重复投递、自动续答和 SSE。需要创建临时库和启用 pgvector 的权限。结果写入 `outputs/e2e/`。[真实问答评测与费用口径](evaluation/README.md#http-e2e)

## 技术与文档

Vue 3 + TypeScript 提供工作台，FastAPI 通过 SSE 推送进度和回答。LangChain 与百炼 DeepSeek V4.1 Flash 负责问答和工具调用，Qwen3-VL-Plus 负责画面理解，Qwen-VL-OCR 提取画面文字，RabbitMQ 分发视频任务，Worker 使用 yt-dlp、FFmpeg、Fun-ASR 和 Qwen 处理视频。PostgreSQL 与 pgvector 保存资料和记忆，检索使用 BM25、Qwen3.7 Text Embedding（2560 维）、RRF 和 Qwen3.7 Text Rerank。重排暂不可用时保留RRF 融合排序。跨语言检索由 Agent 选择查询词，必要时用原语言重查。摘要经过引用校验与独立复核，最多修订一次，缓存命中仍需复核。

[架构](docs/architecture.md) · [前端](frontend/README.md) · [后端 API](backend/README.md) · [使用与维护](docs/usage.md) · [自动评测](evaluation/README.md) · [并发与恢复测试](docs/reports/web-load.md) · [开发复盘](docs/问题复盘/README.md)

## 算法学习工作台

除原有视频问答外，工作台采用左侧会话列表 + 右侧「AI 学习助手 / 学习面板」布局：学习面板包含「会话视频」列表与「动态演示」「学习笔记」折叠区，宽屏可拖拽调整分栏、展开演示为左右双栏；窄屏（<900px）通过顶部「学习 / 对话」切换；桌面端会话列表可收起/展开（带过渡动画，可减少动态效果偏好下瞬切）。

- **题目与解法**。视频含多道题时，Agent 先从字幕生成题目/解法目录，一次演示当前题目；未生成的题目与未覆盖的解法分别记录在 `spec.problems`、`spec.pending_methods`，可在演示面板题目栏切换或点“补生成”。一次最多生成六种解法（`MAX_METHODS=6`），共用同一输入；结果不一致时由独立复算只保留一致的方法，未通过运行/复核的附加解法会省略或列为待补生成。
- **模型自主演示**。演示由学习模型按题意生成：默认编写教学代码（可指定语言与教学重点，Python 仅做 `compile` 语法检查，不执行），并产出 JS 模拟程序交给 QuickJS/WASM 沙箱运行；只有明确要求原片原代码时才核对代码画面或对话中的 `C0/C1…` 代码。没有按题号或算法分派的固定模板。画面支持通用节点关系图（树/链表/网络，可缩放平移）、数组、网格、柱图与白名单 SVG。
- **运行与隔离**。本地需要 Node.js 20.11+ 和 `npm --prefix frontend ci`，建议 Node 22。`frontend/runtime.mjs` 在独立 Node 进程内的 QuickJS/WASM 运行模拟函数，不提供文件、网络、DOM 或宿主 API；每虚拟机限 12 MiB、180 ms 计时中断、最多 512 帧，进程最长 3 秒。模型脚本不直接进入应用页面，画面只接受结构化数据及经白名单重序列化的 SVG（iframe 保留沙箱与 CSP）。不要直接运行模型给出的脚本。
- **校验与复核**。沙箱运行后逐帧校验协议、代码行锚点、树/图/栈/指针等不变量，并对模型给出的边界用例（probes）试跑比对；独立复核模型再检查代码与帧语义、返回值、复杂度，并返回按代码行归属的 `stages` 阶段划分（改例重跑后沿用）。演示说明与阶段高亮、调用栈、变量、代码行联动均由服务端轨迹驱动。
- **修改输入与追问**。“测试用例”输入 JSON 或 `nums = [1,2,3]` 等带名参数（最长 4096 字符）后点击运行或回车，服务端用已保存程序在沙箱中重算全部解法，不调用模型、不写入数据库；点“恢复视频案例”或刷新页面回到原例。暂停在某一步点“问这一步”或在暂停状态直接提问，会附带演示、方案、输入与步骤作为冻结引用；只有规划判定 `playback=locate` 时 `control_visualization(step)` 定位才生效，前端经会话/手动交互/重试守卫决定自动执行或显示可点击按钮。
- **持久化与接口**。每个演示在 `visualizations` 中保存一份原始轨迹与 `programs`（不再有多版本修订表）；`GET /api/visualizations/{id}` 读取原例，`POST /api/visualizations/{id}/run` 临时运行新案例；`POST /api/conversations/{id}/messages` 支持 `visualization_context`（步骤引用）与 `problem`（切题/补生成）。升级前备份数据库，停止旧服务后执行 `python -m scripts.manage --init-db`。接口细节见 [后端说明](backend/README.md#学习产物接口)。
- **测试**：`python -m unittest discover -s agent/tests -t agent`（需 `VIDEOMIND_TEST_DSN` 运行数据库用例；当前单进程全量可能触发 PostgreSQL 连接数上限，可分模块运行）、`python -m unittest discover -s backend/tests -t .`、`node --experimental-strip-types --test frontend/tests/*.test.mjs`、`npm --prefix frontend run build`。共享演示夹具位于 `agent/tests/fixtures/visualization/`。已知问题与待修清单见 [代码审查问题清单](docs/代码审查问题清单-20270102.md)。

# VideoMind 架构

## 项目范围

当前功能包括

- 网页对话和单 Agent
- FastAPI 注册、登录、JWT 认证和按账户隔离的会话接口
- 视频解析 Workflow
- PostgreSQL + pgvector
- RabbitMQ 与后台 Worker
- 多模态 RAG
- 会话记忆和上下文管理
- 本地视频与在线视频来源
- Web 本地视频上传、在线视频提交和解析进度查询
- Web Agent 问答和 SSE 事件推送
- Vue 3 工作台、会话视频列表、实时进度、Markdown 回答、模型生成的交互演示与学习笔记

以下内容暂不实现：

- 独立的多 Agent 协作
- MCP 服务
- Redis、Elasticsearch、Milvus 等额外基础设施

## 进程边界

```text
backend.main  FastAPI、Web 认证、视频来源、解析任务、进度、会话管理、问答和 SSE
worker.py     视频整片解析与索引、任务恢复
PostgreSQL    任务、视频、片段、会话、消息和学习产物状态
pgvector      视频资料和记忆向量
RabbitMQ      视频解析任务分发、重试和死信
```

Web 视频接口把账户会话 ID 和来源一起提交给应用服务。上传文件先保存到配置的上传目录，再登记 PostgreSQL 任务。链接只保存规范化 URL，实际下载由 Worker 完成。任务登记成功后尝试投递 RabbitMQ，队列不可用时保留待投递状态，由 Worker 扫描补发。`GET /api/videos/{id}/progress` 读取最新任务的状态、阶段、解析耗时和错误信息；当前整片一次处理，不按分段计数，`progress` 在 READY 时为 1.0，其余为 0.0 并由前端显示不定进度。

`POST /api/conversations/{id}/messages` 复用 `ChatService` 和现有单 Agent。资料完整时同步返回回答，资料不足时返回待答状态。Worker 的续答结果写回同一个 `turn_id`。`GET /api/conversations/{id}/events` 通过 PostgreSQL 消息更新时间和 UUID 游标推送等待状态、完成回答、失败结果及视频进度。SSE 断开后使用 `Last-Event-ID` 重连，历史仍以 `/messages` 为准。

## 源码目录

| 目录 | 主要职责 |
| --- | --- |
| [service.py](../agent/src/videomind/service.py) | ChatService 负责会话恢复、视频登记、问答、待答、记忆管理和结果保存。FastAPI 与自动评测共用这一入口 |
| [core](../agent/src/videomind/core/) | 单 Agent 的决策、规划、工具执行、证据核验与答案整合。主要提示词在 [prompts.py](../agent/src/videomind/core/prompts.py) |
| [runtime](../agent/src/videomind/runtime/) | 模型调用和超时、资源配额、用量与进度事件、日志与链路追踪 |
| [context](../agent/src/videomind/context/) | session.py 管理本轮视频范围、证据、冻结步骤引用和任务就绪检查。工具执行和等待登记共用同一套参数检查。builder.py 和 tokens.py 管理历史、上下文压缩与输入预算 |
| [workflow](../agent/src/videomind/workflow/) | worker.py 消费解析任务，resume.py 负责续答，analyzer.py 负责整理转写和保存按需采集的视觉资料。pipeline.py 编排整片解析与索引 |
| [learning](../agent/src/videomind/learning/) | animation.py 负责问题目录/多解法动画生成、校验、复核与改例重跑，sandbox.py 在 QuickJS/WASM 中运行模型生成的模拟程序，state.py 提供步骤状态、定位指令与笔记草稿 |
| [video](../agent/src/videomind/video/) | 本地与在线媒体、字幕、语音转写、画面描述和 OCR |
| [rag](../agent/src/videomind/rag/) | BM25、Qwen3.7 文本向量、pgvector 召回、融合和重排序 |
| [storage](../agent/src/videomind/storage/) | PostgreSQL 连接与表结构、数据访问、会话记忆、待答请求、学习产物和磁盘缓存 |
| [generation](../agent/src/videomind/generation/) | 视频摘要生成与复核，提示词见 [generation/overview.py](../agent/src/videomind/generation/overview.py) |
| [utils.py](../agent/src/videomind/utils.py) | 文本清洗、采样与 JSON 解析 |

配置由 [config.py](../agent/src/videomind/config.py) 从根目录的 `.env` 加载。数据库继续使用 `videomind_v24` Schema，源码改名无需迁移数据。

## Agent 内部职责

[VideoAgent.ask](../agent/src/videomind/core/agent.py) 仍是单轮问答入口。它组装上下文、调用模型、处理工具与回答之间的切换，并控制纠错轮数。规划区分普通对话、单视频问答、会话操作、历史查询、自拟推演和可视化。主循环依次处理模型生成、工具执行或候选答案核验。

| 模块 | 负责的工作 |
| --- | --- |
| [planner.py](../agent/src/videomind/core/planner.py) | 读取完整问题和同范围近期对话，一次规划确定视频、取证需求、学习产物、原代码模式（original_code）与暂停演示引用处理方式（playback） |
| [executor.py](../agent/src/videomind/core/executor.py) | 按允许的工具范围执行预取和模型请求，去重、限制读取与执行次数、记录来源，处理等待与异常。[tools.py](../agent/src/videomind/core/tools.py) 普通问答提供 5 个工具（load_video、search_video、get_video_content、get_frames、create_output），学习任务提供 8 个工具（前 4 个读取工具 + create_visualization、get_execution_state、control_visualization、create_notes），不包含 create_output |
| [evidence.py](../agent/src/videomind/core/evidence.py) | 普通问答校验本轮可见引用、原文、视频和任务归属。画面问题还需原帧或 OCR，空间位置须有原帧 |

每条消息由一个 Agent 执行。多个问题共用同一份上下文、证据编号、模型调用和抽帧预算。模型可在一轮中提出多个工具请求。若某次读取需要等待，程序还会登记同一组请求的其余区间，资料就绪后重新取证并写回原轮次。

## Web 账户与数据隔离

[FastAPI 后端](../backend/README.md) 在登录时签发短期 JWT。每次访问受保护接口时验证令牌并回查 Web 用户。[路由层](../backend/api/) 使用 [公共依赖](../backend/core/dependencies.py) 从认证结果构造 [Workspace](../agent/src/videomind/storage/accounts.py)，[业务服务](../backend/services/) 复用该数据访问边界，查询、重命名和删除会话时都带上用户 ID。[接口模型](../backend/schemas/) 负责参数校验和响应字段定义。跨账户访问和不存在的会话统一返回 404。历史消息按会话隔离，接口仅返回用户和助手的可展示字段。

数据库共 10 张表：9 张业务表（`users`、`conversations`、`videos`、`video_tasks`、`video_segments`、`video_vectors`、`messages`、`visualizations`、`learning_notes`）和 1 张用于磁盘清理的内部表 `file_cleanup`。`visualizations` 每个产物只保存一份原始轨迹（含 `spec` 与可重跑的 `programs`），不再保存多版本/修订行；`learning_notes` 保存笔记正文、引用和版本号。`users.username` 和 `password_hash` 仅用于 Web 账户。内部评测身份没有登录凭据。视频按 `(owner_id, source)` 去重，PostgreSQL 15+ 的 `NULLS NOT DISTINCT` 让旧的空归属视频继续按来源复用。Web 账户使用各自的 UUID，同一链接在不同账户下有独立的视频、任务与索引记录。这里的隔离由服务和查询条件执行。内部 Worker 仍有跨任务处理权限，磁盘缓存没有作为 Web 资源开放。

## 会话服务

每个 `ChatService` 实例只处理一个会话，调用方按顺序提交问题。评测在临时库内使用独立身份和逐题会话。已知可信会话 ID 时可直接用 `ChatService(conversation_id)` 恢复。服务本身不验证登录身份，Web 接口通过已认证的 Workspace 验证会话与资源归属。同一会话一次只接收一个前台提问，并发冲突返回 409。进入待答状态即释放提问锁。

- `register(source)` 接收调用方确认的本地文件或链接。`ask(question)` 只接收问题，避免将用户文本中的任意路径直接当成服务器文件打开。
- `ask` 返回 `ChatReply`，包含轮次 ID、正文、本轮主模型用量、证据、工具与文件记录。若 `wait_status` 非空，正文是待答回执，后续结果与回执共用同一 `turn_id`。前台与 Worker 通过 `generate_answer` 共用取证和产物收集逻辑，Worker 另行核对任务版本再原子回写。
- 历史消息从会话接口读取，SSE 推送待答状态和回答。
- 评测通过单轮事件记录采集工具、检索和模型用量。

## 启动与执行

`uv run --locked python -m scripts.serve` 启动本地服务。`worker.py` 与 `uv run videomind-worker` 使用 [workflow/worker.py](../agent/src/videomind/workflow/worker.py)。首次安装时执行 `uv run --locked python -m scripts.manage --init-db`。旧索引由 Worker 在获得独占锁后升级。

1. 网页提交上传的文件或视频链接，由后端登记来源。模型不能提供文件路径。视频、会话选择、任务与待投递标记先在同一事务中保存。[tasks.py](../agent/src/videomind/workflow/tasks.py) 在提交后通知 RabbitMQ，队列不可用时保留待投递状态。
2. [Worker](../agent/src/videomind/workflow/worker.py) 支持同机多进程，每个进程由主线程维护 RabbitMQ 心跳与逐条确认，默认并行处理两个任务。只有获得 PostgreSQL 会话锁的协调进程执行补发、续答和缓存清理。续答领取和恢复通过同一持锁连接执行，回写需匹配该次领取的数据库时间戳，避免旧进程覆盖新结果。其他进程每次扫描时尝试接管。任务锁和来源锁在同一主机的共享缓存目录内生效。一个任务对应整片视频，音频转写在任务内部按 30 秒请求块提交，不再拆分为多个视频分段任务。
3. [Workflow](../agent/src/videomind/workflow/pipeline.py) 整片处理本地媒体或在线链接，优先字幕，缺少字幕时整片音频分块转写（每块最多 30 秒）。每条原文保留毫秒时间戳。临时故障按 30、120、600 秒退避，最多执行四次。字幕格式、鉴权、文件缺失和数据库硬限制等确定性错误直接失败。只有失败状态或下一代任务落库后才确认或拒收原消息。终态失败交由 RabbitMQ 死信路由。无法写入数据库时保持消息未确认，重连后重新投递。
4. [单 Agent](../agent/src/videomind/core/agent.py) 按任务绑定[可用工具](../agent/src/videomind/core/tools.py)。除登记来源外，问答直接查库。视频列表按首次加入排序，每个视频只读取当前会话最新任务已就绪的分段。模型只能引用本轮工具成功返回、上下文裁剪后仍可见的字幕和视觉结果。程序逐条校验引文、视频和任务归属，默认隐藏证据明细。

### 如何处理连续追问

普通会话在工具执行前调用[本轮规划](../agent/src/videomind/core/planner.py)。模型读取当前问题、视频清单和同范围内最近至多四轮对话，输出意图、产物清单、消歧所需的对象、检索主题和目标编号。普通视频取证时，模型可留空 query，在工具循环中选择读取全文、检索或查看画面。明确指定的时刻、区间与视频范围仍由程序校验。本次调用计入模型预算。

规划器还会标明问题依据。独立介绍只带对象名和类别，明确脱离视频时丢弃旧题设。用户自拟练习只使用本轮题设和同范围近期用户输入，不以字幕核验计算结果。明确按序号复述的问题由当前会话直接查库，跳过上传回执。演示只接受经过参数校验和独立审核的结构化数据，需要片中依据时先检索。涉及当前案例的追问沿用同一视频的主题和约束，重新检索并核实，不把历史答案当证据。明确换片时清除旧片推断出的主题和题设。编号问句由模型按原顺序统一回答。代码段和讲解步骤的序号不作为选片编号。单视频上传时若尚无可读资料，首次规划推迟至后台就绪后，绑定原视频，不允许改选后续上传的任务。预算不足、规划格式异常时回到常规工具决策。

| 用户目标 | 取证与回答 |
| --- | --- |
| 闲聊、通用知识和产品介绍 | 规划只读最近问答，不触发向量召回。直接生成 Markdown，仅传本轮问题和必要的消歧提示，不检索原片或注入完整历史 |
| 单片全片概括 | 规划选定目标后直接调用一次 create_output，沿用资料覆盖检查和摘要证据复核 |
| 对上一轮提出反馈 | 根据同范围内的近期问答澄清和补答。要求重新查证时，按视频事实取证 |
| 询问视频事实 | 由模型给出预检索词或直接选择工具。按本轮可见的片段逐条核验，不能把上次评价当作新证据 |
| 评价和建议 | 引用视频时检查来源，建议与视频依据分开展示。独立知识和用户自拟推演直接回答 |
| 画面问题 | 模型按指定时刻或检索线索取帧，每条画面结论都要有可见的原帧或 OCR 来源。分区覆盖可预取 |

普通问答对同一份回答整体检查，任一条引用无效时最多允许模型修正一次。再次失败则给出未核实提示。程序不再逐项推断自由文本里的数值、单位、时长和表格对应关系。模型可使用自行构造的算法推导例子，应明确区分示例与原片事实。

### 单轮调用优化

模型按需发起检索。普通回答通过本地引用检查后直接返回，进度中的 verify 也包括本地检查。摘要和回看定位仍按各自的协议复核，额外模型请求计入本轮预算。

### 多视频管理与单视频分析

一个会话可保存多个视频，支持查看清单、进度、时长和切换当前视频。一次内容分析只使用一个视频，可指定编号或标题。未指定时默认当前视频。需要同时分析多个视频时，助手会提示先选一个。用户仍可对比同一视频里的多个算法、实现或时间段。

检索、摘要、画面、案例、笔记与待答共享本轮目标。历史问答按视频范围召回，旧的联合分析记录保留在聊天历史中，不再用作新问题的比较上下文。

用户要求重新核对时，Agent 重新读取当前任务的资料。新回答保留为一次独立对话，不根据新旧结论的差异自动作废历史。

### 引用检查与学习工具

只允许引用模型实际收到的本轮工具结果。引文须为连续原文。画面描述只能用于定位，匹配到同任务、同时刻的原帧后才可以改用原帧编号。引用有效只说明来源真实可用，不能保证模型推断、ASR 或 OCR 内容正确。

普通问答使用 `load_video`、`search_video`、`get_video_content`、`get_frames`、`create_output`。学习任务复用前四个读取工具，增加 `create_visualization`、`get_execution_state`、`control_visualization`、`create_notes` 四个工具（共 8 个），不再提供 `create_output`。

#### 动态演示生成与校验

- 学习请求可先由 `learning/animation.py::discover_problems` 从字幕生成题目/解法目录（`problem` 上下文），一次只生成当前选中的题目；未生成的目录项记录在 `spec.problems`、未覆盖的解法记录在 `spec.pending_methods`，前端可切题或补生成。补生成通过同一 `visualization_id` 追加单一方法，并在持久化层以 `programs` 数量做乐观并发校验。
- 模型按题意自主选择画面形式并生成可执行模拟程序（JS）与教学代码。默认由模型编写教学代码（LeetCode 风格或完整函数，Python 会做 `compile` 语法检查，不执行）；仅当用户明确要求原片原代码时走原代码模式，按代码画面或对话代码核实。对话代码通过 `C0`、`C1`… 行号映射选取（`C0` 为当前提问，历史消息顺延编号，跳过摘要），不抽帧；`get_frames(read_example=true)` 可让视觉模型独立读取案例，不向它提供候选答案。
- 生成结果先由 `learning/sandbox.py` 在独立 Node 子进程内的 QuickJS/WASM 虚拟机运行：12MB 内存、192KB 栈、180ms 计时中断、仅开放 `EVAL/JSON/MAP_SET/REGEXP`、无 DOM/IO/宿主 API，进程最长 3 秒，同时最多 3 个任务。沙箱内置 `binaryTree` 严格按层序分配左右孩子。
- `_trace` 逐帧校验协议与树/图不变量：最多 512 帧、graph 最多 256 节点/512 边、栈保留最近 64 层（记录 `stack_depth`）、rows 最多 32 行（记录 `hidden_rows`）、可选字段非法值独立降级；代码行锚点、图槽位/父子/环/多父/指针等都有明确校验。模型给出的 1–2 个边界用例（probes）与实际主案例共享，逐一在沙箱试跑并比对结果。
- 独立复核模型（`animation_review`）按执行顺序核对代码行、说明、变量、图/栈状态、返回值、边界输入、复杂度与代码完整性，可返回一句话 `summary`、`time` 与按代码行划分的 `stages`（改例重跑后仍沿用同一阶段映射，歧义行不高亮）。多解法结果冲突时不投票，而是让独立模型重新求解，只保留与其结果一致的方法；最多 6 种解法，单方法失败时保留成功方法并报告缺口。
- 每个演示持久化为一条 `visualizations` 记录，保存 `spec.programs` 以便改输入时在沙箱内确定性重跑（`POST /api/visualizations/{id}/run`，不调用模型、不落库）。返回给前端的 `VisualizationDetail` 会移除 `programs`。
- 追问时 `state.py` 根据冻结步骤返回状态、代码行、变量差异、图摘要、最近栈帧与总深度；`control_visualization(step)` 仅在规划判定用户明确要求跳转（`playback=locate`）时生效并返回定位指令，前端需在当前会话、无手动跳转、无重试/重放的守卫下才自动执行。

#### 学习与实践

普通问答与学习任务共用同一 Agent 循环与证据编号；学习产物（演示、笔记）在消息事务内落库并随消息返回引用（`learning_artifacts`），清空会话时在同一事务内清理。问题目录、补生成、阶段与原始代码来源分别保存在 `spec` 中，供后续追问、切题与改例复用。

## 全片总结

每条结论只在自己的引用中选择回看位置。优先采用与结论重合关键词最多的原句，同分时优先短句，无匹配时保留最早的来源。时间点之间至少间隔 15 秒。超过 5 秒的证据显示原始区间，短句显示句首所在秒。时间只表示资料位置。

[总结工具](../agent/src/videomind/generation/overview.py) 按时间整理当前任务的原始字幕和转写，一次提交全部资料生成草稿。超出模型可用输入窗口时提示用户指定时间段或算法步骤，不截断原文后冒充完整总结。

- 每条结论绑定来源。生成格式或引用错误时按摘要流程重试，能定位引文时只发送附近资料。
- 最终复核只把每条结论自己的引文作为依据。仅当复核明确批准完整摘要或批准保留的句子时才显示。删句后还须有至少三条结论、有效且不重复的编号，并有前中后三段的来源。复核未通过时，原引用向前后各扩展最多两条，候选原文上限约 16,000 Token。允许一次修订并重新复核，失败时不显示草稿。相邻资料未必包含跨章节证据。
- 同一视频和任务、会话、问题、模型与原始资料匹配时复用磁盘草稿，命中后重新检查引用并复核结论。草稿按视频 UUID 的摘要存放在 `.videomind/videos/<key>/summary-*.json`，与视频缓存一起管理。更换会话、问题或模型不会复用原草稿。可通过 `uv run --locked python -m scripts.manage --cache stats` 查看命中统计。清空聊天记录不会清除视频缓存。
- 总结工具完成后直接返回。普通问答可按需读取多个区间，连续两轮读取没有新增证据时停止重复读取。

## 混合检索

ASR 请求每次最多发送 30 秒音频。词表和文本完整对齐时按句末标点或至少 1 秒的停顿切分，超过 10 秒的长句可在逗号处分开。[切句逻辑](../agent/src/videomind/video/transcription.py)跳过单独计时的空格并保留原文。若末词已到达音频边界，允许把末尾 150 毫秒容差内的连续尾词并入末句，不给越界词单独分配时间。词表缺失、乱序或不匹配时保留原句时间范围。切句版本参与任务和转写缓存标识，重新提交旧视频时可能触发重新转写。

- Worker 调用 [IndexService](../agent/src/videomind/rag/embedding.py)。千问文本向量使用 2560 维输出，按模型版本、维度与内容哈希复用。已有字幕标记 SUBTITLE，语音分段转写标记 ASR。视频标题作为元信息。开启视觉服务时，Worker 使用 Fun-ASR 内置 VAD，在空白 400 响应时用 Qwen Audio 复核；对连续至少 12 秒无字幕的静默时段按 30 秒粒度取中点并抽样（默认最多 `VIDEOMIND_VISUAL_FRAMES=4` 帧），逐帧调用视觉模型生成画面描述和 OCR 并写入片段。全片总结可读取自动采样资料，具体画面问题由 `get_frames` 核实，优先复用缓存。
- [search_video](../agent/src/videomind/core/tools.py) 对每个视频独立限定会话、最新任务、已完成分段、时间和类型。摘要不作为原片证据。检索读入限定范围的文本，缓存最近三份 BM25 索引。
- [混合检索](../agent/src/videomind/rag/hybrid.py) 并行执行 BM25 与 pgvector 精确余弦检索。向量侧过滤过期和低分记录。
- [字幕检索](../agent/src/videomind/rag/retrieval.py) 在选定任务和请求时间范围内保留所有候选。明确换题信号限制邻句扩展，Agent 可以分别检索多个主题。
- 每路最多取 20 个候选，同一片段在两路的得分相加。每路按名次计分，第一名为 1/11，第二名为 1/12，以此类推。
- [混合检索](../agent/src/videomind/rag/hybrid.py) 融合 BM25 和向量排名，将最多 30 个候选交给模型重排，取前 5 条。重排失败时使用 RRF 顺序。按需补充口述、OCR 和画面描述，继续按原文核验。
- 普通问答按原排名保留直接命中，由[会话层](../agent/src/videomind/context/session.py)在任务和时间筛选范围内扩展一次。相邻口述间隔至多 3 秒，扩展距离至多 15 秒，遇到明确换题停止。短问答可向后补到第六条。优先保留同期 OCR 或口述，普通窗口最多 14 条。生成的画面描述仅作定位。回看区间附带的后续上下文与原证据坐标分开。
- [OCR](../agent/src/videomind/video/vision.py) 优先保留题面、代码缩进、空值和二维数据的行列关系。长文本使用[通用节选](../agent/src/videomind/rag/retrieval.py)，不保证同时保留表头和命中行。模型根据问题组织 Markdown，并为完整内容提供来源。
- 多主题回看时，Agent 可调用 `search_video(locate=true)`。请求范围内的字幕至多 180 条、合计至多 6,000 字符、每条至多 1,200 字符时，按时间提供完整字幕序列。超过限制则只返回命中附近的窗口。[核验器](../agent/src/videomind/core/evidence.py)逐项核对 `locations`，允许在本轮可见的同任务字幕范围内修正起点。程序按核准片段的起点生成近似分秒。见[案例与测试边界](问题复盘/15-句级转写与多主题定位.md)。
- 向量不可用时工具标记降级并保留 BM25。索引恢复使用 `uv run --locked python -m scripts.manage --reindex`。见[离线评测](reports/hybrid-retrieval.md)。

## 会话记忆

[会话存储](../agent/src/videomind/storage/conversation.py) 使用现有 conversations 和 messages 表。问答通过 turn_id 成对保存，工具结果保留简短摘录，证据与文件路径随回答保存。普通聊天和单视频问答按会话与视频范围隔离。初始请求使用当前视频历史，工具确定新目标后，下一次模型请求换用对应范围。

[上下文组装](../agent/src/videomind/context/builder.py) 优先保留最近四轮完整问答。较早历史按需使用 BM25、Qwen3.7 文本向量 + pgvector 和 RRF，最多回查三轮。检索先去掉常见问法词，BM25 提供词项匹配信号，千问向量候选还需接近最高分（分差至多 0.12）。纯语义候选最低 0.60，有关键词支持时最低 0.38。完整关键词命中或多个词项同时命中可以通过关键词路径召回。每次最多为 64 条旧回答补建问答向量。首次召回暂未编码的旧记录仍可用关键词检索。视频事实需要本轮取证。模型识别明确纠错时须引用本轮用户原话和可见的历史轮次，旧问答退出召回并作废关联摘要。历史页面仍可查看原文。

[预算](../agent/src/videomind/context/tokens.py) 取项目上限、1,000,000 和模型总窗口减输出预留的最小值。总窗口由配置提供，不自动识别供应商。以 1M 总窗口和 8,192 输出预留为例，输入上限为 991,808，初始再按 1.35 倍估算余量控制，并依据接口用量调整。系统提示、工具定义和工具结果均计入预算。主模型接口返回的输入、输出 Token 会在 trace 模式中按本轮展示，后台续答和手动压缩也会记录。接口未返回用量时保留调用次数，并标注 Token 统计不完整。历史同时受 HISTORY_TOKENS 和 HISTORY_CHARS 限制，任一设为零就不注入历史。

[滚动压缩](../agent/src/videomind/context/builder.py) 在 auto 模式按总输入或两项历史预算任一达到配置阈值触发。manual 仅由服务层 compact() 触发，off 不生成也不使用摘要。手动压缩按当前会话的视频组合分别处理，每组最多处理一个能放入预算的早期批次。只有摘要实际放入预算后，才排除其来源轮次。新主题可跳过无关摘要，要求原话、纠错或命中的旧回答包含摘要遗漏的关键词时优先回查原文。相同问答按规范化正文去重。自动摘要和问答共享每轮调用限额。摘要可能产生模型费用，未缩短、生成失败或版本冲突时不覆盖有效记录。

清空、摘要和问答提交均在会话行锁内核对版本，旧请求不能将已清空的内容重新写回。视频任务保持不变。普通问答、待答登记和自动续答按行锁串行追加，只有清空和更正会使旧的前台问答版本失效。确认清空时还会检查最近更新时间，避免误删确认期间收到的新消息。

## 待答请求

会话服务在工具读取、总结或抽帧前确认当前视频任务是否 READY。已就绪时正常取证；仍在排队、解析或等待重试时保存原问题，等同一任务完成后由 Worker 续答。解析失败、取消或任务被替换时不会继续等待。

[待答存储](../agent/src/videomind/storage/pending.py) 在 messages 中保留用户原问题、任务版本、会话、视频范围和视觉权限。相同会话、任务版本、当前目标、视觉授权、学习目标和问题的重复待答请求复用一条记录。RabbitMQ 仍只传视频任务。

[Worker 续答线程](../agent/src/videomind/workflow/resume.py) 由任务完成事件唤醒，并按队列扫描间隔兜底。等待时只查库。资料满足要求后，从 WAITING_FOR_VIDEO 或 READY_TO_RUN 原子领取并转为 RUNNING。资料就绪后使用同一套 Agent 和工具，历史按原问题提交时间截断，禁止切换用户当前视频。结果、证据和 COMPLETED 标记一起提交。替换视频任务会使旧请求失效。

模型容量、连接池等待超时或 429、503 短退避可延迟调度一次，原请求保留重试时间和累计用量。结果未知的模型超时、权限错误和核验失败不触发整轮重放。重试耗尽后变为 FAILED。

后台单片摘要核验失败时，若原文能放入一次补证预算（最多 16000 Token）且至少剩余两次调用，重新按原问题提取并独立核验一次。普通后台续答仍须提交原始任务的引用。

网页通过 SSE 接收续答，刷新后可从会话历史恢复。Worker 重启时恢复中断的 RUNNING 请求，模型调用可能重做，数据库仅接受一次最终结果。

## 磁盘缓存与复用统计

[缓存管理](../agent/src/videomind/storage/cache.py) 在项目根目录下管理 `.videomind/`。本地媒体沿用原有路径、大小、修改时间的组合哈希，在线来源沿用规范 URL 的哈希。ASR 分段的 generation 和时间边界校验沿用原规则。

| 位置 | 内容 |
| --- | --- |
| `models/` | 模型和分词器，不参与缓存清理 |
| `videos/<哈希>/` | 本地视频的内嵌字幕/转写 SRT、ASR 原始句缓存、摘要草稿与视觉缓存 |
| `sources/<哈希>/` | 在线视频的字幕、转写 SRT、ASR 缓存与摘要草稿 |
| `frames/<哈希>/` | 按原片毫秒命名的截图 |
| `temp/` | 媒体处理临时文件，正常退出即时回收 |
| `.locks/`、`usage.json` | 跨进程文件锁和持久化计数 |

统计从升级后开始。任务命中表示复用同一会话中已登记的任务，包括尚在处理的任务。磁盘命中分别统计可读取的字幕、有效的 ASR 原始句缓存（含静音）和截图。各项分母为该类命中与未命中次数之和。原始外挂字幕不计入磁盘缓存，复用率不能直接换算为节省费用。清理缓存后累计计数保留。

数据库中已就绪的任务可继续问答。截图清理后历史文件路径可能已失效，按需抽帧时从原始来源重新获取。使用说明见[项目首页](../README.md)。

## 网页会话删除

按用户和会话锁定所属记录，依次锁定关联视频与任务。片段通过任务外键级联删除，向量随片段级联删除。删除会话会级联清理消息、记忆、`visualizations` 与 `learning_notes`。其他会话仍引用的同一视频保留副本和其他任务，不回收共用缓存。

数据库事务同时写入文件清理清单，提交后再尝试移除文件。仅处理上传目录内符合命名规则的视频副本，以及可识别的缓存。其他账号引用相同来源时保留共用缓存。正在使用的文件或暂时失败的清理由 Worker 在 30 秒后重新检查引用。清理成功即移除清单。初始化数据库时创建该表。

解析中的任务删除后，迟到的队列消息按缺失任务确认，正在转写的分段完成后停止写入。前台回答或后台续答占用会话时拒绝删除，避免与尚未保存的回答冲突。

### Web 用户与 Worker 资源调度

[用户请求限流](../backend/core/admission.py)按账户分别维护提问和视频提交的滑动窗口。用户身份和会话归属验证通过后才检查额度。用户提交的文件仍按照账户和内容摘要复用。同一会话同一来源和配置重复提交时复用已有任务，不重复入队。

[任务投递](../agent/src/videomind/storage/dispatch.py)将空闲名额分配给该用户最早到期的待处理任务。补发扫描按用户内序位轮转，处理每个用户的第一项后再考虑第二项。直投和补发都使用同一 PostgreSQL 事务锁重新验证名额，预留 SENDING 状态后释放数据库连接，再通知 RabbitMQ。确认成功改为 CONFIRMED，失败恢复 PENDING，投递进程异常退出后 60 秒可重新预留。任务已被 Worker 领取或进入下一代时，旧投递结果不能覆盖新状态。仍采用至少一次投递和消费端任务锁，不能保证消息只到达一次。

[模型并发控制](../agent/src/videomind/runtime/resources.py)通过共享工作目录的文件锁限制同机跨进程在途请求。主模型、ASR、视觉分别计数。VLM 与 OCR 使用同一组名额。锁随进程退出释放。主模型遇到 429 或 503 且预算允许时最多再试一次，超长 Retry-After 或不明确的超时直接交由上层处理，快速查询改写保留回退逻辑。限流不改变证据核验要求。

[多用户实测与复现说明](reports/multi-user.md) · [参数与运维命令](../backend/README.md)
### 分段边界与问答时间预算

本地音频按原视频的分段起止时间确定允许读取的采样点数。转写时取实际解码长度和分段长度中的较小值，避免重采样误差产生额外请求。如果真实音频在 30 秒边界之后仅剩不足半秒，从上一块借出样本合并为半秒的最后一块，原始采样顺序不变。

主模型默认单次最多等待 30 秒，同一轮从第一次主模型请求开始共享 120 秒预算。可在 .env 中配置 VIDEOMIND_MODEL_CALL_SECONDS 和 VIDEOMIND_MODEL_TURN_SECONDS。该预算限制模型等待，未中断已启动的工具、数据库操作或后台视频解析。调用方停止等待后，已发出的供应商请求仍可能计费，实际执行结束时才归还并发名额。超时后不再启动额外的事实补救请求。

同轮只读工具按视频、任务及规范化参数去重。连续两批读取没有新增资料时停止重复取证。同一条问题中的不同小问可以共用检索结果。视觉访问被拒绝或限流时本轮停止继续请求画面，认证、授权和模型不存在的错误不会进入 Worker 重试。只有 OCR 成功时只允许引用画面文字。混合片段保留已取得的语音资料，完全没有可用资料时仍报告失败。

同一时刻的多个问题共享画面。视频时长取自媒体元数据。仅带明确视频标识的编号参与程序选片，其他指代交给模型结合清单判断。

## 配置和统计口径

模型名称由 [config.py](../agent/src/videomind/config.py) 统一读取。先加载项目环境，再按调用时的配置选择模型。显式传入的转写模型优先，出题和阅卷可分别覆盖默认视觉模型。Agent 指令位于 `core/prompts.py`，生成指令位于 `generation/overview.py`，压缩指令随 `context/builder.py` 维护。

视频详情、用户视频列表和会话视频列表共用 `storage/database.py` 中的 `PARSE_MS_SQL`。耗时从开始处理算到结束，暂停时取最近更新时间，未开始或仍在处理时为空。

## 算法学习工作台

学习场景在原有视频问答之上提供模型生成的交互演示（协议 v2）与学习笔记，不改动普通问答的引用核验链路。

- **演示生成**：`core/agent.py::_learn` 依据规划给出的 `artifacts`（`note`、`visualization` 或两者）进入学习循环；`learning/animation.py` 将模型生成的可执行 JS 模拟程序放在沙箱中运行并校验，生成 `DemoTrace`（`schema_version=2`，`variant` 为 `array/grid/bars/free/graph`，`frames` 为逐帧快照）。`graph` 帧使用通用节点关系图（`tree/linear/network`，节点/边/指针/栈），不再有按题号或算法分派的专用模板。页面与类型契约见 `frontend/src/visualization/`（`types.ts`、`graph.ts`、`trace.ts`、`scene.ts`）。
- **前端组件**：`VisualizationPlayerV2` 负责解法切换、播放控制、测试用例重跑、步骤说明、变量与调用栈面板、代码视图与阶段高亮；`GraphScene` 使用确定性布局函数绘制树/链表/网络图（支持缩放、平移与沿边动画），`AutoScene` 渲染数组/网格/柱图，`CodeView` 做语法高亮、当前行定位与展开查看，`LearningPane` 承载会话视频列表、动态演示/学习笔记折叠区、题目切换与待补解法按钮，`Studio.vue` 负责双栏布局、暂停步骤引用、定位指令守卫与尺寸拖拽。旧版 `VisualizationPlayer`、`ArrayView/PointerView/RecursionTreeView/StackView/VariableView/ResultsView` 与 `algorithms/`、`learning/examples.py` 已删除。
- **状态与持久化**：`learning/state.py` 提供执行状态（`get_execution_state`）、定位指令（`control_visualization`）与笔记草稿；`storage/learning.py` 在 `MemoryStore.save` 和 `pending.finish` 同一事务内写入 `visualizations` / `learning_notes`，按 `(conversation_id, turn_id, artifact_slot)` 去重，补生成按乐观并发更新同一条演示。清空消息同事务清理产物，会话删除级联清理。
- **接口**：`GET /api/visualizations/{id}` 读取原例（`spec.problems.ids` 会补齐同组题目对应演示 ID）；`POST /api/visualizations/{id}/run` 用存档程序临时重跑新输入，不写库、不调模型；`POST /api/conversations/{id}/messages` 支持 `visualization_context`（引用某步）与 `problem`（切题或补生成）。详见[后端接口说明](../backend/README.md#学习产物接口)。

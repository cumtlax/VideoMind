# VideoMind 架构

## 项目范围

当前功能包括

- 命令行入口和单 Agent
- 视频解析 Workflow
- PostgreSQL + pgvector
- RabbitMQ 与后台 Worker
- 多模态 RAG
- 会话记忆和上下文管理
- 本地视频与在线视频来源

以下内容暂不实现：

- FastAPI 后端
- Vue 3 前端
- 用户注册登录
- 多用户权限系统
- 独立的多 Agent 协作
- MCP 服务
- Redis、Elasticsearch、Milvus 等额外基础设施

## 进程边界

```text
main.py       CLI、单 Agent、用户问答
worker.py     视频解析、增量索引、任务恢复
PostgreSQL    任务、视频、分段、会话和消息状态
pgvector      视频资料和记忆向量
RabbitMQ      视频解析任务分发、重试和死信
```

## 源码目录

| 目录 | 主要职责 |
| --- | --- |
| [cli](../agent/src/videomind/cli/) | app.py 负责输入解析、会话和命令执行。commands.py 提供唯一命令列表，terminal.py 处理补全 |
| [core](../agent/src/videomind/core/) | agent.py 负责决策循环、上下文组装和工具调度，tools.py 定义五个工具的接口。evidence.py 和 claims.py 校验证据，runtime.py 统计调用 |
| [context](../agent/src/videomind/context/) | session.py 管理本轮视频范围、资料需求和证据。工具执行和等待登记共用同一套参数检查，coverage.py 统一判断资料是否齐备。builder.py、compressor.py、budget.py 和 tokens.py 管理历史与输入预算 |
| [workflow](../agent/src/videomind/workflow/) | worker.py 消费解析任务，resume.py 负责续答，analyzer.py 负责整理转写和保存按需采集的视觉资料。pipeline.py 编排分段解析和增量索引 |
| [video](../agent/src/videomind/video/) | 本地与在线媒体、字幕、语音转写、画面描述和 OCR |
| [rag](../agent/src/videomind/rag/) | BM25、E5、pgvector 召回、融合和重排序 |
| [storage](../agent/src/videomind/storage/) | PostgreSQL 连接与表结构、数据访问、记忆、待答请求和磁盘缓存 |
| [generation](../agent/src/videomind/generation/) | 分批摘要、笔记复核与写入、交互演示模板 |
| [utils.py](../agent/src/videomind/utils.py) | 文本清洗、采样与 JSON 解析 |

配置由 [config.py](../agent/src/videomind/config.py) 从根目录的 `.env` 加载。数据库继续使用 `videomind_v24` Schema，源码改名无需迁移数据。

## 启动与执行

`main.py`、`uv run videomind` 和 `python -m videomind` 使用 [cli/app.py](../agent/src/videomind/cli/app.py)。`worker.py` 与 `uv run videomind-worker` 使用 [workflow/worker.py](../agent/src/videomind/workflow/worker.py)。首次安装时执行 `uv run main.py --init-db`。旧索引由 Worker 在获得独占锁后升级。

1. CLI 从用户原文提取来源，调用 `load_video(open)`。模型不能提供文件路径。视频、会话选择、任务与待投递标记先在同一事务中保存。[tasks.py](../agent/src/videomind/workflow/tasks.py) 在提交后通知 RabbitMQ，队列不可用时保留待投递状态。
2. [Worker](../agent/src/videomind/workflow/worker.py) 独占 PostgreSQL 会话锁。主线程保持队列心跳，每次交给工作线程一个任务，完成后确认消息。当前一条消息对应整个任务，按 90 秒逐段提交，尚未拆为多条批次消息。长任务仍可能触及 RabbitMQ 消费确认超时。
3. [Workflow](../agent/src/videomind/workflow/pipeline.py) 处理本地媒体或在线链接，优先字幕，缺少字幕时分段转写。每条原文保留毫秒时间戳。临时故障按 30、120、600 秒退避，最多执行四次。字幕格式、鉴权、文件缺失和数据库硬限制等确定性错误直接失败。只有失败状态或下一代任务落库后才确认或拒收原消息。终态失败交由 RabbitMQ 死信路由。无法写入数据库时保持消息未确认，重连后重新投递。
4. [单 Agent](../agent/src/videomind/core/agent.py) 使用[五个工具](../agent/src/videomind/core/tools.py)。除登记来源外，问答直接查库。视频列表按首次加入排序，每个视频只读取当前会话最新任务已就绪的分段。模型只能引用本轮工具成功返回、上下文裁剪后仍可见的字幕和视觉结果。程序逐条校验引文、数字、比例、时长及多视频来源，默认隐藏证据明细。

[证据校验](../agent/src/videomind/core/evidence.py) 使用同一主模型发起一次独立复核。视频问答可附带同范围内、主模型实际收到的上一问前 256 个字符用于理解指代，历史回答和摘要不参与复核。普通聊天须判定为非视频事实，视频回答、最终摘要和 Markdown 笔记须有原始资料支持。复核请求共用本轮调用预算，重试也计费。该机制无法保证模型判断或原始 ASR、OCR 一定正确。
5. `load_video` 管理视频，`search_video` 按短关键词分视频检索，`get_video_content` 读取区间，`get_frames` 需视觉授权且每轮最多四帧，`create_output` 负责分批摘要、Markdown 和交互式 HTML。摘要直接显示，文件路径由本地代码返回。

## 全片总结

[总结工具](../agent/src/videomind/generation/overview.py) 按时间读取当前任务的字幕或转写。根据模型窗口、预留输出、服务端用量反馈、提示和字幕的 Token 估算安排批次。能一次读完就直接生成，否则先分批概括再合并。超长字幕保留分片编号，引用仍指向原始记录。

- 每条结论单独绑定原文，型号与普通数值分开检查。格式或数字校验每批最多重试一次，整次总结共享两次此类重试。能定位引文时只发送附近资料。
- 最终复核只把每条结论自己的引文作为依据。仅当复核明确批准完整摘要或批准保留的句子时才显示。删句后还须有至少三条结论、有效且不重复的编号，并有前中后三段的来源。复核未通过时，原引用向前后各扩展最多两条，候选原文上限约 16,000 Token。允许一次修订并重新复核，失败时不显示草稿。相邻资料未必包含跨章节证据。
- 同一视频和任务、会话、问题、模型与批次资料匹配时复用磁盘草稿，命中后重新检查引用并复核结论。草稿按视频 UUID 的摘要存放在 `.videomind/videos/<key>/summary-*.json`，与视频缓存一起管理。更换会话、问题或模型不会复用原草稿。可通过 `/cache` 查看命中统计。清空聊天记录不会清除视频缓存。
- 总结工具结束后不再启动下一轮无关检索。单视频累计两轮纯检索后收回局部读取工具。已有证据且累计两轮取证后，后续读取和抽帧会收到停止补查提示。多视频比较应在同一轮收集各视频的证据。

## 混合检索

- Worker 分段调用 [IndexService](../agent/src/videomind/workflow/index.py)。E5 使用 passage 和 query 前缀，按模型版本、维度与内容哈希复用。已有字幕标记 SUBTITLE，语音分段转写标记 ASR。视频标题作为元信息。OCR 和画面描述支持检索已入库记录，尚无自动视觉采集。
- [search_video](../agent/src/videomind/core/tools.py) 对每个视频独立限定会话、最新任务、已完成分段、时间和类型。摘要不作为原片证据。检索读入限定范围的文本，缓存最近三份 BM25 索引，长视频仍有文本传输和内存开销。
- [混合检索](../agent/src/videomind/rag/hybrid.py) 并行执行 BM25 与 pgvector 精确余弦检索。向量侧过滤过期和低分记录。每路最多取 20 个候选，按权重除以 10 加名次的和进行 RRF 融合。中文查询英文资料时，若有语义命中且关键词超过两个，关键词路权重降至 0.35。
- 重排序结合融合顺位、余弦分差、BM25 分数、稀有词覆盖、短语命中和相邻语段支持。每个视频先取前五条，再补相邻字幕和去重，合计最多八条。保留来源与时间。仅有生成画面描述时不能独立证明画面事实。
- 向量不可用时工具标记降级并保留 BM25。索引恢复使用 `uv run main.py --reindex`。见[离线评测](reports/hybrid-retrieval.md)。

## 会话记忆

[会话存储](../agent/src/videomind/storage/conversation.py) 使用现有 conversations 和 messages 表。问答通过 turn_id 成对保存，工具结果保留简短摘录，证据与文件路径随回答保存。普通聊天、单视频、视频组合按会话和视频 ID 集合隔离。初始请求使用当前视频历史，工具确定新目标后，下一次模型请求换用对应范围。跨视频比较不改变当前选择。

[上下文组装](../agent/src/videomind/context/builder.py) 优先保留最近四轮完整问答。较早历史按需使用 BM25、E5 + pgvector 和 RRF，最多回查三轮。检索先去掉常见问法词，BM25 提供词项匹配信号，E5 候选还需接近最高分（分差至多 0.025）。纯语义候选最低 0.90，有关键词支持时最低 0.84。完整关键词命中或多个词项同时命中可以通过关键词路径召回。每次最多为 64 条旧回答补建问答向量。首次召回暂未编码的旧记录仍可用关键词检索。视频事实需要本轮取证。模型识别明确纠错时须引用本轮用户原话和可见的历史轮次，旧问答退出召回并作废关联摘要。历史页面仍可查看原文。

[预算](../agent/src/videomind/context/budget.py) 取项目上限、1,000,000 和模型总窗口减输出预留的最小值。总窗口由配置提供，不自动识别供应商。以 1M 总窗口和 8,192 输出预留为例，输入上限为 991,808，初始再按 1.35 倍估算余量控制，并依据接口用量调整。系统提示、工具定义和工具结果均计入预算。主模型接口返回的输入、输出 Token 会在 trace 模式中按本轮展示，后台续答和手动压缩也会记录。接口未返回用量时保留调用次数，并标注 Token 统计不完整。历史同时受 HISTORY_TOKENS 和 HISTORY_CHARS 限制，任一设为零就不注入历史。

[滚动压缩](../agent/src/videomind/context/compressor.py) 在 auto 模式按总输入或两项历史预算任一达到配置阈值触发。manual 仅由 /compact 触发，off 不生成也不使用摘要。手动命令按当前会话的视频组合分别处理，每组最多处理一个能放入预算的早期批次。只有摘要实际放入预算后，才排除其来源轮次。新主题可跳过无关摘要，要求原话、纠错或命中的旧回答包含摘要遗漏的关键词时优先回查原文。相同问答按规范化正文去重。自动摘要和问答共享每轮调用限额。摘要可能产生模型费用，未缩短、生成失败或版本冲突时不覆盖有效记录。

/clear 需要独立终端确认。清空、摘要和问答提交均在会话行锁内核对版本，旧请求不能将已清空的内容重新写回。视频任务和生成文件保持不变。普通问答、待答登记和自动续答按行锁串行追加，只有清空和更正会使旧的前台问答版本失效。确认清空时还会检查最近更新时间，避免误删确认期间收到的新消息。

## 待答请求

CLI 根据单 Agent 选择的工具、时间参数或结构化等待请求判断所需资料。读取已有资料时正常回答，局部回答标明进度。指定区间按原片毫秒检查连续覆盖，不能跳过中间缺口。全片总结等待 READY 和全范围覆盖。只有资料尚未就绪时才排队，已处理范围检索不到匹配内容并不等于需要等待。

[待答存储](../agent/src/videomind/storage/pending.py) 在 messages 中保留用户原问题、时间范围、任务版本、会话、视频范围和视觉权限。来源路径在 CLI 已替换为当前视频。同批工具调用或多视频检索在等待时按视频记录各自的任务与时间要求。所有目标均满足要求后才续答，任一来源失效时提示重新提问。每个关联视频的 /progress 均可查看该请求。相同会话、任务版本、当前目标、视觉授权、覆盖范围和问题的重复待答请求复用一条记录。RabbitMQ 仍只传视频任务。

[Worker 续答线程](../agent/src/videomind/workflow/resume.py) 由分段提交事件唤醒，并按队列扫描间隔兜底。等待时只查库。请求从 WAITING_FOR_VIDEO 转为 READY_TO_RUN，原子领取后变为 RUNNING。资料就绪后使用同一套 Agent 和工具，历史按原问题提交时间截断，禁止切换用户当前视频。结果、证据、文件关联和 COMPLETED 标记一起提交。失败变为 FAILED，可重新提问。替换视频任务会使旧请求失效。

交互终端等待输入时检查新结果，普通管道模式在启动和读取输入后检查。重新进入同名会话会显示等待状态或未读结果。/history 保留已完成的问答。/clear 后已删除的请求无法回写，但已经发出的模型调用仍可能计费。Worker 重启时恢复中断的 RUNNING 请求，模型调用可能重做，数据库仅接受一次最终结果。

## 磁盘缓存与复用统计

[缓存管理](../agent/src/videomind/storage/cache.py) 在项目根目录下管理 `.videomind/`。本地媒体沿用原有路径、大小、修改时间的组合哈希，在线来源沿用规范 URL 的哈希。ASR 分段的 generation 和时间边界校验沿用原规则。

| 位置 | 内容 |
| --- | --- |
| `models/` | 模型和分词器，不参与缓存清理 |
| `videos/<哈希>/` | 本地视频的内嵌字幕、分段转写、历史场景资料 |
| `sources/<哈希>/` | 在线字幕和分段转写 |
| `frames/<哈希>/` | 按原片毫秒命名的截图 |
| `temp/` | 媒体处理临时文件，正常退出即时回收 |
| `.locks/`、`usage.json` | 跨进程文件锁和持久化计数 |

统计从升级后开始。任务命中表示复用同一会话中已登记的任务，包括尚在处理的任务。磁盘命中分别统计可读取的字幕、有效的 ASR 分段（含静音）和截图。各项分母为该类命中与未命中次数之和。原始外挂字幕不计入磁盘缓存，复用率不能直接换算为节省费用。清理缓存后累计计数保留。

数据库中已就绪的任务可继续问答。截图清理后历史文件路径可能已失效，按需抽帧时从原始来源重新获取。使用说明见[项目首页](../README.md)。

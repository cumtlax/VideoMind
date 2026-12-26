# VideoMind v24 架构边界

VideoMind v24 的架构设计和分阶段实施顺序以项目根目录的 [`建议.md`](../建议.md) 为准。

## 本轮保留的边界

本轮只实现以下内容：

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

## 迁移说明

当前仓库仍保留 v23 的 `core/`、`memory/`、`generation/` 和旧 `video/` 实现，作为阶段 1 到阶段 6 的迁移来源。它们不再作为 v24 的新增代码入口。新代码应按 `建议.md` 中的 `agent`、`workflow`、`context`、`rag`、`models`、`storage` 和 `tools` 边界逐步迁移。

v24 使用全新的 PostgreSQL 数据库或独立 `videomind_v24` schema，不迁移 v23 的学习数据，也不继续扩展 `study`、`profiles` 和 `notes` 业务模型。

阶段 1 已新增 `storage/v24_database.py`、`storage/v24_models.py` 和
`storage/v24_repositories.py`。它们使用独立的 `videomind_v24` schema，提供
用户、会话、视频、解析任务、视频分段、视频资料、向量和消息的基础存储边界。

## 阶段 4 的实际运行路径

根目录 `main.py`、`uv run videomind` 和 `python -m videomind` 统一指向 [v24_cli.py](../agent/src/videomind/v24_cli.py)。旧入口仅供兼容回归，使用 `python -m videomind.cli`。首次安装或升级后运行 `uv run main.py --init-db`，更新当前视频字段和分段去重约束，日常启动不执行 DDL。

1. CLI 从用户原文提取来源，调用 `load_video(open)`。模型不能提供文件路径。视频、会话选择、任务与待投递标记先在同一事务中保存。[tasks.py](../agent/src/videomind/workflow/tasks.py) 在提交后通知 RabbitMQ，队列不可用时保留待投递状态。
2. [Worker](../agent/src/videomind/worker.py) 独占 PostgreSQL 会话锁。主线程保持队列心跳，每次交给工作线程一个任务，完成后确认消息。当前一条消息对应整个任务，按 90 秒逐段提交，尚未拆为多条批次消息。长任务仍可能触及 RabbitMQ 消费确认超时。
3. [Workflow](../agent/src/videomind/workflow/pipeline.py) 处理本地媒体或在线链接，优先字幕，缺少字幕时分段转写。每条原文保留毫秒时间戳。处理失败时按 30、120、600 秒退避。失败耗尽后拒收消息并交由 RabbitMQ 死信路由。
4. [单 Agent](../agent/src/videomind/v24_agent.py) 使用[五个工具](../agent/src/videomind/v24_tools.py)。除登记来源外，问答直接查库。视频列表按首次加入排序，每个视频只读取当前会话最新任务已就绪的分段。模型引用由程序回查编号、引文和时长，默认隐藏证据明细。
5. `load_video` 管理视频，`search_video` 按短关键词分视频检索，`get_video_content` 读取区间，`get_frames` 需视觉授权且每轮最多四帧，`create_output` 负责分批摘要、Markdown 和交互式 HTML。摘要直接显示，文件路径由本地代码返回。

## 阶段 5 的混合检索

- Worker 分段调用 [IndexService](../agent/src/videomind/workflow/index.py)。E5 使用 passage 和 query 前缀，按模型版本、维度与内容哈希复用。已有字幕标记 SUBTITLE，语音分段转写标记 ASR。视频标题作为元信息。OCR 和画面描述支持检索已入库记录，尚无自动视觉采集。
- [search_video](../agent/src/videomind/v24_tools.py) 对每个视频独立限定会话、最新任务、已完成分段、时间和类型。摘要不作为原片证据。检索读入限定范围的文本，缓存最近三份 BM25 索引，长视频仍有文本传输和内存开销。
- [混合检索](../agent/src/videomind/rag/hybrid.py) 并行执行 BM25 与 pgvector 精确余弦检索。向量侧过滤过期和低分记录。每路最多取 20 个候选，按权重除以 10 加名次的和进行 RRF 融合。中文查询英文资料时，若有语义命中且关键词超过两个，关键词路权重降至 0.35。
- 重排序结合融合顺位、余弦分差、BM25 分数、稀有词覆盖、短语命中和相邻语段支持。每个视频先取前五条，再补相邻字幕和去重，合计最多八条。保留来源与时间。仅有生成画面描述时不能独立证明画面事实。
- 向量不可用时工具标记降级并保留 BM25。索引恢复使用 `uv run main.py --reindex`。见[离线评测](reports/rag-v24.md)。

## 阶段 6 的会话记忆

[会话存储](../agent/src/videomind/storage/conversation.py) 使用现有 conversations 和 messages 表。问答通过 turn_id 成对保存，工具结果保留简短摘录，证据与文件路径随回答保存。普通聊天、单视频、视频组合按会话和视频 ID 集合隔离。初始请求使用当前视频历史，工具确定新目标后，下一次模型请求换用对应范围。跨视频比较不改变当前选择。

[上下文组装](../agent/src/videomind/context/builder.py) 优先保留最近四轮完整问答。较早历史按需使用 BM25、E5 + pgvector 和 RRF，最多回查三轮。每次最多为 64 条旧回答补建问答向量。首次召回暂未编码的旧记录仍可用关键词检索。视频事实需要本轮取证。模型识别明确纠错时须引用本轮用户原话和可见的历史轮次，旧问答退出召回并作废关联摘要。历史页面仍可查看原文。

[预算](../agent/src/videomind/context/budget.py) 取项目上限、1,000,000 和模型总窗口减输出预留的最小值。总窗口由配置提供，不自动识别供应商。以 1M 总窗口和 8,192 输出预留为例，输入上限为 991,808，初始再按 1.35 倍估算余量控制，并依据接口用量调整。系统提示、工具定义、图片和工具结果均计入预算。历史同时受 HISTORY_TOKENS 和 HISTORY_CHARS 限制，任一设为零就不注入历史。

[滚动压缩](../agent/src/videomind/context/compressor.py) 在 auto 模式按总输入或两项历史预算任一达到配置阈值触发。manual 仅由 /compact 触发，off 不生成也不使用摘要。手动命令按当前会话的视频组合分别处理，每组最多处理一个能放入预算的早期批次。自动摘要和问答共享每轮调用限额。摘要可能产生模型费用，未缩短、生成失败或版本冲突时不覆盖有效记录。

/clear 需要独立终端确认。清空、摘要和问答提交均在会话行锁内核对版本，旧请求不能将已清空的内容重新写回。视频任务和生成文件保持不变。

## 阶段 7 的待答请求

CLI 根据单 Agent 选择的工具、时间参数或结构化等待请求判断所需资料。读取已有资料时正常回答，局部回答标明进度。指定区间按原片毫秒检查连续覆盖，不能跳过中间缺口。全片总结等待 READY 和全范围覆盖。只有资料尚未就绪时才排队，已处理范围检索不到匹配内容并不等于需要等待。

[待答存储](../agent/src/videomind/storage/pending.py) 在 messages 中保留用户原问题、时间范围、任务版本、会话、视频范围和视觉权限。来源路径在 CLI 已替换为当前视频。相同会话、任务版本和问题指纹的重复待答请求复用一条记录。RabbitMQ 仍只传视频任务。

[Worker 续答线程](../agent/src/videomind/resume.py) 由分段提交事件唤醒，并按队列扫描间隔兜底。等待时只查库。请求从 WAITING_FOR_VIDEO 转为 READY_TO_RUN，原子领取后变为 RUNNING。资料就绪后使用同一套 Agent 和工具，历史按原问题提交时间截断，禁止切换用户当前视频。结果、证据、文件关联和 COMPLETED 标记一起提交。失败变为 FAILED，可重新提问。替换视频任务会使旧请求失效。

交互终端等待输入时检查新结果，普通管道模式在启动和读取输入后检查。重新进入同名会话会显示等待状态或未读结果。/history 保留已完成的问答。/clear 后已删除的请求无法回写，但已经发出的模型调用仍可能计费。Worker 重启时恢复中断的 RUNNING 请求，模型调用可能重做，数据库仅接受一次最终结果。

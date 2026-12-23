# VideoMind v23 架构

VideoMind 在一个 Python 进程中处理视频和连续问答。命令行负责接收输入和显示结果，问答服务负责一次学习会话，Agent 负责决定如何取证和交付答案。PostgreSQL 和 pgvector 保存字幕、向量与命名会话。后台线程可以在用户提问时继续转写。

## 会话和视频边界

`conversation.py` 管理一个对话，`service.Session` 管理一个视频。`load_video` 只能打开本轮输入中提取的来源，模型不能传入路径或链接。历史视频按当前会话内的编号选择。新视频成功准备后关闭旧时间轴的后台任务，保留分段缓存。命名会话由 PostgreSQL 的 `session_videos` 保存来源及最近访问顺序，匿名会话共享临时表。学习位置保存在对应媒体的 `study.cursor`，与后台转写进度分别记录。跨视频比较分别检索并为证据编号加 A、B 前缀，比较结果不写入单视频的历史。

全片摘要先逐章校验。超过 8 章时以连续 6 章为一组生成阶段摘要，缓存到 `.videomind/stages/`。缓存键包含章节指纹和实际摘要，最后一次汇总才加入用户问题及历史。默认输入预算 128000 tokens，默认每轮最多 96 次模型请求。

## 模型决策与程序约束

[会话工具和系统提示](../agent/src/videomind/core/decision.py) 定义了模型可见的能力。对话入口将用户提供的路径或链接替换为本轮来源标记，保留原问题。模型可直接闲聊、澄清，或选择一个会话工具。程序按当前清单、来源和权限动态开放工具，校验参数后执行。

| 工具 | 作用 |
| --- | --- |
| `load_video`、`list_videos`、`switch_video` | 打开本轮来源、查看清单、选择已有视频 |
| `video_task` | 选择视频、章节、时间范围、输出要求和规划模式，再由视频 Agent 循环调用取证与生成工具 |
| `compare_videos`、`resume_study` | 比较两份材料、按断点继续 |
| `update_learning`、`study_state` | 保存有用户原文依据的偏好与进度、查看学习记录 |

普通聊天和视频工具共享每轮模型请求上限。模型返回无效调用时允许一次纠正。显式命令由本地分派，模型不能执行清空历史等管理指令。视频回答继续校验来源、时长及画面。普通聊天没有视频取证，路由可能误判，可用 `--trace` 核对。

## 一次提问如何执行

以“视频里的空值缓存多久？”为例。下面的图表示运行时调用关系。

~~~mermaid
flowchart TD
    CLI["main.py → cli.py"] --> C["conversation.py · Conversation"]
    C --> D
    C <--> L
    C --> S["service.py · Session"]
    S --> V["video · 字幕、分段和时间轴"]
    V --> R["rag · 检索索引"]
    S --> M["memory · 学习记录和历史"]
    S --> A["core · 规划与执行"]
    A <--> L["LangChain 聊天模型"]
    A --> T["tools · 可用工具与调用额度"]
    T --> R
    T --> V
    T --> G["generation · 摘要和交互课"]
    T --> A
    A --> E["core · 引用校验和审查"]
    E --> S
    V --> D["storage · PostgreSQL + pgvector"]
    M --> D
    R --> D
~~~

1. [cli.py](../agent/src/videomind/cli.py) 解析参数。[config.py](../agent/src/videomind/config.py) 读取已由 `.env` 加载的数据库配置，只有需要聊天模型时才读取密钥、地址和模型名。
2. [service.py](../agent/src/videomind/service.py) 的 `prepare_video()` 获取字幕或分段来源，确定媒体标识并关联字幕存储。`initial_view()` 选择本次可见的时间范围。
3. `Session.answer()` 取得当前时间轴快照，按预算选入学习偏好和历史问答。它把问题、字幕索引、历史和可选的视频源交给 [ask()](../agent/src/videomind/core/agent.py)。
4. 快速模式直接执行。深度模式由 [planner.py](../agent/src/videomind/core/planner.py) 划分最多三个子任务。子任务共享调用额度，分别记录工具结果、截图和证据。
5. 模型可以调用 `search_video` 搜索“空值缓存”，也可以用 `get_transcript` 查看时间段。只有开启视觉且有视频源时才提供 `get_frames`。
6. [answer.py](../agent/src/videomind/core/answer.py) 校验模型输出。[evidence.py](../agent/src/videomind/core/evidence.py) 核对本轮模型可见的证据编号和引文，[claims.py](../agent/src/videomind/core/claims.py) 校验对象和时长。深度模式还会运行 [reviewer.py](../agent/src/videomind/core/reviewer.py)，必要时定向补查一次。
7. 服务将完成的问答、学习状态更新和相应断点清理放在同一事务中。CLI 显示答案和选定的证据。历史摘录只帮助理解问题，不能充当本轮视频证据。

## 模块分工

源码位于 [agent/src/videomind](../agent/src/videomind/)。从下面的入口可以找到各项功能。

| 模块 | 主要职责 | 关键文件 |
| --- | --- | --- |
| [core](../agent/src/videomind/core/) | 规划、模型往返、结果审核、上下文裁剪和调用计量 | agent.py、prompts.py、answer.py、context.py、runtime.py |
| [tools](../agent/src/videomind/tools/) | 定义 LangChain 工具、按请求注册、去重、处理工具错误 | registry.py、state.py 和五个工具模块 |
| [video](../agent/src/videomind/video/) | 在线解析、字幕选择、音视频处理、转写、快照和章节 | online.py、captions.py、prepare.py、transcription.py、segments.py、timeline.py、boundaries.py、chapters.py |
| [rag](../agent/src/videomind/rag/) | 分块、分词、查询改写、BM25 与向量召回、融合排序 | chunking.py、tokenization.py、rewrite.py、embedding.py、retrieval.py、rerank.py |
| [memory](../agent/src/videomind/memory/) | 学习记录、记忆召回、历史组装和显式记忆命令 | manager.py、learning.py、policy.py、recall.py、history.py、commands.py |
| [storage](../agent/src/videomind/storage/) | 建表、连接池、会话事务、问答归档、字幕和向量读写 | database.py、postgres.py、memory.py、archive.py、transcripts.py、vectors.py |
| [generation](../agent/src/videomind/generation/) | 分层概括、教学内容生成和本地 HTML 模板 | overview.py、demo.py、templates/ |
| [utils](../agent/src/videomind/utils/) | 繁简转换、模型 JSON 解析和均匀采样 | text.py、parsing.py、sampling.py |

## 终端交互

[terminal.py](../agent/src/videomind/terminal.py) 在交互提问时创建一个 prompt_toolkit 会话。命令菜单和纯文本帮助共用 [commands.py](../agent/src/videomind/commands.py) 的命令名称、参数和说明。选项移动只改变高亮，Tab 或 Enter 才替换输入。CLI 继续负责命令分发，`/summary` 作为自然语言概括请求进入 Agent。管道输入和单次问答不依赖菜单。

## 工具与交付

[ToolRegistry](../agent/src/videomind/tools/registry.py) 每次执行时构造本轮可用的工具。模型选择工具，Python 执行调用并返回 `ToolMessage`。重复调用不会再次执行。工具参数错误会反馈给模型，生成失败会保留错误信息，已完成的成果仍可交付。

| 模型看到的工具 | 定义位置 | 调用的能力 |
| --- | --- | --- |
| search_video | [search.py](../agent/src/videomind/tools/search.py) | 可选查询改写、章节限制和混合检索 |
| get_transcript | [transcript.py](../agent/src/videomind/tools/transcript.py) | 截取时间范围，记录已展示的字幕 |
| get_frames | [frames.py](../agent/src/videomind/tools/frames.py) | 检查时间范围和额度，提取本地或在线截图 |
| summarize_video | [summary.py](../agent/src/videomind/tools/summary.py) | 全片分层摘要、章节目录或单章摘要 |
| create_demo | [demo.py](../agent/src/videomind/tools/demo.py) | 生成可交互页面，按需复用已交付的演示参数 |

[ToolContext](../agent/src/videomind/tools/state.py) 分开保存字幕 S、截图 F 和生成结果 R。模型可先概括再生成演示，最后选取 R 编号。程序按编号交付真实摘要和文件路径，只提交已交付结果的学习状态。局部摘要不会覆盖完整视频的章节与概括记录。

## 数据与并发

- 预处理和分段转写共用 [transcription.py](../agent/src/videomind/video/transcription.py)。FFmpeg 提取 16 kHz 单声道 WAV，按最多 30 秒分块，通过百炼非实时 HTTP 提交 Base64 编码的 WAV 或 MP3，按 sentence_end 收集最终句并将毫秒时间戳映射回原片。已知时长的长视频按 90 秒分段，支持按需处理。时间轴在新索引就绪后发布快照，使当前问答可以继续使用原快照。
- 字幕元数据按媒体标识存入 videos、transcript_parts、subtitles。静音段有完成记录。文本向量按模型版本和内容哈希复用，pgvector 负责持久化，单视频检索用 NumPy 计算相似度。
- 命名会话按视频和会话名隔离。显式设置的 profile 可跨同名会话共享。未命名会话使用临时表，连接归还前清理。历史向量通过 pgvector 余弦距离检索，与关键词结果按 RRF 融合。
- [memory/history.py](../agent/src/videomind/memory/history.py) 选择历史内容，[core/context.py](../agent/src/videomind/core/context.py) 管理完整模型请求的 token 预算，保留工具调用和结果的配对关系。
- 模型文件、媒体缓存和章节缓存保存在 `.videomind/`，导出截图放在 `.frames/`，演示页面放在 `outputs/demos/`。v19 保留原表和原始轮次，首次连接需要表结构变更权限。

## 长期记忆的写入与召回

1. **写入。** [manager.py](../agent/src/videomind/memory/manager.py) 在同一事务中保存原始问答、更新偏好和学习状态、标记被质疑的旧轮次、同步归档。若同一会话在纠错期间又出现其他回答，会拒绝将纠错错误地应用于新回答。
2. **索引。** 离开最近两轮的有效回答同时保留短摘录和清洗后正文的关键词索引。命中时从原文提取相关句。长回答按 240 字窗口、200 字步长增量生成片段向量，按轮次取最佳命中。相同模型再次访问可复用向量。
3. **排序。** [policy.py](../agent/src/videomind/memory/policy.py) 根据模型返回的序号与召回类型分配历史预算。在 RRF 候选集内综合词项覆盖、短语、排名、重要性和时间衰减。无查询的近期回顾会略过 90 天前的普通项，明确检索仍可找回。相同问题只选一个候选，原始问答保留。
4. **上下文。** 近期候选中最多向前检查六个有效回答，尝试匹配“第二种”等显式序号和数字列表。字符、token 两个预算同时约束入选内容。模型仍必须检索本轮视频证据，不能直接引用旧答案。
5. **升级。** 首次连接补齐 turns 的时间、优先级、主题及纠错关联，增加 extracts 的索引版本标记和 memory_passages 表。旧轮次缺少时间戳时不施加时间惩罚。首次打开旧会话自动补建原文索引，首次语义查询重新生成相应向量，长会话首次处理可能较慢。无须删除数据库或导入旧文件。

详见 [v19 对照评测](reports/memory-v19.md)。

## 开发与验证

公开问答入口仍为 `from videomind.agent import ask`。需要连续问答时使用 `service.Session`，可传入模型实例并直接调用 `answer()`。调用方负责关闭时间轴和记忆连接。完整示例见 [test_session_without_cli](../agent/tests/test_architecture.py)。原来直接引用内部模块的脚本需按上表更新导入路径。

新增工具时，在 tools 下实现 `make_tool(ctx)`，在 registry.py 声明可用条件。将算法写入对应业务模块。若新增交付类型，还需更新结果校验和模型提示。

在项目根目录设置 `VIDEOMIND_TEST_DSN` 指向单独的、已启用 vector 的 PostgreSQL 测试库。不要使用日常学习库。

~~~powershell
uv sync --locked
uv run --locked python -m unittest discover -s agent/tests -t agent -q
node --test agent/tests/algorithm.test.js
~~~

[架构测试](../agent/tests/test_architecture.py) 检查模块依赖、工具名称和参数、执行状态隔离及独立服务调用。使用方式和数据库部署见[详细指南](guide.md)。

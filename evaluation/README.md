# VideoMind 自动评测

从仓库根目录运行。出题阶段不启动 Agent、Worker 或数据库，不读取会话历史。答题和阅卷分开运行，只有阅卷阶段可以读取参考答案。生成的题库用于开发回归，未经人工确认的题目不能当作标准答案。

## 第一阶段　自动出题

默认使用 `E:\VIDEOMIND_DATA`，可用 `--root` 或 `.env` 中的 `VIDEOMIND_DATA_DIR` 指定其他目录。输入为 `01_*/video/` 到 `07_*/video/` 内的本地视频。存在多个版本时选择唯一含音轨的版本。优先读取字幕或已有 ASR 分段，缺少转写时默认停止。

~~~powershell
uv run --locked python -m evaluation.generate --check
uv run --locked python -m evaluation.generate
~~~

`--check` 在本地检查题源、计划和抽帧，不调用云端模型。首次需要转写时用 `--transcribe`，会将缺失的音频段发往阿里云。出题使用项目已有的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_VLM_BASE_URL`，默认使用 `DASHSCOPE_VLM_MODEL`，可通过 `VIDEOMIND_EXAM_MODEL` 单独指定支持图文输入的模型。只上传出题所需的字幕和指定帧，会产生 API 费用。可以用 `--workers 2` 调整并行请求数。

## 出题计划

[plan.json](plan.json) 为每个视频配置独立事实题 fact、成对问题 pair、两轮追问 memory、指定区间问题 range、限定区间无答案问题 unanswerable、概括题 summary、画面帧秒数 frames 和比较对象 compare。每个 pair 生成两题并共享参考答案、证据和 group_id。同一组应放在同一数据划分内。english_first 表示每个文字批次的第一组优先用英语。

默认 100 题共 110 轮。长视频按时间顺序分段出题。超过 10 万字符的概括素材均匀抽取最多 100 条字幕，跨视频问题每片最多抽取 16 条。引用只能来自本次提供的资料。抽样不能证明全片没有某个事实，因此拒答题只针对题干注明的时间范围。注意自动转写、视觉理解、说话人归属及语义改写均可能出错。

## 文件和复用

数据目录下的 `evaluation/question-cache/` 按出题模型、提示和证据内容缓存成功的批次。重新运行只请求缺失或无效的批次。输出位于 `evaluation/candidates/<内容标识>/`，内容变化时新建目录。

| 文件 | 用途 |
| --- | --- |
| paper.md | 人读的无答案卷 |
| paper.jsonl | 每行只含 id、video_ids 和 questions，供未来执行器逐题读取 |
| review.md | 参考答案、核对要点、时间位置和原帧 |
| review.jsonl | 完整证据、题型、分组、可接受的工具和待审核状态 |
| frames/ | 审核用的原帧 |
| manifest.json | 题源相对路径、出题模型、抽样信息和题型统计 |

测试时每题使用独立会话，按 video_ids 顺序加载视频。多轮题在同一会话依次发送，后一问不能提前传给 Agent。审核资料、缓存和参考答案不应加入被测知识库。建议用测试库隔离历史。

## 核对与修订

可以在外部 JSON 中按 review.jsonl 的 batch 和 slot 指定修改后的整组问答，字段为 question、answer、points 和 ids，结构参考对应的 question-cache 文件。pair 和 memory 必须提供两轮。模型生成缓存不被覆盖，修订后仍会校验来源，状态保持 pending。以下命令可在本机使用保存的修订和缓存离线复现本次题库。

~~~powershell
uv run --locked python -m evaluation.generate --offline --edits E:\VIDEOMIND_DATA\evaluation\edits.json
~~~

`--offline` 不会调用模型，缓存缺失时会报出批次。新增或变更视频时应重新检查修订文件中的证据和编号。

## 第二阶段　自动答题

在项目根目录运行。启动 PostgreSQL、pgvector 和 RabbitMQ 服务即可，无需另外运行网页服务和 Worker。脚本仅从题库加载 `manifest.json` 中的视频映射和 `paper.jsonl` 中的盲卷，拒绝含答案字段的输入。题库 ID 取自第一阶段输出目录名。运行会调用真实主模型，启用 `--vision` 会按需把视频帧发送至已配置的百炼视觉接口，可能产生费用。

先挑选几道题检查环境，再执行全卷。下列题库为本机七段视频的候选卷。

~~~powershell
uv run --locked python -m evaluation.runner --dataset 99a8b52fb2dd79a7 --vision --numbers 2 8 38 40
uv run --locked python -m evaluation.runner --dataset 99a8b52fb2dd79a7 --vision --workers 6
~~~

- `--root`、`VIDEOMIND_DATA_DIR` 与出题阶段使用相同的路径约定。程序校验视频相对路径、时长、原字幕或转写指纹。缺少转写时先用第一阶段命令补齐。
- 使用 `VIDEOMIND_TEST_DSN`，未设置时使用项目 PostgreSQL 连接，在同一实例中新建随机命名的临时数据库，需要建库和启用 vector 的权限。使用单独的 RabbitMQ 交换机和队列。正常结束或异常退出清理临时资源。进程被强制终止时可能需要清理残留的 vm_exam_ 资源。
- 每个视频先由 Worker 处理一次。每题在独立会话中按指定顺序复制就绪的字幕、分段与向量，不复制上一题的历史或后续画面记录。多轮问题只在同一题内共享历史，后一问在前一问返回后才发送。使用独立的本次运行缓存，视觉结果可能在本轮复用，未复用历史答卷。
- 默认两个并发题目，`--workers` 范围 1 到 8。测试的是资料就绪后的问答，未计入打开发现视频、排队、转写、建索引和复制会话的时间。按题统计的延迟是该题各轮延迟之和，所有题耗时之和不等于并发运行的墙钟时间。
- 运行开头打印本次目录。意外中断后，在同一条命令末尾追加 `--resume "E:\VIDEOMIND_DATA\evaluation\runs\本次目录名"`，完整返回的题会跳过。题目执行异常或未完成时，从该题第一问重跑并替换其结果。新汇总仅计最终保留的记录。完全返回的答卷也可用此方式重新生成报告，无需再次请求模型。

### 查看执行记录

| 文件 | 内容 |
| --- | --- |
| run.json | 试卷指纹、题号、主模型、视觉开关 |
| cases/*.json | 按题原子写入的执行记录，包括原问题、回答、工具参数、结果摘要、候选排名、时间窗、最终引用、调用次数和耗时 |
| answers.jsonl | 按题号排序的所有记录，供后续评分使用 |
| answers.md | 逐题阅读和定位异常，每题链接到 JSON 明细 |
| summary.json | 执行状态、返回类型、工具异常、模型用量以及单轮和整题 P50、P95 |

工具的 call_id 对应检索记录。ranks 是各路前五个候选的片段 ID，candidate_windows 给出候选起止毫秒数，hits 是工具实际返回的片段。范围读取不经过排名，画面和摘要依据见工具的 refs 与 summary_refs。video_map 将本次临时视频 UUID 映射为试卷编号。响应时间包括模型决策、工具、复核与回答保存。工具和模型耗时可能嵌套，不要相加。

returned 代表保存了响应。cited 表示带引用，abstained 表示标准证据不足提示，unverified 表示核验失败等提示，uncited 表示其他无引用结果。pending 和 error 代表未完成或异常。这些状态不能用作正确率。模型输入输出按真实接口返回的用量汇总，unmetered_calls 表示缺失用量的次数，主模型和视觉接口在 by_provider_role 分列。报告保留问题和视频证据，请按原始素材的保密要求保存。

## 前后版本对比

对同一份答题目录评分后，可用以下命令生成优化前后的对比。两次必须使用相同试卷、选题和裁判模型。某次运行有多份评分时，直接把对应的 grading-* 目录传给 --before 或 --after。

~~~powershell
uv run --locked python -m evaluation.compare --before "E:\VIDEOMIND_DATA\evaluation\runs\优化前" --after "E:\VIDEOMIND_DATA\evaluation\runs\优化后"
~~~

报告会比较平均分、严格通过率、正确率、未核验轮次、Token 和延迟。

## 第三阶段　自动阅卷

在项目根目录运行，将 `--run` 指向已完成的答题目录。阅卷读取已保存的答案与证据，不重新调用被测 Agent，不需要启动数据库、队列和 Worker。

~~~powershell
uv run --locked python -m evaluation.grade --run "E:\VIDEOMIND_DATA\evaluation\runs\20261227T051444Z-01554f" --workers 6
~~~

默认使用 `DASHSCOPE_VLM_MODEL`。可以通过 `.env` 中的 `VIDEOMIND_JUDGE_MODEL` 指定支持图片和文字的其他百炼模型。首次执行会把问题、候选标注、回答、相关引文和视觉题原帧送给裁判，产生 API 费用。已完成的复核按实际输入、提示和裁判模型缓存到运行目录的 `judge-cache`。添加 `--offline` 可直接用缓存重算；缺失或损坏时停止，不用零分顶替裁判故障。更换同名模型的服务端版本后可用新的运行目录避免复用旧裁判。

评分时先核对试卷指纹、题号、视频、轮次和题干，按工具记录还原最终引用，视觉题核对原帧哈希。首轮裁判指出题源疑点、摘要题或实际引文与参考位置未对齐时，会隐去考生回答后再次检查候选标注。二次检查只标记复查项，保留原分和原卷。

| 维度 | 权重 | 方法 |
| --- | ---: | --- |
| 核心答案 | 40 | 模型判定正误，允许等价表达和单位换算 |
| 要点完整性 | 20 | 模型按问题和候选要点判定 |
| 证据支持 | 20 | 模型检查实际引用。缺少必要引用时由规则取消依据分 |
| 工具取证 | 10 | 成功执行可接受工具并取得目标视频资料 |
| 引用范围 | 10 | 核对视频归属、指定时间、帧和跨视频范围 |

语义项裁判给 0、1、2 三档，再按权重换算。系统失败或错误拒答整轮零分，不能把统一失败提示当成正确拒答。正确拒答按题干指定时间区间核对。视觉题允许 1 秒误差及同位置 OCR 证据。多轮题按轮平均，每题等权。严格通过要求每轮语义项满分，规则均通过，追问承接正确，无不受支持的断言。分数用于开发回归，候选参考和模型裁判均需抽查。

输出位于运行目录的 `grading-<内容标识>` 中。打开 `report.md` 查看总分、题型、检索、失败和复查项，打开 `details.md` 对照每道题的回答和参考。`scores.jsonl` 保留每轮原始判定与各项得分，`metrics.json` 保存汇总指标。每次更换评分标准时要对对照组和实验组一起重算。

## 调用链路审计

评测自动输出 `summary.json` 中的 `by_model_stage` 和 Markdown 阶段表。每道题的 `model_calls` 记录阶段、子题编号、工具开关、服务耗时与提供方上报的用量。未上报用量的调用单独计数。

- `plan` 和 `route` 负责规划和工具选择，`respond`、`correct` 和 `repair` 负责生成、修正与补证。
- `evidence_review`、`analysis_review` 和 `consistency` 分别核对事实、推断和批内一致性。跨片缺项检查与归纳单列。
- 缓存命中量包含在输入中，推理量包含在输出中。并行调用的累计耗时有重叠，用每轮 `elapsed_ms` 比较用户等待时间。只在直连 DeepSeek Flash 且未传自定义 extra_body 时对部分规划和只读任务使用快速模式。

## 单独评测 RAG 检索

准备 UTF-8 的 manifest.json，路径相对于清单所在目录。每个题源提供一份 SRT 和一组或多组标签，language 填 zh 或 en。请将开发集和未参与调参的题源分开运行。

~~~json
{
  "talk": {"srt": "talk.srt", "language": "en", "labels": ["topics.json"]}
}
~~~

topics.json 中的 windows 使用秒，区间左闭右开。无答案问题用空数组。题目应有独立标注，尽量覆盖所有相关位置。检索只接收问题和字幕，标签在排序后用于打分。

~~~json
[
  {"query": "演讲在哪一段介绍索引？", "windows": [[120, 129], [158, 163]]},
  {"query": "这段演讲是否谈过如何做面包？", "windows": []}
]
~~~

~~~powershell
uv run --locked python -m evaluation.retrieval manifest.json --out outputs/rag/run.json
~~~

需要本地 E5 模型和有创建临时库权限的 PostgreSQL + pgvector。使用项目的隔离评测库，退出时自动删除。无需启动 Worker 或请求云端模型。命令会写入同名 JSON 和 Markdown，请使用新的输出文件名。

- 同一查询只采集一次候选。BM25 为词法排序，pgvector 为原始向量排序，filtered 应用现行向量阈值。blend 将两个通道的前 20 名按各自峰值归一后加权相加，RRF 使用现行加权倒数排名融合。后两者都使用过滤后的语义候选和现行跨语言权重。rerank 还包括特征重排及强语义命中保留。
- 测量前五条直接候选，关闭邻接扩展。与任一标注时间窗有正长度重叠的字幕为相关片段，同一片段计一次。Hit@K 衡量至少命中一条的比例，Recall@K 衡量每题相关片段找回的比例。MRR@5 使用首个命中的倒数排名，nDCG@5 使用二元相关度和对数折扣。
- 正例逐题等权，负例单独计算空召回率。按查询是否含汉字和字幕语言分组。JSON 保留题源摘要、逐题片段序号（从 1 开始）、排序和指标，Markdown 列出未命中正例。字幕粒度和时间窗标注质量会影响指标，最终回答正确性需要另外评测。

### 中文问题检索英文字幕

Agent 会在当前可见片段以英文为主、查询含中文且可用向量存在时，尝试调用主模型。改写只接收查询和当前检索范围内最多 14 个高频英文词，用于生成英文问句及检索术语。改写结果不能作为回答依据。每次调用使用本轮模型预算，保留最后三次调用给其他步骤，单轮按查询和高频词缓存结果。查询超过 500 个字符、模型不可用、返回异常或预算不足时使用原查询。

离线评测默认不调用模型。添加 --rewrite 可按线上逻辑调用 .env 的主模型，会产生 API 费用。输出 JSON 记录英文改写、调用耗时和 Token，注意保管含原题的文件。

~~~powershell
uv run --locked python -m evaluation.retrieval manifest.json --rewrite --out outputs/rag/cross.json
~~~

同一次运行会复用每题的模型输出，比较以下策略。若没有可用的改写，各策略都保留原始结果。

|策略|含义|
|---|---|
|original|原始查询，保留阶段 3 的过滤与重排|
|fixed|双路检索和重排，译文向量最低门槛固定为 0.85|
|cross_fusion|动态门槛下的加权 RRF 融合，尚未做最终重排|
|rerank|动态门槛、融合和最终重排，保留原查询首位候选|

对比 fixed 和 rerank 可检查动态门槛的影响。对比 cross_fusion 和 rerank 可检查最后重排的影响。译文核心词覆盖充分，或向量分数有明显区分且前列有词法命中时，最低门槛可从 0.85 降至 0.81。扩展词只参与排序。门槛基于当前 E5 模型和开发集的经验设置，更换模型时需重新验证。

<a id="http-e2e"></a>
## HTTP 端到端回归

### 隔离模式

在项目根目录执行 `uv run --locked python -m evaluation.e2e`。需要 FFmpeg、可创建临时库并启用 pgvector 的 PostgreSQL 账号。默认使用配置中的数据库连接创建独立的临时库，退出时只清理本次创建的库和临时文件。

这条测试用 FastAPI TestClient 注册、登录、创建会话，上传带合成音轨的 10 秒视频，提交问题，重复投递给 Worker，检查原轮次自动续答与重放，再测试有证据的问答和当前视频查询。队列传输、ASR 和主模型使用模拟响应，不发起付费调用。此模式验证接口契约，不评估模型理解能力、浏览器渲染、真实网络延迟或 RabbitMQ 的可用性。TestClient 会缓冲响应，所以首个进度时间留空。

### 真实服务模式

使用专用测试账号，新建测试会话并提前解析视频。不要混用旧会话或把另一会话的视频当作当前视频。仅在评测连续追问时刻意复用同一会话。根据原片或已核实字幕先确定参考答案及毫秒区间。下面的 UUID 需要换成测试会话与视频的实际 ID，试卷保存到本地 `outputs/paper.json`。

~~~json
{
  "cases": [
    {
      "id":"redis-01",
      "conversation_id":"00000000-0000-0000-0000-000000000001",
      "video_id":"00000000-0000-0000-0000-000000000002",
      "question":"片中空值缓存多久？只回答数字和单位。",
      "expected":["60 秒","60秒"],
      "evidence":[{"video_id":"00000000-0000-0000-0000-000000000002","start_ms":3000,"end_ms":7000}]
    }
  ]
}
~~~

启动本地服务，在当前终端环境变量 `VIDEOMIND_EVAL_TOKEN` 中提供测试账号有效的登录令牌，执行以下命令。真实模式会写入指定会话并产生模型费用。令牌不写入试卷或报告。

~~~powershell
uv run --locked python -m evaluation.e2e --live-paper outputs/paper.json --port 8000
~~~

- 可指定 `task_id` 固定解析版本，`vision: true` 允许按需抽帧。每轮检查会话中的就绪视频。题号必须唯一，每轮只发一次 POST，不会在超时时自动重发。
- 结果在 `outputs/e2e/<运行编号>/report.json`。检查 `mode`，分别记录未完成、未核验、答案不匹配和证据不匹配。只有已完成且有参考答案的题参与严格匹配率，每个指定证据区间都要求同视频引用与其重叠。开放题省略 `expected`，交给人工或独立阅卷流程。严格匹配率不能代表语义准确率。
- `client_ms` 从发送问题到收到 SSE 最终事件，`first_progress_ms` 是首个进度事件，`server_ms` 是后端记录的处理耗时。P50、P95 只统计完成的请求，需同时看未完成数量。首个进度不代表正文首字。
- 试卷顶层可选 `rates`，其中 `input` 和 `output` 为主模型每百万 Token 的人民币单价。缺少单价或计量不完整时费用留空。该项只估算本轮主模型调用，不含 ASR、视觉、向量、重排、缓存折扣和优惠。模拟模式报告中的 0 元只表示没有调用真实云服务。

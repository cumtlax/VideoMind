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

在项目根目录运行。启动 PostgreSQL、pgvector 和 RabbitMQ 服务即可，无需另外运行 CLI 和 Worker。脚本仅从题库加载 `manifest.json` 中的视频映射和 `paper.jsonl` 中的盲卷，拒绝含答案字段的输入。题库 ID 取自第一阶段输出目录名。运行会调用真实主模型，启用 `--vision` 会按需把视频帧发送至已配置的百炼视觉接口，可能产生费用。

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

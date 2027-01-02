# VideoMind 重构执行进度（WorkBuddy）

> **历史进度记录（已过时）**：本文为阶段验收/进度快照，其中测试数量、模块路径、修订接口与表结构仅对应当时版本，当前说明见 [架构文档](architecture.md)。

> 依据：`docs/VideoMind-WorkBuddy执行方案.md`。每次阶段结束更新本文件，中断后从本文件「已验证节点」续做。
> 不记录密钥、原始用户对话、内部思考。

## 0. 现场基线（S0）

- 执行时间：2027-01-01 11:30–12:00（北京时间）
- 工作目录：`D:/lax/agent/VideoMind`
- `git log -1 --oneline`：`7511443 v1.9`
- `git status --short`：无已跟踪文件修改；7 个未跟踪文件（5 份历史 47 轮报告 + `docs/reports/agent-core-audit.md` + `docs/VideoMind-WorkBuddy执行方案.md`）与未跟踪目录 `验收测试-新卷-2026-12-31/`。全部保留，不动。
- 工具链：Python 3.12.13（`.venv`）、Node v22.23.4、npm 10.9.9
- 基线行数（`git ls-files` 统计，含未跟踪用户文件不计）：源码 Python 127 文件 / 20357 行；测试 Python 42 文件 / 10277 行；`frontend/src` 15 文件 / 2894 行；`docs/*.md` 17 文件 / 996 行。总跟踪文件 255。

### 0.1 隔离测试环境

- 原开发 PostgreSQL（`127.0.0.1:55432`）`max_connections=100`，整套 DB 用例同进程并发连接会触发 `too many clients already`（S0 首次运行 2 个 worker 用例报错，单独运行通过）。
- 已启动独立测试容器：`docker run --name videomind-test-pg -p 55433:5432 pgvector/pgvector:pg17 -c max_connections=300`，库 `videomind_test`。
- 测试 DSN 写入 `.videomind/test_dsn.txt`（gitignore 下，不入库）：`host=127.0.0.1 port=55433 dbname=videomind_test user=postgres password=testpg`。
- 测试命令前执行：`export VIDEOMIND_TEST_DSN="$(cat .videomind/test_dsn.txt)"`（PowerShell：`$env:VIDEOMIND_TEST_DSN = Get-Content .videomind/test_dsn.txt -Raw`）。

### 0.2 基线测试结果

| 套件 | 命令 | 结果 |
|---|---|---|
| Agent 单测（无测试库） | `.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s agent/tests -t agent -q` | 552 通过，71 跳过（需 `VIDEOMIND_TEST_DSN`） |
| Agent 单测（带隔离库） | 同上 + `VIDEOMIND_TEST_DSN` | 552 通过，0 跳过 |
| 后端单测（带隔离库） | `python -B -X utf8 -m unittest discover -s backend/tests -t . -q` | 47 通过 |
| 前端单测 | `node --experimental-strip-types --test frontend/tests/{composer,turns,visualization,markdown}.test.mjs` | 27 通过 |
| 前端构建 | `npm --prefix frontend run build` | 通过（9.06s，dist 无 git 变更） |
| diff 健康 | `git diff --check` | 通过 |

### 0.3 当前调用链（摘要）

```
前端 App.vue（会话/上传/SSE）
  → backend/api（auth/conversations/videos/chat/media）
  → backend/services（chat.py 调 ChatService；videos.py 提交/暂停/恢复；conversations.py 历史消息）
  → ChatService.ask / generate_answer
      → VideoAgent.ask（core/agent.py：planner → tools → evidence → claims → reconcile）
      → build_tools（core/tools.py：load_video/search_video/get_video_content/get_frames/create_output/create_visualization）
      → context/session.py（ToolContext：范围、覆盖、read_many、prepare_output）
      → rag/hybrid.py（BM25 + pgvector + RRF + rerank）
  → storage（repositories / conversation / pending / database）
Worker → workflow/worker.py → pipeline.py（MediaProcessor → ContentAnalyzer → IndexService）→ resume.py（自动续答）
```

## S0 代码精简盘点（仅盘点，不改业务）

分类：A=确定无用可直接删；B=仍有调用需迁移后删；C=需保留（有具体依据）；D=阻塞（写明解除条件）。

| 阶段 | 候选路径 / 符号 | 当前调用者 | 分类 | 处理计划 / 替代 |
|---|---|---|---|---|
| S1 | `video/online.py::canonical_url` 中 `douyin.com`（L42-46）、`youtube.com / m.youtube.com / music.youtube.com / youtu.be / youtube-nocookie.com`（L47-57）分支 | `workflow/tasks.py::_submit`、`backend/services/videos.py::submit_url` | A（本轮删除） | 收敛为 B 站 + `b23.tv` 唯一入口；非 B 站链接抛明确提示 |
| S1 | `video/online.py::canonical_url` 末尾 `return url`（未知域名原样放行） | 同上 | A | 删除，改为抛 `ValueError("仅支持 B 站单视频链接")` |
| S1 | `backend/services/videos.py::submit_url` 白名单（含 youtube/douyin） | 路由 `POST /api/videos` | A | 只保留 `www.bilibili.com/video/` |
| S1 | `backend/services/media.py::external_url` 白名单（含 youtube/douyin） | `backend/api/media.py` | A | 只保留 bilibili，历史非 B 站返回 400 |
| S1 | `frontend/src/composer.ts` 链接正则含 youtube/youtu.be/douyin | `submission()`（前端单测 + Studio） | A | 只识别 bilibili/b23.tv；提示文案改「仅支持 B 站单视频链接或本地视频上传」 |
| S1 | `core/prompts.py` 旧平台支持列表/站点提示 | 提示词 | B | 与 S1 同步改文案，保留归属规则 |
| S1 | `core/claims.py` 中 yt/douyin 关键词（链接清洗用） | `claims.py` | C | 仅核对用途，保留通用文本保护，不因关键词误删 |
| S1 | 历史非 B 站视频只读/禁止重试与按需抽帧 | `video/online.py`、`workflow/pipeline.py`、`core/tools.py::get_frames`、`backend/services/media.py` | B | 在入口处按来源类型拒绝，保留历史消息/回答/旧动画读取 |
| S1 | `backend/tests/test_api.py` 中 youtube/douyin 用例 | 单测 | B | 改为 B 站等价场景 + 拒绝测试 |
| S2 | 新增 `agent/src/videomind/algorithms/`（models/registry/engine/trace/runners） | 新模块 | — | 方案 6.1/6.2 |
| S2 | `generation/visualization.py` 旧 Visualization 模型 | `core/tools.py::create_visualization`、`backend/schemas/chat.py` | C（本轮保留兼容） | 新增带版本 v2 协议，旧模型仅旧协议兼容 |
| S3 | `frontend/src/App.vue`、`Studio.vue`、`styles.css` | 入口 | B | 重构为双栏学习台 |
| S3 | `frontend/src/visualization.ts` framesFor（旧版浏览器重算） | `VisualizationPlayer.vue`、旧消息回放 | C（旧消息回放保留） | 新版只用服务端轨迹 |
| S3 | `frontend/src/VisualizationPlayer.vue` | 旧消息 | C | 保留旧播放器，新版播放器独立组件 |
| S4 | 三张新表（algorithm_examples / visualizations / learning_notes） | — | — | 增量迁移脚本 + init.sql + 隔离库验证 |
| S4 | `storage/conversation.py::save` 与 `storage/pending.py::finish` | `service.py`、`workflow/resume.py` | B | 统一产物写入函数，两条路径共用 |
| S5 | `core/agent.py::_visualize`、`core/prompts.py::VISUAL_PLAN` | `VideoAgent._dispatch` | B（S5 迁移后移除） | 学习请求走共用 `_run_loop`，不再单独预取 |
| S5 | `core/agent.py::_dispatch_comparison`、`core/comparison.py::extract_facts`、`core/batch.py::BatchRunner`、`core/assembly.py::combine_videos/_comparison_table/_supplements/synthesize` | `agent.py`、`batch.py` | B（S7 迁移后移除） | 先保持到 S7 再按引用删除 |
| S5–S6 | `core/facts.py`、`core/claims.py`、`core/constraints.py`、`video/tables.py`、`core/reconcile.py` | 多处 | B | 核对后移除旧垂类特判，保留通用校验 |
| S7 | 全仓第二轮清理 | — | — | 见 S7 记录 |

## S1 来源收缩（2026-01-01）

状态：完成（离线/数据库/前端 PASS；浏览器/真实服务 BLOCKED：无真实 B 站与外部授权）。

### 实际改动
- `agent/src/videomind/video/online.py`：重写 `canonical_url`，只接受 `bilibili.com / www.bilibili.com / m.bilibili.com` 的 `/video/{BV11|av数字}` 单视频与 `b23.tv` 短链；拒绝用户信息、非默认端口、伪装子域、非视频路径（合集/直播/番剧）、媒体直链、未知域名；`p` 缺失默认 1，重复/空/0/负数/小数/超 6 位拒绝；规范化输出 `https://www.bilibili.com/video/{id}?p=N`。新增 `UnsupportedSource`、`is_bilibili_source`（无网络判断）、`display_source`（历史渲染本地规范化，不发短链请求）。
- 删除 YouTube / youtu.be / youtube-nocookie / 抖音解析分支与未知域名原样放行路径。
- `OnlineVideo.metadata` 记录 `requested_page`：p>1 时校验返回标题分集编号，缺格式时区分“所选分集不存在”，不回落 P1。
- `workflow/worker.py`：已排队 ONLINE 旧来源在发起网络请求前判定，抛 `UnsupportedSource`，`retry_delay` 不再重试，直接 FAILED；错误信息“该在线来源不在当前支持范围，仅保留历史记录，不能重新解析。”。
- `backend/services/videos.py::submit_url` 去掉多平台白名单；`resume` 对旧非 B 站在线来源 400；`backend/services/media.py::external_url` 仅放行 B 站，旧来源 400；`backend/services/conversations.py` 历史渲染改用 `display_source`（旧来源显示“在线视频”，不解析短链）。
- `agent/src/videomind/storage/accounts.py` 新增 `video_origin`。
- `agent/src/videomind/workflow/coverage.py`：任务已结束错误附 `error_message` 摘要，等待请求失败时能说明原因。
- `agent/src/videomind/video/vision.py`：旧在线来源按需抽帧前置拒绝，提示保留历史记录。
- `core/prompts.py` PRODUCT 文案、`core/claims.py` 链接清洗正则收敛到 B 站；`frontend/src/composer.ts` 链接识别只留 bilibili/b23；空状态文案；README / backend/README 更新。
- 测试：`test_links_eval.py`（严格拒绝矩阵、短链跳转、无网络渲染）、`test_worker.py`（旧来源不重试不触网）、`test_api.py`（URL 拒绝矩阵、旧来源只读、历史占位）、`composer.test.mjs`（B 站与拒绝）。

### 清理清单（S1）
| 删除/收敛的符号 | 合并 / 替代 | 验证 |
|---|---|---|
| `video/online.py` 中 douyin、youtube 五个域名的解析分支 + `return url` 放行 | 单一 `_bilibili_page` + `_short_target` | `test_links_eval.py::LinkTests` |
| `backend/services/videos.py::submit_url` 三平台白名单 | `canonical_url` 作为最终裁决 | `test_api.py::test_only_bilibili_links_accepted` |
| `backend/services/media.py::external_url` 的 youtube/douyin 白名单 | `is_bilibili_source` | `test_api.py::test_legacy_online_video_is_read_only` |
| `frontend/src/composer.ts` 的 youtube/youtu.be/douyin 链接识别与旧提示 | bilibili/b23 正则 + 新提示 | `composer.test.mjs` |
| `backend/services/conversations.py` 直接调用 `canonical_url` 渲染历史 | `display_source`（本地，无网络） | `test_links_eval.py::test_display_normalization_never_calls_network`、`test_api.py` |

### 测试结果
- agent：555 通过（含隔离库）
- backend：49 通过（含隔离库）
- frontend：28 通过；`npm --prefix frontend run build` 通过
- 真实 B 站网络验证：BLOCKED（未获授权访问真实外站，未下载真实视频）

## S2 确定性演示引擎（2026-01-01）

状态：完成（离线/单测 PASS；浏览器/真实服务 N/A）。

### 交付物
- `agent/src/videomind/algorithms/`：`models.py`（Frame/TreeNode/CodeBlock/DemoTrace/RunLimits，协议 schema_version=2、engine_version=1.0）、`trace.py`（TraceBuilder：操作后快照、深拷贝、帧/时间限额）、`registry.py`（binary_search.closed / binary_search.half_open / permutations.used_array 三个变体的输入约束、模板、事件、组件、独立 verify）、`engine.py`（输入校验→runner→独立验证→编码大小复验；`VIDEOMIND_DEMO_MAX_FRAMES/BYTES/SECONDS` 配置）。
- runners：`runners/binary_search.py`（闭区间/左闭右开模板与行映射；init/compare/move_left/move_right/found/not_found；排除区间只在比较帧说明，边界只在移动帧改变；不访问越界下标）；`runners/permutations.py`（scan/skip/mark_used/append_path/enter/save_copy/return/pop_path/release_used/done；节点按选择下标路径唯一；返回帧恢复父栈与父层 i；末态空路径全 false 空栈）。
- 共享夹具（真实 runner 输出）：`agent/tests/fixtures/visualization/{binary_closed,binary_half_open,permutations}.json`，由 `test_algorithms.py::FixtureTests` 校验与当前 runner 一致。
- TS 消费契约：`frontend/src/visualization/types.ts`（DemoTrace/DemoFrame/DemoNode/StackFrame/VisualizationDetail/LearningArtifact/LearningNote）。
- `.env.example` 增加演示资源上限配置。

### 测试
- `agent/tests/test_algorithms.py`：19 通过。覆盖 [1,3,5,7,9,11,13] 找 9 的 mid=3,5,4；闭区间/右开首次 mid 对照 1 vs 2；空数组/单元素/首尾/缺失/重复/负数随机 120 组双变体属性测试；边界只在移动帧缩小；全排列六个唯一且与 `itertools.permutations` 一致、非排序输入顺序保持、事件顺序、撤销过渡断言、深拷贝、节点唯一与创建帧、结果前缀可见、行映射真实、超限拒绝、最大输入 [5,4,3,2,1]：3807 帧 / 1645906 字节 / 0.14s（均未超 5000 帧、4 MiB、2 秒）。
- agent 全量：574 通过（含隔离库）。S2 命令：`python -B -X utf8 -m unittest discover -s agent/tests -t agent -p test_algorithms.py -v`。

## S3 前端学习工作台（2026-01-01）

状态：S3 可独立部分完成（浏览器实测 PASS，真实后端问答/笔记/改例接口已接前端调用但后端在 S4 实现——BLOCKED 到 S4）。

### 实际改动
- 新增 `frontend/src/visualization/`：
  - `trace.ts`：步数钳制、`stepLabel`、变量前后差异（前驱帧；初始帧标初值）、数组单元状态、L/mid/R 指针、可见节点与当前路径、递归树布局、事件 occurrence 定位（1 起始）、`parseDemoInput` 前端输入校验（整数/范围/非降序/互异/上限）。
  - `ArrayView.vue`、`PointerView.vue`（同位置指针分层；支持 -1 与 right=n 数组外边界）、`RecursionTreeView.vue`（按 created_frame 显示、当前路径高亮、仅看当前路径）、`StackView.vue`、`VariableView.vue`（变量/执行前/执行后，变化高亮）、`CodeView.vue`（line_id→模板行高亮并滚动入容器）、`ResultsView.vue`。
  - `VisualizationPlayerV2.vue`：标题/变体/来源标签、可编辑输入与重新运行、上一步/播放暂停/下一步/重置/调速/进度拖动（拖动暂停）、当前步骤说明与下一步预告、问这一步（暂停并发出冻结步引用）、保持原片、键盘（←/→/空格/Home/End；输入框/选择器/按钮不拦截）、减少动效；暴露 `jumpTo`/`pause`/`snapshot`。
  - `VisualizationCard.vue`（消息卡片，可重开）、`LearningPane.vue`（视频/动态演示/学习笔记三标签、空态引导与快捷生成）、`VideoPanel.vue`（本地原片播放、在线 B 站原片/带时间链接、可回看时间点、解析进度与暂停继续）。
- 布局重构：`Studio.vue` 改为顶部栏（会话抽屉、当前视频选择器、解析状态、账户）+ 左学习区（`1.85fr`）/右对话（`minmax(300px,1fr)`）双栏，窄屏（<900px）“学习/对话”切换；`App.vue` 历史侧栏可折叠（进入视频学习自动收起，顶部 ☰ 再开）；新会话居中输入框 + 快捷提问（概括视频/生成笔记/动态演示，只填可编辑意图不建空任务），隐藏空播放器/空面板；`ChatComposer.vue` 从 Studio 抽出复用（链接+问题、文件+问题、拖放）；引用条可取消；消息支持 v2 演示卡片与笔记卡片；左侧保持独立滚动。
- 交互接线：`onAskStep` 冻结 step/event/description/visualization_id/revision 并在发送时作为 `visualization_context` 传给 `api.ask`（仅非空时发送）；`rerun` 调用 `POST /api/visualizations/{id}/revisions`；`openArtifact` 调用 `GET /api/visualizations/{id}?revision=N` / `GET /api/notes/{id}`；`api.ts` 新增对应三方法与类型；`events.ts`/`turns.ts` 传递 `learning_artifacts`。
- 样式：`styles.css` 新增学习台布局、窄屏切换、引用条、卡片、空态；删除废弃的 `.resources`/`.video-list`/旧 `.composer` 全局样式；移除 Studio 未用导入与冗余计算。

### 清理（S2–S3）
| 删除 / 收敛 | 说明 | 验证 |
|---|---|---|
| `.resources`、`.video-list` 相关 CSS | 常驻第三列视频列表已由顶部选择器 + 视频标签替代 | build 通过，页面无引用 |
| Studio 中旧的常驻视频面板、独立 header、重复 composer 模板 | 合并到 `ChatComposer.vue`、`LearningPane`、顶栏 | build + 截图 |
| 临时夹具页 `frontend/tests/harness.{html,ts}` 与复制的 fixture 副本 | 仅用于 S3 浏览器实测，实测后已删除（正式包不引用夹具） | `ls frontend/tests`、vite build |
| Studio 未用导入/函数（VideoProgress、allArtifacts、onReferenceTab） | 无用代码 | vue-tsc/build 通过 |

### 浏览器实测（无头 Chrome + CDP 精确视口；截图见 `docs/reports/s3-evidence/`）
- 1440×900：左学习区 65% / 右对话 35%；三标签、递归树、结果列表、代码/变量/栈三区同屏可滚动（`pane-perm-1440.png`、`perm-pop-1440.png`、`perm-release-1440.png`、`binary-compare-1440.png`、`binary-half-1440.png`）。
- 1024×768：单列降级可滚动、无重叠（`pane-perm-1024.png`）。
- 390×844：移动端切换条“学习/对话”，无整页横向溢出，滚动条位于学习区内（`pane-perm-390.png`）。
- 键盘与播放控制（`interaction.txt`）：→ 步进 0→1→2，← 回退 1；输入框聚焦时 → 不改变步数；播放 1.7s 自动前进到 2 且按钮显示暂停；暂停后再等 1.8s 步数保持；拖动滑杆到 20 立即定位并暂停（按钮显示播放）。代码高亮行随帧变化。
- 未覆盖：真实后端 SSE/续答/改例/笔记（S4–S6 实现后复测）。

## S4 持久化与接口（2027-01-01）

状态：完成（离线/数据库/前端构建 PASS；浏览器真实读写待 S5–S6 联调）。

### 交付物
- 表结构：`database/init.sql` 新增 `algorithm_examples`、`visualizations`（`visualization_id,revision` 联合主键，首版 `(conversation_id,turn_id,artifact_slot)` 部分唯一、`(conversation_id,visualization_id,request_id)` 唯一、`base_revision` 记录改例基线）、`learning_notes`；增量迁移 `database/migrations/20270101_learning_artifacts.sql`（IF NOT EXISTS，可重复执行，不 DROP）。
- `agent/src/videomind/storage/learning.py`：`persist(db, conv, turn, drafts)` 在消息事务内写产物按 (会话, 轮次, 插槽) 去重；`visualization_detail/note_detail` 带 owner 过滤（越权/不存在统一 ArtifactMissing→404）；`create_revision` 事务外运行同一变体 runner，行锁首版串行，请求编号重放返回原版本，同编号异参/旧基线→ArtifactConflict→409，非法输入→ArtifactInvalid→422；`clear_for_conversation` 清空消息时同事务清理产物；`drafts_from_artifacts` 统一引用提取。
- 写入路径统一：`MemoryStore.save(..., drafts=)` 与 `pending.finish(..., drafts=)` 共用 `learning.persist`；`generate_answer` 返回第四项 drafts；`resume._finish_claim` 兼容 3/4 元组；清空会话继续用 `messages` 删除 + 产物清理同事务；摘要只删 SYSTEM 消息不动产物。
- 接口：`AskRequest.visualization_context`（visualization_id/revision/step，额外字段仍 forbid）；`AskResponse.learning_artifacts`；`Message.learning_artifacts`；SSE `message_data` 含同字段；`GET /api/visualizations/{id}?revision=N`、`POST /api/visualizations/{id}/revisions`、`GET /api/notes/{id}`（`backend/api/learning.py`、`services/learning.py`、`schemas/learning.py`），错误码 401/404/422/409 与方案一致；上下文校验（步骤越界 422、越权/跨会话 404）在调用模型前完成。
- 签名兼容：`request_signature` 在 `visualization_context` 缺省/null 时用 `model_dump_json(exclude={"visualization_context"})`，保持旧字段顺序/默认值/序列化；非空才包含。视频列表响应新增只读 `source`（仅 ONLINE，本地返回 null，不泄露服务器路径）。
- `backend/services/chat.py` 的 `learning_artifacts()` 统一即时/历史/SSE/重放四处产物转换。

### 测试
- `agent/tests/test_learning.py`：7 通过（去重、两条写入路径、详情隔离、改例重放/冲突/校验、并发同基线仅一方成功、清空只清本会话、旧库升级保留数据且幂等）。
- `backend/tests/test_learning_api.py`：3 通过（消息引用与三接口/越权/版本；改例幂等 409/422；上下文校验与旧签名字节 fixture）。
- 全量：agent 581 通过（含隔离库），backend 52 通过。

## S5 视频取证与 Agent 学习循环（2027-01-01）

状态：完成离线模拟（模拟模型/字幕/画面夹具）；真实外部视频与付费模型 BLOCKED（未获授权）。

### 交付物
- `learning/examples.py`：`extract_example` 逻辑——校验来源编号在本轮 `ctx.seen` 可见；核对 nums/target 数值确实出现在引用文本（按整数边界匹配，保留负号）；缺数值返回 `needs_input` + 一个关键问题，不建候选；识别 `left < right / right = len(nums) / right = mid` 与闭区间写法冲突；识别“找最左/lower_bound”等非精确查找语义返回 `unsupported`；支持 `user_input`（用户补充/自改，mixed 标记）与 `concept_only`（等价示例）。
- `create_visualization` 学习模式仅接受本轮 `candidate_id`（服务端解析 runner 与模板，不能由模型重传参数替换输入），生成草稿（trace/spec/code/来源标签/example 字段来源/video_id）写入 `ctx.learning_drafts`，重复调用不新增。旧版 `spec` 路径仅在非学习请求保留兼容。
- `learning/state.py`（S6 同文件）与 `core/agent.py::_learn`：规划为 visualization 的请求进入共用工具循环（学习工具集 9 个，普通问答仍为原 6 个工具）；连续两批读取无新证据时置 `reads_closed` 但不阻断生成；模型提前输出文本且未生成所要求演示时最多提醒一次；缺数值/冲突/不支持的终态不会被强制继续；`AwaitVideo` 仍交由 pending 延迟并设 `plan_on_resume`，恢复时重新取证，不提前发布卡片。
- `core/prompts.py`：新增 `LEARNING_SYSTEM`、`LEARNING_NUDGE`；删除失效的 `VISUAL_PLAN`；更新旧 SYSTEM_PROMPT 的工具说明。
- 清理：删除 `agent.py::_visualize` 旧预取/重试循环；旧路由测试改写为学习循环测试；学习模式不注入 `create_output`。

### 测试
- `agent/tests/test_learning_flow.py`：13 通过（候选核验/数值缺失/冲突/左边界/用户输入/概念示例/草稿标签/学习工具注册表/提前结束提醒/缺值提问/冲突克制的说明/直接调用无产物兜底）。
- `agent/tests/test_learning.py` 新增草稿→数据库→回放详情集成测试（1 通过）。
- 模拟覆盖 B01–B05 关键行为：两变体与冲突识别、画面缺失询问、同视频多来源标记、视觉关闭无数组仍可提问笔记、读工具关闭后仍能生成、模型提前结束提醒一次、重复创建不重复。

## S6 交互、控制与笔记（2027-01-01）

状态：离线/单测/构建 PASS；全栈真实浏览器交互未跑（无授权真实模型与视频），前端指令守卫与播放定位逻辑经单测与构建验证。

### 交付物
- 工具：`get_execution_state`（只读读取冻结步骤或指定步骤，返回事件/代码行与 code_line/变量/调用栈/活动节点/result_count/前驱差异 changes，范围校验）；`control_visualization`（仅当问题含明确控制措辞才生成指令，事件+从 1 开始的 occurrence → 定位帧；无匹配返回原因不建指令）；`create_notes`（校验正文非空≤20000 字，构建与演示版本/视频时间的结构化 references，重复调用复用）。
- 指令交付：`ctx.visualization_commands` 随 `generate_answer` 写入 artifacts `{"visualization_command": ...}`；后端 `AskResponse.visualization_command` 由共享 `visualization_command()` 提取；仅前台最终响应携带，SSE/续答/历史不自动执行。
- 前端：`VisualizationCommand` 类型与 `canAutoApply` 守卫（重试/重放、切换会话或视频、版本不一致、已执行、用户手动跳转或改例时拒绝自动执行）；`VisualizationPlayerV2.locate()` 暂停并定位；`LearningPane` 暴露 `snapshot()/locate(step)`、版本目录下拉（`@switch-revision` 纯读库切换）；笔记面板显示来源引用（点击回到原片时间或指定演示版本）、导出 UTF-8 Markdown、切回笔记恢复阅读位置；`Studio` 的 `applyCommand` 在版本不匹配时先读取指定修订再定位，失败只显示“定位指令”按钮（定位/忽略）。
- 组合产物：回复同时含演示+笔记时分别展示卡片；一项失败保留另一项并说明（测试覆盖空笔记失败保留原演示）。

### 测试
- `agent/tests/test_learning_state.py`：15 通过（pop_path 帧前后差异与代码行、边界、冻结步骤默认读取、二分操作数、第一次/第二次撤销定位、无匹配不建指令、非控制请求忽略、笔记校验与引用、9 工具注册表、状态追问只调只读工具、控制指令进入 generate_answer artifacts、演示+笔记组合与单项失败）。
- `backend/tests/test_learning_api.py` 增加 `visualization_command` 提取与空值断言。
- `frontend/tests/command.test.mjs`：4 通过。
- 浏览器端到端 C02/C08/C09/D01 的真实全栈交互未运行（BLOCKED：需要授权真实模型密钥与 B 站视频/本地视频，且需启动 API+Worker+DB 交互环境；离线部分已由单测与 S3 夹具浏览器实测覆盖）。

## S7 回归、清理与交付（2027-01-01）

状态：离线全量回归通过；真实模型/B 站端到端 BLOCKED（见上）。

### 全量回归
- `python -B -X utf8 -m unittest discover -s agent/tests -t agent`（`VIDEOMIND_TEST_DSN` 指向隔离容器 `videomind-test-pg:55433`）→ **610 通过，0 失败/跳过**
- `python -B -X utf8 -m unittest discover -s backend/tests -t .` → **52 通过**
- `node --experimental-strip-types --test frontend/tests/{composer,turns,visualization,markdown,trace,command}.test.mjs` → **42 通过**
- `npm --prefix frontend run build`（含 vue-tsc）→ 通过；`git diff --check` → 无空白错误。

### 清理清单（已删除 / 合并 / 保留依据）
| 删除或收敛项 | 合并到 / 替代 | 验证 | 剩余引用及理由 |
|---|---|---|---|
| `video/online.py` YouTube/抖音解析与未知域名放行 | B 站唯一 `_bilibili_page` + `_short_target` | `test_links_eval.py`、`test_api.py` | 仅测试中保留外站样例用于拒绝与历史兼容断言 |
| 后端多平台白名单、播放白名单 | `canonical_url` / `is_bilibili_source` | `test_api.py` | 无 |
| `core/agent.py::_visualize`、`prompts.VISUAL_PLAN` | `_learn` 共享循环 + 学习提示词 | `test_learning_flow.py`、`test_evidence.py` | 无 |
| 学习模式下旧 `create_visualization(spec)` 参数生成 | 强制 `candidate_id` | 同上 | 非学习请求保留旧 `spec` 兼容（旧消息回放/既有测试依赖） |
| 前端常驻视频列 CSS/组件、旧 composer 模板、临时夹具页与夹具副本 | 顶部选择器、`ChatComposer.vue`、`LearningPane` | build、截图 | `frontend/src/visualization.ts` 与 `VisualizationPlayer.vue` 保留用于历史四种 kind 回放（旧消息依赖） |
| `learning/examples.py::ALGORITHM_LABEL`、`learning/state.py` 未用 import | — | import 检查 / 单测 | 无 |
| `core/facts.py`、`claims.py`、`constraints.py`、`video/tables.py`、`reconcile.py` 旧垂类特判 | 保留通用校验 | `grep 荣耀/手机/续航/AED/急救/旅游/厦门…` 无命中 | 仍被普通问答验证链使用；未发现题号/品牌硬编码 |
| 多片比较链路 `batch.py`/`comparison.py`/`assembly.py` | 保留 | 全量回归 610 通过 | S7 计划允许在替代完成后删除；本轮未完成多片学习化替代，按“不牺牲未替代能力”保留，风险：同一 Agent 仍存在两条对比路径 |

### 未完成 / 阻塞项
- 真实 B 站与真实模型（付费）端到端：未授权，BLOCKED；所有模型行为均以 Mock/模拟模型验证，不宣称真实准确率。
- 浏览器全栈交互（真实登录、上传、SSE 续答 → 自动续答卡片、改例、控制指令自动执行/降级按钮）：需要运行中的 API+Worker 与真实模型，本轮离线单测与 S3 夹具浏览器截图已覆盖组件与布局；真实界面联调待授权后复测。

## 阶段状态总表

| 阶段 | 状态 | 通过/失败/跳过 | 备注 |
|---|---|---|---|
| S0 | 完成 | 基线 552+47+27 全通过 | 盘点已登记 |
| S1 | 完成（离线/DB/前端 PASS；真实外站 BLOCKED） | 555+49+28 | 来源收缩与清理已落地 |
| S2 | 完成 | 19+574 全通过 | 三变体轨迹、夹具与限额 |
| S3 | 完成（S3 独立部分；真实接口待 S4） | 38 前端测试 + build + 3 档浏览器截图 | 双栏、播放器、键盘、三标签 |
| S4 | 完成 | 7+3 新增 + 全量 581/52 通过 | 三表、接口、签名兼容 |
| S5 | 完成（离线模拟） | 13+1 新增通过 | 真实外站/模型 BLOCKED |
| S6 | 完成（离线/单测/构建） | 15+4 新增通过 | 全栈真实交互 BLOCKED |
| S7 | 完成（离线回归与清理） | 610+52+42 通过 | 验收报告见下 |

## 已验证节点 / 恢复方式

- 2027-01-01：S0 基线完成。后续阶段从 S1 开始。
- 每阶段完成后在此节追加：阶段、命令、结果、遗留。

# VideoMind 算法学习工作台 · 验收报告（WorkBuddy）

> **历史进度记录（已过时）**：本文为阶段验收/进度快照，其中测试数量、模块路径、修订接口与表结构仅对应当时版本，当前说明见 [架构文档](architecture.md)。

日期：2027-01-01。依据 `docs/VideoMind-WorkBuddy执行方案.md`，按 S0→S7 实施。过程记录见 `docs/WorkBuddy进度.md`。

## 1. 交付范围

### 保留并复用
FastAPI/JWT/Workspace、Vue 会话与 SSE、RabbitMQ/Worker、PostgreSQL+pgvector、FFmpeg/字幕/ASR/OCR/VLM、混合检索、缓存与断点恢复、自动续答、Trace、Docker。

### 收缩 / 下线
- 在线来源仅支持 B 站单视频（`bilibili.com`/`m.bilibili.com`/`b23.tv` 短链，规范化为 `https://www.bilibili.com/video/{BV|av}?p=N`）；YouTube/抖音/未知域名/媒体直链/非法 p 一律拒绝；历史非 B 站来源只读（禁止新提交、播放、恢复、抽帧、重新入队，Worker 在联网前按不可重试终态结算）。
- 旧版动态演示仅保留历史回放兼容（`visualization.ts` 与旧 `VisualizationPlayer.vue`）；学习请求统一走新的确定性引擎和学习循环，不再使用 `_visualize` 预取与 `VISUAL_PLAN`。

### 新增
- 确定性演示引擎 `agent/src/videomind/algorithms/`：协议 v2（schema_version=2、engine_version=1.0），三个变体 `binary_search.closed`、`binary_search.half_open`、`permutations.used_array`，逐帧操作后快照、变量/栈/树节点/结果前缀、代码行映射、独立 verify 与限额（5000 帧 / 4 MiB / 2 秒，可配置）。
- 学习业务 `agent/src/videomind/learning/` 与工具：`extract_example`、新版 `create_visualization`（仅接收 candidate_id）、`get_execution_state`、`control_visualization`、`create_notes`；学习循环 `VideoAgent._learn`（读工具关闭后仍可生成、提前结束最多提醒一次、缺值只问一个关键问题、冲突/不支持不伪装）。
- 三张表：`algorithm_examples`、`visualizations`（首版插槽唯一 + request_id 幂等 + 版本递增）、`learning_notes`；增量迁移文件 `database/migrations/20270101_learning_artifacts.sql`。
- 接口：`GET /api/visualizations/{id}?revision=N`、`POST /api/visualizations/{id}/revisions`、`GET /api/notes/{id}`；`POST /api/conversations/{id}/messages` 支持 `visualization_context`（旧请求签名字节不变）；响应新增 `learning_artifacts` 与 `visualization_command`。
- 前端学习工作台：自适应双栏（左学习 ~65% / 右对话 ~35%）、可折叠历史侧栏、顶部视频选择器与进度、三标签（视频/动态演示/学习笔记）、窄屏“学习/对话”切换；Vue 播放器（数组/指针/递归树/栈/变量前后差异/代码同步/结果、播放控制、键盘、减少动效、可编辑重跑、版本切换、问这一步、回看原片、指令守卫）；笔记来源引用与 Markdown 导出。

## 2. 启动与回退

- 初始化/升级数据库：`uv run --locked python -m scripts.manage --init-db`（幂等，等价于执行 `database/migrations/20270101_learning_artifacts.sql`）。
- 启动：`uv run --locked python -m scripts.serve`（API+Worker），或 `docker compose -f compose.stack.yaml up -d --build --wait`。
- 回退：停止新版写入后隐藏学习入口即可；新增表与既有数据保留，不做 DROP、不批量改写旧库；旧消息四种 kind 仍由旧播放器回放。B 站来源限制独立生效，不随前端回退重新放开。

## 3. 测试与证据

| 套件 | 结果 | 命令/证据 |
|---|---|---|
| Agent 单测（隔离 PostgreSQL） | 610 通过 | `VIDEOMIND_TEST_DSN` 指向隔离容器；`python -B -X utf8 -m unittest discover -s agent/tests -t agent` |
| Backend 单测（隔离库） | 52 通过 | `python -B -X utf8 -m unittest discover -s backend/tests -t .` |
| 前端单测 | 42 通过 | `node --experimental-strip-types --test frontend/tests/{composer,turns,visualization,markdown,trace,command}.test.mjs` |
| 前端构建/类型 | 通过 | `npm --prefix frontend run build` |
| 浏览器夹具实测（S3） | 1440/1024/390 截图 + 键盘/播放交互 | `docs/reports/s3-evidence/`（`pane-perm-*.png`、`binary-compare-1440.png`、`perm-pop-1440.png`、`interaction.txt`） |
| 真实 B 站与真实模型端到端 | BLOCKED | 未获外部授权与付费调用；未下载真实视频、未调用真实模型 |

## 4. 可复现步骤（离线）

1. **演示引擎与持久化**：`python -B -X utf8 -m unittest discover -s agent/tests -t agent -p test_algorithms.py` → 生成/校验 [1,3,5,7,9,11,13] 找 9（mid=3,5,4，结果 4）、闭区间/右开首次 mid 对照、全排列 [1,2,3] 六个结果及出口顺序、最大输入 3807 帧/约 1.65 MB/0.14 s。再跑 `test_learning.py`、`backend/tests/test_learning_api.py` 验证两条写入路径、改例幂等 409、清空与旧库升级。
2. **学习循环**：`python -B -X utf8 -m unittest discover -s agent/tests -t agent -p test_learning_flow.py` 与 `-p test_learning_state.py` → 模拟模型依次 `extract_example → create_visualization` 后输出可用草稿；缺 nums 只问一个关键问题；变体冲突/找左边界不伪造演示；`get_execution_state` 读取 pop_path 帧（path=[1,2]、used 仍全 true、前驱 path=[1,2,3]）；`control_visualization` 第一次/第二次撤销定位及“无匹配不跳首帧”。

## 5. 剩余风险

- 真实模型对 `LEARNING_SYSTEM` 的遵循度、真实 B 站页面/分 P 越界与真实视频的 OCR/ASR 质量未实测；`BLOCKED` 项需授权后复测。
- 真实浏览器全栈（登录、SSE 续答卡片、改例版本、笔记与指令自动执行）仅以单测与模拟响应验证，未在运行中的完整服务上演练。
- 多片比较旧链路（`batch.py`/`comparison.py`/`assembly.py`）仍在，未做学习化替代，因此按方案保留未删；普通问答验证链（`facts.py`/`claims.py`/`constraints.py`/`tables.py`/`reconcile.py`）未发现题号/品牌硬编码，保留。
- 旧版 `create_visualization(spec)` 仅为历史回放与非学习请求兼容保留，学习场景已强制 `candidate_id`。

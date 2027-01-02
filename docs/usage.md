# VideoMind 使用与维护

## 首次安装或升级

在项目根目录使用 uv 和 Python 3.12。确保 FFmpeg 和 FFprobe 可用，PostgreSQL 已启动且启用 pgvector。项目的 Compose 文件只启动 RabbitMQ。

~~~powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
~~~

在 `.env` 配置模型和数据库。使用本地 Compose 时填写 `RABBITMQ_DEFAULT_USER` 和 `RABBITMQ_DEFAULT_PASS`，已有实例沿用其实际凭据。外部服务可直接设置 `RABBITMQ_URL`。没有可用字幕时，音频会发给百炼转写。设置 `DASHSCOPE_VISION_ENABLED=true` 后，`get_frames` 会调用 `DASHSCOPE_VLM_MODEL` 生成画面描述，并调用 `DASHSCOPE_OCR_MODEL` 识别画面文字。首次安装或升级后执行一次以下命令，保留已有视频资料。

~~~powershell
uv run --locked python -m scripts.manage --init-db
uv run --locked python -m scripts.manage --reindex
~~~

从旧版升级时先退出旧 Worker。新版 Worker 首次启动时会在独占锁下将片段正文索引替换为 SHA-256 摘要索引，保留原文和向量。也可在 Worker 停止时执行 `uv run --locked python -m scripts.manage --init-db`，它会自动升级旧的分段结构与待答字段。

新视频由 Worker 自动建索引。已有视频用 `--reindex` 补建缺失或过期的向量。升级时先运行 `uv run --locked python -m scripts.manage --init-db` 放宽旧记忆向量的维度限制。百炼向量接口不可用时保留 BM25，重排失败时使用RRF 融合排序。网页执行记录中可查看工具和用量。接口未返回用量时会明确标注统计不完整。详见[短视频系统评测](reports/short-video.md)。

## Web 工作台

按[根目录 README](../README.md) 构建前端后，运行 `uv run --locked python -m scripts.serve`。该命令同时启动 Web 服务与 Worker。多进程与恢复行为见[并发测试报告](reports/web-load.md)。

在聊天框拖入本地文件或粘贴链接，可以同时附上问题。右侧展示解析进度。已解析的区间可直接提问，需要完整资料的问题会等待 Worker 自动续答。关闭网页不会停止后台任务。重新打开会话可以查看结果。

## 管理本地缓存

截图、画面描述和 OCR 结果保存在 `.videomind/frames/`。同一视频内按图片内容、接口、模型和提示词分别复用描述和 OCR，无文字结果也会缓存。清理磁盘缓存保留已入库的检索资料。

以下维护操作在项目根目录执行。将 VIDEO_UUID 换成视频的实际 UUID。清理默认仅预览，确认范围后可在 clean 或 expired 命令末尾加 `--apply`。相同来源可能共用磁盘缓存，清理后重新解析可能产生费用。

~~~powershell
uv run --locked python -m scripts.manage --cache stats
uv run --locked python -m scripts.manage --cache stats --video-id VIDEO_UUID
uv run --locked python -m scripts.manage --cache clean --video-id VIDEO_UUID
uv run --locked python -m scripts.manage --cache expired
uv run --locked python -m scripts.manage --cache index-asr
~~~

根目录 `.env` 中 `VIDEOMIND_CACHE_TTL_DAYS=30` 表示保留 30 天，按记录的最近使用和缓存文件修改时间中较新的时间计算。`VIDEOMIND_CACHE_AUTO_CLEAN=0` 默认仅手动清理。设为 `1` 并重启 Worker 后，其消费循环启动时执行一次，此后每天检查一次。跳过正在使用、等待处理、含链接或无法识别文件的目录。清理不删除原视频、模型、数据库资料。

Worker 启动时会把旧哈希目录移入 `.videomind/videos/`。也可在项目根目录单独运行 `uv run --locked python -m scripts.manage --cache migrate`，已有同名目录时保留双方。运行 `uv run --locked python -m scripts.manage --cache stats` 可离线查看统计。

## 自动评测

在项目根目录运行 `uv run --locked python -m evaluation.generate --check` 检查本地素材。运行 `uv run --locked python -m evaluation.runner --dataset 题库ID --vision` 自动答题并记录工具、检索、用量和耗时。使用 `uv run --locked python -m evaluation.grade --run 答题目录` 生成评测报告。出题、答题、阅卷与断点续跑见[评测模块说明](../evaluation/README.md)。


### 对话取证与续答预算

- 对话抽帧优先复用已有识别结果。未命中时，OCR 默认单图最多输出 1200 Token，同一批画面共享 12 秒 OCR 等待时间，可在 `.env` 调整 `VIDEOMIND_OCR_CHAT_TOKENS` 和 `VIDEOMIND_OCR_CHAT_SECONDS`。输出上限还受 `VIDEOMIND_OCR_MAX_TOKENS` 限制。截断内容不入缓存，成功的视觉描述仍可使用。这个等待时间不包括视频下载和画面描述，不保证整轮在 12 秒内结束。
- 后台视频解析仍使用完整 OCR。对话精简结果不会覆盖完整缓存。已经发出的云端请求即使前端不再等待，仍可能计费。
- `VIDEOMIND_MAX_CALLS` 和 `VIDEOMIND_MODEL_TURN_SECONDS` 约束同一轮主模型执行，前台已用额度会传入续答和一次短暂故障重试，排队等待视频的时间不计入。题目目录发现（`intent` 阶段）、动画生成、输入复核与独立复核等均计入同一轮调用预算。
- 全片总结需将原始资料放入一次模型请求。资料太多时，请指定讲解主题或时间段。

### 无解说和动作类视频

- 解析时，系统会在无连续口述的区间内按时间中点稀疏采样画面，默认最多 `VIDEOMIND_VISUAL_FRAMES=4` 帧。新采样策略用于后续解析，不会自动重建旧视频的索引。
- 已解析视频可直接询问动作和位置。例如“约 10:00 人物、陶罐与沟槽如何摆放？”系统会在取帧额度和已处理区间允许的范围内补看邻帧。方向以画面为准。屏幕文字本身不足以确认空间关系。
- 零散自动转写不等于连续解说。索引中的 OCR 文字也不等于对白字幕。没有独立的音频分类证据时，系统不能通过图像判断具体环境声音。

### 回答核验与重试

多个问题可以在一条消息中提出，例如“这段二分查找为什么用闭区间？退出条件是什么？用同一组输入做个演示”。助手会共享同一视频的证据，按需读取多个时刻。


### 部分音频识别失败

语音服务拒绝单个小块时，解析任务先处理其他分段，再对失败的区间补偿。补偿后仍被拒绝的小块会记录原片起止时间，保留相邻已识别的字幕。启用视觉分析后，会在现有帧预算内优先采样缺口。画面补充不能还原原话。

当其他资料可用时，视频状态为 READY，网页显示“部分资料不完整”和缺口范围。解析不再按分段统计百分比，100% 仅表示整片处理完成，不表示所有语音均转写成功。确认没有人声时仍按正常的无解说流程处理。历史缓存中的空字幕没有缺口记录，无法反推是否曾经识别失败。鉴权、余额或媒体错误不会按单个音频缺口跳过。

## 算法学习演示

- 在对话中粘贴 B 站单视频链接或上传本地视频，然后说“用视频里的例子做一个动态演示”或“整理这个视频的学习笔记”。系统先检索字幕/查画面提取案例；视频含多道题或多解法时先生成题目目录，一次演示当前选中的题目，其余题目和未生成的解法分别记录在 `spec.problems` 与 `spec.pending_methods`，可在演示面板的题目栏切换或点“补生成”。
- 演示由模型按题意自主生成：学习模型编写教学代码（默认 LeetCode 风格或完整函数；仅当明确要求原片原代码时才走原代码模式核实代码画面），同时生成可执行 JS 模拟程序。服务端在 QuickJS/WASM 沙箱中运行程序（12MB 内存、180ms 指令中断、无宿主 API、进程 3 秒超时），逐帧校验后交独立模型复核。最多一次生成 6 种解法，结果冲突时由独立复算只保留一致方法。
- 演示可呈现通用节点图（树/链表/一般有向图，支持缩放、平移）、数组、网格、柱图和经白名单校验的 SVG；支持播放/暂停/调速、键盘 ←/→/Home/End、步骤高亮与调用栈，以及“阶段”列表随当前代码行高亮。
- 播放器支持“测试用例”重跑：输入 JSON 或 `nums = [1,2,3]` 等带名参数（最长 4096 字符）后点击“运行”或回车，服务端用已保存的程序在沙箱中重算全部解法，不调用模型、不写入数据库；点“恢复视频案例”或刷新页面回到原例。
- 点“问这一步”或在暂停状态直接提问，会把演示、解法、输入与当前步骤作为冻结引用发送；`control_visualization` 定位仅在 `playback=locate` 且用户未手动跳转时自动执行，否则只显示可点击按钮。
- 演示与笔记由数据库保存（`visualizations` / `learning_notes`）；清空会话会一并清理其产物。演示阶段/图/栈的帧数上限（512 帧）、图规模（256 节点/512 边）等为代码内固定限制。

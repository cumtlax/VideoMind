# VideoMind 详细使用指南

VideoMind 是一个用 Python 和 LangChain 开发的命令行视频学习助手。输入本地视频、在线视频链接或 SRT 字幕，就可以围绕同一段内容连续提问、查看原文和时间点，或生成能在浏览器里操作的教学演示。

例如，看完一节双指针算法课，可以先问“这节课的主线是什么”，再问“为什么和偏大时能排除右端点”，最后输入“用数组 [2,3,4,6,8] 演示两数之和，目标值为 9”。这三次请求分别需要理解全片、查找局部证据和生成交互页面。

**当前可运行的是 Python Agent。** `frontend/` 和 `backend/` 分别为 Vue 和 Spring Boot 预留。请先[配置数据库](#记忆与上下文)，再运行 Python 入口。

[快速启动](#快速启动) · [首次安装](#首次安装) · [跟着示例学习](#跟着示例学习) · [项目架构](#项目架构) · [记忆与上下文](#记忆与上下文) · [常见问题](#常见问题)

## 快速启动

以下命令使用 Windows PowerShell。已经安装依赖并配置好模型的用户，直接运行下面两行。首次使用请先看[首次安装](#首次安装)。

~~~powershell
cd D:\lax\agent\VideoMind
uv run main.py
~~~

如果仓库放在其他目录，请替换第一行路径。所有命令都从仓库根目录运行，方便复用同一份模型、索引和会话。

自然语言输入（包括问候、切换视频和设置偏好）会调用聊天模型，需配置问答密钥。可用 `--trace` 查看模型选择的会话工具。启动后直接提问，例如“帮我分析 examples/demo.mp4”，或“请总结这个视频，链接是 https://www.bilibili.com/video/BV1bP411c7oJ/”。每次提供一个新来源。只粘贴路径或链接会打开视频，附上问题会立即分析。

- 输入 `/videos` 查看清单，星号标记最近打开的视频。输入 `/switch 2`、`回到上一个视频` 或 `回到 Redis 视频` 切换。匹配多个标题时请用编号。
- 输入“对比这两个视频”比较最近打开的两段视频。系统分别检索和采样字幕，验证双方引用。输入 `/chat 什么是 Java 多态` 可单独闲聊，普通聊天仅在本次运行保留。
- 在相同的命名会话中输入“继续学习”或 `/resume`。断点按章节结束、选定范围结束或回答引用的最后一个时间点记录，代表学习位置，不能读取播放器播放进度。全片概括不会把进度推进到结尾。输入 `/state` 查看，`/forget` 清除学习进度。
- 命名会话保存视频来源及指定的字幕路径。临时带参数的第三方链接仅在当前进程中使用。重启后请重新提供此类链接。重新打开本地视频需要原文件仍在。

已有字幕时直接建立索引。需要转写且已知时长时，交互模式先处理首个 90 秒分段，再在后台处理后续内容。局部回答会标出覆盖范围。输入 `/progress` 查看进度，输入 `/exit` 退出。

想观察 Agent 的工具选择、检索结果和模型请求次数，可以这样启动。

~~~powershell
uv run main.py --trace
~~~

## 首次安装

### 1. 准备运行环境

安装 [uv](https://docs.astral.sh/uv/) 和包含 FFmpeg、ffprobe 的工具包。项目通过 uv 自动获取 Python 3.12。

~~~powershell
uv --version
ffmpeg -version
ffprobe -version
~~~

从 v16 升级时，若旧环境继承了 Conda 或系统包，请先关闭使用它的进程，退出已激活的环境，并将原有 .venv 改名备份。随后在根目录重新同步。

### 2. 创建虚拟环境并安装依赖

~~~powershell
cd D:\lax\agent\VideoMind
uv sync --locked
uv run main.py --help
~~~

根目录的 [pyproject.toml](../pyproject.toml) 声明依赖和打包路径，[uv.lock](../uv.lock) 锁定解析结果。uv 只选用自己管理的 Python，运行时无需激活环境。添加依赖用 uv add 包名，移除用 uv remove 包名。

### 3. 配置数据库并验证字幕检索

按[数据库配置](#记忆与上下文)启用 PostgreSQL + pgvector。字幕检索、预处理和问答使用同一数据库。离线算法演示和单帧导出可独立运行。

~~~powershell
uv run main.py examples/demo.srt --retrieval keyword --search "空值缓存"
~~~

这条命令直接搜索示例字幕，无需聊天密钥或向量模型。第一条结果应为以下内容。

~~~text
[S0002 00:00:03.000–00:00:07.000] 针对缓存穿透，本例将空值缓存 60 秒。
~~~

### 4. 配置聊天模型

在项目根目录复制模板，填写自己的模型配置。启动时自动加载当前目录的 `.env`，非空值优先于系统环境变量，空白项沿用系统配置。修改后重新启动程序。文件以 UTF-8 保存，内容按原样读取，密钥中的 $ 不会触发变量替换。

~~~powershell
Copy-Item .env.example .env
~~~

`API_KEY`、`BASE_URL`、`MODEL` 用于 DeepSeek 等问答服务。`DASHSCOPE_API_KEY`、`ASR_MODEL` 用于百炼云端转写。数据库连接与密码统一写入 `.env` 的 `VIDEOMIND_POSTGRES_DSN`，默认会话名使用 `VIDEOMIND_SESSION`。

`.env` 已被 Git 忽略，真实密钥只放本机。仓库中的模板不含密钥。以下系统环境变量方式仍可使用。


问答使用兼容 OpenAI Chat Completions 且支持工具调用的模型。开启画面分析时，模型还需支持图片输入。

| Windows 环境变量 | 填写内容 |
| --- | --- |
| `API_KEY` | 模型服务提供的密钥 |
| `BASE_URL` | 服务商提供的 API 基础地址 |
| `MODEL` | 服务商支持的模型标识 |

已设置系统变量时，重新打开 PowerShell 即可。下面的检查只输出变量是否有值。

~~~powershell
foreach ($name in 'API_KEY', 'BASE_URL', 'MODEL') {
    $configured = -not [string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))
    Write-Output "$name = $configured"
}
~~~

如果尚未配置，可以在当前 PowerShell 窗口临时设置。请把地址和模型名替换为服务商提供的值。

~~~powershell
$env:API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host '输入 API Key' -AsSecureString)).Password
$env:BASE_URL = '替换为 API 基础地址'
$env:MODEL = '替换为模型标识'
~~~

运行一次真实问答，检查鉴权和工具调用是否可用。

~~~powershell
uv run main.py examples/demo.srt --ask "示例中的空值缓存多久？" --trace
~~~

预期答案是 **60 秒**，依据位于第 3 至 7 秒。真实请求可能计费。模型服务会收到问题、选中的历史和相关字幕，概括时可能分批收到全片字幕，开启视觉后还可能收到截图。

## 跟着示例学习

### 区分字幕和画面中的信息

仓库自带 [Redis 演示视频](../examples/demo.mp4) 和[同名字幕](../examples/demo.srt)。下面的命令会直接打开视频并进入连续问答。

~~~powershell
uv run main.py examples/demo.mp4 --vision --trace
~~~

在提问处逐行输入下面的内容。

~~~text
概括视频内容
/evidence
空值缓存设置了多久？
如果商品编号一直变化，老师建议怎么办？
画面中锁的过期时间是多少？
/exit
~~~

字幕中空值缓存的时长是 **60 秒**。第 12 秒起，画面里的锁过期时间是 **30 秒**。这两个数字对应不同对象。最后一问需要抽帧，单独传入 SRT 无法查看画面。也可用以下命令单独导出第 14 秒的截图核对。

~~~powershell
uv run main.py examples/demo.mp4 --frame 14
~~~

### 学习在线视频并保留进度

~~~powershell
uv run main.py "https://www.bilibili.com/video/BV1bP411c7oJ/" --session algorithm --trace
~~~

进入问答后，可以按下面的顺序学习。

~~~text
/remember 我熟悉 Java，请先解释思路，再讲实现。
这节课主要解决什么问题？
老师为什么先讲两数之和？
动态演示这个算法
/history
/exit
~~~

下一次运行相同命令并使用相同字幕，即可继续该会话。只想预先准备字幕和索引，可以将问答参数换为 `--prepare`。本地视频在预处理时还会扫描场景并生成预览图。

### 只看长视频的一段

例如，只想了解第 15 分钟到第 16 分 30 秒的内容，可直接在 PowerShell 中指定范围。路径换成自己的视频，也可用链接。

~~~powershell
uv run main.py "D:\课程\Redis.mp4" --range 15:00 16:30 --trace
uv run main.py examples/demo.srt --range 3 7 --search "缓存" --retrieval keyword
~~~

也可以启动 `main.py --on-demand`，选择视频后按下列顺序操作。只想看指定片段时，可以在 `/all` 之前退出。

~~~text
/range 15:00 16:30
这段讲了什么？
/progress
/all
/chapters
~~~

每段转写和索引独立保存。退出再打开时可以复用已完成的工作。按需模式只转写和请求范围相交的 90 秒块，检索时再筛选与指定区间重叠的字幕。字幕跨越范围边界时保留整句。在线分段依赖平台支持，网络传输量可能超过所选时段。详见[增量处理实测](reports/incremental-v14.md)。

### 按章节学习长视频

在提问处输入以下命令。首次生成章节标题和摘要需要调用聊天模型。想先看一章时，直接输入 `/chapter 2` 即可。

~~~text
/chapters
/chapter 2
/evidence
/state
~~~

也可以在 PowerShell 中直接运行。第一条只预览分章时间，第二条生成带摘要的目录，第三条查看第二章及原始引文。

~~~powershell
$videoUrl = "https://www.bilibili.com/video/BV1bP411c7oJ/"
uv run main.py $videoUrl --prepare
uv run main.py $videoUrl --chapters --trace
uv run main.py $videoUrl --chapter 2 --evidence
~~~

分章综合考虑字幕用词变化、停顿、句末标点和转场语，实际位置可能与老师的章节安排不同。每章完成校验后单独保存。遇到中断或请求额度不足，重新运行相同命令即可复用已完成的章节。如果用了 `--refresh`，续跑时请去掉它。

章节缓存位于 `.videomind/chapters/`，可跨会话复用。命中缓存时，直接查看已有目录或单章无需请求聊天模型。用自然语言提问时仍由 Agent 选择工具，全片概括还需要合并各章要点。详见[分章实测](reports/chapters-v11.md)。

### 生成可以操作的 HTML 演示

在问答中可以自然表达需求，也可以输入 `/demo`。这些请求交给模型选择工具。

~~~text
概括视频内容，并生成三数之和的动态演示
/demo 两数之和 [2,3,4,6,8] 目标值为9
/demo 缓存穿透的处理过程
~~~

程序会输出 `outputs/demos/` 下的 HTML 文件路径。用浏览器打开后，可以播放、暂停、单步查看和回答练习题。算法页面还可以修改数组和目标值。

内置算法包括**两数之和、三数之和、二分查找**。演示会先排序，指针和下标对应排序后的数组，两数及三数之和按数值去重。其他主题可以根据字幕生成 3 到 7 步的互动课程。演示示例可与视频原例不同。

只想练习内置算法时，以下命令无需视频、聊天密钥或模型请求。

~~~powershell
uv run main.py --demo "两数之和 [2,3,4,6,8] 目标值为9"
uv run main.py --demo "三数之和"
uv run main.py --demo "二分查找 [1,3,5,7,9] 目标值为7"
~~~

## 项目架构

VideoMind 在一个 Python 进程中完成媒体准备、检索、工具调用和回答校验。LangChain 提供聊天模型接口、消息类型和工具定义。项目自己的 [agent.py](../agent/src/videomind/core/agent.py) 控制每轮执行、调用额度和证据校验。

~~~mermaid
flowchart TD
    CLI["main.py → cli.py"] --> Service["service.py · 学习会话"]
    Service --> Local["本地视频或 SRT"]
    Service --> Online["在线视频链接"]
    Local --> Prep["读取字幕或分段转写"]
    Online --> Fetch["yt-dlp 获取字幕或媒体"]
    Fetch --> Prep
    Prep --> Cues["带编号和起止时间的字幕"]
    Cues --> Index["增量更新 BM25 与可选向量索引"]
    CLI --> Q["用户问题"]
    Q --> Service
    Service --> Agent["Agent 工具循环"]
    Mem["PostgreSQL + pgvector"] <--> Agent
    Agent <--> LLM["聊天模型选择工具"]
    Agent --> Read["搜索字幕或读取时间段"]
    Index --> Read
    Agent --> Frame["按需抽帧"]
    Agent --> Summary["全片概括或按章阅读"]
    Agent --> Demo["生成交互演示"]
    Cues --> Chapters["本地分章与章节摘要缓存"]
    Chapters --> Summary
    Cues --> Demo
    Read --> Result["工具结果"]
    Frame --> Result
    Summary --> Result
    Demo --> Result
    Result --> Agent
    Agent --> Verify["核对引用或工具结果编号"]
    Verify --> Out["带依据的回答、摘要或 HTML 路径"]
~~~

### 视频如何变成可检索的资料

1. **获取字幕。** 本地视频优先使用 `--srt` 或同名字幕，再尝试缓存、内嵌字幕和百炼语音转写。在线链接优先使用指定字幕或缓存，再尝试平台字幕、部分网页的独立字幕和音轨转写。没有独立音轨时可能下载完整媒体。
2. **统一时间轴。** [media.py](../agent/src/videomind/video/media.py) 将字幕解析成带编号、开始时间、结束时间和原文的记录。例如 `S0002` 就对应前面示例中的第 3 至 7 秒。
3. **建立索引。** [retrieval.py](../agent/src/videomind/rag/retrieval.py) 按章节、停顿和转场组合短语段，用 BM25 检索原始字幕。启用向量检索后，系统还会编码单条字幕、相邻窗口和语段。RRF 合并候选后，再按关键词覆盖、短语命中、向量相似度和邻近内容重排序。
4. **按需获取画面。** 开启 `--vision` 后，模型可以指定时间点。FFmpeg 提取截图，在线来源会尝试获取相关视频片段。模型用图片核对字幕没有说明的内容。

默认 `--retrieval auto` 在语义模型不可用时可退回关键词检索。`keyword` 只用关键词，`hybrid` 要求混合检索可用。首次安装语义模型时需要联网，中文等非英语为主的字幕默认下载 BGE，英语为主的字幕下载多语言 E5。

~~~powershell
uv run main.py examples/demo.srt --prepare --download-model --trace
uv run main.py examples/demo.srt --retrieval hybrid --search "缓存穿透"
~~~

### 查看检索依据

默认 `--search` 显示最多 5 条直接命中。配合 `--with-context` 可以补全同一语段里解释原因的字幕，最多共 12 条。`--within-chapter` 从 1 开始，限定搜索范围。以下命令使用示例字幕，无需聊天模型。

~~~powershell
uv run main.py examples/demo.srt --retrieval keyword --search "空值" --within-chapter 1 --with-context --trace
~~~

交互问答会自动补充邻近字幕。对英文课程的中文检索词和部分指代不清的追问，Agent 可在预算足够时调用模型生成独立检索词，同时保留原词。查看[检索评测与限制](reports/rag-v12.md)。

### Agent 如何决定下一步

[cli.py](../agent/src/videomind/cli.py) 读取问题，[Session](../agent/src/videomind/service.py) 组装历史并调用 `ask()`。[工具注册表](../agent/src/videomind/tools/registry.py) 与执行循环通过 LangChain 的 `@tool` 和 `bind_tools()` 向模型提供下列工具。模型返回工具名和参数，Python 执行工具，再通过 `ToolMessage` 把结果交回模型。

| 工具 | 适合的请求 | 返回内容 |
| --- | --- | --- |
| `search_video(query, chapter=0)` | “第 2 章为什么要去重？” | 前 5 条候选和同一语段中的补充字幕，0 表示全片 |
| `get_transcript(start, end)` | “第 7 到第 8 分钟讲了什么？” | 最多 120 秒、30 段字幕，参数单位为秒 |
| `get_frames(timestamps)` | “屏幕上的 TTL 是多少？” | 指定时间的截图，仅有视频并开启视觉时提供 |
| `summarize_video(request, chapter=0, outline=False)` | “概括第 2 章”或“列出章节目录” | 全片短摘要、单章解读或章节目录 |
| `create_demo(request)` | “把这个算法做成动画” | 本地 HTML 文件路径 |

以“动态演示这个算法”为例，模型可以先调用 `summarize_video` 确定主题，再调用 `create_demo`。假设摘要编号为 `R1`，演示编号为 `R2`，模型可以只选择 `R2` 交付。程序根据编号取回实际路径。用户同时要求概括和演示时，可以交付两份结果。实际调用顺序由模型决定，用 `--trace` 可以查看。

普通问答默认显示简体中文正文。需要核对时，输入 `/evidence`、提问时明确要求“请附上字幕原文”，或启动时添加 `--evidence`。展开后 `S` 编号对应字幕、`F` 编号对应截图，原始字幕保留原字形。画面回答需要本轮截图。程序检查编号、引文、时长和可识别的对象名，例如“空值缓存 60 秒”不能证明“锁过期时间为 60 秒”。引用通过校验仍可能存在理解偏差，关键细节可以按时间回看。

### 快速问答与深度问答

| 策略 | 执行方式 |
| --- | --- |
| `--strategy auto` | 模型根据任务是否需要拆分、交叉核实决定流程 |
| `--strategy fast` | 直接进入工具循环，适合单个问题 |
| `--strategy deep` | 先拆分为 1 到 3 个子任务，预检索后逐项执行，对普通证据回答进行独立审查，必要时定向补查 |

~~~powershell
uv run main.py examples/demo.srt --strategy deep --trace --ask "分别说明空值缓存时间和商品编号变化时的处理方案"
~~~

一轮提问默认最多 96 次模型请求，`--max-calls` 可设置为任意正整数。各子任务共享 8 次模型发起的工具调用和 4 次抽帧额度。工具内部的概括、演示编排也可能请求模型，因此工具调用次数和模型请求次数通常不同。

## 记忆与上下文

### PostgreSQL + pgvector 数据库

v16 统一存储媒体元数据、字幕、向量和会话。下面是本机 Docker 测试环境，端口只绑定本机。已有 PostgreSQL 时可以跳过容器步骤，在目标库中启用 `CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;`。应用账号需要能在该库创建 `videomind` 模式，或由管理员预建该模式并授权应用账号使用和建表。

~~~powershell
# 仅首次创建容器时运行。请用密码管理器保存输入的密码。
$env:POSTGRES_PASSWORD = [System.Net.NetworkCredential]::new('', (Read-Host '设置本地数据库密码' -AsSecureString)).Password
docker run -d --name videomind-pg -p 127.0.0.1:55432:5432 -v videomind-data:/var/lib/postgresql/data -e POSTGRES_PASSWORD -e POSTGRES_DB=videomind pgvector/pgvector:pg17
Remove-Item Env:POSTGRES_PASSWORD
# 等待 docker exec videomind-pg pg_isready -U postgres 返回 accepting connections
docker exec videomind-pg psql -U postgres -d videomind -c "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;"
~~~

以后若容器已停止，先运行 `docker start videomind-pg`。填写 .env 后执行 `uv run main.py`。生产环境请使用专用低权限账号。

- PostgreSQL 保存原始问答、学习进度、偏好、备注、任务断点、摘录与向量。媒体文件、模型和转写中间文件保留在本机。连接失败时会报错，不会悄悄切换数据库。
- 最近两轮保留原始对话窗口。更早的有效问答提取短摘要，过滤失败回答、旧证据编号和回看链接。下一次语义检索时，每批最多补齐 32 条缺失向量。BGE 和 E5 分开存储，重启后可复用。
- 交互输入 `/recap 查询内容`，或直接追问。系统按当前视频和会话筛选，使用 pgvector 余弦距离和关键词分别检索，按 RRF 融合。按意图选择一至五条去重摘录进入提问上下文，受字符与 token 预算限制。低相似度结果会被过滤。无编码器、关键词模式或单次 `--ask "/recap 查询内容"` 只查关键词。
- 输入 `/turn 轮次编号` 查看原文，`/forget-turn 轮次编号` 删除该轮原文、摘录、倒排记录和关联向量。单轮删除保留独立的学习状态、任务断点及其他问答。用 `/clear` 清空当前视频会话，跨视频偏好另用 `/unprofile` 删除。会话名用于分组，不能用作用户认证。
- 集成测试使用独立的、已启用 vector 的测试库。设置 `VIDEOMIND_TEST_DSN` 后运行 `uv run --locked python -m unittest discover -s agent/tests -t agent -q`。请使用专用测试库，勿接入日常学习库。

### 在 .env 中配置数据库

所有服务配置统一放在项目根目录的 `.env`。示例模板不含真实密码。

~~~dotenv
VIDEOMIND_POSTGRES_DSN="host=127.0.0.1 port=55432 dbname=videomind user=postgres password=请填写数据库密码"
VIDEOMIND_SESSION=study
~~~

配置后运行 `uv run main.py` 即可恢复同一视频的学习记录。用 `--session 其他名称` 临时切换会话。修改 .env 后重新启动程序。旧版 TOML 配置不再读取，本机旧文件已改名为 .toml.bak 备份，迁移不改变数据库中的历史记录。

### 云端语音转写

~~~dotenv
DASHSCOPE_API_KEY=
ASR_MODEL=fun-asr-realtime
DASHSCOPE_WORKSPACE_ID=
~~~

已有可用字幕时无需语音密钥。缺字幕时按最多 30 秒一份直接上传音频，超过 12 秒时用 FFmpeg 压缩为 MP3，其余使用 WAV，无需 OSS。模型自动识别语言，原有本地模型与语言切换参数已移除。已知时长时默认每段 90 秒，后台增量处理。使用 `--on-demand` 可先选范围，`--full-audio` 会先获取整条音轨再分块请求。失败分段不写缓存，使用 `/all` 或重启重试。旧版语音缓存与新模型隔离，首次云端转写会生成新的字幕与会话标识。

### 终端命令菜单

进入提问界面后输入 `/` 即可打开菜单。继续输入命令前缀筛选，按退格恢复候选项。输入 `/me` 后按 Tab 补全为 `/memory`，回车即可查看学习记忆。用 ↑ 和 ↓ 切换选项，Esc 收起菜单并保留已输入的内容。

- 按 Enter 执行选中的命令。若需要参数，如 `/range`，会先补全命令和空格，输入 `00:00 01:30` 后再回车。
- 通过缩写选择 `/clear`、`/forget`、`/unprofile` 时，第一次回车只补全，确认完整命令后再回车执行。`/forget-turn` 还需要提供轮次编号。
- `/summary` 等同于提问“概括视频内容”，由 Agent 选择工具。自然语言、网址以及已有参数不会触发菜单。
- 输入输出重定向时仍可逐行输入完整命令。单次 `--ask` 不启动交互菜单。输入 `/help` 可查看完整清单。

### 命名会话与临时会话

[Memory](../agent/src/videomind/memory/manager.py) 使用 PostgreSQL 保存对话。通过配置文件或 `--session` 命名的会话按媒体和会话名持久化。未设置会话名时使用 PostgreSQL 临时表，关闭后清理。深度模式还会记录任务进度，使用相同会话、问题、历史和配置重试时可恢复已完成的子任务。

| 交互命令 | 作用 |
| --- | --- |
| `/help` | 查看全部命令和参数提示 |
| `/summary` | 概括当前视频或选定范围 |
| `/demo [主题]` | 生成交互演示 |
| `/history` | 查看最近 10 轮问答 |
| `/progress` | 查看已载入的时间范围、分段进度与字幕数 |
| `/range 起点 终点` | 切换到指定时段，支持秒、分:秒和时:分:秒 |
| `/all` | 补齐缺失的分段，切回完整时间轴 |
| `/recap [关键词]` | 查看最近或匹配关键词的早期问答摘录，最多 6 条 |
| `/turn N` | 根据摘录中的编号查看完整原问答，例如 `/turn 2` |
| `/forget-turn N` | 删除指定轮次的问答和检索记录 |
| `/state` | 查看最近查看的章节、全片概括、演示名称、文件位置及算法参数 |
| `/chapters` | 生成或读取全部章节标题、时间范围和摘要 |
| `/chapter N` | 查看第 N 章，从 1 起，支持继续追问 |
| `/remember 内容` | 保存一条最多 400 字的学习备注，再次设置会覆盖原备注 |
| `/memory` | 查看手动备注、自动记录的偏好和自述学习进度 |
| `/forget` | 删除当前视频会话的备注、自动偏好和进度，保留原问答 |
| `/profile [内容]` | 查看或显式设置同名会话跨视频共享的偏好，最多 400 字 |
| `/unprofile` | 删除同名会话的共享偏好 |
| `/evidence` | 查看最近一次回答、概括或章节的原始依据、时间和可用链接 |
| `/clear` | 清除当前视频会话的历史、摘录、学习记录和断点，保留共享偏好和章节缓存 |
| `/exit` | 退出程序 |

用下面的命令体验连续修改演示。示例字幕提供会话来源，算法由用户指定。

~~~powershell
uv run main.py examples/demo.srt --session practice --context-tokens 16000 --trace
~~~

~~~text
/demo 两数之和 [1,3,5,8,11] 目标值为9
只把目标改成 12，其他不变
只换成数组 [2,4,8,9]，继续演示
/state
~~~

最后一次演示应显示数组 [2,4,8,9] 和目标值 12。每次修改生成新文件。命名会话允许退出后重新执行同一启动命令继续练习。程序记录的是交付时的参数，在浏览器里临时修改的值不会回传。切换算法后使用新算法的参数。模型若误解追问，可以明确指定算法、数组和目标值。

可以直接说“你刚才说错了，应该是 60 秒”，也可以用“更正 #12 实际是 60 秒”指定本会话的原轮次。新问答成功保存后，被质疑的原回答将退出自动召回，仍可通过 `/turn 12` 查看。该标记代表用户提出异议，正确值仍需从视频核实。删除纠错轮次不会自动恢复旧回答。

也可以在提问处直接说明学习偏好和进度。

~~~text
以后请用 Java 举例
以后回答简洁一点
我还没理解双指针
我已经掌握了双指针
/memory
/recap 双指针
~~~

例如“我更习惯看 Java 的例子”“以后不要再用 Java 举例了”“缓存穿透我已经懂了”。模型提取明确自述并给出用户原话，程序校验原话和字段值后保存。模型可能误解临时要求，可用 `/memory` 核对，用 `/forget` 清除当前视频的自动偏好和学习进度。同类偏好以后一次声明为准。“这次用 Java 举例”只用于本轮。“我还没理解双指针”会请求讲解，并在本次问答保存时标为待复习。课程进度由用户自述，系统不评定掌握程度。跨视频共享需要用 `--session` 指定同一名称，并显式输入 `/profile 先讲原理，再给例子`。

一般问答优先保留近期两轮，旧问答按意图选入最多 1 到 5 条。显式序号追问会优先保留对应段落。超过 102 轮的旧对话也可从正文定位细节。原始历史可用 `/turn` 查看。历史和摘录只帮助理解问题，回答视频事实仍需取得本轮证据。详见[长期记忆评测](reports/memory-v19.md)。

`--history-chars` 默认限制历史为 30000 字符。`--history-tokens` 默认限制为 32000 tokens。任一上限设为 0 都能关闭历史注入，仍保存新问答。`--context-tokens` 默认给整个请求分配 128000 tokens，包含系统指令、问题、历史、工具定义、工具结果和图片估算。输出默认最多 8192 tokens。可在 `.env` 设置 `VIDEOMIND_CONTEXT_TOKENS`、`VIDEOMIND_HISTORY_CHARS`、`VIDEOMIND_HISTORY_TOKENS`、`VIDEOMIND_MAX_OUTPUT_TOKENS` 和 `VIDEOMIND_MAX_CALLS`。命令行显式传值优先。使用 `--trace` 查看选中的记录和压缩情况。首次使用 tiktoken 可能联网下载分词表，无法读取时按 UTF-8 字节数保守估算。

多章视频先生成各章要点，再按本轮问题分层合并。长章节可按输入预算继续拆批。单章视频的普通全片概括沿用直接分批流程。原始引文在本地校验。中文全片概述正文最多 250 个字符，附最多 3 个关键时间点。

## 源码阅读路线

建议从 [main.py](../main.py) 进入 [cli.py](../agent/src/videomind/cli.py)，先看 [service.py](../agent/src/videomind/service.py) 如何准备视频，再看 `chat()` 如何接收连续提问，最后进入 [agent.py](../agent/src/videomind/core/agent.py) 的 `ask()` 和 `execute()`。

| 关注点 | 源码位置 |
| --- | --- |
| 在线链接、平台字幕、媒体片段 | [online.py](../agent/src/videomind/video/online.py) |
| 云端转写、场景扫描、字幕解析与截图 | [prepare.py](../agent/src/videomind/video/prepare.py) · [media.py](../agent/src/videomind/video/media.py) |
| 取音频片段、断点缓存、后台处理与索引快照 | [segments.py](../agent/src/videomind/video/segments.py) · [timeline.py](../agent/src/videomind/video/timeline.py) |
| 检索排序、向量编码和索引缓存 | [retrieval.py](../agent/src/videomind/rag/retrieval.py) · [embedding.py](../agent/src/videomind/rag/embedding.py) |
| 任务规划、答案审查、用量统计 | [planner.py](../agent/src/videomind/core/planner.py) · [reviewer.py](../agent/src/videomind/core/reviewer.py) · [evidence.py](../agent/src/videomind/core/evidence.py) · [runtime.py](../agent/src/videomind/core/runtime.py) |
| 学习记录、会话历史、断点与上下文预算 | [learning.py](../agent/src/videomind/memory/learning.py) · [memory.py](../agent/src/videomind/memory/manager.py) · [context.py](../agent/src/videomind/core/context.py) |
| 自动分章、章节摘要缓存与恢复 | [chapters.py](../agent/src/videomind/video/chapters.py) |
| 全片概括和教学演示 | [overview.py](../agent/src/videomind/generation/overview.py) · [demo.py](../agent/src/videomind/generation/demo.py) · [HTML、CSS 和 JavaScript 模板](../agent/src/videomind/generation/templates/) |
| 检索评测和自动化测试 | [evaluate.py](../agent/src/videomind/evaluate.py) · [测试目录](../agent/tests/) |

## 常见问题

**在线链接要求登录、返回 403 或 429 怎么办？**

先确认自己能在浏览器访问该视频。遇到限流可稍后再试。需要登录的平台可使用自己有权访问的 Netscape 格式 Cookie 文件，或直接指定已有的 UTF-8 SRT。平台限制可能导致字幕、音频或画面获取失败。Cookie 文件保存在仓库外。

~~~powershell
uv run main.py --cookies "D:\Private\cookies.txt"
uv run main.py "https://www.bilibili.com/video/BV1bP411c7oJ/" --srt "D:\课程\双指针.srt"
~~~

**为什么首次处理很慢，字幕还出现错别字或繁体？**

没有可用字幕时，程序通过 [Fun-ASR 非实时 HTTP 接口](https://help.aliyun.com/zh/model-studio/non-real-time-speech-recognition-for-fun-asr-realtime) 直接上传音频分段，可能产生费用。请在根目录 .env 配置北京地域密钥。DASHSCOPE_WORKSPACE_ID 可留空，填写后使用北京业务空间专属域名。

~~~powershell
uv run main.py "D:\课程\Redis.mp4" --range 0 90 --search "缓存"
~~~

**为什么能问字幕，却看不到画面？**

请提供视频文件或可读取的视频链接，以 `--vision` 启动，并确认模型支持图片。`--vision` 表示允许查看画面。生成交互演示无需开启这个选项。

**长视频概括提示调用额度不足怎么办？**

可按提示提高上限，例如 `uv run main.py --max-calls 48 --trace`。分段、合并和最终交付均消耗额度，提高上限可能增加费用。也可以分章节处理。用 `--trace` 查看各批次和已用额度。

**生成的文件放在哪里？**

运行目录下的 `.videomind/` 保存连接配置、模型和媒体缓存，`.frames/` 保存手动导出的截图，`outputs/demos/` 保存可离线打开的 HTML。不要把密钥、Cookie 或私有视频提交到 Git。

## 从 v15 升级

已有 PostgreSQL 会话可直接使用，首次启动自动补建表。未使用旧版文件数据库时跳过迁移。旧版静态向量文件在下次索引时按需重算。

独立脚本 [migrate_v15.py](../scripts/migrate_v15.py) 只读旧文件。先停止旧程序，在项目根目录试运行。按实际存在的文件选择参数，核对数量后加 `--apply` 提交。

~~~powershell
uv run scripts/migrate_v15.py --dialogs .videomind/dialogs.sqlite3 --blocks .videomind/index/blocks.sqlite3
~~~

脚本不会覆盖已有向量。会话数据存在冲突时整批回滚。问答编号重新分配，摘要和历史向量在会话打开与查询时重建。试运行不提交数据，可能创建空表并占用序列号。请保留原始备份直至核验完成。

## 测试与评测

先把 `VIDEOMIND_TEST_DSN` 设置为已启用 vector 的独立空库连接串。测试会写入模拟向量与会话，请勿使用日常数据库。在仓库根目录运行以下命令。JavaScript 算法测试需要 Node.js。最后一条命令使用关键词模式评测检索，无需聊天模型。

~~~powershell
uv run --locked python -m unittest discover -s agent/tests -t agent -v
node --test agent/tests/algorithm.test.js
uv run scripts/evaluate.py examples/demo.srt evaluation/demo.json --mode keyword
~~~

评测报告中的 `recall@5` 衡量前五条结果覆盖了多少标注时间区间，`mrr@5` 反映首个命中结果的排名，`p95_ms` 表示检索耗时的第 95 百分位，单位为毫秒。示例集用于验证流程，更多数据见[评测说明](../evaluation/README.md)和[真实长视频复测报告](reports/fixes5787.md)。

更多细节可查阅[完整使用说明](usage.md)、[目录与调用关系](architecture.md)和 [Python 包说明](../agent/README.md)。

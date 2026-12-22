# VideoMind 使用与实现说明

## 交互演示

在提问处输入“动态演示这个算法”或 `/demo`，模型会根据对话和视频字幕选择演示主题，无需开启 `--vision`。视频涉及多个算法时，可以直接指定 `/demo 三数之和`。也可以输入 `/demo 缓存穿透的处理过程` 生成交互课。“视频里有没有动态演示”这类问题仍会进入视频问答。

交互问答中，Agent 自主选择 `summarize_video` 和 `create_demo`，与字幕检索、时间范围读取和抽帧工具使用相同的调用循环。开启 `--trace` 可查看实际选择。模型可以先概括以确定算法主题，再调用演示工具。最终交付时通过本轮结果编号引用已完成的摘要和文件路径。工具选择、内部编排和最终交付均计入 `--max-calls`。模型可能选择错误，可明确说明需求后重试。

1. 直接指定“三数之和”“两数之和”“二分查找”会使用本地实现。示例输入独立于视频，页面上可以更改。数组自动升序排列，指针和下标均对应排序后的数组。两数与三数之和按数值去重，二分查找返回一个匹配下标。可直接运行 python main.py --demo "三数之和 [-1,0,1,2,-1,-4] 目标值为0"。
2. 根据视频自动生成时，短字幕保留连续上下文，长字幕选取最多 90 条均匀采样字幕和最多 5 个检索结果，每条送入模型的正文最多 140 字符。模型选择已有算法或编排 3～7 个教学步骤及选择题。系统检查字幕编号和选项范围，生成的讲解和答案仍可能出错，可展开原始字幕核实。其他主题按分步课展示，不执行模型生成的程序。
3. 生成物位于 outputs/demos/。用 Chrome 或 Edge 打开 HTML，可暂停、调速、拖动进度，或用左右方向键切换步骤。演示内含引用的字幕片段，联网回看原视频时才需要访问对应平台。该目录默认不提交 Git。

本地开发时可用 node --test agent/tests/algorithm.test.js 验证前端算法，正常使用演示只需浏览器。

## 命令行问答

省略视频参数运行 python main.py，会显示两个输入选择。本地文件填完整路径，在线方式填 HTTP(S) 单视频链接。输入无效会提示重试，资料准备完成后进入连续问答。可在选择或输入阶段用 /exit 退出。其他选项仍可使用，例如 python main.py --vision --trace。直接传入 source 参数时沿用原来的命令行流程。

全片概述的正文最多 250 字符，最多 3 个时间点。用 OpenCC 将中文概述的输入和正文统一为简体。核验依据仍来自原始字幕，可能包含繁体或识别错误。简繁转换不纠正听写错误。普通的具体问题仍显示对应证据。

交互时，/evidence 查看最近一次成功概述的完整引用，/clear 或退出后清空该视图。引用详情只在本进程内保留，命名会话的历史保存简短摘要。单次命令可直接展开引用，例如 python main.py examples/demo.srt --ask "概括视频内容" --evidence。

抖音精选页等包含 modal_id 的地址会转换为 https://www.douyin.com/video/视频ID，交给专用解析器。转换只解决地址识别，平台仍可能要求有效 Cookie 或返回 HTTP 429。启动时可用 --cookies 指定本地 Netscape 格式文件，例如 python main.py --cookies "D:\Private\douyin-cookies.txt"，随后仍按菜单选择链接。Cookie 不要提交仓库或发到聊天。短分享链接交给 yt-dlp 解析，实际可用性需要测试。

自然语言提问由模型选择 summarize_video 的全片、目录或单章模式。多章视频先复用或生成各章摘要，再结合提问和历史合并，保留原始字幕编号。全片汇总可能分多次请求完成。章节标题和摘要可能受转写误差影响，可以按引用时间回看。

## 长视频分章

| 操作 | 用途 |
| --- | --- |
| `--prepare` | 预览章节时间范围，无需聊天模型。转写和下载仍可能需要网络 |
| `--chapters` 或 `/chapters` | 显示全部章节的标题、摘要、时间范围和可用回看链接 |
| `--chapter 2` 或 `/chapter 2` | 单独查看第二章，未生成时只处理这一章 |
| `--chapter 2 --evidence` | 展开字幕依据。交互模式下先输入 /chapter 2，再输入 /evidence |

章节从 1 编号。选择某一章后可用 /state 查看最近章号。追问时该章时间范围会作为定位提示，视频事实仍需重新取证。分章基于字幕，章与章之间可能有停顿。

首次生成会向模型发送当前章节的字幕。章节摘要固定为简体中文，保留英文技术术语。每章独立保存到 `.videomind/chapters/` 下的 JSON 文件，包含生成的要点和引用的字幕原文。使用相同模型和服务地址时，字幕内容、编号和时间一致的章节可跨会话复用。/clear 只清理当前会话，保留共享章节缓存。

中断后重新运行原命令。已经完成的章节会跳过，正在处理的那章会重做。使用 --refresh 可强制重新生成，它也会刷新媒体与索引缓存。续跑时去掉 --refresh。直接读取缓存无需聊天密钥，保留原来的 MODEL 和 BASE_URL 以匹配缓存。用自然语言请求章节时，Agent 的工具选择和交付仍可能计费。

## 在线视频处理

支持在线视频链接、本地视频和 SRT 的命令行问答。Python 3.12、LangChain、FFmpeg、yt-dlp 和本地 faster-whisper。请确保 ffmpeg 和 ffprobe 都在 PATH 中。

## 长视频实测后的本地修复

- 网页内单独列出的字幕链接与页面中唯一视频同源同名时，尝试获取该 SRT/VTT。普通链接的签名、平台授权仍由原流程处理。无法确定字幕归属时保留音频降级。
- ASR 每 90 秒独立解码，不沿用上一段文本。多处语音探测结果一致时锁定语言，可用 --asr-lang en 或 zh 指定。低置信度、过高压缩比或语言不一致会对本段再解码一次，按平均对数概率选择结果。此重试不能保证纠正所有识别错误。
- 中文字幕使用原 BGE。以英语为主的字幕在安装模型后使用多语言 E5-small，仍运行在 ONNX 和 NumPy 上。用 --download-model 根据字幕语言安装相应模型。E5 的 passage/query 前缀、mask mean pooling 与 BGE 的 CLS 不共用缓存。模型不存在时 auto 可降级，检索器会报告实际后端。
- 英语字幕的 Agent 规划使用英文检索词。工具收到中文检索词且模型额度大于 2 时，调用同一聊天模型改写一次并在本轮复用。该请求计入 --max-calls 和用量，--trace 可观察查询。纯 --search 仍是离线检索，不会自行调用模型翻译。只换多语言模型未必足够，中文提问英文内容时建议通过 Agent 使用改写能力。
- 英语字幕的 E5 相似度阈值暂设为有词项匹配 0.80、无词项匹配 0.84，BGE 不再为英语字幕提供完全无词项支持的语义召回。这是单视频回归上的经验门槛，需要更多视频校准。
- 在线相邻画面合并请求，间隔不超过 4 秒且组内跨度最多 10 秒，取回一个片段后抽多帧。分离的时间组最多两个并发。模型仍只能看每问最多四帧。
- 重复的工具名及参数不重复执行。两轮工具调用未新增证据时，或临近模型预算时，保留最终回答机会并停止工具调用。审查器可删掉草稿缺乏直接支持的部分，剩余答案再通过引用规则检查后展示。模型审查仍可能误判。

复测见 [长视频修复记录](reports/fixes5787.md)。旧转写保留，新流水线使用独立 asr2/speech2 缓存。断点任务身份已升级，避免恢复旧行为的结果。没有新增 Python 依赖包。

## 只有视频链接时

在项目根目录的 PowerShell 中使用虚拟环境。把示例地址替换为可访问的单条视频链接，包含 & 的链接也请保留引号。

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$videoUrl = "https://www.youtube.com/watch?v=视频ID"
.\.venv\Scripts\python.exe main.py $videoUrl --prepare --trace
.\.venv\Scripts\python.exe main.py $videoUrl --search "Redis"
.\.venv\Scripts\python.exe main.py $videoUrl --session redis --trace
~~~

--prepare 准备在线字幕和索引，并预览章节时间，--search 只检索。两者都不调用聊天模型。可直接运行最后一条命令边准备边进入问答。需要看画面时加 --vision，或用 --frame 95 单独保存第 95 秒附近的一张截图。

1. 优先使用 --srt 指定的本地字幕，否则通过 yt-dlp 查找人工或自动字幕。默认优先原语言，可用 --sub-lang zh 或 --sub-lang en 选择字幕。找不到可用字幕时获取音轨，用本地 Whisper 转录原语言，不执行翻译。部分网站只有音画合并文件，可能需要下载完整媒体。
2. --vision 模式下，只有模型调用 get_frames 才按指定时间请求约两秒的媒体片段并抽帧。区间下载依赖网站支持，实际流量和定位精度取决于服务器与关键帧。在线模式不扫描整部视频。即使只需要画面，常规问答也需要字幕或可转录音轨。
3. 字幕与按需截图保存在 .videomind/sources/ 下。YouTube 普通链接、短链接与 Shorts 按视频 ID 共用缓存，标准 B 站链接保留分 P。缓存命中后重复检索无需访问平台，内容改变时加 --refresh。YouTube 和标准 B 站链接的检索、回答引用会附上跳转地址，播放时间从视频开头计算。
4. 仅支持 yt-dlp 能解析的单个非直播视频。YouTube 解析可能需要 JavaScript 运行时，检测到 Node.js 会自动启用，Deno 按 yt-dlp 默认配置使用。详见 [yt-dlp 官方 EJS 说明](https://github.com/yt-dlp/yt-dlp/wiki/EJS)。平台要求登录时，可显式传入 --cookies "D:\Private\cookies.txt"（Netscape 格式）。程序不会自行读取浏览器账号。Cookie 文件请放在仓库外。受限链接仍可能无法读取。

在线视频问答使用与本地相同的 API_KEY、BASE_URL、MODEL。开启 --vision 需要聊天模型支持图片。输入链接只交给下载工具，聊天模型接收问题、历史上下文和提取的证据。

## 本机试用

在项目根目录打开 PowerShell。安装依赖后，预处理、字幕搜索和单独抽帧可在本地运行，无需聊天密钥。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py examples/demo.mp4 --prepare --download-model
python main.py examples/demo.srt --search "空值缓存"
python main.py examples/demo.mp4 --frame 14
python main.py examples/demo.srt --ask "空值缓存多久？" --trace
python main.py examples/demo.mp4 --vision --trace
```

最后一条进入连续问答，可问“画面中锁的过期时间是多少？”，输入 /exit 退出。随附的 16 秒测试视频没有音轨，配套字幕第 3 秒提到空值缓存 60 秒，第 12 秒开始画面单独展示锁的 TTL 为 30 秒。可对照 .frames 中的截图核实。

## v6 中断恢复、并发和用量

~~~powershell
python main.py examples/demo.mp4 --prepare --workers 2
python main.py examples/demo.srt --session study --strategy deep --max-calls 10 --trace --ask "分别说明空值缓存时间和商品编号变化时的方案"
python scripts/evaluate.py examples/demo.srt evaluation/demo.json --repeat 5
~~~

**断点恢复**　深度模式在规划后、每个子任务结束后保存进度。中断时，用同一命名会话和问题重新执行即可。来源、会话、实际传入的历史、模型、网关、策略、视觉开关和检索模式需要一致。已完成的子任务复用原结果及剩余工具和图片额度，未完成的子任务从头开始。--refresh 跳过已有进度并重新规划。完整回答与断点清理在同一个 SQLite 事务中提交。/clear 同时清除本会话的断点。匿名会话退出后无法恢复。深度模式断点包含子问题、检索词、已完成子答案和概括引文。重启恢复时可以用 /evidence 查看已完成概括的引用。旧版断点不参与新版恢复。

**并发**　--workers 只控制 --prepare 的预览抽帧，范围 1 到 4，默认 2。每张图片先写临时文件，成功后替换目标。再次执行时复用有完整 JPEG 起止标记的文件。字幕、转写和向量化沿用阶段缓存，不支持从半段音频继续转写。

**成本**　--max-calls 限制每次提问发起的模型请求次数，默认 22，可显式设置更高的正整数，原有各阶段上限仍生效。中断后再次执行会单独计数。--trace 显示本次用量和耗时。可用 --prices 1 2 传入每百万输入、输出 token 的单价（示例数值），当全部请求都返回用量时才估算费用。计价单位与传入单价相同，不区分缓存折扣等特殊计价规则。

**本地评测**　[scripts/evaluate.py](../scripts/evaluate.py) 输出 JSON，包括 Recall@5、MRR@5、负例返回空结果的比例和检索 P95。需要纯关键词时加 --mode keyword。样例与实测边界见 [评测记录](../evaluation/README.md)。

## 会话记忆与上下文压缩

默认问答只在当前进程保留历史。用 --session 给会话取名，退出后在同一个工作目录打开同一份视频和字幕即可续聊。下列命令中，两条普通问题需要聊天接口，/demo 交由 Agent 处理，/chapters 和 /chapter N 在缓存缺失时调用模型，其余管理命令在本机处理。

~~~powershell
python main.py examples/demo.srt --session redis --ask "/remember 我熟悉 Java，解释时请举一个简短例子"
python main.py examples/demo.srt --session redis --ask "空值缓存多久？"
python main.py examples/demo.srt --session redis --trace --ask "那商品编号一直变化呢？"
python main.py examples/demo.srt --session redis --ask "/history"
~~~

省略 --ask 可进入连续问答。通过 /help 查看命令。

| 命令 | 当前会话内的作用 |
|---|---|
| /history | 显示最近 10 轮完整问答 |
| /evidence | 查看最近一次概括或章节的原始字幕、时间戳和可用链接 |
| /remember 内容 | 保存或替换一条学习备注，最多 400 字 |
| /state | 查看最近的学习章节、全片概括和演示参数 |
| /memory | 查看学习备注 |
| /forget | 删除备注，保留问答 |
| /clear | 清除本会话的问答、备注、学习状态、临时向量和断点，保留导出的 HTML |
| /exit | 退出交互 |

[memory.py](../agent/src/videomind/memory.py) 用 Python 自带的 SQLite 保存命名会话。数据库位于运行目录下的 .videomind/dialogs.sqlite3，明文存储问答和备注，不存工具消息或图片。会话按名称、源文件绝对路径、大小、修改时间和解析后的字幕内容隔离。移动或更新文件会切换到新的记录范围。旧记录仍在本地数据库中。

每轮先分配历史字符预算（默认 3000），依次考虑备注、最近演示参数、全片概括、最近两轮和更早 100 轮中的最多三轮相关摘录。历史原始引文和程序生成的演示路径会被移除。早期问答使用关键词召回，若已启用本地编码器，再用 RRF 合并向量排序。问答向量仅在会话内存缓存，未安装向量模型时仍能按关键词查找。--history-chars 0 禁止注入历史和学习状态，仍会记录新问答。

执行 /demo 两数之和 [1,3,5,8,11] 目标值为9 后，可追问“只把目标改成 12”。模型选择 create_demo 并传入 reuse_previous=true 时，同一算法会沿用未指定的参数。学习状态取自实际交付的 HTML 初始数据，随问答一起写入 SQLite。只有命名会话支持跨进程恢复。浏览器内临时修改不会同步，已有旧会话也不会从旧文件回填演示参数。

--context-tokens 设置单次请求的输入预算，默认 16000。系统按 o200k_base 估算文本和工具定义，每张图片按 1024 tokens 估算，首次预留 1.35 倍余量，再根据本次运行中模型报告的用量向上调整。不同供应商的实际计数可能有差异，输出需另留空间。使用 --trace 查看请求前估算和请求后报告。新预算配置参与深度任务断点匹配。

命令行输入预算最低为 2048 tokens。超出预算时先移除较早的问答对，再压缩旧工具调用、结果和截图，保留交付编号。必要时减少近期历史和背景信息，按完整字幕行缩短检索结果。若系统指令、问题或必要证据仍放不下，程序会提示调整预算。分层汇总仍超限时，会标明未完成并提供已核验的分段摘录。

历史只帮助理解指代和学习偏好。快速回答和深度执行仍需获取本轮证据，审查器只接收子问题、草稿和引用材料。自动路由依据当前问题，追问时可以指定 --strategy deep。

## 任务规划、证据审查和纠错

用演示视频检查 Agent 能否区分字幕里的空值缓存时间和屏幕里的锁过期时间。需要支持工具调用和图片输入的聊天模型。

~~~powershell
python main.py examples/demo.mp4 --vision --strategy deep --trace --ask "分别说明空值缓存多久、画面中的锁多久过期，并标出依据。"
~~~

| --strategy | 行为 |
|---|---|
| auto（默认） | 根据“分别”“比较”“总结”等词或多问号选择深度模式，其余走快速模式。路由规则见 review.py 的 needs_plan。 |
| fast | 沿用工具循环和引用校验，每问最多 6 次模型请求。 |
| deep | 同一个模型分阶段规划、执行和审查，适合多项问题或需要核查的回答。 |

1. [规划器](../agent/src/videomind/review.py) 将问题拆成 1 到 3 项，分别提供检索词和是否需要画面的标记。计划无法解析时用原问题作为单项任务。
2. [执行器](../agent/src/videomind/agent.py) 为每项单独检索，按需调用工具。快速和深度模式都会核对引用编号、字幕原文和中文时长单位（毫秒、秒、分钟、小时），允许等价换算。多个不同时长要拆成独立的 claims，每个字幕结论的 subject 必须在回答和对应时长的原文中出现。明确询问画面时需开启 --vision 并引用本轮截图。图片中的数字依赖视觉模型判断。
3. 审查时模型在独立上下文中读取子问题、草稿和引用的字幕或截图。若有问题，程序使用审查建议的关键词补查一次。格式或引文出错时按子问题补查。再次失败则标记无法确认，保留其他已通过的答案。--trace 显示计划、工具调用、审查反馈和补查词。

深度模式每问最多 1 次规划，每项最多 5 轮执行及相关审查，模型请求总数由 --max-calls 限制，默认 22 次。概括分批处理和演示编排的内部请求也消耗该额度。各项共用 8 次模型发起的工具调用和 4 次抽帧额度。自动预检索和补查为本地操作。审查时会再次发送引用的截图，可能增加费用。审查仍可能误判，计划也可能遗漏问题。全片总结应由 summarize_video 遍历字幕完成。

## 长字幕检索

第一次用 --download-model 从 [Hugging Face](https://huggingface.co/Xenova/bge-small-zh-v1.5) 下载约 24 MB 的量化 BGE 中文模型和分词器。文件校验通过后保存在当前目录的 .videomind/models/ 下。已有文件可直接复用，字幕和查询在本机编码。问答仍需配置聊天模型。

默认 auto 模式在模型可用时启用混合检索，未安装时自动使用 BM25。仅需关键词检索可以跳过模型下载。用下面两条命令对照同一个问题，--trace 会打印各路召回和最终排序的原始字幕编号。

```powershell
python main.py examples/demo.srt --search "空值缓存多久" --retrieval keyword --trace
python main.py examples/demo.srt --search "空值缓存多久" --retrieval hybrid --trace
```

详见 [retrieval.py](../agent/src/videomind/retrieval.py)。BM25 在检索时统一简繁和英文大小写，对部分英语词形做低权重匹配。跨两条字幕的中文双字词在同一语段内可共同命中。模型看到的引文仍保留原字形和原时间戳。

长字幕优先按句末或空格切分，单块最长 240 字符、重叠 32 字符。相邻窗口不跨章。连续字幕还会按停顿、转场和句末组合成父语段，通常不超过 7 条、40 秒、480 字符，单条超长字幕独立处理。两路候选各取前 20 名，用 RRF 融合，再依据向量相似度、关键词覆盖、连续短语等信号重排序。相同文本优先只选一处。默认保留前 5 条，再按距离补充同一父语段的原文，总数最多 12 条。工具回包仍受字符和 token 预算限制。

交互检索会在模型额度允许时补全部分追问里的指代。改写失败时沿用原词。改写后的词和原词共同参与召回。对缺少共同语段支持的英文改写，系统会限制孤立匹配。规则和相似度门槛都可能漏检。纯 `--search` 无额外聊天请求。以下命令先查看分章，再查询指定范围。

~~~powershell
python main.py examples/demo.srt --prepare --retrieval keyword
python main.py examples/demo.srt --search "空值" --within-chapter 1 --with-context --trace
~~~

在交互模式下，先用 `/chapter 2` 查看第二章，再问“这一章为什么要这样做”。若启用了历史上下文，Agent 可以利用会话中的章号和先前问题定位。检索词、候选排名和语段补充可通过 `--trace` 检查。参见 [v12 检索报告](reports/rag-v12.md)。

[embedding.py](../agent/src/videomind/embedding.py) 按分块文本和模型版本缓存向量到 .videomind/index/。连续提问复用同一份内存索引。改动字幕文字会重新编码，仅调整时间且分块内容不变时可复用向量。--refresh 可强制重建。使用 NumPy 全量计算相似度，适合单个视频。

超过 1000 字符的字幕按命中词或向量块截取连续原文，沿用原字幕时间范围。同一轮看到同一段的不同摘录时，后续编号追加 -2、-3 等后缀。引用只对已展示的摘录生效。为防止复用旧校验逻辑下生成的答案，本次修复前未完成的深度问答需要重新开始，已保存的聊天记录不受影响。

## 自己的课程

直接传入 UTF-8 SRT 或视频路径。视频依次使用 --srt 指定的文件、同名 .srt、首条可转换的内嵌字幕，最后用 FFmpeg 提取第一条音轨并在本地转写。外部字幕格式错误时提示修正。没有字幕和音轨时仍可用 --frame 手动截图。--search 按关键词重合度返回最多五段。

首次转写需要联网下载模型，默认 tiny，可用 --asr-model base 或 small 切换。也可将完整的对应 faster-whisper 模型目录放到 .videomind/models/tiny 等路径。CPU 使用 int8 推理。长视频会临时生成完整 WAV 并加载波形，需预留磁盘和内存。自动字幕可能听错，关键数字请回看原视频。

--prepare 生成字幕、场景时间索引和最多 12 张预览图。--vision 将最多 32 个候选时间提供给模型，按需提取最多 4 张原图。扫描每秒采样两次，比对 64×36 的 RGB 缩略图。连续静态画面合并，小幅变化间隔 30 秒后才保留，短暂画面或细小代码改动可能漏掉。可用 --frame 精确指定秒数复查。

缓存保存在运行目录下的 .videomind/，按视频绝对路径、大小、修改时间区分。转写缓存还区分模型。--refresh 强制重新处理本次需要的阶段。缓存、预览和本地模型已加入 Git 忽略列表。

```powershell
python main.py "D:\课程\Redis.mp4" --prepare
python main.py "D:\课程\Redis.mp4" --vision --trace
```

问答读取系统变量 API_KEY、BASE_URL、MODEL，需要兼容 OpenAI Chat Completions 且支持工具调用的服务。在线请求可能计费，会发送问题、预算内的历史问答和学习备注，以及工具取得的字幕。开启 --vision 后允许发送按需提取的 JPEG，模型还需支持图片输入。--trace 显示工具名、参数和文本结果。

## 读代码

从 main.py 进入 agent.py 的 ask。模型选择 search_video 搜索、get_transcript 读取附近原文或 get_frames 查看指定秒数。media.py 负责字幕与 FFmpeg。程序检查引用编号和字幕引文，并从本地补入时间。画面时间为请求的采样位置。引用匹配无法证明回答推理正确。

运行 python -m unittest discover -s agent/tests -t agent -v 检查检索、时间边界、无效引用、工具循环和逐项纠错。测试使用模拟聊天回复和真实 FFmpeg，已安装本地 BGE 时也会测试语义检索。

# VideoMind v6

轻量命令行视频问答。Python 3.12、LangChain、FFmpeg 和本地 faster-whisper。请确保 ffmpeg 和 ffprobe 都在 PATH 中。

## 本机试用

在项目根目录打开 PowerShell。安装依赖后，预处理、字幕搜索和单独抽帧可在本地运行，无需聊天密钥。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py demo.mp4 --prepare --download-model
python main.py demo.srt --search "空值缓存"
python main.py demo.mp4 --frame 14
python main.py demo.srt --ask "空值缓存多久？" --trace
python main.py demo.mp4 --vision --trace
```

最后一条进入连续问答，可问“画面中锁的过期时间是多少？”，输入 /exit 退出。随附的 16 秒测试视频没有音轨，配套字幕第 3 秒提到空值缓存 60 秒，第 12 秒开始画面单独展示锁的 TTL 为 30 秒。可对照 .frames 中的截图核实。

## v6 中断恢复、并发和用量

~~~powershell
python main.py demo.mp4 --prepare --workers 2
python main.py demo.srt --session study --strategy deep --max-calls 10 --trace --ask "分别说明空值缓存时间和商品编号变化时的方案"
python evaluate.py demo.srt eval/demo.json --repeat 5
~~~

**断点恢复**　深度模式在规划后、每个子任务结束后保存进度。中断时，用同一命名会话和问题重新执行即可。来源、会话、实际传入的历史、模型、网关、策略、视觉开关和检索模式需要一致。已完成的子任务复用原结果及剩余工具和图片额度，未完成的子任务从头开始。--refresh 跳过已有进度并重新规划。完整回答与断点清理在同一个 SQLite 事务中提交。/clear 同时清除本会话的断点。匿名会话退出后无法恢复。深度模式会额外保存子问题、检索词和已完成子答案。

**并发**　--workers 只控制 --prepare 的预览抽帧，范围 1 到 4，默认 2。每张图片先写临时文件，成功后替换目标。再次执行时复用有完整 JPEG 起止标记的文件。字幕、转写和向量化沿用阶段缓存，不支持从半段音频继续转写。

**成本**　--max-calls 限制每次提问发起的模型请求次数，默认 22，原有各阶段上限仍生效。中断后再次执行会单独计数。--trace 显示本次用量和耗时。可用 --prices 1 2 传入每百万输入、输出 token 的单价（示例数值），当全部请求都返回用量时才估算费用。计价单位与传入单价相同，不区分缓存折扣等特殊计价规则。

**本地评测**　[evaluate.py](evaluate.py) 输出 JSON，包括 Recall@5、MRR@5、负例返回空结果的比例和检索 P95。需要纯关键词时加 --mode keyword。样例与实测边界见 [评测记录](eval/README.md)。

## 会话记忆与上下文压缩

默认问答只在当前进程保留历史。用 --session 给会话取名，退出后在同一个工作目录打开同一份视频和字幕即可续聊。下列命令中，两条普通问题需要聊天接口，斜杠命令在本机处理。

~~~powershell
python main.py demo.srt --session redis --ask "/remember 我熟悉 Java，解释时请举一个简短例子"
python main.py demo.srt --session redis --ask "空值缓存多久？"
python main.py demo.srt --session redis --trace --ask "那商品编号一直变化呢？"
python main.py demo.srt --session redis --ask "/history"
~~~

省略 --ask 可进入连续问答。通过 /help 查看命令。

| 命令 | 当前会话内的作用 |
|---|---|
| /history | 显示最近 10 轮完整问答 |
| /remember 内容 | 保存或替换一条学习备注，最多 400 字 |
| /memory | 查看学习备注 |
| /forget | 删除备注，保留问答 |
| /clear | 清除本会话的问答和备注 |
| /exit | 退出交互 |

[memory.py](memory.py) 用 Python 自带的 SQLite 保存命名会话。数据库位于运行目录下的 .videomind/dialogs.sqlite3，明文存储问答和备注，不存工具消息或图片。会话按名称、源文件绝对路径、大小、修改时间和解析后的字幕内容隔离。移动或更新文件会切换到新的记录范围。旧记录仍在本地数据库中。

每次提问默认最多附带 3000 个历史字符，按备注、最近两轮、再往前 100 轮中最多三条相关摘录的顺序分配。较早回答从前 2000 字中按词项重合度抽取一句，移除此前程序追加的来源行，无需额外模型调用。按时间顺序发送选中的问答。--trace 显示历史字符用量。--history-chars 0 禁止附带历史，仍会记录新问答。此上限只约束历史文本，不包含本轮问题、工具结果、图片或提示词，也不等于模型 Token 数。

历史只帮助理解指代和学习偏好。快速回答和深度执行仍需获取本轮证据，审查器只接收子问题、草稿和引用材料。自动路由依据当前问题，追问时可以指定 --strategy deep。

## 任务规划、证据审查和纠错

用演示视频检查 Agent 能否区分字幕里的空值缓存时间和屏幕里的锁过期时间。需要支持工具调用和图片输入的聊天模型。

~~~powershell
python main.py demo.mp4 --vision --strategy deep --trace --ask "分别说明空值缓存多久、画面中的锁多久过期，并标出依据。"
~~~

| --strategy | 行为 |
|---|---|
| auto（默认） | 根据“分别”“比较”“总结”等词或多问号选择深度模式，其余走快速模式。路由规则见 review.py 的 needs_plan。 |
| fast | 沿用工具循环和引用校验，每问最多 6 次模型请求。 |
| deep | 同一个模型分阶段规划、执行和审查，适合多项问题或需要核查的回答。 |

1. [规划器](review.py) 将问题拆成 1 到 3 项，分别提供检索词和是否需要画面的标记。计划无法解析时用原问题作为单项任务。
2. [执行器](agent.py) 为每项单独检索，按需调用工具。程序核对引用编号、字幕引文和必需的图片。纯字幕答案额外检查阿拉伯数字表示的毫秒、秒、分钟和小时，允许等价换算。每项只能引用自己取得的材料。
3. 审查时模型在独立上下文中读取子问题、草稿和引用的字幕或截图。若有问题，程序使用审查建议的关键词补查一次。格式或引文出错时按子问题补查。再次失败则标记无法确认，保留其他已通过的答案。--trace 显示计划、工具调用、审查反馈和补查词。

深度模式每问最多 1 次规划，每项最多 5 次执行模型请求和 2 次审查，合计最多 22 次模型请求。各项共用 8 次模型发起的工具调用和 4 次抽帧额度。自动预检索和补查为本地操作。审查时会再次发送引用的截图，可能增加费用。审查仍可能误判，计划也可能遗漏问题。长视频总结仅基于检索到的片段。

## 长字幕检索

第一次用 --download-model 从 [Hugging Face](https://huggingface.co/Xenova/bge-small-zh-v1.5) 下载约 24 MB 的量化 BGE 中文模型和分词器。文件校验通过后保存在当前目录的 .videomind/models/ 下。已有文件可直接复用，字幕和查询在本机编码。问答仍需配置聊天模型。

默认 auto 模式在模型可用时启用混合检索，未安装时自动使用 BM25。仅需关键词检索可以跳过模型下载。用下面两条命令对照同一个问题，--trace 会打印各路召回和最终排序的原始字幕编号。

```powershell
python main.py demo.srt --search "空值缓存多久" --retrieval keyword --trace
python main.py demo.srt --search "空值缓存多久" --retrieval hybrid --trace
```

检索过程见 [retrieval.py](retrieval.py)。BM25 按中文双字词、英文和数字匹配。语义检索将长字幕按 240 字符切分，重叠 32 字符，同时为间隔不超过 3 秒的相邻字幕构建跨句窗口。BGE 余弦相似度达到 0.5 的候选映射回原始字幕。这个阈值是经验值，仍可能漏检或误匹配。两路各取前 20 名，用倒数排名融合（RRF）返回最多 5 段。Agent 和命令行共用检索器，引用时间取自 SRT。

[embedding.py](embedding.py) 按分块文本和模型版本缓存向量到 .videomind/index/。连续提问复用同一份内存索引。改动字幕文字会重新编码，仅调整时间且分块内容不变时可复用向量。--refresh 可强制重建。使用 NumPy 全量计算相似度，适合单个视频。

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

运行 python -m unittest -v 检查检索、时间边界、无效引用、工具循环和逐项纠错。测试使用模拟聊天回复和真实 FFmpeg，已安装本地 BGE 时也会测试语义检索。

# 视频检索回归集

v12 增加了 [RedisJSON 中文问题](redisjson_zh.json)、[PostgreSQL 中文问题](postgres_zh.json) 和[固定检索改写](rewrites.json)。改写仅由中文问题生成，用于离线复测，不参与生产查询。运行 `uv run scripts/benchmark_rag.py` 需要下文两份本地 SRT、逻辑复制讲座的 reference.srt 和 segmented.srt，以及本地 BGE 和 E5 模型。单个数据集可用 `uv run scripts/evaluate.py .videomind/dataset/postgres.srt evaluation/postgres_zh.json --mode hybrid --rewrites evaluation/rewrites.json` 评测。参见[回归对比与复现说明](../docs/reports/rag-v12.md)。

从项目根目录执行。两段英文讲座来自 FOSDEM。仓库仅收录问题及时间区间，视频与字幕保存在本地 .videomind/dataset/。先按项目 README 安装环境及 BGE 模型。

| 文件 | 来源 | 时长 | 字幕 |
|---|---|---:|---|
| redisjson.webm | [RedisJSON, A document DB in Rust](https://archive.fosdem.org/2020/schedule/event/rust_redisjson/) | 40:18 | 本地 faster-whisper tiny，446 段 |
| postgres.webm | [PostgreSQL Performance, 20 Years of Improvements](https://archive.fosdem.org/2025/schedule/event/fosdem-2025-4615-postgresql-performance-20-years-of-improvements/) | 49:25 | 官方 VTT 转 SRT，851 段 |

首次准备数据时在空目录中下载。以下命令从项目根目录运行，使用项目的 Python 环境。RedisJSON 首次转写后，--trace 输出字幕文件路径，将该 SRT 复制为 .videomind/dataset/redisjson.srt。已有同名字幕时会优先使用它。

~~~powershell
New-Item -ItemType Directory -Force .videomind/dataset
curl.exe -fL https://video.fosdem.org/2020/K.3.401/rust_redisjson.webm -o .videomind/dataset/redisjson.webm
curl.exe -fL https://video.fosdem.org/2025/ua2220/fosdem-2025-4615-postgresql-performance-20-years-of-improvements.av1.webm -o .videomind/dataset/postgres.webm
curl.exe -fL https://video.fosdem.org/2025/ua2220/fosdem-2025-4615-postgresql-performance-20-years-of-improvements.vtt -o .videomind/dataset/postgres.vtt
ffmpeg -n -i .videomind/dataset/postgres.vtt .videomind/dataset/postgres.srt
uv run main.py .videomind/dataset/redisjson.webm --trace --retrieval keyword --search "key value store"
~~~

## 运行

~~~powershell
uv run scripts/evaluate.py .videomind/dataset/redisjson.srt evaluation/redisjson.json --repeat 5
uv run scripts/evaluate.py .videomind/dataset/postgres.srt evaluation/postgres.json --repeat 5
~~~

每条记录由 query 和 windows 组成，时间单位为秒。按字幕和讲座主题选定目标区间，未穷举所有正确位置。召回率按每题命中的标注区间占比取平均，字幕与区间有交集算命中。MRR 取前五条结果中首次命中排名的倒数再平均，未命中记零。空区间列表表示负例，单独统计无结果比例。每题只计一次质量分。P95 统计五次重复中全部 25 次检索的耗时，包含查询编码，不含建库和聊天生成。

## v6 本机一次运行

| 字幕 | 检索 | Recall@5 | MRR@5 | 负例返回空 | P95 毫秒 |
|---|---|---:|---:|---:|---:|
| RedisJSON | BM25 | 0.75 | 0.75 | 1/1 | 0.070 |
| RedisJSON | 混合 | 0.75 | 0.75 | 0/1 | 7.722 |
| PostgreSQL | BM25 | 1.00 | 1.00 | 1/1 | 0.090 |
| PostgreSQL | 混合 | 1.00 | 1.00 | 0/1 | 10.445 |

每段视频只有四个正例和一个负例。这些用例用于检查回归，不能推断整体问答准确率。RedisJSON 开场的专名在 tiny 自动字幕中被误转写，两个检索器均未命中指定开场位置。中文 BGE 在两个英文负例上均召回不相关内容。模型或硬件变化可能改变转写分段、排序和时延。

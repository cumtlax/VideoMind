# 视频检索回归集

仓库内的小型样本位于 `agent/tests/fixtures/`。在项目根目录运行 `uv run scripts/evaluate.py agent/tests/fixtures/demo.srt agent/tests/fixtures/demo.json --mode keyword` 即可验证基本检索。

真实视频测试集与历史评测资料共用数据根目录。默认位置为 `E:/VIDEOMIND_DATA`，可在项目根目录的 `.env` 设置 `VIDEOMIND_DATA_DIR`。以下示例使用默认位置。

| 相对数据根目录 | 内容 |
| --- | --- |
| `01_*` 到 `07_*` | 手动整理的真实视频样本，各自包含视频、字幕、音轨和参考记录目录 |
| `evaluation/labels/` | RedisJSON、PostgreSQL、逻辑复制的标注及固定查询改写 |
| `evaluation/dataset/` | 两段 FOSDEM 讲座和字幕 |
| `evaluation/bench5787/` | 逻辑复制讲座、参考字幕、分段转写和历史评测文件 |
| `evaluation/rag12/` | 历史检索结果和复现资料 |

运行 `uv run scripts/benchmark_rag.py` 需要以上标注、讲座字幕、逻辑复制的 reference.srt 和 segmented.srt，以及本地 BGE、E5 和已配置的向量数据库。记忆评测使用独立的 `VIDEOMIND_TEST_DSN`。外部数据不随新代码分发。重新搭建时可从 v23 标签的 evaluation 目录取回 6 份非 demo 的 JSON，放到 labels 中。标注与历史结果见[评测报告](reports/rag-v12.md)。

下表列出两段 FOSDEM 讲座的原始评测条件。

| 文件 | 来源 | 时长 | 字幕 |
|---|---|---:|---|
| redisjson.webm | [RedisJSON, A document DB in Rust](https://archive.fosdem.org/2020/schedule/event/rust_redisjson/) | 40:18 | 本地 faster-whisper tiny，446 段 |
| postgres.webm | [PostgreSQL Performance, 20 Years of Improvements](https://archive.fosdem.org/2025/schedule/event/fosdem-2025-4615-postgresql-performance-20-years-of-improvements/) | 49:25 | 官方 VTT 转 SRT，851 段 |

首次准备数据时在空目录中下载。以下命令从项目根目录运行，使用项目的 Python 环境。RedisJSON 首次转写后，--trace 输出字幕文件路径，将该 SRT 复制为 E:/VIDEOMIND_DATA/evaluation/dataset/redisjson.srt。已有同名字幕时会优先使用它。

~~~powershell
New-Item -ItemType Directory -Force E:/VIDEOMIND_DATA/evaluation/dataset
curl.exe -fL https://video.fosdem.org/2020/K.3.401/rust_redisjson.webm -o E:/VIDEOMIND_DATA/evaluation/dataset/redisjson.webm
curl.exe -fL https://video.fosdem.org/2025/ua2220/fosdem-2025-4615-postgresql-performance-20-years-of-improvements.av1.webm -o E:/VIDEOMIND_DATA/evaluation/dataset/postgres.webm
curl.exe -fL https://video.fosdem.org/2025/ua2220/fosdem-2025-4615-postgresql-performance-20-years-of-improvements.vtt -o E:/VIDEOMIND_DATA/evaluation/dataset/postgres.vtt
ffmpeg -n -i E:/VIDEOMIND_DATA/evaluation/dataset/postgres.vtt E:/VIDEOMIND_DATA/evaluation/dataset/postgres.srt
uv run main.py E:/VIDEOMIND_DATA/evaluation/dataset/redisjson.webm --trace --retrieval keyword --search "key value store"
~~~

## 运行

~~~powershell
uv run scripts/evaluate.py E:/VIDEOMIND_DATA/evaluation/dataset/redisjson.srt E:/VIDEOMIND_DATA/evaluation/labels/redisjson.json --repeat 5
uv run scripts/evaluate.py E:/VIDEOMIND_DATA/evaluation/dataset/postgres.srt E:/VIDEOMIND_DATA/evaluation/labels/postgres.json --repeat 5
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

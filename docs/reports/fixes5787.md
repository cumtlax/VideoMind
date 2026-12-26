# 51 分钟讲座的修复复测

基线为 v7（4e85768），同一段 [FOSDEM 逻辑复制讲座](https://archive.fosdem.org/2025/schedule/event/fosdem-2025-5787-logical-replication-live-session-keep-on-streaming/)。这些修复随 v8 发布。未引入新的 Python 依赖，新增的多语言 E5 与 BGE 共用 ONNX Runtime。E5 权重约 118 MB，分词器约 17 MB，不提交到 Git。

## 链接和语音处理

| 项目 | v7 | 修复后 |
|---|---|---|
| 活动页字幕 | 未发现独立 VTT，选择 1.18 GB MP4，四分钟后由评测者停止 | 取得 486 段 VTT，13.5 秒完成字幕与索引检查（索引命中缓存） |
| 本地整片语音转写 | 单次长波形，约 16 分钟含建库，729 段，存在语言漂移 | 90 秒分段，多处探测 en，4 段触发重试，189.3 秒完成字幕流程，840 段 |
| 相邻四帧冷取 | 4 次区间下载，整题含模型请求 113.4 秒 | 合并为一个区间，媒体取回并抽四帧 41.1 秒，不含模型请求 |

不同次网络条件会影响耗时，以上不是严格性能基准。网页字幕匹配使用唯一同源同名媒体规则，普通平台可读字幕仍优先由 yt-dlp 解析。

ASR 同时改了分段、前文条件、温度、语言探测和重试。因此不能把全部变化单独归因于某一项。原 25–40 分钟的三个 5 分钟窗口，英文词邻域覆盖诊断为 0%；本次分别 90.2%、89.3%、90.1%。仅作异常定位，不是词错误率。官方字幕也可能错误。

## 同一批检索题

用例为 [logical_replication.json](../evaluation.md)，12 个英文主题、12 个对应中文主题和 4 个负例。时间窗按官方字幕标注，未穷举其他正确位置。Recall@5 为每题窗口命中比例再平均，5 次重复用于计时。无语言改写时的对照如下。

| 字幕 | 查询 | v7 混合 Recall@5 | 修复后混合 Recall@5 |
|---|---|---:|---:|
| 官方 486 段 | 英文 | 87.5% | 87.5% |
| 官方 486 段 | 中文 | 8.33% | 25% |
| tiny 自动 | 英文 | 37.5% | 91.67% |
| tiny 自动 | 中文 | 16.67% | 16.67% |

仅替换多语言模型仍有不足。再用同一个聊天模型把 12 条中文查询改写为英文，官方字幕 Recall@5 为 70.83%，新自动字幕为 83.33%。这次改写用了 12 次额外请求，共报告 771 输入、1570 输出 token，不包含生成答案的调用。

两份字幕的 4 个负例，修复后的静态混合检索均返回空（v7 均为 1/4）。E5 的 0.80/0.84 阈值在这批题上调过，不能推广到未见视频。翻译措辞会随模型变化，翻译也不能补足原本不存在的证据。

## 真实模型复测

这些问答使用官方字幕，模型、视频与基线一致，采样变化仍可能影响结果。

| 问题 | v7 | 修复后观察 |
|---|---|---|
| 物理复制是否能只选单张表 | 耗尽工具额度 | 正确引用第 4 分钟证据回答会复制全部内容 |
| 讲座推荐的 Redis 锁及过期秒数 | 工具额度耗尽，运行失败 | 3 次模型请求后明确证据不足 |
| 序列同步与 replica identity 两项 | 第一项整体拒答，第二项正确 | 8 次请求，两个子问题都保留有据结论，删除额外推断 |
| 订阅立即重连 | 正确，3 次请求约 4.07 秒 | 正确，3 次请求约 1.96 秒 |
| 酸面包面粉克数 | 正确拒答 | 正确拒答，4 次请求 |

这五题没有重算原先十题的完整通过率。部分答案来自模型审查，程序再核验引用和数值，无法证明任意语义蕴含都正确。

## 复现

--rewrite 会调用配置的聊天模型并可能计费。字幕可以换成改进后的本地转写字幕。

~~~powershell
python main.py "https://archive.fosdem.org/2025/schedule/event/fosdem-2025-5787-logical-replication-live-session-keep-on-streaming/" --prepare --download-model --trace
python main.py E:/VIDEOMIND_DATA/evaluation/bench5787/lecture.webm --asr-lang en --prepare --trace
python scripts/compare.py E:/VIDEOMIND_DATA/evaluation/bench5787/reference.srt E:/VIDEOMIND_DATA/evaluation/labels/logical_replication.json
python scripts/compare.py E:/VIDEOMIND_DATA/evaluation/bench5787/reference.srt E:/VIDEOMIND_DATA/evaluation/labels/logical_replication.json --rewrite
python -m unittest discover -s agent/tests -t agent -v
~~~

自动化覆盖独立字幕跳过媒体下载、四帧只下载一次、重复工具跳过、收尾拒答、改写计入预算、部分答案保留和分段时轴。原始字幕、改进字幕和媒体留在 .videomind/ 下。

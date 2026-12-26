# v14 增量视频处理实测

## 51 分钟讲座

使用[逻辑复制讲座](https://archive.fosdem.org/2025/schedule/event/fosdem-2025-5787-logical-replication-live-session-keep-on-streaming/) 本地 WebM，媒体时长 3061.573 秒。使用已安装的 faster-whisper tiny、CPU int8、英语参数和 E5 混合检索。使用独立缓存目录和已有模型，冷启动重新转写并重算向量，热启动在同一 Python 进程中重新创建处理对象。首段可检索后立即查询 logical replication，再等待后台结束。

| 实测项目 | 结果 |
| --- | ---: |
| 第一段 90 秒可检索 | 6.532 秒 |
| 第一段字幕数 | 28 |
| 全片 35 段完成，含第一次检索 | 163.182 秒 |
| 完整字幕数 | 845 |
| 最终向量块数 | 1878 |
| 重建处理对象并复用完整缓存 | 1.703 秒 |
| 热启动新增向量 | 0 |

在 [logical_replication.json](../evaluation.md) 的 12 个英文正例上，按原片时间窗计算 Recall@5 为 91.67%，MRR@5 为 0.8083。只统计直接检索的前五条，未计入额外补充的相邻原文。该组样本较小，未测量逐字转写正确率。

以上为一次本机观测。计时从媒体探测开始，不含 Python 进程启动、依赖导入、首次模型下载、场景扫描、平台传输和聊天模型生成。不同阶段与测试、开发任务共享本机资源，未做严格的跨版本测速。

## 增量索引

截取同一讲座的前 205 秒音频做三段检查。7.651 秒时第一段可检索，15.215 秒时全部完成。三段依次新增 61、76、23 个向量，合计 160 个。第二次加载复用 160 个向量。通过旧快照检索期间，后续段的字幕不会进入该次回答。

## 按需解析

只指定 15:00 至 16:30 时，本次载入第 11 段，共 22 条字幕。询问发布和订阅配置时，回答注明当前范围，引用时间从 00:15:00.110 开始。会话结束时已载入的仍为 1/35 段。

另通过本机 HTTP 服务提供 205 秒音频直链，yt-dlp 的元数据未包含时长。ffprobe 获取时长后，真实下载工具、FFmpeg 和 Whisper 对 90 至 180 秒进行处理，识别出 34 条字幕。此测试验证区间和输出，不代表视频平台一定支持分段，也没有证明网络只传输了这些字节。

## 本机复现

将以下路径换成没有配套字幕的教学视频。第一条进入交互模式，出现提示时可输入 /progress 和问题。第二条展示指定范围内的离线检索。第三条只运行增量回归测试。

~~~powershell
.\.venv\Scripts\python.exe main.py E:/VIDEOMIND_DATA/evaluation/bench5787/lecture.webm --asr-lang en --trace
.\.venv\Scripts\python.exe main.py E:/VIDEOMIND_DATA/evaluation/bench5787/lecture.webm --asr-lang en --range 15:00 16:30 --search "database" --trace
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s agent/tests -t agent -p test_incremental.py -v
~~~

上述 WebM 为本地评测数据，未提交到仓库。已存在外部字幕、内嵌字幕或旧的整片转写缓存时会优先复用。

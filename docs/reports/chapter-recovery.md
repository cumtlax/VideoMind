# v11 长视频分章与恢复验证

使用已有的 [FOSDEM 逻辑复制讲座](https://archive.fosdem.org/2025/schedule/event/fosdem-2025-5787-logical-replication-live-session-keep-on-streaming/) 英文字幕，486 段，最后一段结束于 00:50:51 左右。测试从本地 SRT 开始，使用实际聊天模型，未计入媒体下载和转写。

| 操作 | 模型请求 | 观察结果 |
| --- | ---: | --- |
| 首次生成，限制为 2 次 | 2 | 两章已写入缓存，第 3 章提示额度不足 |
| 在新进程中运行 `--chapters --max-calls 8` | 6 | 命中前两章，补完其余六章 |
| 再次运行 `--chapters` | 0 | 全部命中 |
| 运行 `--chapter 5 --evidence` | 0 | 返回第 5 章及对应原始字幕 |
| 自然语言“概括视频内容” | 3 | 选择工具、合并八章、交付结果 |
| 追问“请概括第 5 章” | 2 | 模型传入 chapter=5，复用已生成的摘要 |

这次第五章覆盖 00:26:36 至 00:34:32，主题是逻辑复制冲突，首条依据 S0262 引入冲突处理。测试核对了缓存复用、时间定位和引用，未逐句评价摘要语义，也没有人工标注的标准章节边界。不同模型、提示和字幕会影响结果及请求次数。

另用 [B 站算法课](https://www.bilibili.com/video/BV1bP411c7oJ/) 已有的 245 条本地转写字幕验证中文转场。第一次生成用了 2 次模型请求。第一章讲有序数组两数之和，第二章从 00:07:13 开始讲三数之和。该转场参与过分章规则调试，只用作回归检查。

## 复现

在项目根目录运行下面的命令，将路径换成自己的长视频字幕。第一次使用新资料时，可将调用预算设为 2，模拟提前停止。后续命令会复用缓存。

~~~powershell
$srt = "E:/VIDEOMIND_DATA/evaluation/bench5787/reference.srt"
.\.venv\Scripts\python.exe main.py $srt --prepare --retrieval keyword
.\.venv\Scripts\python.exe main.py $srt --chapters --max-calls 2 --trace
.\.venv\Scripts\python.exe main.py $srt --chapters --trace
.\.venv\Scripts\python.exe main.py $srt --chapter 5 --trace --evidence
~~~

示例 SRT 属于本地评测资料，未包含在仓库中。已缓存的文件再次执行不会重复触发首次生成。

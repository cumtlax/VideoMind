# VideoMind

命令行视频问答。Python 3.12、LangChain 的模型与工具组件、FFmpeg。可直接使用本机已有的 langchain Conda 环境。新环境运行 python -m pip install -r requirements.txt，并确保 ffmpeg 在 PATH 中。

## 本机试用

在 PowerShell 中执行以下命令，前两项在本地运行，无需密钥。

```powershell
cd D:\lax\agent\VideoMind
conda activate langchain
python main.py demo.srt --search "空值缓存"
python main.py demo.mp4 --frame 14
python main.py demo.srt --ask "空值缓存多久？" --trace
python main.py demo.mp4 --vision --trace
```

最后一条进入连续问答，可问“画面中锁的过期时间是多少？”，输入 /exit 退出。随附的 16 秒测试视频没有音轨，配套字幕第 3 秒提到空值缓存 60 秒，第 12 秒开始画面单独展示锁的 TTL 为 30 秒。可对照 .frames 中的截图核实。

## 自己的课程

传入 UTF-8 SRT 或视频路径。视频默认读取同名 .srt，也可以用 --srt 指定其他路径。只有 --frame 单独抽帧时无需字幕。本版没有自动转写。--search 只返回按关键词重合度排序的候选，最多五段。

```powershell
python main.py "D:\课程\Redis.mp4" --srt "D:\字幕\第一课.srt" --vision --trace
```

问答读取系统变量 API_KEY、BASE_URL、MODEL，需要兼容 OpenAI Chat Completions 且支持工具调用的服务。在线请求可能计费，会发送问题、最近两轮对话和工具取得的字幕。开启 --vision 后允许发送按需提取的 JPEG，模型还需支持图片输入。--trace 显示工具名、参数和文本结果。

## 读代码

从 main.py 进入 agent.py 的 ask。模型选择 search_video 搜索、get_transcript 读取附近原文或 get_frames 查看指定秒数。media.py 负责字幕与 FFmpeg。每次提问最多六轮模型请求、八次工具调用、四次抽帧。程序检查引用编号和字幕引文，并从本地补入时间。画面时间为请求的采样位置。引用匹配无法证明回答推理正确。

运行 python -m unittest -v 检查检索、时间边界、无效引用及工具循环。测试拦截模型 HTTP 请求，真实运行 FFmpeg。

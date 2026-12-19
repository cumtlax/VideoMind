# VideoMind v2

轻量命令行视频问答。Python 3.12、LangChain、FFmpeg 和本地 faster-whisper。请确保 ffmpeg 和 ffprobe 都在 PATH 中。

## 本机试用

在项目根目录打开 PowerShell。安装依赖后，预处理、字幕搜索和单独抽帧可在本地运行，无需聊天密钥。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py demo.mp4 --prepare
python main.py demo.srt --search "空值缓存"
python main.py demo.mp4 --frame 14
python main.py demo.srt --ask "空值缓存多久？" --trace
python main.py demo.mp4 --vision --trace
```

最后一条进入连续问答，可问“画面中锁的过期时间是多少？”，输入 /exit 退出。随附的 16 秒测试视频没有音轨，配套字幕第 3 秒提到空值缓存 60 秒，第 12 秒开始画面单独展示锁的 TTL 为 30 秒。可对照 .frames 中的截图核实。

## 自己的课程

直接传入 UTF-8 SRT 或视频路径。视频依次使用 --srt 指定的文件、同名 .srt、首条可转换的内嵌字幕，最后用 FFmpeg 提取第一条音轨并在本地转写。外部字幕格式错误时提示修正。没有字幕和音轨时仍可用 --frame 手动截图。--search 按关键词重合度返回最多五段。

首次转写需要联网下载模型，默认 tiny，可用 --asr-model base 或 small 切换。也可将完整的对应 faster-whisper 模型目录放到 .videomind/models/tiny 等路径。CPU 使用 int8 推理。长视频会临时生成完整 WAV 并加载波形，需预留磁盘和内存。自动字幕可能听错，关键数字请回看原视频。

--prepare 生成字幕、场景时间索引和最多 12 张预览图。--vision 将最多 32 个候选时间提供给模型，按需提取最多 4 张原图。扫描每秒采样两次，比对 64×36 的 RGB 缩略图。连续静态画面合并，小幅变化间隔 30 秒后才保留，短暂画面或细小代码改动可能漏掉。可用 --frame 精确指定秒数复查。

缓存保存在运行目录下的 .videomind/，按视频绝对路径、大小、修改时间区分。转写缓存还区分模型。--refresh 强制重新处理本次需要的阶段。缓存、预览和本地模型已加入 Git 忽略列表。

```powershell
python main.py "D:\课程\Redis.mp4" --prepare
python main.py "D:\课程\Redis.mp4" --vision --trace
```

问答读取系统变量 API_KEY、BASE_URL、MODEL，需要兼容 OpenAI Chat Completions 且支持工具调用的服务。在线请求可能计费，会发送问题、最近两轮对话和工具取得的字幕。开启 --vision 后允许发送按需提取的 JPEG，模型还需支持图片输入。--trace 显示工具名、参数和文本结果。

## 读代码

从 main.py 进入 agent.py 的 ask。模型选择 search_video 搜索、get_transcript 读取附近原文或 get_frames 查看指定秒数。media.py 负责字幕与 FFmpeg。每次提问最多六轮模型请求、八次工具调用、四次抽帧。程序检查引用编号和字幕引文，并从本地补入时间。画面时间为请求的采样位置。引用匹配无法证明回答推理正确。

运行 python -m unittest -v 检查检索、时间边界、无效引用及工具循环。测试拦截模型 HTTP 请求，真实运行 FFmpeg。

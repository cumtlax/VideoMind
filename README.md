# VideoMind v8

通过视频链接、本地视频或字幕提问，返回带时间戳和原文依据的回答。

## 项目结构

~~~text
VideoMind/
├── agent/                  Python Agent 独立项目
│   ├── src/videomind/       模型、工具、检索、记忆与媒体处理
│   ├── tests/              自动化测试
│   ├── pyproject.toml      包与命令行入口
│   └── requirements.txt    Python 依赖
├── frontend/               Vue 前端预留目录
├── backend/                Spring Boot 业务后端预留目录
├── examples/               小型演示视频与字幕
├── evaluation/             检索标注用例与数据来源说明
├── scripts/                评测命令入口
├── docs/                   使用说明、架构与实测报告
├── main.py                 兼容命令行入口
├── requirements.txt        安装本地 Agent 包
├── .videomind/             本地模型、视频、会话和缓存（不提交）
└── .frames/                导出截图（不提交）
~~~

目前实现 Python Agent，前后端目录仅用于后续开发。已有模型、视频和会话保持原路径，统一从仓库根目录运行命令。

## 开始使用

需要 Python 3.12+、FFmpeg 和 ffprobe。第一次安装可使用项目虚拟环境。

~~~powershell
cd D:\lax\agent\VideoMind
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py examples/demo.srt --search "空值缓存"
.\.venv\Scripts\python.exe main.py examples/demo.mp4 --vision --trace
~~~

已经有虚拟环境时，跳过创建步骤，重新执行依赖安装即可更新本地包。你的 Windows 系统变量 API_KEY、BASE_URL、MODEL 可以直接使用，修改系统变量后需重新打开终端。

示例字幕第 3 秒描述空值缓存 60 秒，视频第 12 秒开始显示锁的 TTL 为 30 秒。开启视觉后可问“画面中锁的过期时间是多少”。输入 /exit 退出，--trace 显示工具、检索和用量。

也可以运行 python -m videomind，参数与 main.py 相同。依赖安装后提供 videomind 命令。问答读取系统变量 API_KEY、BASE_URL、MODEL，真实请求可能计费，视觉问答需要模型支持图片。纯字幕搜索无需聊天密钥。

~~~powershell
.\.venv\Scripts\python.exe -m videomind "视频链接" --prepare --trace
.\.venv\Scripts\python.exe -m videomind "视频链接" --session course --vision --trace
~~~

没有配套字幕的本地视频会自动尝试转写。首次使用 Whisper 模型需要联网下载。语义检索模型需显式使用 --download-model 安装，缺少模型时 auto 可使用关键词检索。

~~~powershell
.\.venv\Scripts\python.exe main.py examples/demo.mp4 --prepare --download-model --trace
.\.venv\Scripts\python.exe main.py "D:\课程\Redis.mp4" --session redis --strategy deep --vision --trace
.\.venv\Scripts\python.exe main.py "视频链接" --prepare --download-model --trace
~~~

YouTube 等平台可能要求登录。可用 --cookies 指定自己导出的 Netscape 格式 Cookie 文件。当前网络环境的公开 YouTube 链接曾触发登录验证，不能保证所有链接都能直接获取。前后端目前是预留目录，运行项目使用上述命令行即可。

## 验证与评测

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s agent/tests -t agent -v
.\.venv\Scripts\python.exe scripts/evaluate.py examples/demo.srt evaluation/demo.json
~~~

## 文档

- [完整使用说明](docs/usage.md)
- [目录与调用关系](docs/architecture.md)
- [真实长视频修复复测](docs/reports/fixes5787.md)
- [数据来源与检索基线](evaluation/README.md)
- [Python 项目说明](agent/README.md)

技术栈由 Python、LangChain、FFmpeg、yt-dlp、faster-whisper、ONNX Runtime、NumPy 和 SQLite 组成。语义检索按字幕语言选择本地 BGE 或 E5，详细边界与成本见使用说明。

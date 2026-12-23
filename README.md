# VideoMind

VideoMind 是一个面向长视频的 AI 学习助手。输入本地视频路径或在线视频链接，就能在命令行里边看边问，按时间点回看讲解。

## 项目功能

- **视频问答**：概括全片、按章节总结，回答时提供字幕原文和时间点。
- **长视频处理**：优先使用已有字幕，缺少字幕时将音频分段发送到百炼转写，支持边处理边提问或只分析指定时段。
- **学习记忆**：保存命名会话的问答、偏好和学习进度，方便下次继续。
- **交互演示**：生成可在浏览器中操作的 HTML 教学页面，逐步演示双指针、二分查找等算法。

## 技术栈

| 模块 | 技术 |
| --- | --- |
| Agent 与工具调用 | Python 3.12、uv、LangChain、兼容 OpenAI 的模型接口 |
| 视频解析与转写 | yt-dlp、FFmpeg、阿里云百炼 Fun-ASR |
| 混合检索（RAG） | BM25、BGE / E5、RRF 排序融合 |
| 数据与向量存储 | PostgreSQL、pgvector |
| 交互演示 | HTML、CSS、JavaScript |

## 如何使用 Agent

安装 [uv](https://docs.astral.sh/uv/) 和 FFmpeg 后，在项目根目录执行以下命令。uv 会自动准备 Python 3.12 和项目依赖。

```powershell
uv sync --locked
```

配置[数据库](docs/guide.md#记忆与上下文)，复制 [.env.example](.env.example) 为 `.env` 并填写问答密钥和北京地域的 `DASHSCOPE_API_KEY` 后，运行以下命令。下次使用相同的会话名即可继续学习。

```powershell
uv run main.py --session study
```

选择 `1` 输入本地视频路径，或选择 `2` 粘贴视频链接。资料就绪后直接提问，Agent 会根据问题选择工具。

以双指针算法课为例，你可以这样追问。

> 这节课主要讲了什么？
>
> 为什么两数之和偏大时，要把右指针往左移？
>
> 用数组 [2, 3, 4, 6, 8] 动态演示这个算法，目标值是 9。

提问时输入 `/` 打开命令菜单，继续输入筛选，用 `↑↓` 选择、`Tab` 补全、`Enter` 确认、`Esc` 取消。输入 `/exit` 退出。更多示例见[详细使用指南](docs/guide.md)。开发者可查看[项目架构](docs/architecture.md)。

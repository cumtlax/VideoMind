# VideoMind

VideoMind 是一个面向长视频的 AI 学习助手。输入本地视频路径或在线视频链接，就能在命令行里边看边问，按时间点回看讲解。

## 项目功能

- **视频问答**：概括全片、按章节总结，按需查看字幕原文和时间点。
- **长视频处理**：优先使用已有字幕，缺少字幕时将音频分段发送到百炼转写，支持边处理边提问或只分析指定时段。
- **学习记忆**：一个会话可以切换、对比多个视频，分别保存学习进度。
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
uv run main.py
```

启动后直接对话，问候和自然语言操作也会调用模型。用 `--trace` 查看工具选择和用量。路径有空格时请加引号。可以按下面的顺序试用。

> 帮我分析这个视频 examples/demo.mp4
>
> 为什么要缓存空值？
>
> 再看看这个视频 https://www.bilibili.com/video/BV1bP411c7oJ/
>
> 对比这两个视频
>
> 回到上一个视频

输入 `/videos` 查看列表，`/switch 2` 切换视频。在同一命名会话中重启后，输入“继续学习”从上次讲解的位置接着学。

提问时输入 `/` 打开命令菜单，继续输入筛选，用 `↑↓` 选择、`Tab` 补全、`Enter` 确认、`Esc` 取消。输入 `/exit` 退出。更多示例见[详细使用指南](docs/guide.md)。开发者可查看[项目架构](docs/architecture.md)。

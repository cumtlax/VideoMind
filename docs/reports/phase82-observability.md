# 阶段 8.2 · 统一日志与 Trace ID

> **历史报告（非当前状态）**：本文记录当时版本的实验、压测或审计结果，模型、提示词、限额与模块结构后续均有变动，数字与结论仅作历史基线。

VideoMind 现在为每个 HTTP 请求生成一个 32 位十六进制 Trace ID。客户端也可以通过 X-Trace-ID 提供合法的非零编号。响应头、SSE 最终结果和错误事件会返回该编号。前端发送一次“视频文件 + 问题”时，上传和提问共用同一个编号。

## 覆盖范围

| 环节 | 事件 |
|---|---|
| FastAPI | http、video.submit、queue.publish、sse.answer、chat |
| Worker | worker.process、transcribe、asr、vision、embedding、index |
| Agent | context.build、model、retrieval、tool |
| 后台续答 | reply.resume，会恢复原始问题的 Trace ID |
| 模型字段 | 阶段、模型名、耗时、队列等待、输入和输出 Token、缓存 Token |
| 视频任务字段 | task_id、video_id、分段号、完成数量、索引数量、重试秒数 |

JSON 日志只允许输出白名单字段。问题文本、用户名、密码、令牌、字幕、工具参数、原始模型回答和视频文件名不会写入结构化运行日志。

## 查看一次调用链

容器部署默认启用 VIDEOMIND_TRACE_LOGS=1。先从浏览器响应头、SSE 结果或前端聊天记录中取得 Trace ID，然后执行：

~~~powershell
uv run --locked python -m scripts.trace_report 2c6c982666030d2c2582e93ccd11133a --project videomind-stack
~~~

输出会按相对起点展示服务、事件、状态、耗时、排队时间和模型 Token。脚本默认读取 Compose 的 API 和 Worker 日志。也可以读取保存的 JSON Lines 日志：

~~~powershell
docker compose -f compose.stack.yaml logs --no-log-prefix --no-color api worker | uv run --locked python -m scripts.trace_report 2c6c982666030d2c2582e93ccd11133a --file -
~~~

日志保留由 Compose 的 json-file 配置控制，单个日志文件最多 20 MB，最多保留 5 个文件。生产环境应将 stdout 交给宿主机日志系统或集中式日志采集器。

## 字段说明

- trace_id 表示一次用户请求或后台续答任务
- span_id 表示一个处理阶段
- parent_span_id 表示调用层级
- elapsed_ms 是该阶段耗时，嵌套阶段不能相加计算总耗时
- queue_ms 是等待模型、ASR 或视觉并发名额的时间
- input_tokens、output_tokens 和 cached_tokens 仅在供应商返回用量时出现
- status=waiting 表示视频资料未覆盖，问题进入待答流程
- status=error 表示该阶段失败，错误类型只输出异常类名

## 本次验证

- Agent 测试 271 项通过
- FastAPI 测试 43 项通过
- 前端测试 9 项通过
- 真实容器链路通过，包含视频上传、Worker 转写、pgvector 建索引、SSE 问答、后台续答和第二轮追问
- 同一 Trace ID 在 API、Worker 和自动续答日志中保持一致
- 容器重建后的原有数据仍然保持不变

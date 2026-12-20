# 目录与调用关系

frontend/ 预留 Vue 页面，backend/ 预留 Spring Boot 业务接口，agent/ 为独立 Python 项目，目前只实现 Agent。

Agent 主链路从 videomind.cli 进入，调用 online/prepare 取得字幕和画面，retrieval/embedding 检索原文，agent/review 负责规划执行和审查，memory/runtime 负责会话、断点和用量。evaluate 提供独立检索评测。

应用入口负责输入、输出和参数。核心 ask 函数可以被后续服务适配层调用，当前不添加 HTTP 服务。根目录 main.py 仅作兼容入口。

examples/ 保存小型演示素材，evaluation/ 保存评测标注，scripts/ 保存可执行评测入口，docs/reports/ 保存实测报告。大型视频、模型、SQLite 会话和本地中间结果继续放在根目录 .videomind/，截图保存在 .frames/，均被 Git 忽略。启动目录仍决定这些运行数据的位置，因此统一从仓库根目录启动。

现有 53 项测试覆盖字幕、检索、工具循环、记忆、恢复、链接和语音分段等功能。新增能力时按职责扩展现有模块，出现实际复杂度后再拆分子包。

演示素材从根目录移到了 examples/，其绝对路径发生变化，因此演示文件会形成新的会话范围。现有 SQLite 和缓存未删除，其他原位置的视频不受影响。旧的根目录 test_*.py 已移到 agent/tests/，请使用文档中的 discover 命令，避免默认发现跳过测试。

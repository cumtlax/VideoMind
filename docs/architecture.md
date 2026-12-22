# 目录与调用关系

交互教学由 videomind.demo 从明确的算法名称或字幕生成演示数据。templates/ 下的 algorithm.js 生成可回放状态，player.js 负责交互和练习，demo.html 与 demo.css 负责结构和布局。导出时脚本和样式全部内联，模型输出仅作为数据，页面通过 textContent 填入文本。

frontend/ 预留 Vue 页面，backend/ 预留 Spring Boot 业务接口，agent/ 为独立 Python 项目，目前只实现 Agent。

Agent 主链路从 videomind.cli 进入，调用 online/prepare 取得字幕和画面，retrieval/embedding 检索原文，agent/review 负责规划执行和审查，memory/runtime 负责会话、断点和用量。evaluate 提供独立检索评测。

Agent 的工具包括 search_video、get_transcript、summarize_video、create_demo，以及开启视觉后的 get_frames。概括和动态演示由模型在工具调用循环中选择，原来的关键词分流已移除。summarize_video 复用 overview.py 的全片分批概括和引用校验，create_demo 复用 demo.py 的演示生成。两者将结果以本轮 R 编号返回模型，模型可继续检索、概括或生成演示。最终通过 results 数组选择交付结果，程序校验编号并填入原始短摘要和真实文件路径，未知编号会被拒绝。内部模型请求与工具选择、最终交付共用调用预算。CLI 的 /demo 会送入 Agent，单独运行无视频参数的 --demo 已知算法主题仍可离线使用。

应用入口负责输入、输出和参数。核心 ask 函数可以被后续服务适配层调用，当前不添加 HTTP 服务。根目录 main.py 仅作兼容入口。

examples/ 保存小型演示素材，evaluation/ 保存评测标注，scripts/ 保存可执行评测入口，docs/reports/ 保存实测报告。大型视频、模型、SQLite 会话和本地中间结果继续放在根目录 .videomind/，截图保存在 .frames/，均被 Git 忽略。启动目录仍决定这些运行数据的位置，因此统一从仓库根目录启动。

自动化测试覆盖字幕、检索、工具循环、记忆、恢复、链接、语音分段和全片概述等功能。全片概述在 overview.py 中按字幕时间顺序构建批次，各层合并只允许引用当前分组中的原始编号。问答和概述共用 evidence.py 校验引文。review.py 检查明确要求的交付物，执行循环可提示模型补全遗漏的任务。纯画面问题仅向模型提供检索、时间段读取和抽帧工具。新增能力时按职责扩展现有模块，出现实际复杂度后再拆分子包。

演示素材从根目录移到了 examples/，其绝对路径发生变化，因此演示文件会形成新的会话范围。现有 SQLite 和缓存未删除，其他原位置的视频不受影响。旧的根目录 test_*.py 已移到 agent/tests/，请使用文档中的 discover 命令，避免默认发现跳过测试。

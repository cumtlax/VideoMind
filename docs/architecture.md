# 目录与调用关系

交互教学由 videomind.demo 从明确的算法名称或字幕生成演示数据。templates/ 下的 algorithm.js 生成可回放状态，player.js 负责交互和练习，demo.html 与 demo.css 负责结构和布局。导出时脚本和样式全部内联，模型输出仅作为数据，页面通过 textContent 填入文本。

frontend/ 预留 Vue 页面，backend/ 预留 Spring Boot 业务接口，agent/ 为独立 Python 项目，目前只实现 Agent。

Agent 主链路从 videomind.cli 进入，调用 online/prepare 取得字幕和画面，retrieval/embedding 检索原文，agent/review 负责规划执行和审查，memory/runtime 负责会话、断点和用量。evaluate 提供独立检索评测。

Agent 的工具包括 search_video、get_transcript、summarize_video、create_demo，以及开启视觉后的 get_frames。概括和动态演示由模型在工具调用循环中选择，原来的关键词分流已移除。summarize_video 复用 overview.py 的全片分批概括和引用校验，create_demo 复用 demo.py 的演示生成。两者将结果以本轮 R 编号返回模型，模型可继续检索、概括或生成演示。最终通过 results 数组选择交付结果，程序校验编号并填入原始短摘要和真实文件路径，未知编号会被拒绝。内部模型请求与工具选择、最终交付共用调用预算。CLI 的 /demo 会送入 Agent，单独运行无视频参数的 --demo 已知算法主题仍可离线使用。

应用入口负责输入、输出和参数。核心 ask 函数可以被后续服务适配层调用，当前不添加 HTTP 服务。根目录 main.py 仅作兼容入口。

learning.py 从用户明确自述中提取偏好与学习进度，并为离开最近两轮的问答选取一句相关原文作为摘录。SQLite 的 extracts 和 extract_terms 保存摘录及倒排索引，指向原始 turns 编号。第一次打开旧会话时自动补建，后续随问答提交递增更新。profiles 仅保存用户主动设置的同名跨视频偏好。

memory.py 先按字符和 token 两种上限选择历史。context.py 再为完整请求计算输入量、消除重复字幕并按优先级压缩。执行模型调用时记录实际输入，evidence.py 将可引用的字幕行和图片限定在本轮已送达的集合内。旧问答和摘要只能提供背景。

检索与章节模块共用 tokenization.py 的分词和 chapters.py 的边界算法。Retriever.search 返回按相关性排序的原始字幕，Retriever.expand 为 Agent 补充相邻依据。初次检索、深度预检索和审查后的补查共用同一条检索路径。模型可用 search_video 的 chapter 参数限定章节。历史只用于理解指代，引用仍需匹配本轮返回的字幕原文。检索评测只统计直接命中。

CLI 为每次打开的视频创建一个 ChapterBook，首次访问章节时才计算边界。Python 集成可通过 `ask(..., book=ChapterBook(cues))` 开启相同的跨会话复用。自然语言请求由模型选择 summarize_video 的全片、目录或单章模式。显式章节命令直接访问 ChapterBook，全部命中时无需初始化聊天客户端。

章节与模型输入批次独立。chapters.py 用前后各最多 8 条字幕的词频余弦相似度估计主题变化，同时考虑停顿、转场语、句末和时长。以约 6 分半为目标，在通常 3 至 9 分钟的窗口内挑选边界，尽量避免过短的尾章。稀疏字幕和长时间无语音时只能在已有字幕间切分。

各章调用 overview.py 提炼标题、要点和证据，跨章汇总只允许引用已通过校验的编号。每个缓存文件以该章字幕编号、时间、原文、模型、服务地址和提示版本计算摘要作为文件名。写入先经过临时文件再原子替换。读取时校验编号和引文，回看链接按当前视频重建。跨会话共享的章节生成过程不接收对话历史或用户问题。最终全片回答可使用历史和本轮请求。

examples/ 保存小型演示素材，evaluation/ 保存评测标注，scripts/ 保存可执行评测入口，docs/reports/ 保存实测报告。大型视频、模型、SQLite 会话和本地中间结果继续放在根目录 .videomind/，截图保存在 .frames/，均被 Git 忽略。启动目录仍决定这些运行数据的位置，因此统一从仓库根目录启动。

自动化测试覆盖字幕、检索、工具循环、记忆、恢复、链接、语音分段和全片概述等功能。全片概述在 overview.py 中按字幕时间顺序构建批次，各层合并只允许引用当前分组中的原始编号。问答和概述共用 evidence.py 校验引文。review.py 检查明确要求的交付物，执行循环可提示模型补全遗漏的任务。纯画面问题仅向模型提供检索、时间段读取和抽帧工具。新增能力时按职责扩展现有模块，出现实际复杂度后再拆分子包。

演示素材从根目录移到了 examples/，其绝对路径发生变化，因此演示文件会形成新的会话范围。现有 SQLite 和缓存未删除，其他原位置的视频不受影响。旧的根目录 test_*.py 已移到 agent/tests/，请使用文档中的 discover 命令，避免默认发现跳过测试。

"""仅在当前会话和当前任务内取证。模型不能指定来源路径或输出路径。"""

from __future__ import annotations

import json
from concurrent.futures import Future
from dataclasses import replace
from threading import Lock
from typing import Literal

from langchain_core.tools import tool
from pydantic import StrictInt

from videomind.context.session import (
    ToolContext,
    VideoNotice,
    duration_answer,
    duration_difference,
    duration_extremes,
    public_progress,
)
from videomind.core.constraints import limits_for
from videomind.generation.overview import (
    SummaryValidationError,
    recover_events,
    recover_summary,
    reviewed_summary,
    summary_history,
)
from videomind.learning.examples import build_draft, extract_candidate
from videomind.learning.state import control_command, create_note_draft, read_state
from videomind.runtime.model import MeteredModel
from videomind.storage.repositories import (
    SegmentRepository,
    TaskRepository,
)
from videomind.utils import english
from videomind.video.media import Cue
from videomind.workflow.analyzer import ScreenText, frame_evidence, visual_timeline
from videomind.workflow.tasks import submit


class FrameMemo:
    """同轮相同任务和时间只提取一次。并发请求只等待已有作业，失败可重试。"""

    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def completed(self, row):
        with self.lock:
            return {
                t for (vid, task, t), job in self.jobs.items()
                if (vid, task) == (row.id, row.task_id) and job.done() and job.result()
            }

    def read(self, row, times):
        fresh = []
        jobs = {}
        with self.lock:
            for t in times:
                key = (row.id, row.task_id, t)
                if key not in self.jobs:
                    self.jobs[key] = Future()
                    fresh.append(t)
                jobs[t] = self.jobs[key]
        if fresh:
            try:
                frames = frame_evidence(row, fresh)
                for t, text in frames:
                    if t in fresh and not jobs[t].done():
                        jobs[t].set_result(text)
            finally:
                with self.lock:
                    for t in fresh:
                        if not jobs[t].done():
                            self.jobs.pop((row.id, row.task_id, t))
                            jobs[t].set_result(None)
        return [(t, job.result()) for t, job in jobs.items() if job.result()]


def build_tools(ctx: ToolContext):
    @tool
    def load_video(
        action: Literal["open", "list", "switch", "status", "duration"] = "list",
        video_id: str = "",
        finish: bool = False,
        seconds: float | None = None,
        compare_to: str = "",
    ) -> str:
        """打开本轮用户给定来源、列出视频、切换或查询。video_id 可填编号、UUID 或唯一标题。只问会话视频清单、数量、已解析哪些视频时用 list 且 finish=true。只要求切换或查进度也设 finish=true。
        duration 查时长，用 video_id 和 compare_to 指定两段视频直接计算时长差，video_id="all" 查全部并计算最长与最短差值，seconds 指定要检查是否越界的时间点（秒）。"""
        if action == "duration":
            ctx.operation = _duration(ctx, video_id, compare_to, seconds)
            return ctx.operation
        if action == "list":
            ctx.operation = ctx.video_list_answer()
            return ctx.operation
        if action == "open":
            if not ctx.source:
                raise ValueError("仅能打开本轮用户提供的来源")
            if ctx.opened:
                return ctx.opened
            ctx.current_video_id, ctx.opened = submit(ctx.conversation_id, ctx.source)
            row = ctx.select()
            return f"{ctx.opened}。{public_progress(row)}"
        row = ctx.select(video_id)
        if action == "switch":
            if ctx.pinned is not None:
                raise ValueError("续答不能切换用户的当前视频")
            if not ctx.subtask:
                TaskRepository().select_video(ctx.conversation_id, row.id)
            ctx.current_video_id = row.id
            ctx.operation = f"已切换到 {row.title}。"
        else:
            ctx.operation = public_progress(row)
        return ctx.operation

    @tool
    def search_video(
        query: str,
        video_ids: list[str] | None = None,
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
        locate: bool = False,
    ) -> str:
        """逐视频混合检索，可选毫秒区间和资料类型。video_ids 用会话编号字符串，省略为当前视频。查起点用 locate=true，query 合并同片各主题，按时间返回字幕。"""
        if not query.strip():
            raise ValueError("需要非空关键词")
        targets = [ctx.select(key) for key in dict.fromkeys(video_ids or [""])]
        return ctx.read_many(targets, query.strip(), start_ms, end_ms, segment_type, locate=locate)

    @tool
    def get_video_content(
        video_id: str = "",
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
    ) -> str:
        """仅用于局部问答，读取指定区间原文和时间。全片概括直接调用 create_output。资料类型可选 SUBTITLE、ASR、OCR、FRAME_DESCRIPTION、VIDEO_METADATA。"""
        row = ctx.select(video_id)
        prefix = f"{row.source_type} | " if segment_type == "VIDEO_METADATA" else ""
        return prefix + ctx.read(row, "", start_ms, end_ms, segment_type)

    @tool
    def get_frames(timestamps: list[float], video_id: str = "", neighbors: bool = False) -> str:
        """按原片秒数抽取画面发给视觉模型。同屏多目标或转场可用 neighbors=true 自动补相邻帧。单帧优先取指定时间。"""
        row = ctx.select(video_id)
        times = ctx.prepare_frames(row, timestamps, neighbors=neighbors)
        ctx.touched.add(row.id)
        ctx.frames_left -= len(set(times) - ctx.completed_frames(row))
        details = []
        observations = ctx.frame_memo.read(row, times) if ctx.frame_memo else frame_evidence(row, times)
        observations = list(observations)
        for t, text in observations:
            only_text = isinstance(text, ScreenText)
            ref = f"S{len(ctx.seen) + 1:04}" if only_text else f"F{len(ctx.seen) + 1}"
            ctx.seen[ref] = Cue(ref, t, t, text)
            ctx.record(row, ref, "OCR" if only_text else "FRAME", round(t * 1000), round(t * 1000))
            if only_text:
                details.append("画面描述不可用，仅识别到屏幕文字。只能引用以下 OCR 文字，不推断动作和外观。")
            details.extend([f"视频 {row.id}", ctx.seen[ref].render()])
        if not details:
            raise VideoNotice("未取得指定时间的画面，请检查视频来源或更换时间点。")
        if len(observations) < len(times):
            details.append("部分采样未返回。仅描述成功获取的时刻，不推断其余时刻。")
        return "\n".join(details)

    @tool
    def create_output(
        type: Literal["summary"] = "summary",
        video_id: str = "",
        partial: bool = False,
        compact: bool = False,
        focus: str = "",
    ) -> str:
        """summary 自动读取全片字幕、转写及无人声区间的画面资料，按用户的范围、格式和引用要求汇总并复核。多视频分别概括时 focus 仅填当前视频的主题或格式要求，不能重复其他视频的问题。无需提前读取字幕。要求一句话、限定字数或仅正文时 compact=true，隐藏标题和时间点。partial 仅用于明确要求总结已解析部分。"""
        return _summarize(ctx, video_id, partial, compact, focus)

    reads = [load_video, search_video, get_video_content, get_frames]
    if not ctx.learning:
        return [*reads, create_output]

    @tool
    def extract_example(
        algorithm: Literal["binary_search", "permutations"],
        variant: str,
        nums: list[StrictInt] | None = None,
        target: StrictInt | None = None,
        source_ids: list[str] | None = None,
        user_input: bool = False,
        concept_only: bool = False,
    ) -> str:
        """核验算法案例候选并登记本轮 candidate_id。algorithm 取 binary_search 或 permutations；
        variant：二分取 closed（闭区间）/ half_open（左闭右开），全排列取 used_array。
        nums 为整数数组（二分需非降序，0-64 个；全排列 1-5 个互异整数）；二分必须给整数 target。
        source_ids 填本轮可见的 S/F 编号，工具会核对数值确实出现在引文中；用户本轮给出或修改的数值设 user_input=true；
        视频只证明思路、不能逐行还原原实现时设 concept_only=true。缺数值时返回 needs_input，请按提示补读或向用户提问，不要猜。"""
        return extract_candidate(
            ctx,
            algorithm=algorithm,
            variant=variant,
            nums=nums,
            target=target,
            source_ids=source_ids,
            user_input=user_input,
            concept_only=concept_only,
        )

    @tool
    def create_visualization(candidate_id: str) -> str:
        """只用本轮 extract_example 已核实的 candidate_id 生成可回放演示。"""
        if any(d["type"] == "visualization" for d in ctx.learning_drafts):
            return json.dumps({"status": "created", "duplicate": True})
        built = build_draft(ctx, candidate_id)
        draft = built["draft"]
        ctx.learning_drafts.append(draft)
        for note in ctx.learning_drafts:
            if note["type"] == "note":
                note["references"].append({"type": "visualization", "visualization_id": draft["id"], "revision": 1})
        return json.dumps(built["summary"], ensure_ascii=False)

    @tool
    def get_execution_state(step: int | None = None, visualization_id: str = "") -> str:
        """只读读取演示在指定步骤（该步执行后）的状态：事件、代码行、变量、栈、递归树活动节点与上一帧差异。
        默认读取用户提问瞬间冻结的步骤；步骤范围 0 到 total_steps，第 0 帧为初始状态。只读状态不算抽帧，不改变播放。"""
        return read_state(ctx, step, visualization_id)

    @tool
    def control_visualization(event: str, occurrence: int = 1, visualization_id: str = "") -> str:
        """仅当用户明确要求定位/回到某个演示事件时调用：event 用帧事件名（如 pop_path、release_used、
        compare、move_left、found、save_copy），occurrence 为从 1 开始的出现序号。返回定位指令，由页面决定是否自动执行；
        没有匹配事件时如实说明，不盲目跳到首帧。"""
        return control_command(ctx, event, occurrence, visualization_id)

    @tool
    def create_notes(title: str = "", content: str = "", video_id: str = "") -> str:
        """创建学习笔记（Markdown）。content 为完整笔记正文，至少包含思路、案例、关键步骤与代码来源、复杂度与假设、易错点；
        视频案例与用户自定案例要分开标注，缺失或未核实的项写明。引用与关联演示由服务端按本轮案例和演示自动附加。"""
        return json.dumps(create_note_draft(ctx, title=title, content=content, video_id=video_id), ensure_ascii=False)

    return [*reads, extract_example, create_visualization, get_execution_state,
            control_visualization, create_notes]


def _duration(ctx, video_id, compare_to, seconds):
    rows = ctx.videos() if video_id == "all" else [ctx.select(video_id)]
    if compare_to and video_id != "all":
        rows.append(ctx.select(compare_to))
    if not rows:
        return ctx.video_list_answer()
    en = english(ctx.question)
    lines = [duration_answer(ctx.check_target(row), seconds, en=en) for row in rows]
    if seconds is None and len(rows) == 2:
        delta = duration_difference(*rows, en=en)
        if compare_to:
            return delta
        lines.append(delta)
    elif seconds is None and len(rows) > 2:
        lines.append(duration_extremes(rows, en=en))
    return "\n".join(filter(None, lines))


def channel_summary(ctx, row):
    """仅报告索引中实际存在的通道；零散转写和画面均不能证明音轨内容。"""
    ctx.prepare_output(row, False)
    rows = SegmentRepository().evidence(ctx.conversation_id, row.task_id)
    if not rows:
        return None
    speech = [r for r in rows if r[1] == "ASR"]
    subtitles = [r for r in rows if r[1] == "SUBTITLE"]
    screens = [r for r in rows if r[1] == "OCR"]
    frames = [r for r in rows if r[1] == "FRAME_DESCRIPTION"]
    if ctx.select(str(row.id)).task_id != row.task_id:
        raise ValueError("视频任务已变更，请重新取证")
    ctx.touched.add(row.id)
    picks = (speech[:1] + speech[-1:] if len(speech) > 1 else speech) + subtitles[:1] + screens[:1] + frames[:1]
    for sid, kind, a, b, _ in picks:
        key = f"R{len(ctx.refs) + 1}"
        ctx.record(row, key, kind, a, b, sid)
        ctx.output_keys.add(key)
    seconds = sum(max(0, r[3] - r[2]) for r in speech) / 1000
    if english(ctx.question):
        speech_line = (f"- **Speech**: {len(speech)} automatic transcript segments "
                       f"(about {seconds:.0f}s in total), this alone does not confirm narration."
                       if speech else "- **Speech**: no automatic transcript; no verifiable narration found.")
        subtitle_line = ((f"- **Subtitles**: {len(subtitles)} separate subtitle entries in this index."
                          if subtitles else "- **Subtitles**: No separate subtitle entries in this index. ")
                         + ("Screen text does not establish spoken words." if screens and not subtitles
                            else "Screen text alone does not establish spoken words."))
        return (speech_line + "\n" + subtitle_line +
                "\n- **Ambient sound**: The available frame descriptions do not identify audio.")
    if speech:
        speech_line = (f"- **口述**：索引中有 {len(speech)} 条自动转写（累计约 {seconds:.0f} 秒），"
                       "这些统计仅表示识别时长，无法据此确认是否有人讲解。")
    else:
        speech_line = "- **口述**：索引中没有自动转写，未识别到可核实的口述内容。"
    if subtitles:
        subtitle_line = f"- **字幕**：索引中有 {len(subtitles)} 条独立字幕记录。"
    else:
        subtitle_line = ("- **字幕**：索引中没有独立字幕记录。"
                         + ("画面识别到文字，但不能据此认定是对白字幕。" if screens else "不能排除画面内嵌字幕。"))
    return (speech_line + "\n" + subtitle_line +
            "\n- **环境声**：现有资料没有直接的声音分类结果，不能从画面推断具体声音。")


def _summarize(ctx, video_id, partial, compact, focus):
    row = ctx.select(video_id)
    ctx.touched.add(row.id)
    ctx.prepare_output(row, partial)
    records = SegmentRepository().transcript(ctx.conversation_id, row.task_id, include_visual=True)
    if not records:
        return "暂无可用字幕、转写或画面资料，无法生成。"
    labels = {"FRAME_DESCRIPTION": "【画面推断】", "OCR": "【画面文字】"}
    cues = [
        Cue(f"S{i:04}", a / 1000, b / 1000, labels.get(kind, "") + text)
        for i, (_, kind, a, b, text) in enumerate(records, 1)
    ]
    request = ctx.question
    keyframes = visual_timeline(records, row.duration_ms)
    if keyframes:
        request += ("\nSeparate sampled visual observations from inferences. Never infer audio from frames."
                    if english(request) else "\n本片以采样画面为主，可能夹杂零散转写，不能仅凭短字幕认定有人持续讲解。按开头、中段、结尾提取不同操作，逐项注明画面观察或推测。"
                    "只列主要操作，不猜测重量、材料、用途、人物身份、声音或未观察到的过程。")
    limits = limits_for(ctx,ctx.question)
    if limits.points or limits.items:
        compact = False
    elif limits.single or limits.chars:
        compact = True
    if ctx.summary_slots:
        # 子任务只接收本片资料和本片约束，跨片顺序与标题由调用方统一编排。
        request = (
            "Summarize only this video in English. Do not discuss other videos or available sources."
            if english(ctx.question)
            else "只概括当前这部视频的核心内容。直接给出内容，不要讨论资料数量、其他视频或视频编号。"
        )
        if compact:
            request += (
                " Only state the main topic in one short sentence, at most 30 words."
                if english(ctx.question)
                else "用一句不超过60字的话只概括本片主线，省略所有数字、广告、背景及次要细节。选取能直接证明主线的不同阶段的资料。"
            )
        if focus.strip():
            request += " " + focus.strip()[:250]
    if row.error_message and "语音识别失败" in row.error_message:
        request += "\n以下区间语音未核实，不能推断原话或据此断言没有人声：" + row.error_message
    # 时间线先逐项提取，超长输入或复核不通过再走原有分批汇总路径。
    summary = None
    if ctx.ordered_summary or (keyframes and not ctx.summary_slots and not compact and not limits.items):
        try:
            # 画面主导的视频按时间均匀选取代表帧，防止前段密集采样耗尽全部条目。
            material = cues
            if keyframes:
                ids = {r[0] for r in keyframes}
                material = [cue for cue, record in zip(cues, records, strict=True) if record[0] in ids]
            summary = recover_summary(ctx.model, material, request, ordered=True)
            if keyframes and row.duration_ms and not (compact or limits.items or limits.points):
                by_key = {cue.id:cue.start for cue in material}
                times = [by_key[source["id"]] for c in summary.claims for source in c["sources"]]
                # 不把只覆盖局部的取样展示成完整操作流程。
                if times and (min(times)*1000 > row.duration_ms/3 or max(times)*1000 < row.duration_ms*2/3):
                    label = "Partial visual timeline" if english(request) else "仅覆盖部分画面的操作时间线"
                    summary = replace(summary, markdown=f"**{label}**\n\n{summary.markdown}")
        except SummaryValidationError:
            if isinstance(ctx.model, MeteredModel) and not compact and not (limits.items or limits.points):
                try:
                    summary = recover_events(ctx.model, cues, request)
                except SummaryValidationError:
                    pass
            request += ("\nList only verified events in order." if english(request) else
                        "\n按时间顺序逐项列出已发生的事实，排除仅有计划的项目。")
    if summary is None:
        try:
            summary = reviewed_summary(
                ctx.model, cues, request,
                video_id=row.id if isinstance(ctx.model, MeteredModel) else None,
                scope=(str(ctx.conversation_id), str(row.task_id), row.status),
                history=summary_history(ctx.visible_turns, row, ctx.question)
                if not ctx.summary_slots and not ctx.ordered_summary else (),
            )
        except SummaryValidationError:
            if ctx.ordered_summary or not isinstance(ctx.model, MeteredModel) or ctx.model.remaining < 2:
                raise
            if ctx.summary_slots and compact:
                request = ("State the single central topic in one sentence. Cite only direct evidence."
                           if english(ctx.question) else
                           "仅用一个短句点明全片讨论的核心问题。只返回一条结论，引用直接说明该主题的原句，不扩展任何细节。")
            try:
                summary = recover_summary(ctx.model, cues, request)
            except SummaryValidationError:
                try:
                    summary = recover_events(ctx.model, cues, request)
                except Exception as exc:
                    raise SummaryValidationError("事件提取未通过") from exc
    if ctx.summary_slots and not summary.claims:
        raise SummaryValidationError("本片缺少可核实的来源")
    if ctx.select(str(row.id)).task_id != row.task_id:
        raise ValueError("总结期间视频任务已变更，请重试")
    return ctx.record_summary(row, summary, records, compact=compact)

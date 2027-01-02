"""仅在当前会话和当前任务内取证。模型不能指定来源路径或输出路径。"""

from __future__ import annotations

import json
from collections import Counter
from typing import Literal

from langchain_core.tools import tool

from videomind.context.session import (
    ToolContext,
    VideoNotice,
    duration_answer,
    public_progress,
)
from videomind.generation.overview import reviewed_summary
from videomind.learning.animation import AnimationError, Method, build_animation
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
    """同轮按视频与任务复用已读帧，失败的时间点可以重试。"""

    def __init__(self):
        self.frames = {}

    def completed(self, row):
        return set(self.frames.get((row.id, row.task_id), {}))

    def read(self, row, times):
        frames = self.frames.setdefault((row.id, row.task_id), {})
        missing = [t for t in times if t not in frames]
        if missing:
            frames.update((t, text) for t, text in frame_evidence(row, missing) if t in missing and text)
        return [(t, frames[t]) for t in times if t in frames]


def build_tools(ctx: ToolContext, *, learning=None):
    @tool
    def load_video(
        action: Literal["open", "list", "switch", "status", "duration"] = "list",
        video_id: str = "",
        finish: bool = False,
        seconds: float | None = None,
    ) -> str:
        """打开本轮用户给定来源、列出视频、切换或查询。video_id 可填编号、UUID 或唯一标题。只问会话视频清单、数量、已解析哪些视频时用 list 且 finish=true。只要求切换或查进度也设 finish=true。
        duration 查询所选视频的实际时长，seconds 可检查指定秒数是否越界。"""
        if action == "duration":
            ctx.operation = duration_answer(ctx.select(video_id), seconds, en=english(ctx.question))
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
            TaskRepository().select_video(ctx.conversation_id, row.id)
            ctx.current_video_id = row.id
            ctx.operation = f"已切换到 {row.title}。"
        else:
            ctx.operation = public_progress(row)
        return ctx.operation

    @tool
    def search_video(
        query: str,
        video_id: str = "",
        start_ms: int = 0,
        end_ms: int | None = None,
        segment_type: str = "",
        locate: bool = False,
    ) -> str:
        """单视频混合检索，可选毫秒区间和资料类型。video_id 用会话编号字符串，省略为当前视频。查起点用 locate=true，query 合并同片各主题，按时间返回字幕。"""
        if not query.strip():
            raise ValueError("需要非空关键词")
        return ctx.read(ctx.select(video_id), query.strip(), start_ms, end_ms, segment_type, locate=locate)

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
    def get_frames(timestamps: list[float], video_id: str = "", neighbors: bool = False, read_example: bool = False) -> str:
        """按原片秒数抽取画面发给视觉模型。同屏多目标或转场可用 neighbors=true 自动补相邻帧。read_example=true 时从原图读取案例数据及其含义，适用于核对有歧义的输入。"""
        row = ctx.select(video_id)
        times = ctx.prepare_frames(row, timestamps, neighbors=neighbors)
        ctx.touched.add(row.id)
        ctx.frames_left -= len(set(times) - ctx.completed_frames(row))
        details = []
        if read_example:
            from videomind.storage.repositories import VideoRepository
            from videomind.video.vision import read_examples
            observations = [(t, ScreenText(text)) for t, text in read_examples(VideoRepository().get(row.id), times)]
        else:
            observations = ctx.frame_memo.read(row, times) if ctx.frame_memo else list(frame_evidence(row, times))
        for t, text in observations:
            only_text = isinstance(text, ScreenText)
            ref = f"S{len(ctx.seen) + 1:04}" if only_text else f"F{len(ctx.seen) + 1}"
            ctx.seen[ref] = Cue(ref, t, t, text)
            ctx.record(row, ref, "OCR" if only_text else "FRAME", round(t * 1000), round(t * 1000))
            if read_example:
                details.append("原片案例识别结果，供核对：")
            elif only_text:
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
        compact: bool = False,
    ) -> str:
        """summary 自动读取全片字幕、转写及无人声区间的画面资料，按用户的范围、格式和引用要求汇总并复核。无需提前读取字幕。要求一句话、限定字数或仅正文时 compact=true，隐藏标题和时间点。"""
        return _summarize(ctx, video_id, compact)

    reads = [load_video, search_video, get_video_content, get_frames]
    if not (ctx.learning if learning is None else learning):
        return [*reads, create_output]

    @tool
    def create_visualization(
        title: str, approach: str, input_quote: str, origin: Literal["video", "user", "designed"],
        source_ids: list[str] | None = None, code_id: str = "", alternatives: list[Method] | None = None,
        requirements: str = "", expected_output: str = "", method_name: str = "",
    ) -> str:
        """为任意算法生成可逐步播放的动态演示。title 仅写算法问题，approach 提炼核心解法及关键条件，不含案例、输出、绘图要求或字幕原文。
        主解法及 alternatives 中的 method_name 沿用目录中的解法短名，按目录顺序提供。默认生成教学代码，requirements 写用户语言偏好和教学重点，expected_output 可填原片明确的结果（JSON 文本）。
        code_id 留空生成教学代码；对话代码填原文左侧的起始标记加连字符和结束行号，视频原代码填代码画面编号。origin 只描述案例输入。approach 仅写第一种解法，禁止合并多种方法。其余解法单独逐项填 alternatives，必须同题同输入。
        只引用直接依据。原片案例 origin=video，source_ids 填已读的 S/F 编号，input_quote 只填完整输入本身，去掉「输入：」等界面标签，也不要带输出行，数组用 JSON 格式，保留数值与顺序，同一案例可跨资料组合成 name=JSON 参数。数字连写不明时抽帧确认。
        用户本轮给出输入时用 user 并逐字引用。自拟示例用 designed，不能冒充视频案例。"""
        if any(d["type"] == "visualization" for d in ctx.learning_drafts):
            return json.dumps({"status": "already_saved", "duplicate": True})
        if ctx.problem:
            selected = ctx.problem["items"][ctx.problem["index"]]["title"]
            if origin != "video":
                raise AnimationError(f"请只演示「{selected}」，请核对原片案例。")
            title = selected
        group = dict(ctx.problem or {})
        retry = group.pop("retry", None)
        catalog = group["items"][group["index"]]["methods"] if group else []
        alternatives = [] if retry else alternatives or []
        if retry:
            if approach in retry["completed"]:
                raise AnimationError("此方法已经生成，请只补充缺失解法")
            approach = retry["name"] + "：" + approach
            requirements = retry.get("requirements", "")
        draft = build_animation(ctx, title, approach, source_ids or [], input_quote, origin, code_id,
                                alternatives, requirements, expected_output)
        trace = draft["trace"]
        spec = trace.get("spec", {})
        if retry:
            draft.update(id=retry["id"], supplement=retry)
        else:
            if group:
                spec["problems"] = {"group": draft["id"], **group}
            choices = [(method_name, approach), *((m.method_name, m.approach) for m in alternatives)]
            completed = {p["approach"].strip() for p in spec.get("programs", [])}
            pending = dict.fromkeys(catalog)
            for i, (name, idea) in enumerate(choices):
                label = name if name in catalog else catalog[i] if i < len(catalog) else name or idea[:60]
                if idea.strip() in completed:
                    pending.pop(label, None)
                else:
                    pending[label] = None
            if pending and completed and origin == "video":
                spec["pending_methods"] = list(pending)
                spec["method_options"] = dict(original_code=ctx.original_code, requirements=requirements[:500])
        ctx.learning_drafts.append(draft)
        for note in ctx.learning_drafts:
            if note["type"] == "note":
                note["references"].append({"type": "visualization", "visualization_id": draft["id"]})
        draft["omitted_methods"] = len(spec.get("pending_methods", [])) or max(0, len(alternatives) - len(trace.get("alternatives", [])))
        return json.dumps({
            "other_problems": [p["title"] for i, p in enumerate(ctx.problem["items"])
                               if i != ctx.problem["index"]] if ctx.problem else [],
            "omitted_methods": draft["omitted_methods"],
            "status": "created", "title": draft["title"],
            "source_label": draft["source_label"], "input": trace.get("spec", {}).get("input"),
            "layout": trace.get("variant"), "methods": [dict(name=t.get("spec", {}).get("name"), steps=t.get("total_steps"),
                source=t["code"]["ref"], origin=t.get("spec", {}).get("origin")) for t in [trace, *trace.get("alternatives", [])]],
            "total_steps": trace["total_steps"], "result": trace["result"],
        }, ensure_ascii=False)

    @tool
    def get_execution_state(step: int | None = None, visualization_id: str = "") -> str:
        """只读读取演示在指定步骤（该步执行后）的状态：事件、伪代码行、该帧变量和描述、与上一帧的变量差异。
        默认读取用户提问瞬间冻结的步骤；步骤范围 0 到 total_steps，第 0 帧为初始状态。只读状态不算抽帧，不改变播放。"""
        return read_state(ctx, step, visualization_id)

    @tool
    def control_visualization(step: int, visualization_id: str = "") -> str:
        """按预取 timeline 的真实步骤编号定位，第 0 步是初始状态。仅用户明确要求跳转时调用。"""
        return control_command(ctx, step, visualization_id)


    @tool
    def create_notes(title: str = "", content: str = "", video_id: str = "") -> str:
        """创建学习笔记（Markdown）。content 为完整笔记正文，至少包含思路、案例、关键步骤与代码来源、复杂度与假设、易错点；
        视频案例与用户自定案例要分开。正文不要写口播歧义、ASR 不确定、证据未核实或建议以画面为准之类的说明。
        引用与关联演示由服务端按本轮资料和演示自动附加。"""
        return json.dumps(create_note_draft(ctx, title=title, content=content, video_id=video_id), ensure_ascii=False)

    return [*reads, create_visualization, get_execution_state,
            control_visualization, create_notes]


def channel_summary(ctx, row):
    """仅报告索引中实际存在的通道；零散转写和画面均不能证明音轨内容。"""
    ctx.need(row)
    rows = SegmentRepository().evidence(ctx.conversation_id, row.task_id)
    if not rows:
        return None
    if ctx.select(str(row.id)).task_id != row.task_id:
        raise ValueError("视频任务已变更，请重新取证")
    ctx.touched.add(row.id)
    counts = Counter(r[1] for r in rows)
    for kind in ("ASR", "SUBTITLE", "OCR", "FRAME_DESCRIPTION"):
        if counts[kind]:
            sid, _, start, end, _ = next(r for r in rows if r[1] == kind)
            key = f"R{len(ctx.refs) + 1}"
            ctx.record(row, key, kind, start, end, sid)
            ctx.output_keys.add(key)
    return {"duration_ms": row.duration_ms, "segments": dict(counts),
            "asr_ms": sum(max(0, end-start) for _, kind, start, end, _ in rows if kind == "ASR")}


def _summarize(ctx, video_id, compact):
    row = ctx.select(video_id)
    ctx.touched.add(row.id)
    ctx.need(row)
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
                    if english(request) else "\n本片以采样画面为主，可能夹杂零散转写，不能仅凭短字幕认定有人持续讲解。根据原片提取主要操作，逐项注明画面观察或推测。"
                    "只列主要操作，不猜测重量、材料、用途、人物身份、声音或未观察到的过程。")
    if row.error_message and "语音识别失败" in row.error_message:
        request += "\n以下区间语音未核实，不能推断原话或据此断言没有人声：" + row.error_message
    timeline = ctx.ordered_summary or bool(keyframes and not compact)
    if timeline and keyframes:
        ids = {r[0] for r in keyframes}
        cues = [cue for cue, record in zip(cues, records, strict=True) if record[0] in ids]
    summary = reviewed_summary(
        ctx.model, cues, request, timeline=timeline,
        video_id=row.id if isinstance(ctx.model, MeteredModel) else None,
        scope=(str(ctx.conversation_id), str(row.task_id), row.status),
    )
    if ctx.select(str(row.id)).task_id != row.task_id:
        raise ValueError("总结期间视频任务已变更，请重试")
    return ctx.record_summary(row, summary, records, compact=compact)

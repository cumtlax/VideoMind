"""可嵌入的媒体准备与问答服务。调用方负责展示、重试和关闭会话。"""

from contextlib import closing, contextmanager
from dataclasses import dataclass

from videomind import config
from videomind.core.context import ContextBudget, message_cost
from videomind.core.decision import video_task
from videomind.core.runtime import MeteredModel, Usage, job_key
from videomind.memory import Memory, media_key
from videomind.rag.embedding import ensure_model
from videomind.rag.retrieval import mostly_english
from videomind.storage.transcripts import TranscriptStore
from videomind.video.chapters import ChapterBook
from videomind.video.media import read_srt
from videomind.video.online import OnlineVideo
from videomind.video.prepare import subtitles
from videomind.video.timeline import Snapshot, Timeline, time_range


def demo_command(question):
    """仅识别显式命令，演示意图由 Agent 的工具选择处理。"""
    return question.strip().split(maxsplit=1)[0].lower() == "/demo" if question.strip() else False


def chapter_number(text):
    parts = text.split()
    if parts == ["/chapters"]:
        return None
    if len(parts) == 2 and parts[0] == "/chapter" and parts[1].isdecimal():
        return int(parts[1])
    raise ValueError("用 /chapters 查看目录，或用 /chapter 2 查看第二章。")


def chapter_command(text):
    return bool(text and text.strip() and text.split()[0] in ("/chapter", "/chapters"))


@contextmanager
def prepare_video(args, video):
    remote = isinstance(video, OnlineVideo)
    region = time_range(args.region) if args.region else None
    policy = False if args.full_audio else ("range" if region or args.on_demand else True)
    if remote:
        source, subtitle = video.subtitles(
            args.srt, args.sub_lang, config.asr_model(), incremental=policy
        )
    elif video:
        source, subtitle = subtitles(
            video, args.srt, config.asr_model(), args.refresh, incremental=policy
        )
    else:
        source, subtitle = read_srt(args.source), args.source
    with closing(Timeline(source, args.retrieval, args.refresh, args.trace, args.download_model)) as timeline:
        stream = timeline.stream
        original = () if stream else timeline.source
        identity = timeline.source.identity if stream else media_key(args.source, original)
        timeline.store = TranscriptStore(
            identity,
            video.stem if remote else args.source.name,
            "online" if remote else "local",
            timeline.duration,
            timeline.source.count if stream else 1,
        )
        if not stream:
            timeline.store.save(0, original)
        yield timeline, subtitle, region


def open_memory(args, timeline):
    return closing(Memory(args.source, (), args.session, media_id=timeline.store.media))


def initial_view(args, timeline, region):
    stream = timeline.stream
    original = () if stream else timeline.source
    chapter_only = chapter_command(args.ask)
    interactive = args.ask is None and not args.prepare and args.search is None
    if stream and interactive and not region and not args.on_demand:
        timeline.resume()
    if stream and args.on_demand and not region and not interactive:
        raise ValueError("按需单次问答请用 --range START END 指定范围，或在问题中给出时间段。")
    lazy = args.on_demand and interactive and not region
    if not stream and not region and chapter_only:
        view = Snapshot(original, None, (), "")
    elif lazy:
        view = timeline.current
    else:
        view = timeline.load(region, first=interactive and not region)
    cues = view.cues
    if args.download_model and chapter_only and cues and timeline.download:
        ensure_model(download=True, multilingual=mostly_english(cues))
    return view


@dataclass(frozen=True)
class Response:
    text: str
    evidence: str | None = None
    chapter: bool = False
    show_evidence: bool = False


class Session:
    """同一视频的多轮问答。模型按需创建，每次提问重新计量。"""

    def __init__(
        self,
        timeline,
        view,
        memory,
        *,
        video=None,
        scenes=(),
        region=None,
        options: config.SessionOptions = config.SessionOptions(),
        model=None,
    ):
        self.options = options
        self.video = video
        self.timeline = timeline
        self.view = view
        self.scenes = scenes
        self.memory = memory
        self.region = region
        self.context = ContextBudget(options.context_tokens, options.trace)
        self.link = video.link if isinstance(video, OnlineVideo) else None
        self.book = None
        self.model = model

    def get_model(self):
        if self.model is None:
            self.model = config.model_from_env()
        return self.model

    def select(self, region):
        self.view = self.timeline.load(region)
        self.region = region
        return self.view

    def answer(self, question, usage=None, *, decision=None):
        from videomind.core.agent import ask

        args, memory, context = self.options, self.memory, self.context
        usage = usage or Usage(args.max_calls)
        chapter_request = chapter_command(question)
        decision = decision or video_task(demo=demo_command(question))
        if decision.start is not None:
            requested = (decision.start, decision.end)
            if args.fixed_range and requested != self.region:
                raise ValueError("不能超出 --range 指定的范围")
            if requested != self.region:
                self.select(requested)
        elif not self.region and self.timeline.stream:
            self.view = self.timeline.current
        view = self.view
        if not view.cues:
            raise ValueError("暂无可用语音字幕，请查看 /progress，或输入 /range 00:00 01:30 或 /all。")
        cues, index = view.cues, view.index
        if view.coverage and (chapter_request or args.within_chapter):
            raise ValueError("章节编号需要完整时间轴，请先输入 /all。")
        if self.book is None or self.book.cues is not cues:
            self.book = ChapterBook(cues, link=self.link, trace=args.trace, refresh=args.refresh)
        book = self.book
        if chapter_request:
            number = chapter_number(question)
            overview = book.outline(MeteredModel(self.get_model, usage, context, lazy=True), number)
            if number is not None:
                memory.remember_chapter(book.focus(number, overview.title))
            memory.last_evidence = overview.evidence
            return Response(overview.brief, overview.evidence, chapter=True)
        history_limit = (
            context.available // 3
            if args.history_tokens is None
            else min(context.available, args.history_tokens)
        )
        target = memory.correction_target(decision.correction)
        history = memory.context(question, args.history_chars, index.encoder, token_budget=history_limit, decision=decision)
        if args.trace:
            print(
                f"历史上下文 · {sum(len(m.content) for m in history)}/{args.history_chars} 字符"
                f" · {sum(map(message_cost, history))}/{history_limit} tokens"
                f" · 选中 {', '.join(m.id for m in history) or '无'}"
            )
        job = job_key(
            question,
            history,
            args.strategy,
            args.vision,
            index.backend,
            args.context_tokens,
            coverage=view.coverage + decision.model_dump_json(),
        )
        answer = ask(
            MeteredModel(self.get_model(), usage, context),
            cues,
            question,
            self.video if args.vision else None,
            history,
            args.trace,
            self.scenes,
            index=index,
            strategy=args.strategy,
            memory=memory,
            job=job,
            refresh=args.refresh,
            link=self.link,
            book=book,
            coverage=view.coverage,
            region=self.region,
            include_evidence=False,
            decision=decision,
        )
        if view.coverage:
            answer = f"【{view.coverage}，未覆盖全片】\n{answer}"
        memory.save(question, answer, job, expected_target=target[0] if target else 0, decision=decision)
        memory.last_evidence = memory.answer_evidence
        return Response(answer, memory.answer_evidence or None, show_evidence=decision.evidence)

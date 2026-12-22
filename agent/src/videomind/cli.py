import argparse
import math
from time import perf_counter
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys

from videomind.media import extract, read_srt
from videomind.retrieval import Retriever, mostly_english
from videomind.embedding import ensure_model
from videomind.prepare import cache_dir, previews, scene_times, subtitles
from videomind.online import OnlineVideo, canonical_url
from videomind.demo import generate_demo, topic
from videomind.context import DEFAULT_LIMIT, ContextBudget
from videomind.chapters import ChapterBook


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


def clean_input(value):
    """接受粘贴的带引号路径，并去掉 Windows 复制路径时可能夹带的方向标记。"""
    value = value.strip().strip("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
    if len(value) >= 2 and (value[0], value[-1]) in (('"', '"'), ("'", "'"), ("“", "”")):
        value = value[1:-1]
    return value.strip()


def choose_source():
    print("\n欢迎使用 VideoMind")
    print("1. 本地原始视频文件")
    print("2. 在线视频链接")
    print("输入 /exit 随时退出")
    while True:
        choice = input("请选择 [1/2] > ").strip()
        if choice == "/exit":
            return None
        if choice not in ("1", "2"):
            print("请输入 1 或 2。")
            continue
        break
    while True:
        source = clean_input(input("请输入本地视频文件路径 > " if choice == "1" else "请粘贴视频链接 > "))
        if source == "/exit":
            return None
        if choice == "1":
            path = Path(source).expanduser()
            if source and path.is_file():
                return str(path)
            print("找不到该文件，请输入完整文件路径（含文件名）。")
        else:
            try:
                normalized = canonical_url(source)
                if normalized != source:
                    print(f"已识别单视频链接：{normalized}")
                return normalized
            except ValueError as exc:
                print(f"链接无效。{exc}")


def main():
    parser = argparse.ArgumentParser(description="VideoMind · 在线和本地视频问答")
    parser.add_argument("source", nargs="?", help="视频链接、本地视频或 SRT，省略时进入选择菜单")
    parser.add_argument("--sub-lang", default="auto", help="平台字幕语言，如 zh 或 en")
    parser.add_argument("--cookies", type=Path, help="可选的本地 Netscape 格式 Cookie 文件")
    parser.add_argument("--srt", type=Path, help="另行指定字幕，默认与视频同名")
    parser.add_argument("--vision", action="store_true", help="允许将截图发给支持图片的模型")
    parser.add_argument("--trace", action="store_true", help="显示工具调用与结果")
    parser.add_argument("--evidence", action="store_true", help="概述时展开完整原始字幕依据和链接")
    parser.add_argument("--session", help="指定本地会话名以保存和恢复问答，默认仅在进程内保留")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2, help="预览抽帧并发数")
    parser.add_argument("--max-calls", type=int, default=22,
                        help="单次提问的模型调用上限（正整数，默认 22）")
    parser.add_argument("--prices", type=float, nargs=2, metavar=("INPUT", "OUTPUT"),
                        help="每百万输入、输出 token 单价，用于估算费用")
    parser.add_argument("--history-chars", type=int, default=3000, help="发送给模型的历史字符上限（0 禁用）")
    parser.add_argument("--history-tokens", type=int, help="历史输入的 token 上限，默认使用可用预算的三分之一，0 禁用")
    parser.add_argument("--context-tokens", type=int, default=DEFAULT_LIMIT,
                        help=f"每次模型请求的估算输入 token 上限（默认 {DEFAULT_LIMIT}，不含输出）")
    parser.add_argument("--strategy", choices=["auto", "fast", "deep"], default="auto",
                        help="自动判断、快速问答或规划后逐项核验")
    parser.add_argument("--retrieval", choices=["auto", "keyword", "hybrid"], default="auto",
                        help="自动选择、仅 BM25 或强制混合检索")
    parser.add_argument("--download-model", action="store_true", help="根据字幕安装 BGE 或多语言 E5")
    parser.add_argument("--asr-lang", help="可选的原始语音语言代码，如 en 或 zh")
    parser.add_argument("--asr-model", choices=["tiny", "base", "small"], default="tiny")
    parser.add_argument("--refresh", action="store_true", help="重新生成本次使用的缓存")
    parser.add_argument("--with-context", action="store_true", help="--search 时补充命中语段的相邻原文")
    parser.add_argument("--within-chapter", type=int, metavar="N", help="--search 时限定检索第 N 章")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chapters", action="store_true", help="生成或读取带时间的章节目录和摘要")
    mode.add_argument("--chapter", type=int, metavar="N", help="只生成或读取第 N 章，从 1 开始")
    mode.add_argument("--demo", metavar="主题", help="生成离线 HTML 演示，可直接指定三数之和、两数之和、二分查找")
    mode.add_argument("--prepare", action="store_true", help="本地生成字幕和场景索引，导出最多12张预览")
    mode.add_argument("--search", help="仅在本机搜索字幕")
    mode.add_argument("--frame", type=float, help="仅在本机提取指定秒数的截图")
    mode.add_argument("--ask", help="在线单次提问，省略则连续提问")
    args = parser.parse_args()
    if (args.with_context or args.within_chapter is not None) and args.search is None:
        parser.error("--with-context 和 --within-chapter 需配合 --search")
    if args.within_chapter is not None and args.within_chapter < 1:
        parser.error("--within-chapter 从 1 开始")
    if args.chapters:
        args.ask = "/chapters"
    if args.chapter is not None:
        args.ask = f"/chapter {args.chapter}"
    if args.max_calls < 1:
        parser.error("--max-calls 必须为正整数")
    if args.context_tokens < 2048:
        parser.error("--context-tokens 至少为 2048，请为系统提示和工具定义留出空间")
    if args.demo is not None:
        if args.source is None and topic(args.demo):
            print(generate_demo(args.demo))
            return
        args.ask = "/demo " + args.demo.strip()
    if args.prices and not all(math.isfinite(x) and x >= 0 for x in args.prices):
        parser.error("单价必须是非负有限数值")
    started = perf_counter()
    if not 0 <= args.history_chars <= 12000:
        parser.error("--history-chars 范围为 0 到 12000")
    if args.history_tokens is not None and args.history_tokens < 0:
        parser.error("--history-tokens 不能为负数")
    guided = args.source is None
    if guided:
        args.source = choose_source()
        if args.source is None:
            print("已退出 VideoMind。")
            return
        print("正在准备视频资料，首次转写或建索引可能需要一些时间…")
    remote = args.source.lower().startswith(("https://", "http://"))
    if remote:
        if args.cookies and not args.cookies.is_file():
            parser.error("找不到 --cookies 文件")
        video = OnlineVideo(args.source, args.cookies, args.refresh)
        args.source = video
    else:
        args.source = Path(args.source)
        video = None if args.source.suffix.lower() == ".srt" else args.source
        if not args.source.is_file():
            parser.error("找不到输入文件")
    if (args.vision or args.frame is not None) and not video:
        parser.error("查看画面需要传入视频文件")
    if args.frame is not None:
        target = Path(".frames")
        target.mkdir(exist_ok=True)
        path = target / f"{video.stem}-{args.frame}.jpg"
        path.write_bytes(video.frame(args.frame) if remote else extract(video, args.frame))
        print(path.resolve())
        return
    if remote:
        cues, subtitle = video.subtitles(args.srt, args.sub_lang, args.asr_model, args.asr_lang)
    elif video:
        cues, subtitle = subtitles(video, args.srt, args.asr_model, args.refresh, language=args.asr_lang)
    else:
        cues, subtitle = read_srt(args.source), args.source
    if args.prepare or args.trace:
        print(f"字幕 {subtitle} · {len(cues)} 段")
    chapter_only = chapter_command(args.ask)
    if args.ask is not None and args.ask.strip().startswith("/") and not demo_command(args.ask) and not chapter_only:
        from videomind.memory import Memory
        with closing(Memory(args.source, cues, args.session)) as memory:
            print(memory.command(args.ask))
        return
    if args.download_model:
        ensure_model(download=True, multilingual=mostly_english(cues))
    index = None if chapter_only else Retriever(cues, args.retrieval, args.refresh, args.trace or args.prepare)
    scenes = []
    if video and not remote and (args.prepare or (args.vision and args.search is None)):
        try:
            scenes = scene_times(video, args.refresh)
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            print(f"场景索引不可用，保留字幕和手动抽帧。{exc}", file=sys.stderr)
    if args.prepare:
        print("本地预估章节（按字幕时间）")
        for chapter in ChapterBook(cues).chapters:
            print(chapter.label)
        if scenes:
            folder = cache_dir(video)
            print(f"候选画面 {len(scenes)} 个，预览目录 {folder}")
            count = previews(video, scenes, args.workers, args.refresh)
            print(f"新建预览 {count} 张")
        print(f"预处理耗时 {perf_counter() - started:.3f} 秒")
        return
    if args.search is not None:
        hits = index.search(args.search, chapter=args.within_chapter or 0)
        if args.with_context:
            hits = index.expand(hits)
        print("\n".join((c.render() + " " + video.link(c.start)).rstrip() if remote else c.render()
                        for c in hits) or "没有匹配字幕")
        return

    from videomind.memory import Memory
    with closing(Memory(args.source, cues, args.session)) as memory:
        if guided:
            print("\n资料已准备好，可以开始提问。输入 /exit 退出。")
            print("输入 /demo 根据视频生成交互课，或输入 /demo 三数之和 练习算法。")
            print("输入 /chapters 生成章节目录，或输入 /chapter 2 单独查看第二章。")
            print("输入 /memory 查看学习偏好和进度，/recap 回顾早期对话。")
            if not args.vision:
                print("当前使用字幕问答。查看画面可在下次启动时加 --vision。")
        chat(args, video, cues, scenes, index, memory)


def chat(args, video, cues, scenes, index, memory):
    from videomind.agent import ask, model_from_env
    from openai import APIError
    from videomind.runtime import MeteredModel, Usage, job_key

    model = None
    context = ContextBudget(args.context_tokens, args.trace)
    link = video.link if isinstance(video, OnlineVideo) else None
    book = ChapterBook(cues, link=link, trace=args.trace, refresh=args.refresh)

    def get_model():
        nonlocal model
        if model is None:
            model = model_from_env()
        return model

    while True:
        question = (args.ask if args.ask is not None else input("提问（/help 帮助，/exit 退出）> ")).strip()
        if not question or question == "/exit":
            return
        chapter_request = chapter_command(question)
        if question.startswith("/") and not demo_command(question) and not chapter_request:
            print(memory.command(question))
            if args.ask is not None:
                return
            continue
        usage = Usage(args.max_calls)
        started = perf_counter()
        try:
            if chapter_request:
                number = chapter_number(question)
                overview = book.outline(MeteredModel(get_model, usage, context, lazy=True), number)
                if number is not None:
                    memory.remember_chapter(book.focus(number, overview.title))
                memory.last_evidence = overview.evidence
                print(overview.brief)
                if args.evidence:
                    print(overview.evidence)
                elif args.ask is None:
                    print("输入 /evidence 查看本次章节依据。")
                if args.ask is not None:
                    return
                continue
            if declaration := memory.record_declaration(question):
                print(declaration)
                if args.ask is not None:
                    return
                continue
            history_limit = (context.available // 3 if args.history_tokens is None
                             else min(context.available, args.history_tokens))
            history = memory.context(question, args.history_chars, index.encoder, token_budget=history_limit)
            if args.trace:
                from videomind.context import message_cost
                print(f"历史上下文 · {sum(len(m.content) for m in history)}/{args.history_chars} 字符"
                      f" · {sum(map(message_cost, history))}/{history_limit} tokens"
                      f" · 选中 {', '.join(m.id for m in history) or '无'}")
            job = job_key(question, history, args.strategy, args.vision, index.backend, args.context_tokens)
            answer = ask(MeteredModel(get_model(), usage, context),
                         cues, question, video if args.vision else None,
                         history, args.trace, scenes, index=index, strategy=args.strategy,
                         memory=memory, job=job, refresh=args.refresh,
                         link=link, book=book)
        except APIError as exc:
            message = f"模型请求失败 {type(exc).__name__}，检查服务地址、鉴权、工具和图片支持。"
            if args.ask is not None:
                raise ValueError(message) from None
            print(message)
            continue
        except ValueError as exc:
            if args.ask is not None:
                raise
            print(f"本次回答未完成。{exc}\n可以重新提问，或输入 /exit 退出。")
            continue
        finally:
            if args.trace or args.prices:
                print(f"{usage.summary(args.prices)}，耗时 {perf_counter()-started:.3f} 秒",
                      file=sys.stderr)
        memory.save(question, answer, job)
        has_evidence = bool(memory.answer_evidence)
        print(answer)
        if args.evidence and has_evidence:
            print(memory.answer_evidence)
        elif has_evidence and args.ask is None:
            print("输入 /evidence 查看本次概述的原始字幕和链接。")
        if args.ask is not None:
            return


def run():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    run()

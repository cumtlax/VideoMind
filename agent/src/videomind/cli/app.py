"""终端只负责输入、登记任务和交付结果。"""

import argparse
import re
import sys
from pathlib import Path

import psycopg
from openai import APIError

from videomind.cli.commands import COMMANDS
from videomind.cli.terminal import question_reader
from videomind.config import load_environment, model_from_env, setting
from videomind.context.budget import Policy
from videomind.context.builder import History
from videomind.context.session import ToolContext, progress
from videomind.core.agent import VideoAgent
from videomind.core.runtime import MeteredModel, Usage
from videomind.core.tools import build_tools
from videomind.storage import cache, pending
from videomind.storage.conversation import MemoryStore
from videomind.storage.database import initialize
from videomind.storage.repositories import (
    ConversationRepository,
    TaskRepository,
    UserRepository,
)
from videomind.video.online import canonical_url
from videomind.workflow.coverage import AwaitVideo

EXT = r"\.(?:mp4|mkv|webm|avi|mov|flv|m4v|mts|ts|m4a|mp3|wav|srt|wmv|mpeg|mpg|ogg|aac)(?![a-z0-9])"
SOURCE = re.compile(
    r"""https?://[^\s<>"'“”，。！？、；）】]+"""
    + r"""|["'“][^"'“”\r\n]+?"""
    + EXT
    + r"""["'”]"""
    + r"""|(?:[a-z]:[\\/]|(?:\.\.?|~)?[\\/]|[\w.-]+[\\/])[^<>"|?*\r\n，。！？]+?"""
    + EXT
    + r"|[\w.-]+"
    + EXT,
    re.IGNORECASE,
)


def extract_source(text):
    line = re.sub("[\u202a-\u202e\u2066-\u2069]", "", text)
    hits = list(SOURCE.finditer(line))
    if not hits:
        return None, text
    if len(hits) > 1:
        raise ValueError("请一次提供一个视频，再说“对比这两个视频”。")
    hit = hits[0]
    raw = hit[0].strip("\"'“”").rstrip(".,;)]")
    if raw.lower().startswith(("http://", "https://")):
        source = canonical_url(raw)
    else:
        path = Path(raw).expanduser()
        if not path.is_file():
            raise ValueError("找不到该文件，请提供完整路径，含空格时可加引号。")
        source = str(path.resolve())
    return source, line[: hit.start()] + "【本轮视频来源】" + line[hit.end() :]


class VideoMindCLI:
    def __init__(self, session, *, vision=False, trace=False):
        if not session.strip() or len(session) > 64:
            raise ValueError("会话名需为 1 到 64 个字符")
        user = UserRepository().get_or_create("cli:" + session)
        self.conversation_id = ConversationRepository().get_or_create(user, session)
        self.session = session
        self.store = MemoryStore(self.conversation_id)
        self.policy = Policy.load()
        self.budget = self.policy.budget()
        self.budget.trace = trace
        rows = TaskRepository().videos_for_conversation(self.conversation_id)
        self.current_video_id = next((r.id for r in rows if r.current), rows[-1].id if rows else None)
        self.model = None
        self.trace, self.vision = trace, vision

    def context(self):
        return ToolContext(self.conversation_id, self.current_video_id, vision=self.vision)

    def register(self, source):
        ctx = self.context()
        ctx.source = source
        tools = {t.name: t for t in build_tools(ctx)}
        result = tools["load_video"].invoke({"action": "open"})
        self.current_video_id = ctx.current_video_id
        return result

    def metered(self):
        return MeteredModel(
            self.ensure_model,
            Usage(setting("MAX_CALLS", 96, 1)),
            self.budget,
            lazy=True,
        )

    def ensure_model(self):
        if self.model is None:
            self.model = model_from_env()
        return self.model

    def ask(self, question):
        model = self.metered()
        history = History(self.store, self.policy, model)
        ctx = self.context()
        agent = VideoAgent(model, ctx, trace=self.trace)
        try:
            answer = agent.ask(question, memory=history)
            if agent.evidence and not ctx.summaries:
                answer = ctx.partial_label() + answer
        except AwaitVideo as wait:
            targets = ctx.touched | {wait.row.id}
            tasks = {
                str(r.id): str(r.task_id)
                for r in ctx.videos()
                if r.id in targets or str(r.id) in ctx.task_ids
            }
            if any(tasks.get(k) != v for k, v in ctx.task_ids.items()):
                raise ValueError("视频任务已变化，请重试")
            current = str(ctx.current_video_id)
            if current not in tasks:
                current = str(wait.row.id)
            spec = dict(
                wait.spec,
                tasks=tasks,
                vision=self.vision,
                trace=self.trace,
                current=current,
                needs=ctx.needs,
            )
            message = pending.enqueue(self.store, history.version, question, wait.row, spec)
            return progress(wait.row) + "\n" + message
        finally:
            self.current_video_id = ctx.current_video_id
            self._trace_usage("本轮", model.usage)
        self.store.save(
            self.current_video_id,
            question,
            answer,
            agent.evidence,
            scope=ctx.scope(),
            version=history.version,
            correction=agent.correction,
            artifacts=[*agent.tool_log, *({"file": str(p)} for p in ctx.files)],
        )
        return answer

    def _trace_usage(self, label, usage):
        if self.trace:
            print(f"[{label}] {usage.summary()}", file=sys.stderr)

    def clear(self):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return "非交互环境无法确认，已取消清空。"
        snapshot = self.store.clear_snapshot()
        try:
            reply = input(
                f"将永久删除会话「{self.session}」全部视频的对话、摘要及记忆向量，保留视频和任务。\n输入「确认清空」继续，回车取消 > "
            )
        except (KeyboardInterrupt, EOFError):
            return "已取消清空。"
        if reply != "确认清空":
            return "已取消清空。"
        self.store.clear(*snapshot)
        return "已清空当前会话记忆，视频与任务已保留。"

    def cache_command(self, args):
        apply = args[-1:] == ["--apply"]
        if apply:
            args = args[:-1]
        cleanup = args[:1] in (["expired"], ["clean"])
        if apply and not cleanup:
            raise ValueError("请使用 /cache expired --apply 或 /cache clean 编号 --apply")
        protected = TaskRepository().active_cache_keys() if cleanup else set()
        if args == ["expired"]:
            return cache.report(expired=True, clean=True, apply=apply, protected=protected)
        if not args:
            return cache.report()
        if (args[:1] == ["clean"] and len(args) == 2) or (not cleanup and len(args) == 1):
            from videomind.storage.repositories import VideoRepository

            row = self.context().select(args[-1])
            video = VideoRepository().get(row.id)
            keys = cache.keys_for(row.id, video.source, video.source_type)
            return f"{row.title}（相同来源的会话共用）\n" + cache.report(
                keys, clean=cleanup, apply=apply, protected=protected
            )
        raise ValueError("用法 /cache [编号 | expired | clean 编号] [--apply]")

    def command(self, text):
        if text.split()[:1] == ["/cache"]:
            return self.cache_command(text.split()[1:])
        ctx = self.context()
        if text == "/videos":
            return ctx.listing()
        if text == "/progress":
            if not self.current_video_id:
                return "当前没有视频。"
            row = ctx.select()
            jobs = pending.for_task(self.conversation_id, row.task_id)
            return "\n".join([progress(row), *(f"{state}  {body}" for state, body in jobs)])
        if text == "/history" or text.startswith("/history "):
            page = text.partition(" ")[2].strip() or "1"
            if not page.isdecimal() or len(page) > 8 or int(page) < 1:
                return "用法 /history [正整数页码]"
            labels = {r.id: f"{n}. {r.title}" for n, r in enumerate(ctx.videos(), 1)}
            blocks = []
            for turn in self.store.turns(limit=10, offset=(int(page) - 1) * 10):
                label = "、".join(labels.get(key, "历史视频") for key in turn.scope) or "普通对话"
                blocks.append(
                    f"[{turn.time.astimezone():%H:%M}]【{label}】"
                    + ("（已更正）" if turn.invalidated else "")
                    + "\n"
                    + turn.text()
                )
            return "\n".join(blocks) or "暂无对话记录。"
        if text == "/compact":
            if self.policy.mode == "off" or not self.policy.enabled():
                return "上下文压缩或历史注入已关闭。"
            model = self.metered()
            history = History(self.store, self.policy, model)
            try:
                labels = {r.id: f"{i}. {r.title}" for i, r in enumerate(ctx.videos(), 1)}
                reports = []
                for scope in self.store.scopes():
                    label = "、".join(labels.get(key, "历史视频") for key in scope) or "普通对话"
                    _, note = history.build(scope, "", manual=True)
                    reports.append(f"【{label}】{note}")
                return "\n".join(reports) or "没有新的早期问答需要压缩。"
            finally:
                self._trace_usage("手动压缩", model.usage)
        if text == "/clear":
            return self.clear()
        if text == "/help":
            return "\n".join(f"{c.name} {c.args}  {c.description}" for c in COMMANDS)
        return "未知命令，请输入 /help。"

    def notifications(self, include_waiting=False):
        for mid, title, question, status, error, answer, usage in pending.notices(
            self.conversation_id, include_waiting=include_waiting
        ):
            result = answer or ("续答失败，" + error if error else "等待解析或正在续答")
            print(f"【{title}】{question}\n{result}", flush=True)
            if self.trace and usage:
                self._trace_usage("后台续答", Usage(**usage))
            if status in ("FAILED", "COMPLETED"):
                pending.acknowledge(self.conversation_id, mid)

    def loop(self):
        print("欢迎使用 VideoMind。直接输入视频路径、链接或问题。")
        read = question_reader(COMMANDS, on_idle=self.notifications)
        self.notifications(True)
        while True:
            try:
                text = read().strip()
                self.notifications()
                if not text:
                    continue
                if text == "/exit":
                    return
                if text.startswith("/"):
                    print(self.command(text))
                    continue
                source, question = extract_source(text)
                if source:
                    print(self.register(source), flush=True)
                    if not question.replace("【本轮视频来源】", "").strip(" ，。:："):
                        continue

                print(self.ask(question.replace("【本轮视频来源】", "当前视频")))
            except (EOFError, KeyboardInterrupt):
                return
            except APIError as exc:
                print(f"模型调用失败（{type(exc).__name__}），请检查配置和模型能力。")
            except (OSError, ValueError) as exc:
                print(f"处理失败，{exc}")


def run():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="VideoMind 视频 Agent")
    parser.add_argument("--session", default="default", help="会话名")
    parser.add_argument(
        "--vision",
        action="store_true",
        help="授权向阿里云发送截图，需配置 DASHSCOPE_VISION_ENABLED=true",
    )
    parser.add_argument("--trace", action="store_true", help="显示工具、检索排名、上下文估算及主模型 Token 用量")
    parser.add_argument("--init-db", action="store_true", help="初始化或更新数据库表结构后退出")
    parser.add_argument("--reindex", action="store_true", help="补建已就绪片段的 E5 向量并退出")
    parser.add_argument("--cache", choices=("migrate", "stats"), help="整理旧缓存或查看磁盘缓存统计")
    args = parser.parse_args()
    load_environment()
    try:
        if args.cache == "stats":
            print(cache.report())
            return
        if args.cache == "migrate":
            print("迁移的目录或文件数", cache.migrate())
            return
        if args.init_db:
            print("已初始化", initialize())
            return
        if args.reindex:
            from videomind.workflow.index import IndexService

            print("新增或更新向量", IndexService().backfill())
            return
        cache.migrate()
        VideoMindCLI(args.session, vision=args.vision, trace=args.trace).loop()
    except psycopg.Error:
        sys.exit("无法连接或初始化 PostgreSQL，请检查 .env 和 pgvector。")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))

"""终端负责解析本地输入、确认操作和展示会话结果。"""

import argparse
import re
import sys
from pathlib import Path

import psycopg
from openai import APIError

from videomind.cli.commands import COMMANDS
from videomind.cli.terminal import question_reader
from videomind.config import load_environment
from videomind.context.session import progress
from videomind.core.runtime import Usage, service_error
from videomind.service import ChatService
from videomind.storage import cache
from videomind.storage.database import initialize
from videomind.video.online import canonical_url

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


def write_trace(*parts):
    print(*parts, file=sys.stderr)


class VideoMindCLI:
    def __init__(self, session, *, vision=False, trace=False):
        self.session = session
        self.chat = ChatService.open(
            "cli:" + session, session, vision=vision, trace=write_trace if trace else None
        )

    def ask(self, question):
        reply = self.chat.ask(question)
        if reply.wait_status == "COMPLETED":
            return reply.text + "，可在 /history 中查看。"
        return reply.text

    def clear(self):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            return "非交互环境无法确认，已取消清空。"
        snapshot = self.chat.clear_snapshot()
        try:
            reply = input(
                f"将永久删除会话「{self.session}」全部视频的对话、摘要及记忆向量，保留视频和任务。\n输入「确认清空」继续，回车取消 > "
            )
        except (KeyboardInterrupt, EOFError):
            return "已取消清空。"
        if reply != "确认清空":
            return "已取消清空。"
        self.chat.clear(snapshot)
        return "已清空当前会话记忆，视频与任务已保留。"

    def cache_command(self, args):
        apply = args[-1:] == ["--apply"]
        if apply:
            args = args[:-1]
        cleanup = args[:1] in (["expired"], ["clean"])
        if apply and not cleanup:
            raise ValueError("请使用 /cache expired --apply 或 /cache clean 编号 --apply")
        if args == ["expired"]:
            return self.chat.cache_report(expired=True, clean=True, apply=apply)
        if not args:
            return self.chat.cache_report()
        if (args[:1] == ["clean"] and len(args) == 2) or (not cleanup and len(args) == 1):
            return self.chat.cache_report(args[-1], clean=cleanup, apply=apply)
        raise ValueError("用法 /cache [编号 | expired | clean 编号] [--apply]")

    def _scope_label(self):
        labels = {r.id: f"{n}. {r.title}" for n, r in enumerate(self.chat.videos(), 1)}

        def label(scope):
            return "、".join(labels.get(key, "历史视频") for key in scope) or "普通对话"

        return label

    def command(self, text):
        if text.split()[:1] == ["/cache"]:
            return self.cache_command(text.split()[1:])
        if text == "/videos":
            return self.chat.listing()
        if text == "/progress":
            row, jobs = self.chat.progress()
            if not row:
                return "当前没有视频。"
            return "\n".join([progress(row), *(f"{state}  {body}" for state, body in jobs)])
        if text == "/history" or text.startswith("/history "):
            page = text.partition(" ")[2].strip() or "1"
            if not page.isdecimal() or len(page) > 8 or int(page) < 1:
                return "用法 /history [正整数页码]"
            label = self._scope_label()
            blocks = []
            for turn in self.chat.history(limit=10, offset=(int(page) - 1) * 10):
                blocks.append(
                    f"[{turn.time.astimezone():%H:%M}]【{label(turn.scope)}】"
                    + ("（已更正）" if turn.invalidated else "")
                    + "\n"
                    + turn.text()
                )
            return "\n".join(blocks) or "暂无对话记录。"
        if text == "/compact":
            reports = self.chat.compact()
            if reports is None:
                return "上下文压缩或历史注入已关闭。"
            label = self._scope_label()
            return (
                "\n".join(f"【{label(scope)}】{note}" for scope, note in reports)
                or "没有新的早期问答需要压缩。"
            )
        if text == "/clear":
            return self.clear()
        if text == "/help":
            return "\n".join(f"{c.name} {c.args}  {c.description}" for c in COMMANDS)
        return "未知命令，请输入 /help。"

    def notifications(self, include_waiting=False):
        for mid, title, question, status, error, answer, usage in self.chat.notices(
            include_waiting=include_waiting
        ):
            result = answer or ("续答失败，" + error if error else "等待解析或正在续答")
            print(f"【{title}】{question}\n{result}", flush=True)
            if self.chat.trace and usage:
                self.chat.trace("[后台续答]", Usage(**usage).summary())
            if status in ("FAILED", "COMPLETED"):
                self.chat.acknowledge(mid)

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
                    print(self.chat.register(source), flush=True)
                    if not question.replace("【本轮视频来源】", "").strip(" ，。:："):
                        continue

                print(self.ask(question.replace("【本轮视频来源】", "当前视频")))
            except (EOFError, KeyboardInterrupt):
                return
            except APIError as exc:
                print(service_error(exc))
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
    parser.add_argument(
        "--trace", action="store_true", help="显示工具、检索排名、上下文估算及主模型 Token 用量"
    )
    parser.add_argument("--init-db", action="store_true", help="初始化或更新数据库表结构后退出")
    parser.add_argument("--reindex", action="store_true", help="补建已就绪片段的 百炼向量并退出")
    parser.add_argument("--cache", choices=("migrate", "stats"), help="整理旧缓存或查看磁盘缓存统计")
    args = parser.parse_args()
    load_environment()
    if args.trace:
        from videomind.core.observability import configure
        configure("cli")
    try:
        if args.cache == "stats":
            from videomind.storage import asr
            print(cache.report())
            print(asr.report())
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

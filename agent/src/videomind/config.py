"""模型环境变量与命令行数据库配置。"""

import os
import tomllib
from dataclasses import dataclass, fields

from videomind.core.context import DEFAULT_LIMIT


@dataclass(frozen=True)
class SessionOptions:
    """可独立于命令行构造的问答设置。"""

    strategy: str = "auto"
    max_calls: int = 22
    history_chars: int = 3000
    history_tokens: int | None = None
    context_tokens: int = DEFAULT_LIMIT
    vision: bool = False
    trace: bool = False
    refresh: bool = False
    within_chapter: int | None = None
    fixed_range: bool = False

    @classmethod
    def from_args(cls, args):
        values = {f.name: getattr(args, f.name) for f in fields(cls) if f.name != "fixed_range"}
        return cls(**values, fixed_range=bool(args.region))


def model_identity():
    """章节与深度任务共用原始配置值，保持旧缓存键不变。"""
    return os.getenv("BASE_URL"), os.getenv("MODEL")


def database_dsn():
    return os.getenv("VIDEOMIND_POSTGRES_DSN")


def model_from_env():
    from langchain_openai import ChatOpenAI

    values = [(value or "").strip() for value in (os.getenv("API_KEY"), *model_identity())]
    if not all(values):
        raise ValueError("请设置环境变量 API_KEY、BASE_URL、MODEL")
    return ChatOpenAI(api_key=values[0], base_url=values[1], model=values[2], timeout=45, max_retries=0)


def configure_memory(args, local_pg):
    """只在命令行入口显式传入本机配置，避免测试读取真实会话。"""
    args.memory_dsn = None
    settings = {}
    if local_pg is not None and local_pg.is_file():
        try:
            with local_pg.open("rb") as config:
                settings = tomllib.load(config)
        except (ValueError, OSError):
            raise ValueError(f"无法读取 {local_pg}，请检查权限和 TOML 格式") from None
    if args.session is None:
        args.session = settings.get("session")
    if args.session is not None and (
        not isinstance(args.session, str) or not args.session.strip() or len(args.session) > 64
    ):
        raise ValueError("PostgreSQL 需要 1 到 64 个字符的会话名，请设置 --session 或本机 session")
    args.memory_dsn = database_dsn() or settings.get("dsn")
    if not isinstance(args.memory_dsn, str) or not args.memory_dsn.strip():
        raise ValueError("请设置 VIDEOMIND_POSTGRES_DSN 或本机 dsn")

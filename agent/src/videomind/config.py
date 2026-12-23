"""模型环境变量与命令行数据库配置。"""

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

from dotenv import dotenv_values

from videomind.core.context import DEFAULT_LIMIT


def load_environment(path=Path(".env")):
    """只在入口加载当前项目配置。非空文件值优先，空项保留已有环境变量。"""
    if Path(path).is_file():
        values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
        os.environ.update({key: value for key, value in values.items() if value and value.strip()})


def setting(name, default, minimum=0):
    key = "VIDEOMIND_" + name
    raw = os.getenv(key, str(default)).strip()
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 9 or int(raw) < minimum:
        raise ValueError(f".env 中 {key} 需要填写不小于 {minimum} 的整数")
    return int(raw)


@dataclass(frozen=True)
class SessionOptions:
    """可独立于命令行构造的问答设置。"""

    strategy: str = "auto"
    max_calls: int = 96
    history_chars: int = 30000
    history_tokens: int | None = 32000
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
    return ChatOpenAI(api_key=values[0], base_url=values[1], model=values[2], timeout=120, max_retries=0,
                      max_tokens=setting("MAX_OUTPUT_TOKENS", 8192, 1))


def configure_memory(args):
    """读取由入口加载的 .env 或显式环境变量，不再读取第二份配置文件。"""
    args.memory_dsn = None
    if args.session is None:
        args.session = os.getenv("VIDEOMIND_SESSION") or None
    if args.session is not None and (
        not isinstance(args.session, str) or not args.session.strip() or len(args.session) > 64
    ):
        raise ValueError("会话名需要 1 到 64 个字符，请检查 --session 或 VIDEOMIND_SESSION")
    args.memory_dsn = database_dsn()
    if not isinstance(args.memory_dsn, str) or not args.memory_dsn.strip():
        raise ValueError("请在 .env 中设置 VIDEOMIND_POSTGRES_DSN")


ASR_MODELS = ("fun-asr-realtime", "fun-asr-realtime-2026-02-28")


def asr_model():
    model = os.getenv("ASR_MODEL", ASR_MODELS[0]).strip()
    if model not in ASR_MODELS:
        raise ValueError("请在 .env 中将 ASR_MODEL 设置为 fun-asr-realtime")
    return model


def asr_settings():
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("请在 .env 填写北京地域的 DASHSCOPE_API_KEY，或提供 SRT 字幕")
    workspace = os.getenv("DASHSCOPE_WORKSPACE_ID", "").strip()
    if workspace and not re.fullmatch("[A-Za-z0-9-]{1,63}", workspace):
        raise ValueError("请检查 .env 中的 DASHSCOPE_WORKSPACE_ID")
    host = (
        f"https://{workspace}.cn-beijing.maas.aliyuncs.com" if workspace else "https://dashscope.aliyuncs.com"
    )
    return key, host

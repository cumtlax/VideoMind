"""模型环境变量与数据库配置。"""

import os
import re
from pathlib import Path

from dotenv import dotenv_values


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


def database_dsn():
    return os.getenv("VIDEOMIND_POSTGRES_DSN")


def upload_dir() -> Path:
    value = os.getenv("VIDEOMIND_UPLOAD_DIR", ".videomind/uploads").strip()
    path = Path(value).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _model(key, default):
    return os.getenv(key, "").strip() or default


def embedding_model():
    return _model("DASHSCOPE_EMBEDDING_MODEL", "qwen3.7-text-embedding")


def rerank_model():
    return _model("DASHSCOPE_RERANK_MODEL", "qwen3.7-text-rerank")


def audio_model():
    return _model("DASHSCOPE_AUDIO_MODEL", "qwen-audio-3.1-understanding")


def vlm_model():
    return _model("DASHSCOPE_VLM_MODEL", "qwen3-vl-plus")


def ocr_model():
    return _model("DASHSCOPE_OCR_MODEL", "qwen-vl-ocr")


def model_from_env():
    from langchain_openai import ChatOpenAI

    key, host = asr_settings()
    return ChatOpenAI(
        api_key=key,
        base_url=host + "/compatible-mode/v1",
        model=_model("MODEL", "deepseek-v4.1-flash"),
        extra_body={"enable_thinking": False},
        timeout=setting("MODEL_CALL_SECONDS", 30, 1),
        max_retries=0,
        max_tokens=setting("MAX_OUTPUT_TOKENS", 8192, 1),
    )


ASR_MODELS = ("fun-asr-realtime", "fun-asr-realtime-2026-02-28")


def asr_model():
    model = os.getenv("ASR_MODEL", ASR_MODELS[0]).strip()
    if model not in ASR_MODELS:
        raise ValueError("请在 .env 中将 ASR_MODEL 设置为 fun-asr-realtime")
    return model


def asr_settings():
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("请在 .env 填写北京地域的 DASHSCOPE_API_KEY")
    workspace = os.getenv("DASHSCOPE_WORKSPACE_ID", "").strip()
    if workspace and not re.fullmatch("[A-Za-z0-9-]{1,63}", workspace):
        raise ValueError("请检查 .env 中的 DASHSCOPE_WORKSPACE_ID")
    host = (
        f"https://{workspace}.cn-beijing.maas.aliyuncs.com" if workspace else "https://dashscope.aliyuncs.com"
    )
    return key, host

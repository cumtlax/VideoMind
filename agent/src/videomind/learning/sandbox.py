"""Run only stored simulator functions inside QuickJS/WASM, never in Node's realm."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from threading import BoundedSemaphore

MAX_METHODS = 6
MAX_INPUT = 4096
_SLOTS = BoundedSemaphore(3)
_NODE = shutil.which("node")
_RUNNER = Path(__file__).resolve().parents[4] / "frontend/runtime.mjs"
if not _RUNNER.is_file():  # Docker installs the Python wheel separately.
    _RUNNER = Path("frontend/runtime.mjs").resolve()


def _number_list(text):
    """ASR 常用顿号或空格分隔数字。只转换完整序列，不从自然语言里猜值。"""
    body = text.replace("−", "-")
    if (body[0], body[-1]) in (("[", "]"), ("【", "】"), ("［", "］")):
        body = body[1:-1].strip()
    parts = re.split(r"(?:[ \t]*[,、，][ \t]*|[ \t]+)", body)
    if len(parts) > 1 and all(re.fullmatch(r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?", p) for p in parts):
        return [float(p) if "." in p else int(p) for p in parts]
    return None


def input_value(example):
    """JSON, name=value, named arguments or a plain string. No expression evaluation."""
    text = example.strip()
    if not text or len(text) > MAX_INPUT or "\x00" in text:
        raise ValueError("无效的演示输入")
    # 资料原文常带界面标签，如「输入: root = [2,1,3]」；只去掉整行的输入/输出标签，不猜表达式。
    text = re.sub(r"^(?:输入|input)\s*[:：]\s*", "", text, flags=re.I)
    text = "\n".join(line for line in text.splitlines()
                     if not re.match(r"^\s*(?:输出|output)\s*[:：]", line, re.I)).strip()
    if not text:
        raise ValueError("无效的演示输入")
    # 仅兼容完整数字列表，带引号的字符串交给 JSON 解码。
    single = re.sub(r"^[a-zA-Z_]\w*\s*=\s*", "", text)
    if single and (values := _number_list(single)) is not None:
        return values
    named = {}
    while match := re.match(r"([a-zA-Z_]\w*)\s*=\s*", text):
        name = match[1]
        if name in named:
            raise ValueError("输入参数重复")
        value, end = json.JSONDecoder().raw_decode(text, match.end())
        named[name] = value
        text = text[end:].lstrip(",， \r\n\t")
    if named:
        if text:
            raise ValueError("请使用 name=JSON 格式")
        return next(iter(named.values())) if len(named) == 1 else named
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        if text.startswith(("[", "{")):
            raise ValueError("请检查 JSON 格式") from None
        return text


def execute(programs, value):
    if not _NODE or not _RUNNER.is_file():
        raise RuntimeError("演示运行环境未安装，请检查 Node 与 frontend 依赖")
    payload = json.dumps([dict(program=p, input=value) for p in programs], allow_nan=False)
    if not 1 <= len(programs) <= MAX_METHODS or len(payload) > 400000:
        raise ValueError("演示程序过大")
    if not _SLOTS.acquire(timeout=3):
        raise RuntimeError("演示运行繁忙，请稍后重试")
    try:
        result = subprocess.run(
            [_NODE, "--max-old-space-size=64", str(_RUNNER)],
            input=payload.encode(), capture_output=True, cwd=_RUNNER.parent,
            env={k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}, timeout=3,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("演示执行超时") from None
    finally:
        _SLOTS.release()
    if result.returncode:
        # Only the repair prompt receives the short guest diagnostic.
        raise ValueError("运行失败 " + result.stderr.decode("utf8", "replace")[:180])
    rows = json.loads(result.stdout)
    if len(rows) != len(programs) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("运行结果无效")
    # JSONB and the renderer only accept bounded, finite data.
    def validate(item, depth=0):
        if depth > 16:
            raise ValueError("演示数据嵌套过深")
        if isinstance(item, dict):
            for k, v in item.items():
                validate(k, depth+1)
                validate(v, depth+1)
        elif isinstance(item, list):
            for v in item:
                validate(v, depth+1)
        elif isinstance(item, str) and ("\x00" in item or len(item) > 48000):
            raise ValueError("演示内容无效")
    validate(rows)
    json.dumps(rows, allow_nan=False, ensure_ascii=False).encode()
    return rows

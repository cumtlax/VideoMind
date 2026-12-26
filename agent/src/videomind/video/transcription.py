"""百炼 Fun-ASR 非实时 HTTP。按段上传音频，只有完整的最终句可进入缓存。"""

import base64
import io
import json
import subprocess
import sys
import time
import wave

import httpx

from videomind.config import asr_settings
from videomind.video.media import InvalidMedia, stamp

STEP = 90
REQUEST_SECONDS = 30
PATH = "/api/v1/services/aigc/multimodal-generation/generation"


def timed_phrases(row, start, end, text):
    """有些响应把多句合为一句。仅在词表完整且时间单调时按标点或停顿细分。"""
    words = row.get("words")
    fallback = [(start, end, text)]
    if not isinstance(words, list) or not words:
        return fallback
    groups = []
    phrase = ""
    first = last = start
    for word in words:
        if not isinstance(word, dict):
            return fallback
        a, b = word.get("begin_time"), word.get("end_time")
        if type(a) is not int or type(b) is not int or not start <= a / 1000 < b / 1000 <= end:
            return fallback
        a, b = a / 1000, b / 1000
        if a < last or not isinstance(word.get("text"), str):
            return fallback
        if phrase and (a - last >= 1 or phrase.rstrip().endswith(("。", "！", "？", ".", "!", "?"))):
            groups.append((first, last, phrase.strip()))
            phrase = ""
        if not phrase:
            first = a
        punctuation = word.get("punctuation") or ""
        if not isinstance(punctuation, str):
            return fallback
        phrase += word["text"] + punctuation
        last = b
    groups.append((first, last, phrase.strip()))
    joined = "".join(t for _, _, t in groups)
    if len(groups) < 2 or "".join(joined.split()) != "".join(text.split()):
        return fallback
    return groups


def parse_response(response, duration):
    if "text/event-stream" in response.headers.get("content-type", ""):
        records = (line[5:].strip() for line in response.iter_lines() if line.startswith("data:"))
    else:
        records = [response.text]
    sentences = {}
    pending = set()
    received = False
    for record in records:
        if not record or record == "[DONE]":
            continue
        try:
            output = json.loads(record)["output"]
            if not isinstance(output, dict):
                raise TypeError
            received = True
            row = output.get("sentence")
            if row is None and output.get("text") == "":
                continue
            number = row["sentence_id"]
            if type(number) is not int or not isinstance(row["text"], str):
                raise TypeError
            text = " ".join(row["text"].split())
            if row.get("sentence_end") is False:
                if text:
                    pending.add(number)
                continue
            if row.get("sentence_end") is not True:
                raise ValueError
            pending.discard(number)
            if not text:
                continue
            start, end = row["begin_time"], row["end_time"]
            if type(start) is not int or type(end) is not int:
                raise TypeError
            end = min(end / 1000, duration)
            if not 0 <= start / 1000 < end:
                raise ValueError
            sentences[number] = timed_phrases(row, start / 1000, end, text)
        except (KeyError, ValueError, TypeError):
            raise ValueError("百炼 ASR 返回格式或时间戳异常，该段未缓存。") from None
    if pending or not received:
        raise ValueError("百炼 ASR 响应不完整，该段未缓存。")
    return sorted(part for group in sentences.values() for part in group)


def request_block(pcm, rate, model, *, force_mp3=False):
    if not any(pcm):
        return []
    key, host = asr_settings()
    duration = len(pcm) / (rate * 2)
    if duration > 12 or force_mp3:
        # 控制 JSON 请求大小。30 秒音频编码后约 240 KB（含 Base64）。
        encoded = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "s16le",
                "-ar",
                str(rate),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "48k",
                "-f",
                "mp3",
                "pipe:1",
            ],
            input=pcm,
            capture_output=True, check=False,
            timeout=60,
        )
        if encoded.returncode or not encoded.stdout:
            raise ValueError("FFmpeg 无法编码 MP3，请检查 libmp3lame 支持")
        fmt, binary = "mp3", encoded.stdout
    else:
        with io.BytesIO() as data:
            with wave.open(data, "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(pcm)
            fmt, binary = "wav", data.getvalue()
    audio = base64.b64encode(binary).decode("ascii")
    payload = {
        "model": model,
        "input": {
            "messages": [{"role": "user", "content": [{"audio": f"data:audio/{fmt};base64," + audio}]}]
        },
        "parameters": {"format": fmt, "vad_enabled": True},
        "resources": [],
    }
    headers = {"Authorization": "Bearer " + key, "X-DashScope-SSE": "enable"}
    for attempt in range(3):
        try:
            response = httpx.post(
                host + PATH, headers=headers, json=payload, timeout=120, follow_redirects=False
            )
        except httpx.HTTPError:
            if attempt == 0:
                time.sleep(1)
                continue
            raise ValueError("百炼 ASR 网络异常或超时，请检查网络后重试。") from None
        status = response.status_code
        if status == 200:
            return parse_response(response, duration)
        if status == 400 and fmt == "wav":
            # 短尾段 WAV 可能被拒绝。只重编码本块，保留原始时长，不重复提交整段。
            return request_block(pcm,rate,model,force_mp3=True)
        if status in (401, 403):
            raise InvalidMedia(f"百炼 ASR 鉴权失败（{status}），请检查北京地域 DASHSCOPE_API_KEY 和模型权限。")
        if attempt == 2 or (status != 429 and status < 500):
            raise ValueError(f"百炼 ASR 请求失败（HTTP {status}），请检查模型、音频及服务额度。")
        time.sleep(2**attempt)


def recognize(model, wav, *, trace=False, origin=0):
    rate = wav.getframerate()
    if (rate, wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
        raise ValueError("需要 16 kHz 单声道 16 位 WAV")
    for offset in range(0, wav.getnframes(), REQUEST_SECONDS * rate):
        if trace:
            print(f"百炼 {model} · {stamp(origin + offset / rate)}", file=sys.stderr)
        pcm = wav.readframes(REQUEST_SECONDS * rate)
        for start, end, text in request_block(pcm, rate, model):
            yield offset / rate + start, offset / rate + end, text


def transcribe(audio, output, model_name):
    count = 0
    with wave.open(str(audio), "rb") as wav, output.open("w", encoding="utf-8") as f:
        for start, end, text in recognize(model_name, wav):
            count += 1
            times = f"{stamp(start)} --> {stamp(end)}".replace(".", ",")
            f.write(f"{count}\n{times}\n{text}\n\n")
    if not count:
        raise ValueError("未识别到语音，请提供外部 SRT")

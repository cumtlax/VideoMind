"""百炼 Fun-ASR 非实时 HTTP。按请求块上传音频，只有完整的最终句可进入缓存。"""

import base64
import io
import json
import logging
import re
import subprocess
import time
import wave

import httpx

from videomind.config import asr_settings
from videomind.runtime.resources import slot
from videomind.runtime.telemetry import measure
from videomind.storage import asr, cache
from videomind.video.media import InvalidMedia, stamp
from videomind.video.vad import no_speech

REQUEST_SECONDS = 30
ASR_VERSION = "v3"  # 转写切句策略参与任务指纹和整轨缓存版本。
TAIL_TOLERANCE_MS = 150
PATH = "/api/v1/services/aigc/multimodal-generation/generation"


def timed_phrases(row, start, end, text):
    """有些响应把多句合为一句。仅在词表完整且时间单调时按标点或停顿细分。"""
    words = row.get("words")
    fallback = [(start, end, text)]
    if not isinstance(words, list) or not words:
        return fallback
    # 只按服务端实际词边界切原文。保留英文空格，不能用字符比例推算时间。
    offsets = [i for i, ch in enumerate(text) if not ch.isspace()]
    compact = "".join(text.split())
    aligned = []
    cursor = 0
    last = round(start * 1000)
    limit = round(end * 1000)
    for word in words:
        if not isinstance(word, dict):
            return fallback
        a, b = word.get("begin_time"), word.get("end_time")
        if type(a) is not int or type(b) is not int:
            return fallback
        if not last <= a < b or not isinstance(word.get("text"), str):
            return fallback
        if b > min(limit + TAIL_TOLERANCE_MS, row.get("end_time", limit)):
            return fallback
        last = b
        punctuation = word.get("punctuation") or ""
        if not isinstance(punctuation, str):
            return fallback
        token = "".join((word["text"] + punctuation).split())
        # 英文公式中可能有单独计时的空格。保留原文空格，不将它当作切句点。
        if not token and word["text"].isspace():
            continue
        if not token or not compact.startswith(token, cursor):
            return fallback
        if a < limit:
            aligned.append((a / 1000, min(b / 1000, end), offsets[cursor]))
        elif not aligned or aligned[-1][1] != end:
            return fallback
        # 编码填充可能覆盖几个短词。仅并入已到达边界的末句，不为尾词虚构时间。
        cursor += len(token)
    if cursor != len(compact):
        return fallback

    return _split_aligned(aligned, text) or fallback


def _split_aligned(aligned, text):
    groups = []
    first = 0
    commas = []
    for i, (_, b, pos) in enumerate(aligned):
        stop = aligned[i + 1][2] if i + 1 < len(aligned) else len(text)
        word = text[pos:stop].rstrip()
        if i + 1 < len(aligned):
            pause = aligned[i + 1][0] - b
            boundary = word.endswith(("。", "！", "？", "!", "?", "；", ";"))
            if word.endswith(".") and text[stop - 1].isspace():
                boundary = not re.fullmatch(r"(?:[A-Za-z]|Mr|Mrs|Dr|Ms|e\.g|i\.e)\.", word, re.IGNORECASE)
            if word.endswith(("，", ",")):
                commas.append(i)
            if not boundary and pause < 1:
                continue
        # 保住完整句的主语和谓语，仅对超长句在自然分句处拆开，避免零碎尾句。
        while b - aligned[first][0] > 10:
            cuts = [j for j in commas if 3 <= aligned[j][1] - aligned[first][0] <= 9
                    and b - aligned[j + 1][0] >= 3]
            if not cuts:
                break
            cut = min(cuts, key=lambda j: abs(aligned[j][1] - aligned[first][0] - 6))
            groups.append((aligned[first][0], aligned[cut][1], text[aligned[first][2]:aligned[cut+1][2]].strip()))
            first = cut + 1
        groups.append((aligned[first][0], b, text[aligned[first][2]:stop].strip()))
        first = i + 1
        commas.clear()
    return groups if len(groups) > 1 else []


def parse_response(response, duration, *, include_raw=False):
    if "text/event-stream" in response.headers.get("content-type", ""):
        records = (
            line[5:].strip()
            for line in response.iter_lines()
            if line.startswith("data:")
        )
    else:
        records = [response.text]
    result = _decode(records, duration)
    return result if include_raw else result[0]


def _decode(records, duration):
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
            sentences[number] = row
        except (KeyError, ValueError, TypeError):
            raise ValueError("百炼 ASR 返回格式或时间戳异常，该段未缓存。") from None
    if pending or not received:
        raise ValueError("百炼 ASR 响应不完整，该段未缓存。")
    raw = list(sentences.values())
    return _render(raw, duration), raw


def _render(raw, duration):
    rows = []
    for row in raw:
        if row["sentence_end"] is not True or not isinstance(row["text"], str):
            raise ValueError("无效的 ASR 最终句")
        start = row["begin_time"] / 1000
        end = min(row["end_time"] / 1000, duration)
        text = " ".join(row["text"].split())
        if not 0 <= start < end or not text:
            raise ValueError("无效的 ASR 时间范围")
        rows.extend(timed_phrases(row, start, end, text))
    return sorted(rows)


LOG = logging.getLogger(__name__)


class BlockError(ValueError):
    """音频请求块处理失败，不能将失败当作静音。"""


class AudioRejected(BlockError):
    """400 且可能与音频长度或编码有关。"""


def error_info(response, key):
    # 只保留服务端诊断字段，不打印请求、原始响应或音频。
    try:
        data = response.json()
        if not isinstance(data, dict):
            data = {}
    except ValueError:
        data = {}
    if not data and "text/event-stream" in response.headers.get("content-type", ""):
        for line in response.iter_lines():
            if line.startswith("data:"):
                try:
                    event = json.loads(line[5:])
                except ValueError:
                    continue
                if isinstance(event, dict):
                    data = event
                    if data.get("code") or data.get("error"):
                        break
    error = data.get("error")
    if not isinstance(error, dict):
        error = {}

    def safe(value, limit):
        if not isinstance(value, str):
            return ""
        value = value.replace(key, "***")
        value = re.sub(
            r"(?i)bearer\s+\S+|sk-[\w-]+|data:audio/\S+|https?://\S+|[A-Za-z0-9+/=]{64,}",
            "***",
            value,
        )
        return " ".join(value.split())[:limit]

    code = safe(data.get("code") or error.get("code"), 48)
    rid = safe(
        data.get("request_id")
        or error.get("request_id")
        or response.headers.get("x-request-id"),
        56,
    )
    message = safe(data.get("message") or error.get("message"), 120)
    return f"百炼 ASR HTTP {response.status_code} code={code or '-'} request_id={rid or '-'} {message}".strip()


def request_block(pcm, rate, model, *, folder=None):
    if not any(pcm):
        return []
    key, host = asr_settings()
    duration = len(pcm) / (rate * 2)
    scope, digest = asr.identity(host, model, rate, pcm)
    folder = folder or cache.folder("videos", digest[:24])
    with cache.lock("asr-" + digest[:4], timeout=-1):
        rows = asr.lookup(folder, digest, lambda raw: _render(raw, duration))
        if rows is not None:
            asr.record(scope, digest, duration, "hit")
            return rows

        def record(event, status=None):
            asr.record(scope, digest, duration, event, status=status)

        rows, raw = _submit(pcm, rate, model, key, host, record)
        asr.save(folder, digest, raw)
        record("success")
        return rows


def _submit(pcm, rate, model, key, host, record, *, force_mp3=False, reviewed=False):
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
            capture_output=True,
            check=False,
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
            "messages": [
                {
                    "role": "user",
                    "content": [{"audio": f"data:audio/{fmt};base64," + audio}],
                }
            ]
        },
        "parameters": {"format": fmt, "vad_enabled": True},
        "resources": [],
    }
    headers = {"Authorization": "Bearer " + key, "X-DashScope-SSE": "enable"}
    for attempt in range(asr.MAX_POSTS):
        try:
            with measure("asr", model=model) as event, slot("ASR", event):
                record("post")
                response = httpx.post(
                    host + PATH,
                    headers=headers,
                    json=payload,
                    timeout=120,
                    follow_redirects=False,
                )
                if event is not None:
                    event["http_status"] = response.status_code
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
            record("failure")
            if attempt == 0:
                time.sleep(1)
                continue
            raise asr.SubmissionStopped("百炼 ASR 连接失败，请稍后重试。") from None
        except httpx.HTTPError:
            record("uncertain")
            raise asr.SubmissionStopped("百炼 ASR 已提交但结果未知，已暂停重复请求。") from None
        status = response.status_code
        if status == 200:
            try:
                return parse_response(response, duration, include_raw=True)
            except ValueError as exc:
                record("uncertain", status)
                raise asr.SubmissionStopped(str(exc)) from exc
        if status in (408, 504):
            record("uncertain", status)
            raise asr.SubmissionStopped(f"百炼 ASR HTTP {status}，处理结果未知，已暂停重复请求。")
        record("failure" if status == 429 or status >= 500 else "rejected", status)
        detail = error_info(response, key)
        if status == 400:
            LOG.warning("%s (%s, %.3fs)", detail, fmt, duration)
        if status == 400 and any(
            token in detail.lower()
            for token in (
                "invalidmodel",
                "modelnotfound",
                "invalidapikey",
                "accessdenied",
                "permission",
                "unsupportedmodel",
                "inappropriate",
                "datasafe",
                "quota",
            )
        ):
            raise InvalidMedia(detail)
        if status == 400 and response.content.strip() == b"{}" and not reviewed:
            reviewed = True
            if no_speech(pcm, rate):
                LOG.info("百炼音频复核未检测到人声，保留空字幕区间")
                return [], []
        if status == 400 and fmt == "wav":
            # 短尾段 WAV 可能被拒绝。只重编码本块，保留原始时长，不重复提交整段。
            return _submit(pcm, rate, model, key, host, record, force_mp3=True, reviewed=reviewed)
        if status == 400:
            raise AudioRejected(f"{detail} ({fmt}, {duration:.3f}s)")
        if status in (401, 403):
            raise InvalidMedia(
                f"百炼 ASR 鉴权失败（{status}），请检查北京地域 DASHSCOPE_API_KEY 和模型权限。"
            )
        if attempt == asr.MAX_POSTS - 1 or (status != 429 and status < 500):
            if 400 <= status < 500 and status != 429:
                raise InvalidMedia(detail)
            raise asr.SubmissionStopped(detail)
        time.sleep(2**attempt)


def recognize(model, wav, *, process=None, max_frames=None, folder=None, check=None, gaps=None):
    rate = wav.getframerate()
    if (rate, wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
        raise ValueError("需要 16 kHz 单声道 16 位 WAV")
    missing = 0
    total = wav.getnframes()
    if max_frames is not None:
        total = min(total, max_frames)
    block = REQUEST_SECONDS * rate

    def decode(offset, pcm):
        nonlocal missing
        if check is not None and check():
            raise BlockError("任务已暂停或取消")
        try:
            rows = process(offset, pcm, rate) if process else request_block(pcm, rate, model, folder=folder)
        except AudioRejected as exc:
            # 仅拆分明确被拒的音频。30 → 15 → 7.5 秒，切点对齐 16 位采样。
            size = len(pcm) // 2
            if size >= 15 * rate:
                mid = size // 2
                yield from decode(offset, pcm[:2 * mid])
                yield from decode(offset + mid, pcm[2 * mid:])
                return
            start, end = offset / rate, (offset + size) / rate
            detail = f"语音识别失败 {stamp(start)}–{stamp(end)}（第{offset // block + 1}块，{rate} Hz）：{exc}"
            missing += size
            if gaps is None or missing > min(total // 4, block):
                raise BlockError(detail) from exc
            LOG.warning("%s", detail)
            if gaps and gaps[-1][1] == start:
                start = gaps.pop()[0]
            gaps.append((start, end))
            return
        for start, end, text in rows:
            yield offset / rate + start, offset / rate + end, text

    offset = 0
    while offset < total:
        remaining = total - offset
        count = min(block, remaining)
        # 真正的末尾不足半秒时，从上一块借样本，不丢音频且不超过接口上限。
        if block < remaining < block + rate // 2:
            count = remaining - rate // 2
        yield from decode(offset, wav.readframes(count))
        offset += count


def transcribe(audio, output, model_name, *, folder=None, check=None):
    gaps = []
    with wave.open(str(audio), "rb") as wav, output.open("w", encoding="utf-8") as f:
        rows = recognize(model_name, wav, folder=folder, check=check, gaps=gaps)
        for count, (start, end, text) in enumerate(rows, 1):
            times = f"{stamp(start)} --> {stamp(end)}".replace(".", ",")
            f.write(f"{count}\n{times}\n{text}\n\n")
    return gaps

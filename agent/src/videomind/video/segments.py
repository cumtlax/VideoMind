"""按绝对时间提取音频。缓存原子提交，静音和未处理是两种不同状态。"""

import json
import logging
import math
import subprocess
import sys
import wave
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from videomind.storage import cache
from videomind.video.media import Cue, stamp
from videomind.video.transcription import (
    ASR_VERSION,
    STEP,
    AudioRejected,
    BlockError,
    recognize,
    request_block,
)


def duration_of(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return round(seconds, 3) if 0.001 <= seconds < 360000 else None


def atomic_write(path, text):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(text, encoding="utf-8", newline="\n")
        staged.replace(path)


class Segments:
    def __init__(
        self, video, folder, duration, model_name, refresh=False, *, track=None
    ):
        self.key = folder.name
        self.video = video
        self.duration = duration
        self.count = math.ceil(duration / STEP)
        self.missing_audio = {}  # 分段编号 -> 原片绝对毫秒区间，空字幕不等于识别失败。
        self.model_name = model_name
        self.remote = track is not None
        identity = json.dumps(["fun-asr-http-v2", ASR_VERSION, duration, STEP, model_name, track])
        root = folder / ("segments-" + sha256(identity.encode()).hexdigest()[:24])
        root.mkdir(parents=True, exist_ok=True)
        # 手动刷新开启新一代分段，未完成的区间不能混入旧结果。
        marker = root / "generation"
        generation = (
            marker.read_text(encoding="ascii", errors="replace")
            if marker.exists()
            else "0"
        )
        if (
            refresh
            or not generation
            or len(generation) > 32
            or any(c not in "0123456789abcdef" for c in generation)
        ):
            generation = uuid4().hex
            atomic_write(marker, generation)
        self.folder = root / generation
        self.folder.mkdir(exist_ok=True)

    def bounds(self, number):
        if not 0 <= number < self.count:
            raise ValueError("无效的分段编号")
        return number * STEP, min(self.duration, (number + 1) * STEP)

    def cached(self, number):
        rows = self._cached(number)
        cache.record(self.key, "ASR 分段", rows is not None)
        return rows

    def _cached(self, number):
        path = self.folder / f"{number}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            start, end = self.bounds(number)
            if data["range"] != [start, end] or not isinstance(data["cues"], list):
                return None
            rows = tuple(Cue(**row) for row in data["cues"])
            last = start
            for n, row in enumerate(rows, 1):
                if (
                    row.id != self.cue_id(number, n)
                    or not last <= row.start < row.end <= end
                    or not isinstance(row.text, str)
                    or not row.text.strip()
                ):
                    return None
                last = row.start
            gaps = self._gaps(data, start, end)
            self.missing_audio[number] = gaps
            return rows
        except (ValueError, TypeError, KeyError, OSError):
            return None

    @staticmethod
    def cue_id(number, ordinal):
        # 固定编号空间保证乱序解析不会改变已经引用的 ID。
        return f"S{number * 100000 + ordinal:04}"

    @staticmethod
    def _gaps(data, start, end):
        gaps = data.get("missing_audio_ms", [])
        if not isinstance(gaps, list) or not all(
            isinstance(pair, list) and len(pair) == 2 and all(type(t) is int for t in pair)
            and round(start*1000) <= pair[0] < pair[1] <= round(end*1000) for pair in gaps
        ):
            raise ValueError("无效的音频缺口记录")
        return gaps

    def _block(self, number, offset, pcm, rate, *, compensate=False, gaps=None):
        if gaps is None:
            gaps = []
        before = len(gaps)
        start = self.bounds(number)[0] + offset / rate
        end = start + len(pcm) / (2 * rate)
        path = self.folder / f"block-{number}-{offset}-{len(pcm)}.json"
        split = False
        signature = sha256(pcm).hexdigest()
        if cache.safe(path) and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf8"))
                split = data["sha256"] == signature and data.get("split") is True
                rows = data.get("rows")
                if (
                    data["sha256"] == signature
                    and isinstance(rows, list)
                    and all(
                        0 <= a < b <= len(pcm) / (2 * rate)
                        and isinstance(text, str)
                        and text.strip()
                        for a, b, text in rows
                    )
                ):
                    gaps.extend(self._gaps(data, start, end))
                    return rows
            except (ValueError, KeyError, OSError, TypeError, AttributeError):
                pass
        if not any(pcm):
            logging.getLogger(__name__).info(
                "%s 未检测到人声，跳过语音转写", stamp(self.bounds(number)[0] + offset / rate)
            )
            return []
        samples = len(pcm) // 2
        # 首次失败按 10 秒切分。补偿时仅把未成功的小块继续拆到 5 秒。
        chunk = rate * (5 if compensate and samples <= 10 * rate else 10)
        if compensate and 5 * rate < samples <= 10 * rate:
            split = True
        if not split or samples <= chunk:
            try:
                rows = request_block(pcm, rate, self.model_name, folder=self.folder.parent.parent)
                split = False
            except AudioRejected as exc:
                position = stamp(self.bounds(number)[0] + offset / rate)
                if samples <= chunk:
                    if compensate:
                        logging.getLogger(__name__).warning(
                            "%s 语音识别仍拒绝该段音频且无法确认人声（%s），按资料缺失跳过",
                            position, exc,
                        )
                        interval = [round(start * 1000), round(end * 1000)]
                        gaps.append(interval)
                        atomic_write(path, json.dumps({"sha256": signature, "rows": [],
                                                       "missing_audio_ms": [interval]}))
                        return []
                    raise BlockError(f"{position} {exc}") from exc
                logging.getLogger(__name__).warning(
                    "%s 音频改用 %g 秒分块：%s", position, chunk / rate, exc
                )
                atomic_write(path, json.dumps({"sha256": signature, "split": True}))
                split = True
        if split:
            rows = []
            failed = None
            for i in range(0, samples, chunk):
                try:
                    sub = self._block(
                        number,
                        offset + i,
                        pcm[i * 2 : (i + chunk) * 2],
                        rate,
                        compensate=compensate, gaps=gaps,
                    )
                except BlockError as exc:
                    failed = failed or exc
                    continue
                rows.extend((a + i / rate, b + i / rate, text) for a, b, text in sub)
            if failed:
                raise failed
        atomic_write(
            path, json.dumps({"sha256": signature, "rows": rows, "missing_audio_ms": gaps[before:]}, ensure_ascii=False)
        )
        return rows

    def transcribe(self, number, trace=False, *, compensate=False):
        start, end = self.bounds(number)
        with cache.temporary() as tmp:
            work = Path(tmp)
            source = (
                self.video.audio_section(work, start, end)
                if self.remote
                else self.video
            )
            audio = work / "part.wav"
            args = ["ffmpeg", "-nostdin", "-v", "error"]
            if not self.remote:
                args += ["-ss", str(start)]
            args += [
                "-i",
                str(source.resolve()),
                "-map",
                "0:a:0",
                "-t",
                str(end - start),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(audio),
            ]
            result = subprocess.run(args, capture_output=True, check=False, timeout=90)
            if result.returncode or not audio.is_file():
                raise ValueError("FFmpeg 无法提取该段音频")
            rows = []
            gaps = []
            with wave.open(str(audio), "rb") as wav:
                length = wav.getnframes() / wav.getframerate()
                if self.remote and (not length or length + 1 < end - start):
                    raise ValueError("平台返回的音频片段不完整")
                if length:
                    for a, b, text in recognize(
                        self.model_name,
                        wav,
                        trace=trace,
                        origin=start,
                        max_frames=round((end - start) * wav.getframerate()),
                        process=lambda offset, pcm, rate: self._block(
                            number, offset, pcm, rate, compensate=compensate, gaps=gaps
                        ),
                    ):
                        a, b = (
                            max(start, round(start + a, 3)),
                            min(end, round(start + b, 3)),
                        )
                        text = " ".join(text.split())
                        if text and a < b:
                            rows.append((a, b, text))
            cues = tuple(
                Cue(self.cue_id(number, i), *row)
                for i, row in enumerate(sorted(rows), 1)
            )
            self.missing_audio[number] = gaps
            data = {"range": [start, end], "cues": [asdict(c) for c in cues], "missing_audio_ms": gaps}
            atomic_write(
                self.folder / f"{number}.json", json.dumps(data, ensure_ascii=False)
            )
            # 完整分段已原子写入，临时断点仅在失败期间保留。
            for checkpoint in self.folder.glob(f"block-{number}-*.json"):
                relative = checkpoint.relative_to(self.folder.parent.parent).as_posix()
                if (
                    cache.safe(checkpoint)
                    and checkpoint.is_file()
                    and cache.managed("videos", relative)
                ):
                    checkpoint.unlink(missing_ok=True)
        if trace:
            print(
                f"分段 {number + 1}/{self.count} · {stamp(start)}–{stamp(end)} · {len(cues)} 条",
                file=sys.stderr,
            )
        return cues

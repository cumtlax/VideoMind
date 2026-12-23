"""视频的处理范围与可查询快照。单个工作线程依次转写，问答始终读取同一版索引。"""
import math
import re
import subprocess
import sys
import wave
from contextvars import copy_context
from dataclasses import dataclass
from threading import Event, Lock, Thread

from videomind.rag.embedding import ensure_model
from videomind.rag.retrieval import Retriever, mostly_english
from videomind.video.media import stamp
from videomind.video.segments import Segments


def timestamp(value):
    fields = value.split(":")
    if len(fields) > 3 or not re.fullmatch(r"(?:\d+:){0,2}\d+(?:\.\d+)?", value):
        raise ValueError("时间请用非负秒数、分:秒或时:分:秒")
    total = 0
    for i, part in enumerate(fields):
        n = float(part)
        if not math.isfinite(n) or (i and n >= 60):
            raise ValueError("时间格式无效")
        total = total * 60 + n
    return total


def time_range(values):
    if len(values) != 2:
        raise ValueError("用法：/range 10:00 12:00")
    start, end = map(timestamp, values)
    if not 0 <= start < end < 360000:
        raise ValueError("结束时间需要晚于开始时间，并小于 100 小时")
    return start, end


def question_range(text):
    """只识别显式的时间定位，不把目标值、缓存时长等数字当成播放位置。"""
    clock = r"(?<![\d:])(?:\d+:){1,2}\d{2}(?:\.\d+)?(?![\d:])"
    match = re.search(f"({clock})\\s*(?:至|到|[-–~])\\s*({clock})", text)
    if match:
        return time_range(match.groups())
    match = re.search(r"第?\s*(\d+)\s*(分钟|秒)\s*(?:至|到|[-–~])\s*第?\s*(\d+)\s*\2", text)
    if match:
        unit = 60 if match[2] == "分钟" else 1
        return time_range([str(int(match[1])*unit), str(int(match[3])*unit)])
    match = re.search(r"第\s*(\d+)\s*(分钟|秒)(?:处|时|附近|左右|讲|说|的|$)", text)
    if match:
        point = int(match[1]) * (60 if match[2] == "分钟" else 1)
        return point, point + 60
    return None


def format_range(start, end):
    return f"{stamp(start)}–{stamp(end)}"


@dataclass(frozen=True)
class Snapshot:
    cues: tuple
    index: Retriever | None
    numbers: tuple
    coverage: str


class Timeline:
    def __init__(self, source, mode="auto", refresh=False, trace=False, download=False):
        self.source = source
        self.stream = isinstance(source, Segments)
        self.mode, self.refresh, self.trace = mode, refresh, trace
        self.download = download
        self.parts = {}
        self.store = None
        self.current = Snapshot((), None, (), "")
        self.selection = None
        self.lock = Lock()
        self.stop = Event()
        self.worker = None
        self.error = None
        self.duration = source.duration if self.stream else max(c.end for c in source)

    def _index(self, cues, previous=None, *, incremental=True):
        if self.download:
            ensure_model(download=True, multilingual=mostly_english(cues))
            self.download = False
        return Retriever(cues, self.mode, self.refresh, self.trace,
                         incremental=incremental, previous=previous)

    def _publish(self, parts):
        # 调用者持有写锁，索引或转写失败时旧视图依然可用。
        numbers = tuple(sorted(parts))
        cues = tuple(c for n in numbers for c in parts[n])
        index = self.current.index
        if cues and cues != self.current.cues:
            index = self._index(cues, index)
        coverage = ""
        if len(numbers) < self.source.count:
            intervals = []
            for n in numbers:
                start, end = self.source.bounds(n)
                if intervals and intervals[-1][1] == start:
                    intervals[-1] = (intervals[-1][0], end)
                else:
                    intervals.append((start, end))
            coverage = "仅已处理 " + ("、".join(format_range(*r) for r in intervals) or "暂无")
        elif cues:
            path = self.source.export(cues)
            if self.trace:
                print(f"完整字幕 {path}", file=sys.stderr)
        self.parts = parts
        self.current = Snapshot(cues, index, numbers, coverage)

    def _cached(self, numbers):
        rows = self.store.read(numbers) if self.store else {}
        for n in numbers:
            if n not in rows and (block := self.source.cached(n)) is not None:
                if self.store:
                    self.store.save(n, block)
                rows[n] = block
        return rows

    def _process(self, n):
        with self.lock:
            if n in self.parts or self.stop.is_set():
                return
            rows = self._cached([n]).get(n)
            if rows is None:
                try:
                    rows = self.source.transcribe(n, self.trace)
                except (ValueError, OSError, RuntimeError, ImportError, subprocess.TimeoutExpired,
                        EOFError, wave.Error) as exc:
                    hint = " 可尝试 --full-audio 或 --srt。" if self.source.remote else ""
                    reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                    raise ValueError(f"第 {n+1} 段转写失败（{reason}）。{hint}"
                                     "已完成的分段可以复用。") from exc
                if self.store:
                    self.store.save(n, rows)
            self._publish({**self.parts, n: rows})

    def resume(self):
        """一次加载已完成分段，避免热启动时逐步重建历史快照。"""
        if not self.stream:
            return
        with self.lock:
            parts = self._cached(range(self.source.count))
            if parts:
                self._publish(parts)

    def background(self):
        if not self.stream or self.complete or (self.worker and self.worker.is_alive()):
            return
        self.stop.clear()
        self.error = None

        def work():
            try:
                for n in range(self.source.count):
                    if self.stop.is_set():
                        return
                    self._process(n)
            except Exception as exc:
                self.error = str(exc)
                print(f"\n后台处理暂停。{exc} 输入 /all 重试。", file=sys.stderr)

        self.worker = Thread(target=copy_context().run, args=(work,), name="videomind-asr")
        self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker:
            if self.worker.is_alive():
                print("正在保存当前分段，完成后停止后台处理…", file=sys.stderr)
            self.worker.join()
            self.worker = None

    @property
    def complete(self):
        return not self.stream or len(self.current.numbers) == self.source.count

    def status(self):
        if not self.stream:
            return f"已读取完整字幕，共 {len(self.source)} 段。"
        view = self.current
        label = view.coverage or ("全片完成" if len(view.numbers) == self.source.count else "等待选择范围")
        return (f"本次已载入 {len(view.numbers)}/{self.source.count} 段 · 媒体时长 {stamp(self.duration)} · "
                f"{label} · {len(view.cues)} 条字幕"
                + (f" · {self.error}" if self.error else ""))

    def load(self, region=None, *, first=False):
        """范围请求只生成相交的音频段。返回结果再次按实际请求区间过滤。"""
        if region and not (0 <= region[0] < region[1] < 360000 and region[0] < self.duration):
            raise ValueError(f"时间范围无效，资料结束于 {stamp(self.duration)}")
        if self.worker:
            self.close()
        self.stop.clear()
        self.error = None
        if self.stream:
            numbers = self.source.intersect(*region) if region else range(self.source.count)
            if not first:
                ready = self._cached([n for n in numbers if n not in self.parts])
                if ready:
                    self._publish({**self.parts, **ready})
            for n in numbers:
                if first and 0 in self.parts:
                    break
                self._process(n)
            snapshot = self.current
        else:
            snapshot = Snapshot(tuple(self.source), None, (), "")
        if region:
            start, end = region
            selected = tuple(c for c in snapshot.cues if c.start < end and c.end > start)
            if not selected:
                raise ValueError("所选时间段没有可用字幕，请选择其他区间。")
            index = snapshot.index if selected == snapshot.cues else None
            if self.selection and selected == self.selection.cues:
                index = self.selection.index
            if index is None:
                previous = snapshot.index or (self.selection.index if self.selection else None)
                index = self._index(selected, previous)
            self.selection = Snapshot(selected, index, snapshot.numbers,
                                      "仅指定范围 " + format_range(start, min(end, self.duration)))
            return self.selection
        if first and self.stream and not self.complete:
            return snapshot
        if not snapshot.cues:
            raise ValueError("未识别到语音，请用 --srt 提供字幕。")
        if not self.stream and not self.current.cues:
            self.current = Snapshot(snapshot.cues, self._index(snapshot.cues, incremental=False),
                                    (), "")
        return self.current

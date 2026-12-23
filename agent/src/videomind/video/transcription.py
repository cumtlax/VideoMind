import sys
import wave
from collections import Counter
from pathlib import Path

from videomind.video.media import stamp


def recognize(model, wav, language=None, *, trace=True, origin=0):
    """分段读取音频。只在多处探测结果一致时锁定语言，避免片头干扰。"""
    import numpy as np

    rate = wav.getframerate()
    frames = wav.getnframes()

    def read(pos, count):
        wav.setpos(pos)
        return np.frombuffer(wav.readframes(count), dtype="<i2").astype("float32") / 32768

    if not language and frames >= rate * 90:
        votes = Counter()
        for frac in (0.1, 0.45, 0.8):
            sample = read(int((frames - 30*rate) * frac), 30*rate)
            lang, confidence, _ = model.detect_language(audio=sample)
            if confidence >= 0.5:
                votes[lang] += 1
        if votes and max(votes.values()) >= 2:
            language = votes.most_common(1)[0][0]
    if trace:
        print(f"语音语言 {language or '逐段自动检测'}", file=sys.stderr)
    step = 90 * rate
    for offset in range(0, frames, step):
        block = read(offset, step)
        def decode(lang, beam):
            segments, _ = model.transcribe(block, language=lang, vad_filter=True,
                                           condition_on_previous_text=False, beam_size=beam,
                                           temperature=0)
            return list(segments)

        rows = decode(language, 3)
        text = " ".join(s.text for s in rows)
        if len(text) > 40 and (any(s.avg_logprob < -1.2 or s.compression_ratio > 2.6 for s in rows)
                               or (language and model.detect_language(audio=block)[0] != language)):
            print(f"{stamp(origin + offset/rate)} 低置信度或语言不一致，重试本段", file=sys.stderr)
            retry = decode(language, 5)
            if retry and sum(s.avg_logprob for s in retry)/len(retry) > sum(s.avg_logprob for s in rows)/len(rows):
                rows = retry
        for segment in rows:
            yield (offset/rate + segment.start,
                   (offset + min(len(block), segment.end*rate))/rate, segment.text)


def speech_model(model_name):
    from faster_whisper import WhisperModel

    print(f"正在本地转写（{model_name}），首次使用需要下载模型…", file=sys.stderr)
    local = Path(".videomind/models") / model_name
    return WhisperModel(str(local) if (local / "model.bin").is_file() else model_name,
                        device="cpu", compute_type="int8")


def transcribe(audio, output, model_name, language=None):
    model = speech_model(model_name)
    # FFmpeg 已统一输出 16 kHz 单声道 PCM，直接传波形，避免二次解码。
    count = 0
    with wave.open(str(audio), "rb") as wav, output.open("w", encoding="utf-8") as f:
        for start, end, raw in recognize(model, wav, language):
            text = " ".join(raw.split())
            if not text or round(end*1000) <= round(start*1000):
                continue
            count += 1
            times = f"{stamp(start)} --> {stamp(end)}".replace(".", ",")
            f.write(f"{count}\n{times}\n{text}\n\n")
    if not count:
        raise ValueError("未识别到语音，请提供外部 SRT")

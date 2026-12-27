"""运行 python -m evaluation.generate --help 查看用法。"""

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAIError
from pydantic import ValidationError
from videomind.config import load_environment
from videomind.storage import cache
from videomind.video.media import extract
from videomind.video.segments import atomic_write
from videomind.video.vision import AliyunVisionClient

from .export import export
from .questions import RULES, ask, jobs
from .sources import load_video


def dumps(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def generate(job, work, client, model):
    signature = hashlib.sha256(dumps([RULES, model, job.prompt(), job.refs]).encode()).hexdigest()
    file = work / f"{job.name}-{signature}.json"
    if file.exists():
        try:
            return job.validate(file.read_text(encoding="utf8"))
        except (TypeError, ValueError):
            if client is None:
                raise ValueError("缓存无效，请联网重新生成该批次") from None
    if client is None:
        raise ValueError("缺少缓存，需先生成")
    feedback = ""
    for attempt in range(3):
        try:
            result = job.validate(ask(client, model, job, feedback))
        except (TypeError, ValueError) as exc:
            reason = "字段不符合格式" if isinstance(exc, ValidationError) else str(exc)[:100]
            if attempt == 2:
                raise ValueError(reason) from None
            feedback = f"\n上次输出无效：{reason}。请重新输出所有槽位。"
        else:
            atomic_write(file, dumps(result))
            return result


def validate_plan(plan):
    if not isinstance(plan, dict) or not plan:
        raise ValueError("出题计划不能为空")
    for key, cfg in plan.items():
        if not re.fullmatch(r"[0-9]{2}", key) or not isinstance(cfg, dict):
            raise ValueError("视频编号必须是两位数字")
        if cfg.get("compare") not in plan or cfg["compare"] == key:
            raise ValueError(f"{key} 需要另一个有效视频编号")
        for field in ("fact", "pair", "memory", "range", "unanswerable", "summary"):
            n = cfg.get(field)
            if type(n) is not int or n < 0 or (field == "summary" and n > 1):
                raise ValueError(f"{key} 的 {field} 题数无效")
        frames = cfg.get("frames")
        if (
            not isinstance(frames, list)
            or any(type(t) is not int or t < 0 for t in frames)
            or len(set(frames)) != len(frames)
        ):
            raise ValueError(f"{key} 需要不重复的抽帧秒数")


def main():
    load_environment()
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(os.getenv("VIDEOMIND_DATA_DIR") or "E:/VIDEOMIND_DATA"))
    p.add_argument("--plan", type=Path, default=Path(__file__).with_name("plan.json"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--transcribe", action="store_true", help="通过项目 ASR 补转写缺失的分段")
    p.add_argument("--edits", type=Path, help="可选，按批次和题目槽位应用核对后的改动")
    p.add_argument("--offline", action="store_true", help="仅用已有题目缓存，禁止请求模型")
    p.add_argument("--check", action="store_true", help="仅检查素材和分组")
    args = p.parse_args()
    if (args.offline or args.check) and args.transcribe:
        p.error("离线或检查模式不能发起转写")
    plan = json.loads(args.plan.read_text("utf-8-sig"))
    validate_plan(plan)
    root = args.root.resolve()
    videos = {key: load_video(root, key, args.transcribe) for key in plan}
    work = root / "evaluation" / "question-cache"
    work.mkdir(parents=True, exist_ok=True)
    tasks = list(jobs(videos, plan, lambda path, t: cache.local_frame(path, t, extract)))
    model = os.getenv("VIDEOMIND_EXAM_MODEL") or os.getenv("DASHSCOPE_VLM_MODEL") or "qwen3-vl-plus"
    print(f"{model} · {len(videos)} 个视频 · {len(tasks)} 批 · {work}", flush=True)
    if args.check:
        return
    client = None if args.offline else AliyunVisionClient().client

    def run(job):
        try:
            data = generate(job, work, client, model)
            print("完成", job.name, flush=True)
            return data
        except (ValueError, TypeError, OSError, OpenAIError) as err:
            print(
                "失败",
                job.name,
                type(err).__name__,
                str(err)[:100] if type(err) is ValueError else "",
                flush=True,
            )
            return None

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, tasks))
    if None in results:
        raise SystemExit("存在失败批次，已完成的批次保留。重新运行可续传。")
    edits = json.loads(args.edits.read_text("utf-8-sig")) if args.edits else {}
    print(export(root, videos, model, tasks, results, edits))


if __name__ == "__main__":
    main()

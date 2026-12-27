"""依据已保存的盲卷执行记录进行评分。不会调用被测 Agent。"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from openai import OpenAIError
from videomind.config import load_environment
from videomind.video.vision import AliyunVisionClient

from .judge import adjudicate
from .runner import json_text, paper


def load_run(folder):
    config = json.loads((folder / "run.json").read_text("utf8"))
    name = config["dataset"]
    if not isinstance(name, str) or Path(name).name != name or name in (".", "..", ""):
        raise ValueError("无效题库目录")
    directory = folder.parent.parent / "candidates" / name
    rows, assets = paper(directory)
    selected = [r for r in rows if r["number"] in config["numbers"]]
    if sha256(json_text([selected, assets]).encode()).hexdigest() != config["paper"]:
        raise ValueError("试卷指纹与答卷不一致")

    if not selected or len(selected) != len(config["numbers"]):
        raise ValueError("答卷题号无效")

    def keyed(path):
        items = [json.loads(line) for line in path.read_text("utf8").splitlines()]
        index = {item["id"]: item for item in items}
        if len(items) != len(index):
            raise ValueError(f"{path.name} 存在重复题号")
        return index

    refs = keyed(directory / "review.jsonl")
    answers = keyed(folder / "answers.jsonl")
    if set(refs) != {r["id"] for r in rows} or set(answers) != {r["id"] for r in selected}:
        raise ValueError("题号不完整或包含其他试卷的题目")
    pairs = []
    for row in selected:
        ref = refs[row["id"]]
        case = answers[row["id"]]
        if (
            case["number"] != row["number"]
            or case["status"] != "returned"
            or any(
                x["video_ids"] != row["video_ids"] or [t["question"] for t in x["turns"]] != row["questions"]
                for x in (ref, case)
            )
            or set(case["video_map"].values()) != set(row["video_ids"])
            or any(t["status"] != "returned" for t in case["turns"])
        ):
            raise ValueError(f"第 {row['number']} 题不完整或与原卷不匹配，先核对或续跑")
        pairs.append((case, ref))
    return directory, config, pairs


def main():
    load_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    folder = args.run.resolve()
    directory, config, pairs = load_run(folder)
    model = os.getenv("VIDEOMIND_JUDGE_MODEL") or os.getenv("DASHSCOPE_VLM_MODEL") or "qwen3-vl-plus"
    client = None if args.offline else AliyunVisionClient().client
    cache = folder / "judge-cache"
    cache.mkdir(exist_ok=True)
    print(f"{len(pairs)} 题 · {model} · {cache}", flush=True)

    def run(pair):
        case, ref = pair
        try:
            result = adjudicate(directory, case, ref, model, cache, client)
        except (OpenAIError, OSError, ValueError, TypeError, KeyError) as exc:
            print(
                case["number"],
                "阅卷未完成",
                type(exc).__name__,
                str(exc)[:90] if type(exc) is ValueError else "",
                flush=True,
            )
            return None
        print(case["number"], "已复核", flush=True)
        return result

    with ThreadPoolExecutor(args.workers) as pool:
        verdicts = list(pool.map(run, pairs))
    if None in verdicts:
        raise SystemExit("有题目尚未完成复核，重新执行可复用已完成的裁判结果。未用零分代替失败。")
    from .scoring import publish

    print(publish(folder, model, config, pairs, verdicts))


if __name__ == "__main__":
    main()

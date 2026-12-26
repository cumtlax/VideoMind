"""真实评测资料在外部目录，小型回归样本随仓库分发。"""
import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "agent/tests/fixtures"
key = "VIDEOMIND_DATA_DIR"
value = dotenv_values(ROOT / ".env", encoding="utf-8-sig", interpolate=False).get(key)
DATA = Path(value or os.getenv(key) or "E:/VIDEOMIND_DATA").expanduser() / "evaluation"


def labels(name):
    return (FIXTURES if name == "demo" else DATA / "labels") / f"{name}.json"


def transcript(name):
    if name == "demo":
        return FIXTURES / "demo.srt"
    folder = "bench5787" if name in {"reference", "segmented"} else "dataset"
    return DATA / folder / f"{name}.srt"

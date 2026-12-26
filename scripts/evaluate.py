"""在项目根目录执行 uv run scripts/evaluate.py agent/tests/fixtures/demo.srt agent/tests/fixtures/demo.json。"""
from videomind.evaluate import main
import sys

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

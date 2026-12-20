"""在项目根目录执行 python scripts/evaluate.py examples/demo.srt evaluation/demo.json。"""
from videomind.evaluate import main
import sys

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()

"""VideoMind 回归测试。"""
import os

# 命令行子进程也只允许读取显式指定的独立测试库。
os.environ["VIDEOMIND_POSTGRES_DSN"] = os.getenv("VIDEOMIND_TEST_DSN", "")
os.environ.pop("VIDEOMIND_SESSION", None)

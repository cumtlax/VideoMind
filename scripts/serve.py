"""本机 Web 与 Worker 启动器。所有进程共用项目目录。"""

import argparse
import logging
import multiprocessing
import signal
import time
from pathlib import Path
from socket import socket
from threading import Thread

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parents[1]
STOP = ROOT / ".videomind" / "stop-web"
LOG = logging.getLogger("videomind.launcher")


def child(name, stop):
    # Ctrl+C 统一交给父进程处理，避免 Worker 先中断当前任务。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if name == "web":
        import uvicorn

        server = uvicorn.Server(
            uvicorn.Config("backend.main:app", host="127.0.0.1", port=8000, timeout_graceful_shutdown=5)
        )

        def shutdown():
            stop.wait()
            server.should_exit = True

        Thread(target=shutdown, daemon=True).start()
        server.run()
    else:
        from videomind.workflow.worker import run

        run(stop)


def supervise(workers, grace):
    if not (ROOT / "frontend/dist/index.html").is_file():
        raise SystemExit("请先在 frontend 目录执行 npm ci 和 npm run build")
    try:
        with socket() as probe:
            probe.bind(("127.0.0.1", 8000))
    except OSError:
        raise SystemExit("端口 8000 不可用") from None
    STOP.unlink(missing_ok=True)
    ctx = multiprocessing.get_context("spawn")
    names = ["web", *(f"worker-{i + 1}" for i in range(workers))]
    children = {}
    failures = dict.fromkeys(names, 0)
    starts = {}
    retry_at = {}
    try:
        while not STOP.exists():
            for name in names:
                now = time.monotonic()
                if name in children:
                    process, _ = children[name]
                    if process.is_alive():
                        continue
                    process.join()
                    LOG.warning("%s 已退出，退出码 %s", name, process.exitcode)
                    process.close()
                    del children[name]
                    failures[name] = failures[name] + 1 if now - starts[name] < 30 else 1
                    if failures[name] > 3:
                        raise SystemExit(f"{name} 连续异常退出，请检查配置与日志")
                    retry_at[name] = now + 2 ** failures[name]
                if now < retry_at.get(name, 0):
                    continue
                # 每个进程使用独立停止信号，重启时不复用旧进程的同步对象。
                stop = ctx.Event()
                process = ctx.Process(target=child, args=(name, stop), name=name)
                process.start()
                children[name] = (process, stop)
                starts[name] = now
                LOG.info("%s PID %s", name, process.pid)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        deadline = time.monotonic() + grace
        for process, stop in children.values():
            if process.is_alive():
                stop.set()
        for process, _ in children.values():
            process.join(timeout=max(0, deadline - time.monotonic()))
            if process.is_alive():
                LOG.warning("%s 未在宽限期内退出，未确认的任务将重新投递", process.name)
                process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
        STOP.unlink(missing_ok=True)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", action="store_true", help="停止本机启动器管理的进程")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9), help="Worker 进程数")
    parser.add_argument("--grace", type=int, default=30, help="停止时等待在途任务的秒数")
    args = parser.parse_args()
    if args.grace < 1:
        parser.error("--grace 应为正整数")
    STOP.parent.mkdir(exist_ok=True)
    try:
        with FileLock(STOP.with_suffix(".lock"), timeout=0):
            if args.stop:
                LOG.info("启动器未运行")
            else:
                supervise(args.workers, args.grace)
    except Timeout:
        if args.stop:
            STOP.touch()
        else:
            raise SystemExit("本机启动器已在运行") from None


if __name__ == "__main__":
    main()

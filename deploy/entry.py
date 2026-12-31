"""Container-only entry point. The host environment and its .env stay independent."""

import os
import signal
import sys
from threading import Event
from urllib.parse import quote


def main():
    mode = sys.argv[1]
    user = quote(os.environ["RABBITMQ_DEFAULT_USER"], safe="")
    password = quote(os.environ["RABBITMQ_DEFAULT_PASS"], safe="")
    os.environ["RABBITMQ_URL"] = f"amqp://{user}:{password}@rabbitmq:5672/%2F"
    if mode == "api":
        os.execvp("uvicorn", ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"])
    elif mode == "worker":
        from videomind.workflow.worker import run

        stop = Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        run(stop)
    elif mode == "init":
        from videomind.context.tokens import encoding
        from videomind.storage.database import initialize

        initialize()
        encoding()
        print("Database ready.")
    elif mode == "resources":
        from scripts.resources import snapshot

        print(snapshot())
    else:
        raise SystemExit("Expected api, init, worker or resources")


if __name__ == "__main__":
    main()

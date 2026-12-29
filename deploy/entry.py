"""Container-only entry point. The host CLI and its .env stay independent."""

import os
import shutil
import signal
import sys
from hashlib import sha256
from pathlib import Path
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
        from videomind.rag.embedding import E5, E5_FILES, ensure_model
        from videomind.storage.database import initialize
        from videomind.video.vad import CHECKSUM

        # Reuse verified host weights without exposing the host cache to the API or worker.
        weights = {E5 / Path(k).name: h for k, h in E5_FILES.items()}
        weights[E5.parent / "silero-vad-6.2.onnx"] = CHECKSUM
        for target, digest in weights.items():
            source = Path("/seed") / target.relative_to(E5.parent)
            if not target.exists() and source.is_file() and sha256(source.read_bytes()).hexdigest() == digest:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        initialize()
        ensure_model(download=True)
        encoding()
        print("Database and E5 model ready.")
    elif mode == "resources":
        from scripts.resources import snapshot

        print(snapshot())
    else:
        raise SystemExit("Expected api, init, worker or resources")


if __name__ == "__main__":
    main()

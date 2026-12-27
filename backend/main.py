"""从项目根目录运行 uv run uvicorn backend.main:app。"""

import os
from contextlib import asynccontextmanager
from importlib.metadata import version
from pathlib import Path

import pika
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout
from videomind.config import load_environment
from videomind.storage.database import DatabaseError, connection, coordinator_online
from videomind.workflow.queue import consumer_count

from . import auth, chat, conversations, media, videos

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def cors_origins(env_file) -> list[str]:
    from dotenv import dotenv_values

    key = "VIDEOMIND_CORS_ORIGINS"
    raw = (dotenv_values(env_file, interpolate=False).get(key) if env_file else None) or os.getenv(
        key, "http://127.0.0.1:5173,http://localhost:5173"
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


def create_app(env_file: Path | None = ENV_FILE) -> FastAPI:
    @asynccontextmanager
    async def startup(app):
        if env_file is not None:
            load_environment(env_file)
        app.state.auth = auth.AuthSettings.load()
        # 结构升级由显式 --init-db 完成，服务启动不执行 DDL。
        try:
            with connection() as db:
                db.execute("SELECT username,password_hash FROM users LIMIT 0")
                db.execute("SELECT owner_id FROM videos LIMIT 0")
        except (DatabaseError, PoolTimeout):
            raise RuntimeError("请检查 PostgreSQL 连接并执行 uv run main.py --init-db") from None
        yield

    app = FastAPI(title="VideoMind API", version=version("videomind-agent"), lifespan=startup)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(env_file),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
        expose_headers=["Content-Type"],
    )
    app.include_router(auth.router)
    app.include_router(conversations.router)
    app.include_router(videos.router)
    app.include_router(chat.router)
    app.include_router(media.router)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # FastAPI 的默认错误体包含 input，不能把用户密码或令牌原样返回。
        return JSONResponse(
            status_code=422, content={"detail": [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]}
        )

    @app.exception_handler(DatabaseError)
    @app.exception_handler(PoolTimeout)
    async def database_error(request: Request, exc: Exception):
        return JSONResponse(status_code=503, content={"detail": "数据库暂时不可用"})

    @app.get("/health")
    def health():
        with connection() as db:
            db.execute("SELECT 1")
        return {"api": "ok", "database": "ok"}

    @app.get("/ready")
    def ready():
        leader = coordinator_online()
        try:
            workers = consumer_count()
        except (pika.exceptions.AMQPError, OSError, ValueError):
            workers = None
        return JSONResponse(
            {"database": "ok", "coordinator": leader, "consumers": workers},
            status_code=200 if workers and leader else 503,
        )

    dist = ENV_FILE.parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return app


app = create_app()

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout
from videomind.storage.database import DatabaseError


class ServiceError(Exception):
    """对外可展示的业务错误。"""

    def __init__(self, status_code: int, detail: str, *, headers: dict[str, str] | None = None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.headers = headers


def install_handlers(app: FastAPI):
    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "服务内部错误，请提供追踪编号以便排查"},
            headers={"X-Trace-ID":request.state.trace_id},
        )

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        return JSONResponse(
            status_code=exc.status_code, content={"detail": exc.detail}, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):
        # FastAPI 的默认错误体包含 input，不能把用户密码或令牌原样返回。
        return JSONResponse(
            status_code=422,
            content={"detail": [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]},
        )

    @app.exception_handler(DatabaseError)
    @app.exception_handler(PoolTimeout)
    async def database_error(request: Request, exc: Exception):
        return JSONResponse(status_code=503, content={"detail": "数据库暂时不可用"})

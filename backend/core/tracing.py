"""覆盖 JSON、流式响应和错误响应，统计到响应体发送结束。"""

from starlette.datastructures import Headers, MutableHeaders
from videomind.runtime.observability import span, trace


class TraceMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        with (
            trace(Headers(scope=scope).get("x-trace-id")) as identifier,
            span("http", method=scope["method"]) as data,
        ):
            scope.setdefault("state", {})["trace_id"] = identifier

            async def respond(message):
                if message["type"] == "http.response.start":
                    MutableHeaders(scope=message)["X-Trace-ID"] = identifier
                    data["http_status"] = message["status"]
                await send(message)

            try:
                await self.app(scope, receive, respond)
            finally:
                data["route"] = getattr(scope.get("route"), "path", "unmatched")
                data.setdefault("http_status", 500)

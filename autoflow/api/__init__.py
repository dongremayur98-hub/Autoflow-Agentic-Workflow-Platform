import asyncio
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from autoflow import config, observability, worker
from autoflow.api.routes import router
from autoflow.db import close_db, init_db
from autoflow.graph import build_graph
from autoflow.mcp_client import close_tools, connect_tools
from autoflow.service import ServiceError

log = logging.getLogger(__name__)
request_log = logging.getLogger("autoflow.request")

CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "invalid_request",
    503: "not_ready",
}
SERVICE_STATUS = {"not_found": 404, "conflict": 409, "invalid": 422}


@asynccontextmanager
async def lifespan(app: FastAPI):
    observability.configure_logging()
    app.state.graph = build_graph(await init_db())
    stop = asyncio.Event()
    loops = None
    try:
        if config.RUN_EMBEDDED_WORKER:
            await connect_tools()
            loops = asyncio.create_task(worker.run_forever(app.state.graph, f"api-{uuid4().hex[:8]}", stop))
        yield
    finally:
        stop.set()
        try:
            if loops is not None:
                await loops
        finally:
            await close_tools()
            await close_db()


app = FastAPI(title="Autoflow", lifespan=lifespan)
app.include_router(router)


def error_response(request: Request, status: int, code: str, message: str, headers=None) -> JSONResponse:
    body = {"code": code, "message": message, "request_id": request.state.request_id}
    return JSONResponse(body, status_code=status, headers=headers)


@app.middleware("http")
async def request_id(request: Request, call_next):
    request.state.request_id = uuid4().hex
    started = time.monotonic()
    with observability.bind(request_id=request.state.request_id):
        try:
            response = await call_next(request)
        except Exception:
            # The exception text is for the log only: it can hold provider errors, SQL or tokens.
            log.exception("Unhandled error in %s %s", request.method, request.url.path)
            response = error_response(request, 500, "internal_error", "Something went wrong")
        response.headers["X-Request-ID"] = request.state.request_id
        route = request.scope.get("route")
        # The route template, not the URL: ids and query strings can hold secrets.
        extra = {
            "method": request.method,
            "path": getattr(route, "path", request.url.path),
            "status": response.status_code,
            "duration_ms": round((time.monotonic() - started) * 1000),
        }
        if actor := getattr(request.state, "actor_name", None):
            extra["actor"] = actor
        request_log.info("request", extra=extra)
    return response


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = CODES.get(exc.status_code, "error")
    return error_response(request, exc.status_code, code, str(exc.detail), exc.headers)


@app.exception_handler(ServiceError)
async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
    return error_response(request, SERVICE_STATUS[exc.kind], exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Field names only: the default body echoes the submitted value, which may be a secret.
    fields = dict.fromkeys(".".join(str(part) for part in error["loc"]) for error in exc.errors())
    return error_response(request, 422, "invalid_request", f"Invalid fields: {', '.join(fields)}")

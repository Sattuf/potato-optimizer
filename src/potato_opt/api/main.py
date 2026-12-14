"""FastAPI application.

Run locally::

    uv run uvicorn potato_opt.api.main:create_app --factory --port 8000

Endpoints:

* ``GET  /health``               liveness check
* ``GET  /sites/{lat}/{lon}``    soil profile + climate summary of a point
* ``POST /optimize``             start an optimization job (202 + job id)
* ``GET  /jobs/{job_id}``        job status and, when done, the plan

Security measures (all limits in ``configs/api.yaml``):

* every input validated by pydantic (unknown fields and NaN rejected);
* request bodies over ``max_body_bytes`` refused (413);
* per-client rate limits (429): strict for work, generous for status polling;
* bounded job queue (503);
* errors return a short message and a reference id, never a stack trace;
* security headers on every response; no CORS (the UI calls the API server-side).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, Request, Response, status
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from potato_opt import __version__
from potato_opt.api.schemas import (
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    ErrorOut,
    JobAccepted,
    JobOut,
    OptimizeRequest,
    OptimizeResult,
    SiteOut,
)
from potato_opt.api.service import (
    JobManager,
    RemoteSiteProvider,
    ServiceError,
    SiteProvider,
    load_context,
    site_summary,
    snap,
    solve,
)
from potato_opt.config import ApiConfig, load_yaml_model
from potato_opt.data.http import FetchError
from potato_opt.data.site import Site
from potato_opt.data.soil import NoSoilDataError
from potato_opt.data.weather import WeatherQualityError

log = logging.getLogger("potato_opt.api")

CONFIG_ENV = "POTATO_API_CONFIG"
DEFAULT_CONFIG = Path("configs/api.yaml")
RATE_WINDOW_S = 60.0
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}

Lat = Annotated[float, PathParam(ge=LAT_MIN, le=LAT_MAX)]
Lon = Annotated[float, PathParam(ge=LON_MIN, le=LON_MAX)]


class RateLimiter:
    """Sliding-window limit of requests per client per minute (in memory, per process)."""

    def __init__(self, per_minute: int) -> None:
        """Allow ``per_minute`` requests per client in any 60-second window."""
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        """Record a request; ``False`` if the client is over its limit."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > RATE_WINDOW_S:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


def _error(status_code: int, detail: str, error_id: str | None = None) -> JSONResponse:
    body = ErrorOut(detail=detail, error_id=error_id).model_dump(exclude_none=True)
    return JSONResponse(status_code=status_code, content=body)


def create_app(
    cfg: ApiConfig | None = None,
    site_provider: SiteProvider | None = None,
    jobs: JobManager | None = None,
) -> FastAPI:
    """Build the application (dependencies injectable for tests)."""
    cfg = cfg or load_yaml_model(os.environ.get(CONFIG_ENV, DEFAULT_CONFIG), ApiConfig)
    ctx = load_context(cfg)
    provider: SiteProvider = site_provider or RemoteSiteProvider(cfg)
    manager = jobs or JobManager(
        cfg.limits.max_active_jobs, cfg.limits.max_queued_jobs, cfg.limits.max_stored_jobs
    )
    limiter = RateLimiter(cfg.limits.rate_limit_per_minute)
    poll_limiter = RateLimiter(cfg.limits.poll_rate_limit_per_minute)

    def _allowed(request: Request) -> bool:
        path = request.url.path
        if path == "/health":
            return True
        client = request.client.host if request.client else "unknown"
        if request.method == "GET" and path.startswith("/jobs/"):
            return poll_limiter.allow(client)
        return limiter.allow(client)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        manager.shutdown()

    app = FastAPI(
        title="Potato production optimizer",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )

    @app.middleware("http")
    async def guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > cfg.limits.max_body_bytes):
            response: Response = _error(status.HTTP_413_CONTENT_TOO_LARGE, "request body too large")
        elif length is None and request.method in {"POST", "PUT", "PATCH"}:
            response = _error(status.HTTP_411_LENGTH_REQUIRED, "content-length required")
        elif not _allowed(request):
            response = _error(status.HTTP_429_TOO_MANY_REQUESTS, "too many requests, slow down")
        else:
            response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Echo where and why, never the submitted values.
        parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return _error(status.HTTP_422_UNPROCESSABLE_CONTENT, "; ".join(parts)[:500])

    @app.exception_handler(StarletteHTTPException)
    async def on_http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, str(exc.detail))

    @app.exception_handler(ServiceError)
    async def on_service(_: Request, exc: ServiceError) -> JSONResponse:
        return _error(exc.status_code, exc.public_message)

    @app.exception_handler(Exception)
    async def on_crash(request: Request, _: Exception) -> JSONResponse:
        error_id = uuid.uuid4().hex[:12]
        log.exception("unhandled error on %s (error_id=%s)", request.url.path, error_id)
        return _error(status.HTTP_500_INTERNAL_SERVER_ERROR, "internal error", error_id)

    def get_site(lat: float, lon: float) -> tuple[Site, pd.DataFrame]:
        try:
            return provider(*snap(cfg, lat, lon))
        except NoSoilDataError as exc:
            msg = "no soil data at this point (city, water or rock?); try a nearby field"
            raise ServiceError(msg, 404) from exc
        except (FetchError, WeatherQualityError) as exc:
            msg = "weather or soil service unavailable, please retry later"
            raise ServiceError(msg, 503) from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/sites/{lat}/{lon}", response_model=SiteOut, responses={404: {"model": ErrorOut}})
    def site(lat: Lat, lon: Lon) -> SiteOut:
        s, w = get_site(lat, lon)
        return site_summary(cfg, s, w)

    @app.post(
        "/optimize",
        response_model=JobAccepted,
        status_code=status.HTTP_202_ACCEPTED,
        responses={503: {"model": ErrorOut}},
    )
    def optimize(req: OptimizeRequest) -> JobAccepted:
        lat, lon = snap(cfg, req.lat, req.lon)
        req = req.model_copy(update={"lat": lat, "lon": lon})

        def work() -> OptimizeResult:
            s, w = get_site(lat, lon)
            return solve(ctx, req, s, w)

        job_id = manager.submit(work)
        return JobAccepted(job_id=job_id, status="queued")

    @app.get("/jobs/{job_id}", response_model=JobOut, responses={404: {"model": ErrorOut}})
    def job(job_id: uuid.UUID) -> JobOut:
        found = manager.get(job_id)
        if found is None:
            raise ServiceError("unknown job id", 404)
        return found

    return app

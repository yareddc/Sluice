"""Dashboard server.

``GET /`` serves the page; ``GET /api/summary?window=900`` returns everything
it draws, built from:

* the last ``window`` seconds of the telemetry stream (spend, savings,
  traffic per provider, TTFT, recent requests),
* the alerts stream (drift alert history),
* the gateway's ``/sluice/health`` and ``/sluice/drift`` (live breaker and
  detector state), and today's spend per tenant from the budget keys.

The gateway being down doesn't break the page: Redis-backed panels still
render and the live panels say the gateway is unreachable.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import os
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from ..proxy.budget import Budgets
from ..proxy.config import Config
from .summary import decode_alert, decode_event, summarize

STATIC = Path(__file__).parent / "static"
WINDOWS = (300, 900, 3600, 6 * 3600, 86_400)


class Dashboard:
    def __init__(self, cfg: Config, redis: Any, http: httpx.AsyncClient, gateway_url: str,
                 max_events: int = 50_000):
        self.cfg = cfg
        self.r = redis
        self.http = http
        self.gateway_url = gateway_url.rstrip("/")
        self.max_events = max_events
        self.budgets = Budgets(redis, cfg)
        key = cfg.gateway_keys[0] if cfg.gateway_keys else None
        self.gw_headers = {"x-sluice-key": key} if key else {}

    def authorized(self, request: Request) -> bool:
        if not self.cfg.gateway_keys:
            return True
        given = request.headers.get("x-sluice-key") or request.query_params.get("key") or ""
        return any(hmac.compare_digest(given, k) for k in self.cfg.gateway_keys)

    async def _events(self, start: float) -> list[dict[str, Any]]:
        if not self.cfg.telemetry_stream:
            return []
        rows = await self.r.xrevrange(self.cfg.telemetry_stream, max="+", min=f"{int(start * 1000)}-0",
                                      count=self.max_events)
        return [decode_event(f) for _, f in rows]

    async def _alerts(self) -> list[dict[str, Any]]:
        stream = self.cfg.alerts.redis_stream
        if not stream:
            return []
        rows = await self.r.xrevrange(stream, max="+", min="-", count=200)
        return [a for a in (decode_alert(f) for _, f in rows) if a]

    async def _gateway(self, path: str) -> dict[str, Any] | None:
        try:
            r = await self.http.get(self.gateway_url + path, headers=self.gw_headers, timeout=2.0)
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    async def summary(self, window_s: float) -> dict[str, Any]:
        now = time.time()
        redis_ok = True
        try:
            events, alerts = await asyncio.gather(self._events(now - window_s), self._alerts())
        except Exception:
            events, alerts, redis_ok = [], [], False
        health, drift = await asyncio.gather(self._gateway("/sluice/health"), self._gateway("/sluice/drift"))
        local = {n for n, p in self.cfg.providers.items() if p.local}
        models = {e.get("requested_model") for e in events if e.get("requested_model")}
        models |= {self.cfg.downgrades[m] for m in models if m in self.cfg.downgrades}
        first = {}
        for m in models:
            with contextlib.suppress(Exception):
                chain = self.cfg.chain_for(m)
                if chain:
                    first[m] = chain[0].provider
        out = summarize(events, alerts, now=now, window_s=window_s, providers=list(self.cfg.providers),
                        local_providers=local, first_choice=first,
                        downgrades=self.cfg.downgrades)
        out["truncated"] = len(events) >= self.max_events
        out["redis_ok"] = redis_ok
        out["gateway_ok"] = health is not None
        out["health"] = (health or {}).get("providers")
        out["telemetry"] = (health or {}).get("telemetry")
        out["drift"] = drift
        # Today's spend against the caps, for the tenants on screen.
        if redis_ok:
            for t in out["tenants"][:50]:
                if t["tenant_id"] == "(no tenant)":
                    continue
                b = self.cfg.budget_for(t["tenant_id"])
                with contextlib.suppress(Exception):
                    t["today_usd"] = await self.budgets.spend(t["tenant_id"])
                t["soft_usd_per_day"] = b.soft_usd_per_day
                t["hard_usd_per_day"] = b.hard_usd_per_day
        return out


def create_app(cfg: Config, redis: Any = None, http: httpx.AsyncClient | None = None,
               gateway_url: str | None = None) -> FastAPI:
    gateway_url = gateway_url or os.environ.get("SLUICE_GATEWAY_URL", "http://localhost:8080")
    owns_http = http is None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal redis, http
        if redis is None:
            import redis.asyncio as aioredis
            redis = aioredis.from_url(cfg.redis_url)
        if http is None:
            http = httpx.AsyncClient()
        app.state.dash = Dashboard(cfg, redis, http, gateway_url)
        try:
            yield
        finally:
            if owns_http:
                await http.aclose()

    app = FastAPI(title="Sluice dashboard", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/summary")
    async def summary(request: Request, window: float = Query(900, gt=0, le=7 * 86_400)) -> Any:
        dash: Dashboard = request.app.state.dash
        if not dash.authorized(request):
            return JSONResponse({"error": "missing or invalid key"}, status_code=401)
        return await dash.summary(window)

    return app

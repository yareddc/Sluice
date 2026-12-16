"""OpenAI-compatible gateway: ``POST /v1/chat/completions``.

Per request, on the hot path:

1. Read the tenant's spend for today (one Redis GET) and decide: allow,
   downgrade to a cheaper model (soft cap), local models only or reject
   (hard cap).
2. Walk the fallback chain for the model (primary -> secondary -> local),
   skipping providers whose circuit breaker is open.
3. Send the request. A connection error, timeout, 429 or 5xx, or (for
   streams) no first token within ``ttft_timeout_s``, moves on to the next
   provider. Nothing has reached the client yet at that point, so failover
   is invisible to it.

Everything else (breaker bookkeeping, pricing, spend, telemetry) runs in the
background after the response is under way. Redis trouble fails open: the
gateway keeps routing without budgets or breakers rather than going down.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .breaker import CircuitBreaker
from .budget import BudgetDecision, Budgets
from .config import Config, Provider, Target
from .streaming import StreamStats
from .telemetry import Telemetry
from ..alerts import AlertDispatcher
from ..drift.engine import DriftEngine, warm_up
from ..drift.features import FeatureExtractor

log = logging.getLogger("sluice.gateway")

# Headers never forwarded upstream.
_HOP = {"host", "content-length", "connection", "authorization", "x-sluice-key", "x-tenant-id",
        "x-prompt-tag", "accept-encoding", "transfer-encoding", "keep-alive"}


class UpstreamFailure(Exception):
    def __init__(self, kind: str, status: int | None = None, detail: str = ""):
        super().__init__(f"{kind} {detail}".strip())
        self.kind = kind
        self.status = status
        self.detail = detail


def _error(status: int, message: str, code: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "sluice_error", "code": code}},
                        status_code=status, headers=headers)


class Gateway:
    def __init__(self, cfg: Config, redis: Any, http: httpx.AsyncClient):
        self.cfg = cfg
        self.redis = redis
        self.http = http
        self.breaker = CircuitBreaker(redis, cfg.breaker)
        self.budgets = Budgets(redis, cfg)
        d = cfg.drift
        self.alerts = AlertDispatcher(cfg.alerts, redis, http) if d.enabled else None
        self.drift = DriftEngine(d) if d.enabled and d.mode == "inline" else None
        features = FeatureExtractor(d.json_tags, d.refusal_patterns) if d.enabled else None
        self.telemetry = Telemetry(cfg, redis, self.budgets, features=features, drift=self.drift,
                                   alerts=self.alerts)

    # ---------------------------------------------------------------- helpers
    async def _budget(self, tenant: str | None) -> BudgetDecision:
        try:
            return await self.budgets.decide(tenant)
        except Exception as e:  # Redis down: fail open
            log.warning("budget check failed, allowing: %r", e)
            return BudgetDecision("allow", 0.0, self.cfg.budget_for(tenant))

    async def _allow(self, provider: str) -> bool:
        try:
            return await self.breaker.allow(provider)
        except Exception as e:
            log.warning("breaker check failed, allowing: %r", e)
            return True

    def _upstream_headers(self, provider: Provider, request: Request) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
        headers["content-type"] = "application/json"
        key = provider.resolved_key()
        if key:
            headers["authorization"] = f"Bearer {key}"
        elif "authorization" in request.headers:
            headers["authorization"] = request.headers["authorization"]
        return headers

    def _plan(self, model: str, decision: BudgetDecision) -> tuple[str, list[Target], bool]:
        downgraded = False
        if decision.action == "downgrade" and model in self.cfg.downgrades:
            model = self.cfg.downgrades[model]
            downgraded = True
        chain = self.cfg.chain_for(model)
        if decision.action == "local_only":
            chain = [t for t in chain if self.cfg.providers[t.provider].local]
        return model, chain, downgraded

    # ------------------------------------------------------------- endpoint
    def authorized(self, request: Request) -> bool:
        return not self.cfg.gateway_keys or request.headers.get("x-sluice-key") in self.cfg.gateway_keys

    async def chat_completions(self, request: Request) -> Response:
        t_in = time.perf_counter()
        if not self.authorized(request):
            return _error(401, "missing or invalid X-Sluice-Key", "unauthorized")
        try:
            body = await request.json()
            requested = body["model"]
        except Exception:
            return _error(400, "body must be JSON with a 'model' field", "invalid_request")

        tenant = request.headers.get("x-tenant-id")
        tag = request.headers.get("x-prompt-tag")
        stream = bool(body.get("stream"))
        decision = await self._budget(tenant)
        if decision.action == "reject":
            return _error(429, f"tenant {tenant} is over its daily budget", "budget_exceeded")

        model, chain, downgraded = self._plan(requested, decision)
        if not chain:
            return _error(429, f"tenant {tenant} is over its daily budget and no local model is "
                               f"routed for {requested}", "budget_exceeded")

        ctx = {
            "request_id": uuid.uuid4().hex,
            "ts": time.time(),
            "tenant_id": tenant,
            "prompt_tag": tag,
            "requested_model": requested,
            "stream": stream,
            "downgraded": downgraded,
            "budget_action": decision.action,
            "attempts": [],
            "t_in": t_in,
            "_shape": {"response_format": body.get("response_format"), "tools": bool(body.get("tools")),
                       "tool_choice": body.get("tool_choice")},
        }

        # Breakers are checked lazily, one provider at a time, so a half-open
        # provider's probe slot is only taken when we really send to it.
        # Providers skipped for an open breaker get a last-resort try if
        # everything else failed: a slow answer beats none.
        last: UpstreamFailure | None = None
        skipped: list[Target] = []
        for last_resort in (False, True):
            for target in (skipped if last_resort else chain):
                provider = self.cfg.providers[target.provider]
                if not last_resort and not await self._allow(provider.name):
                    skipped.append(target)
                    continue
                try:
                    if stream:
                        return await self._stream(request, body, provider, target, ctx)
                    return await self._unary(request, body, provider, target, ctx)
                except UpstreamFailure as f:
                    last = f
                    ctx["attempts"].append({"provider": provider.name, "model": target.model,
                                            "outcome": f.kind})
                    self.telemetry.spawn(self.breaker.record_failure(provider.name, f.kind))

        self._emit(ctx, provider=None, model=model, status=(last.status if last else None) or 502)
        status = 429 if last is not None and last.status == 429 else 502
        detail = "; ".join(f"{a['provider']}: {a['outcome']}" for a in ctx["attempts"])
        return _error(status, f"all providers failed ({detail})", "upstream_unavailable",
                      headers={"x-sluice-attempts": str(len(ctx["attempts"]))})

    # ------------------------------------------------------------ attempts
    def _response_headers(self, provider: Provider, target: Target, ctx: dict[str, Any]) -> dict[str, str]:
        return {
            "x-sluice-provider": provider.name,
            "x-sluice-model": target.model,
            "x-sluice-attempts": str(len(ctx["attempts"]) + 1),
            "x-sluice-downgraded": "true" if ctx["downgraded"] else "false",
            "x-sluice-budget": ctx["budget_action"],
            "x-sluice-request-id": ctx["request_id"],
        }

    async def _unary(self, request: Request, body: dict, provider: Provider, target: Target,
                     ctx: dict[str, Any]) -> Response:
        payload = {**body, "model": target.model}
        headers = self._upstream_headers(provider, request)
        url = provider.base_url.rstrip("/") + "/chat/completions"
        t_sent = time.perf_counter()
        ctx.setdefault("gateway_overhead_ms", (t_sent - ctx["t_in"]) * 1000)
        try:
            resp = await self.http.post(url, json=payload, headers=headers, timeout=provider.timeout_s)
        except httpx.TimeoutException as e:
            raise UpstreamFailure("timeout", detail=repr(e))
        except httpx.TransportError as e:
            raise UpstreamFailure("connect_error", detail=repr(e))
        latency_ms = (time.perf_counter() - t_sent) * 1000
        if resp.status_code == 429 or resp.status_code >= 500:
            raise UpstreamFailure(f"http_{resp.status_code}", status=resp.status_code)

        out_headers = self._response_headers(provider, target, ctx)
        if resp.status_code >= 400:
            # The client's fault (bad request, auth): another provider won't help.
            self._emit(ctx, provider=provider.name, model=target.model, status=resp.status_code,
                       latency_ms=latency_ms)
            return Response(resp.content, status_code=resp.status_code, headers=out_headers,
                            media_type=resp.headers.get("content-type", "application/json"))

        self.telemetry.spawn(self.breaker.record_success(provider.name))
        try:
            data = resp.json()
        except ValueError:
            data = None
        usage = data.get("usage") if isinstance(data, dict) else None
        finish = None
        chars = None
        output: dict[str, Any] | None = None
        if isinstance(data, dict) and data.get("choices"):
            ch = data["choices"][0]
            finish = ch.get("finish_reason")
            msg = ch.get("message") or {}
            content = msg.get("content")
            chars = len(content) if isinstance(content, str) else None
            # Handed to the telemetry worker for drift scoring, then dropped.
            calls = [{"name": (c.get("function") or {}).get("name") or "",
                      "arguments": (c.get("function") or {}).get("arguments")}
                     for c in (msg.get("tool_calls") or []) if isinstance(c, dict)]
            output = {"content": content, "refusal": msg.get("refusal"), "tool_calls": calls}
        self._emit(ctx, provider=provider.name, model=target.model, status=resp.status_code,
                   latency_ms=latency_ms, usage=usage, finish_reason=finish, output_chars=chars,
                   _output=output)
        return Response(resp.content, status_code=resp.status_code, headers=out_headers,
                        media_type="application/json")

    async def _stream(self, request: Request, body: dict, provider: Provider, target: Target,
                      ctx: dict[str, Any]) -> Response:
        payload = {**body, "model": target.model, "stream": True}
        client_opts = body.get("stream_options") or {}
        inject = provider.stream_usage and not client_opts.get("include_usage")
        if inject:
            payload["stream_options"] = {**client_opts, "include_usage": True}
        headers = self._upstream_headers(provider, request)
        url = provider.base_url.rstrip("/") + "/chat/completions"
        req = self.http.build_request("POST", url, json=payload, headers=headers,
                                      timeout=httpx.Timeout(provider.timeout_s))
        t_sent = time.perf_counter()
        ctx.setdefault("gateway_overhead_ms", (t_sent - ctx["t_in"]) * 1000)
        try:
            resp = await self.http.send(req, stream=True)
        except httpx.TimeoutException as e:
            raise UpstreamFailure("timeout", detail=repr(e))
        except httpx.TransportError as e:
            raise UpstreamFailure("connect_error", detail=repr(e))

        if resp.status_code == 429 or resp.status_code >= 500:
            await resp.aclose()
            raise UpstreamFailure(f"http_{resp.status_code}", status=resp.status_code)
        out_headers = self._response_headers(provider, target, ctx)
        if resp.status_code >= 400:
            content = await resp.aread()
            await resp.aclose()
            self._emit(ctx, provider=provider.name, model=target.model, status=resp.status_code)
            return Response(content, status_code=resp.status_code, headers=out_headers,
                            media_type=resp.headers.get("content-type", "application/json"))

        stats = StreamStats(t_sent=t_sent, strip_usage_chunk=inject,
                            capture_chars=self.cfg.drift.max_capture_chars if self.cfg.drift.enabled else 0)
        lines = resp.aiter_lines()
        buffered: list[str] = []

        async def until_first_output() -> None:
            async for line in lines:
                forward, output = stats.feed(line)
                if forward:
                    buffered.append(line + "\n")
                if output or stats.done:
                    return
            stats.done = True  # upstream closed without output

        # Hold the response until the first token so a stalled provider can
        # still be swapped out before the client has seen a byte.
        try:
            await asyncio.wait_for(until_first_output(), timeout=provider.ttft_timeout_s)
        except asyncio.TimeoutError:
            await resp.aclose()
            raise UpstreamFailure("ttft_timeout", detail=f">{provider.ttft_timeout_s}s")
        except (httpx.TransportError, httpx.StreamError) as e:
            await resp.aclose()
            raise UpstreamFailure("stream_error", detail=repr(e))

        if stats.ttft_ms is not None:
            out_headers["x-sluice-ttft-ms"] = f"{stats.ttft_ms:.1f}"

        async def relay() -> AsyncIterator[str]:
            try:
                for chunk in buffered:
                    yield chunk
                if not stats.done:
                    async for line in lines:
                        forward, _ = stats.feed(line)
                        if forward:
                            yield line + "\n"
            except (httpx.TransportError, httpx.StreamError) as e:
                # Mid-stream failure: too late to fail over, but the breaker hears about it.
                stats.error = f"stream_cut: {e!r}"
            except asyncio.CancelledError:
                stats.error = "client_disconnected"
                raise
            finally:
                await resp.aclose()
                self._finish_stream(provider, target, ctx, stats, resp.status_code)

        return StreamingResponse(relay(), status_code=resp.status_code, headers=out_headers,
                                 media_type="text/event-stream")

    def _finish_stream(self, provider: Provider, target: Target, ctx: dict[str, Any],
                       stats: StreamStats, status: int) -> None:
        if stats.error and stats.error.startswith("stream_cut"):
            self.telemetry.spawn(self.breaker.record_failure(provider.name, "stream_cut"))
        else:
            self.telemetry.spawn(self.breaker.record_success(provider.name))
        if stats.ttft_ms is not None:
            self.telemetry.spawn(self.breaker.record_ttft(provider.name, stats.ttft_ms))
        usage = stats.usage
        if usage is None and stats.output_chunks:
            usage = {"completion_tokens": stats.output_chunks, "estimated": True}
        self._emit(ctx, provider=provider.name, model=target.model, status=status,
                   latency_ms=(time.perf_counter() - stats.t_sent) * 1000,
                   ttft_ms=stats.ttft_ms, tpot_ms=stats.tpot_ms, usage=usage,
                   finish_reason=stats.finish_reason, output_chars=stats.output_chars,
                   error=stats.error,
                   _output={"content": stats.content, "truncated": stats.truncated, "refusal": stats.refusal,
                            "tool_calls": [stats.tool_calls[i] for i in sorted(stats.tool_calls)]}
                   if stats.capture_chars else None)

    def _emit(self, ctx: dict[str, Any], _output: dict[str, Any] | None = None, **fields: Any) -> None:
        event = {k: v for k, v in ctx.items() if k != "t_in" and not k.startswith("_")}
        event.update(fields)
        event["fallback"] = bool(ctx["attempts"]) and fields.get("provider") is not None
        if _output is not None:
            # Private to the telemetry worker: scored for drift, never stored.
            event["_output"] = {**ctx["_shape"], **_output}
        self.telemetry.emit(event)

    # ----------------------------------------------------------- admin API
    async def health(self) -> dict[str, Any]:
        out = {}
        for name in self.cfg.providers:
            try:
                h = await self.breaker.health(name)
                out[name] = h.__dict__
            except Exception as e:
                out[name] = {"provider": name, "state": "unknown", "error": repr(e)}
        return {"providers": out, "telemetry": {"queued": self.telemetry.queue.qsize(),
                                                "dropped": self.telemetry.dropped,
                                                "processed": self.telemetry.processed}}

    def drift_status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"enabled": self.cfg.drift.enabled, "mode": self.cfg.drift.mode}
        if self.drift is not None:
            out["observed"] = self.drift.observed
            out["detectors"] = self.drift.snapshot()
        if self.alerts is not None:
            out["alerts"] = {"sent": self.alerts.sent, "suppressed": self.alerts.suppressed,
                             "failed": self.alerts.failed, "dropped": self.alerts.dropped}
        return out


def create_app(cfg: Config, redis: Any = None, http: httpx.AsyncClient | None = None) -> FastAPI:
    owns_http = http is None

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal redis, http
        if redis is None:
            import redis.asyncio as aioredis
            redis = aioredis.from_url(cfg.redis_url)
        if http is None:
            http = httpx.AsyncClient(limits=httpx.Limits(max_connections=500, max_keepalive_connections=100))
        gw = Gateway(cfg, redis, http)
        app.state.gateway = gw
        if gw.alerts is not None:
            gw.alerts.start()
        if gw.drift is not None and cfg.telemetry_stream and cfg.drift.warmup_events:
            # Rebuild baselines from recent history so a restart doesn't go blind.
            try:
                n, _ = await warm_up(gw.drift, redis, cfg.telemetry_stream, cfg.drift.warmup_events)
                log.info("drift engine warmed up from %d events", n)
            except Exception as e:
                log.warning("drift warm-up skipped: %r", e)
        gw.telemetry.start()
        try:
            yield
        finally:
            await gw.telemetry.stop()
            if gw.alerts is not None:
                await gw.alerts.stop()
            if owns_http:
                await http.aclose()

    app = FastAPI(title="Sluice gateway", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await request.app.state.gateway.chat_completions(request)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/sluice/health")
    async def provider_health(request: Request) -> Any:
        gw: Gateway = request.app.state.gateway
        if not gw.authorized(request):
            return _error(401, "missing or invalid X-Sluice-Key", "unauthorized")
        return await gw.health()

    @app.get("/sluice/drift")
    async def drift(request: Request) -> Any:
        gw: Gateway = request.app.state.gateway
        if not gw.authorized(request):
            return _error(401, "missing or invalid X-Sluice-Key", "unauthorized")
        return gw.drift_status()

    @app.get("/sluice/spend/{tenant}")
    async def spend(tenant: str, request: Request) -> Any:
        gw: Gateway = request.app.state.gateway
        if not gw.authorized(request):
            return _error(401, "missing or invalid X-Sluice-Key", "unauthorized")
        b = gw.cfg.budget_for(tenant)
        return {"tenant_id": tenant, "spend_usd_today": await gw.budgets.spend(tenant),
                "soft_usd_per_day": b.soft_usd_per_day, "hard_usd_per_day": b.hard_usd_per_day}

    return app

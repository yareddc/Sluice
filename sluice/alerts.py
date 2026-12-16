"""Alert dispatch to Slack, Discord and generic webhooks.

:meth:`AlertDispatcher.submit` only queues; a background task does the HTTP
calls, so a slow webhook never touches telemetry or requests. Before
sending, each alert is deduplicated on (kind, key, status) for ``dedupe_s``
with a Redis ``SET NX`` so several gateway replicas that see the same drift
send one message, not one each. If Redis is unreachable, dedupe falls back
to this process's memory.

Delivery retries connection errors, 429s and 5xx with backoff (honouring a
short ``Retry-After``); other 4xx are not retried.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:  # avoid importing the gateway package at runtime
    from .proxy.config import AlertsConfig, SinkConfig

log = logging.getLogger("sluice.alerts")

SEVERITY = {"info": 0, "warning": 1, "critical": 2}
_COLOURS = {"critical": 0xD93025, "warning": 0xF29900, "info": 0x1A73E8, "resolved": 0x188038}


@dataclass
class Alert:
    kind: str  # e.g. json_invalid, refusal, verbosity, latency
    key: str  # what drifted, e.g. "openai/gpt-4o" or "summarize-v3 @ openai/gpt-4o"
    status: str  # firing | resolved
    severity: str  # info | warning | critical
    summary: str
    value: float
    baseline: float
    ts: float = field(default_factory=time.time)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha1(f"{self.kind}|{self.key}|{self.status}".encode()).hexdigest()[:20]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "fingerprint": self.fingerprint, "source": "sluice"}


# ------------------------------------------------------------------ payloads
def _title(a: Alert) -> str:
    if a.status == "resolved":
        return f"Resolved: {a.kind} drift on {a.key}"
    return f"[{a.severity.upper()}] {a.kind} drift on {a.key}"


def _detail_lines(a: Alert) -> list[str]:
    return [f"{k}: {v:.4g}" if isinstance(v, float) else f"{k}: {v}"
            for k, v in a.details.items() if v is not None]


def slack_payload(a: Alert) -> dict[str, Any]:
    icon = ":white_check_mark:" if a.status == "resolved" else (
        ":rotating_light:" if a.severity == "critical" else ":warning:")
    text = f"{icon} *{_title(a)}*\n{a.summary}"
    lines = _detail_lines(a)
    blocks: list[dict[str, Any]] = [{"type": "section", "text": {"type": "mrkdwn", "text": text}}]
    if lines:
        blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": " · ".join(lines)[:2900]}]})
    return {"text": f"{_title(a)}: {a.summary}", "blocks": blocks}


def discord_payload(a: Alert) -> dict[str, Any]:
    colour = _COLOURS["resolved"] if a.status == "resolved" else _COLOURS.get(a.severity, _COLOURS["info"])
    fields = [{"name": k, "value": (f"{v:.4g}" if isinstance(v, float) else str(v))[:1024], "inline": True}
              for k, v in a.details.items() if v is not None][:25]
    embed = {"title": _title(a)[:256], "description": a.summary[:4096], "color": colour,
             "fields": fields,
             "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(a.ts))}
    return {"username": "Sluice", "embeds": [embed], "allowed_mentions": {"parse": []}}


def webhook_payload(a: Alert) -> dict[str, Any]:
    return a.to_dict()


_FORMATS = {"slack": slack_payload, "discord": discord_payload, "webhook": webhook_payload}


# ---------------------------------------------------------------- dispatcher
class AlertDispatcher:
    def __init__(self, cfg: AlertsConfig, redis: Any = None, http: httpx.AsyncClient | None = None,
                 clock=time.time):
        self.cfg = cfg
        self.r = redis
        self.http = http
        self._owns_http = http is None
        self.clock = clock
        self.queue: asyncio.Queue[Alert] = asyncio.Queue(maxsize=cfg.queue_size)
        self._seen: dict[str, float] = {}  # fallback dedupe when Redis is down
        self._worker: asyncio.Task | None = None
        self.sent = 0
        self.suppressed = 0
        self.failed = 0
        self.dropped = 0

    # --------------------------------------------------------- hot-ish path
    def submit(self, alert: Alert) -> None:
        try:
            self.queue.put_nowait(alert)
        except asyncio.QueueFull:
            self.dropped += 1
            log.warning("alert queue full, dropped %s %s", alert.kind, alert.key)

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.http is None:
            self.http = httpx.AsyncClient()
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def flush(self) -> None:
        if self._worker is not None:
            await self.queue.join()
        else:
            while not self.queue.empty():
                await self.deliver(self.queue.get_nowait())
                self.queue.task_done()

    async def stop(self) -> None:
        await self.flush()
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        if self._owns_http and self.http is not None:
            await self.http.aclose()
            self.http = None

    async def _run(self) -> None:
        while True:
            alert = await self.queue.get()
            try:
                await self.deliver(alert)
            except Exception:
                log.exception("alert delivery failed")
            finally:
                self.queue.task_done()

    # -------------------------------------------------------------- deliver
    async def _first_time(self, alert: Alert) -> bool:
        ttl = max(1, int(self.cfg.dedupe_s))
        if self.r is not None:
            try:
                return bool(await self.r.set(f"sluice:alert:dedupe:{alert.fingerprint}", "1", nx=True, ex=ttl))
            except Exception as e:
                log.warning("alert dedupe via Redis failed, using memory: %r", e)
        now = self.clock()
        self._seen = {k: t for k, t in self._seen.items() if now - t < self.cfg.dedupe_s}
        if alert.fingerprint in self._seen:
            return False
        self._seen[alert.fingerprint] = now
        return True

    async def deliver(self, alert: Alert) -> bool:
        """Dedupe, record and send one alert. Returns False if it was a duplicate."""
        if not await self._first_time(alert):
            self.suppressed += 1
            return False
        if self.r is not None and self.cfg.redis_stream:
            try:
                await self.r.xadd(self.cfg.redis_stream, {"alert": json.dumps(alert.to_dict(), default=str)},
                                  maxlen=self.cfg.redis_stream_maxlen, approximate=True)
            except Exception as e:
                log.warning("could not record alert in Redis: %r", e)
        log.warning("drift alert: %s: %s", _title(alert), alert.summary)
        for sink in self.cfg.sinks:
            if alert.status == "firing" and SEVERITY[alert.severity] < SEVERITY[sink.min_severity]:
                continue
            ok = await self._send(sink, alert)
            if ok:
                self.sent += 1
            else:
                self.failed += 1
        return True

    async def _send(self, sink: SinkConfig, alert: Alert) -> bool:
        url = sink.resolved_url()
        if not url:
            log.warning("alert sink %s has no URL", sink.name or sink.type)
            return False
        body = json.dumps(_FORMATS[sink.type](alert), default=str).encode()
        headers = {"content-type": "application/json", "user-agent": "sluice-alerts", **sink.headers}
        secret = sink.resolved_secret() if sink.type == "webhook" else None
        if secret:
            sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
            headers["x-sluice-signature"] = f"sha256={sig}"
        assert self.http is not None, "call start() first or pass an httpx client"
        for attempt in range(self.cfg.retries + 1):
            delay = self.cfg.retry_backoff_s * (2 ** attempt)
            try:
                resp = await self.http.post(url, content=body, headers=headers, timeout=self.cfg.timeout_s)
            except httpx.HTTPError as e:
                log.warning("alert to %s failed: %r", sink.name or sink.type, e)
            else:
                if resp.status_code < 300:
                    return True
                if resp.status_code != 429 and resp.status_code < 500:
                    log.warning("alert to %s rejected: %s %s", sink.name or sink.type,
                                resp.status_code, resp.text[:200])
                    return False
                retry_after = resp.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = min(float(retry_after), 10.0)
                    except ValueError:
                        pass
                log.warning("alert to %s got %s", sink.name or sink.type, resp.status_code)
            if attempt < self.cfg.retries:
                await asyncio.sleep(delay)
        return False

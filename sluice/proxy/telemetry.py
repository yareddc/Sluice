"""Fire-and-forget telemetry.

The request path only calls :meth:`Telemetry.emit`, a ``put_nowait`` on a
bounded in-memory queue. A background worker prices each event, adds the cost
to the tenant's daily spend, and ships the event to a Redis stream (for the
drift engine and dashboard) and/or a JSON log line. If the queue is full the
event is dropped and counted rather than slowing the user's request.

Drift scoring also happens here: the response summary the gateway attached
(``_output``) is reduced to a few boolean features and dropped, so response
text never reaches Redis or the log. When the drift engine runs inline, the
event then goes through it and any alert is queued for the dispatcher.

Breaker updates use :meth:`spawn`, which runs a coroutine as a tracked
background task for the same reason.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
from typing import Any, Awaitable

from .budget import Budgets, cost_usd
from .config import Config

log = logging.getLogger("sluice.telemetry")


def _field(v: Any) -> str | int | float:
    """Redis stream values must be str/int/float; bools and containers go as JSON."""
    if isinstance(v, (str, float)) or (isinstance(v, int) and not isinstance(v, bool)):
        return v
    return json.dumps(v, default=str)


class Telemetry:
    def __init__(self, cfg: Config, redis: Any, budgets: Budgets, out=None, features: Any = None,
                 drift: Any = None, alerts: Any = None):
        self.cfg = cfg
        self.features = features  # FeatureExtractor, or None
        self.drift = drift  # DriftEngine when running inline
        self.alerts = alerts  # AlertDispatcher
        self.r = redis
        self.budgets = budgets
        self.out = out or sys.stdout
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=cfg.telemetry_queue_size)
        self.dropped = 0
        self.processed = 0
        self._tasks: set[asyncio.Task] = set()
        self._worker: asyncio.Task | None = None

    # ------------------------------------------------------------- hot path
    def emit(self, event: dict[str, Any]) -> None:
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            self.dropped += 1

    def spawn(self, coro: Awaitable[Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.warning("background task failed: %r", task.exception())

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def stop(self) -> None:
        await self.flush()
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    async def flush(self) -> None:
        """Wait until every queued event and background task is done (tests, shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)
        if self._worker is not None:
            await self.queue.join()
        else:
            while not self.queue.empty():
                await self._process(self.queue.get_nowait())
                self.queue.task_done()

    # --------------------------------------------------------------- worker
    async def _run(self) -> None:
        while True:
            event = await self.queue.get()
            try:
                await self._process(event)
            except Exception:  # never let one bad event kill the worker
                log.exception("telemetry event failed")
            finally:
                self.queue.task_done()

    async def _process(self, event: dict[str, Any]) -> None:
        output = event.pop("_output", None)
        if output is not None and self.features is not None:
            event["drift"] = self.features.extract(output, event.get("prompt_tag"), event.get("finish_reason"))
        usage = event.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        provider = self.cfg.providers.get(event.get("provider", ""))
        if provider is not None and provider.local:
            cost = 0.0
        else:
            cost = cost_usd(self.cfg, event.get("model", ""), pt, ct) if usage else None
        event["cost_usd"] = cost
        # What the request would have cost on the model the client asked for.
        if usage and event.get("requested_model") and event.get("requested_model") != event.get("model"):
            would = cost_usd(self.cfg, event["requested_model"], pt, ct)
            if would is not None and cost is not None:
                event["saved_usd"] = max(0.0, would - cost)
        tenant = event.get("tenant_id")
        if tenant and cost:
            await self.budgets.add(tenant, cost)
        if self.cfg.telemetry_stream:
            fields = {k: _field(v) for k, v in event.items() if v is not None}
            await self.r.xadd(self.cfg.telemetry_stream, fields,
                              maxlen=self.cfg.telemetry_stream_maxlen, approximate=True)
        if self.drift is not None:
            try:
                for alert in self.drift.observe(event):
                    if self.alerts is not None:
                        self.alerts.submit(alert)
            except Exception:
                log.exception("drift scoring failed")
        if self.cfg.telemetry_log:
            self.out.write(json.dumps(event, default=str) + "\n")
            self.out.flush()
        self.processed += 1

"""Standalone drift worker: ``python -m sluice.drift``.

Use with ``drift.mode: external`` when several gateway replicas run. The
replicas only compute features; this one process reads the shared
``sluice:telemetry`` stream, so every detector sees all the traffic, and
sends the alerts.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Any

from ..alerts import AlertDispatcher
from ..proxy.config import Config, load_config
from .engine import DriftEngine, decode_stream_event, warm_up

log = logging.getLogger("sluice.drift")


async def run(cfg: Config, redis: Any, stop: asyncio.Event | None = None, block_ms: int = 5000) -> DriftEngine:
    if not cfg.telemetry_stream:
        raise SystemExit("telemetry.redis_stream is disabled; the drift worker has nothing to read")
    engine = DriftEngine(cfg.drift)
    alerts = AlertDispatcher(cfg.alerts, redis)
    alerts.start()
    try:
        n, last_id = await warm_up(engine, redis, cfg.telemetry_stream, cfg.drift.warmup_events)
        log.info("warmed up from %d events", n)
        last_id = last_id or "$"
        while stop is None or not stop.is_set():
            resp = await redis.xread({cfg.telemetry_stream: last_id}, count=500, block=block_ms)
            for _stream, entries in resp or []:
                for entry_id, fields in entries:
                    last_id = entry_id.decode() if isinstance(entry_id, bytes) else entry_id
                    try:
                        for alert in engine.observe(decode_stream_event(fields)):
                            alerts.submit(alert)
                    except Exception:
                        log.exception("drift scoring failed for %s", last_id)
    finally:
        await alerts.stop()
    return engine


def main() -> None:
    ap = argparse.ArgumentParser(description="Sluice drift worker")
    ap.add_argument("--config", default=None, help="config file (default: $SLUICE_CONFIG or sluice.yaml)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    import redis.asyncio as aioredis

    asyncio.run(run(cfg, aioredis.from_url(cfg.redis_url)))


if __name__ == "__main__":
    main()

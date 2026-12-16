"""Redis-backed circuit breaker, one per provider.

State lives in Redis so several gateway replicas share one view of provider
health. Per provider (prefix ``sluice:cb:{provider}:``):

* ``req`` / ``err``  sorted sets of request ids scored by time: the sliding
  window behind the error rate (429, 5xx, timeouts, connection errors).
* ``ttft``  sorted set of ``id|ms`` scored by time: streamed TTFT samples.
* ``base``  one p95 TTFT value per healthy minute, kept for
  ``baseline_window_s`` (7 days by default). The baseline is their median,
  so one bad minute cannot drag it around.
* ``deg``   when the window p95 first went over ``multiplier x baseline``.
  The breaker trips only once that has lasted ``ttft_sustain_s``.
* ``open``  present while the provider is skipped (expires after ``open_s``).
* ``half``  set on trip, cleared by the first success afterwards. While it is
  set and ``open`` has expired, one probe request at a time gets through.
"""
from __future__ import annotations

import math
import statistics
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .config import BreakerConfig


def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


@dataclass
class Health:
    provider: str
    state: str  # closed | open | half_open
    requests: int
    errors: int
    error_rate: float
    ttft_p95_ms: float | None
    ttft_baseline_ms: float | None
    open_reason: str | None


class CircuitBreaker:
    def __init__(self, redis: Any, cfg: BreakerConfig, clock=time.time):
        self.r = redis
        self.cfg = cfg
        self.clock = clock
        self._baseline_cache: dict[str, tuple[float, float | None]] = {}
        self._last_eval: dict[str, float] = {}

    def _k(self, provider: str, name: str) -> str:
        return f"sluice:cb:{provider}:{name}"

    # ---------------------------------------------------------------- queries
    async def allow(self, provider: str) -> bool:
        """True if a request may be sent to ``provider`` now."""
        open_, half = await self.r.mget(self._k(provider, "open"), self._k(provider, "half"))
        if open_ is not None:
            return False
        if half is None:
            return True
        # Half-open: let a single probe through at a time.
        got = await self.r.set(self._k(provider, "probe"), "1", nx=True, px=int(self.cfg.open_s * 1000))
        return bool(got)

    async def health(self, provider: str) -> Health:
        now = self.clock()
        lo = now - self.cfg.window_s
        p = self.r.pipeline()
        p.zcount(self._k(provider, "req"), lo, "+inf")
        p.zcount(self._k(provider, "err"), lo, "+inf")
        p.get(self._k(provider, "open"))
        p.get(self._k(provider, "half"))
        reqs, errs, open_, half = await p.execute()
        samples = await self._ttft_samples(provider, lo)
        state = "open" if open_ is not None else ("half_open" if half is not None else "closed")
        reason = open_.decode() if isinstance(open_, bytes) else open_
        if state == "half_open":
            reason = half.decode() if isinstance(half, bytes) else half
        return Health(
            provider=provider,
            state=state,
            requests=reqs,
            errors=errs,
            error_rate=(errs / reqs) if reqs else 0.0,
            ttft_p95_ms=p95(samples) if samples else None,
            ttft_baseline_ms=await self._baseline(provider, now),
            open_reason=reason,
        )

    # ---------------------------------------------------------------- records
    async def record_success(self, provider: str) -> None:
        now = self.clock()
        p = self.r.pipeline()
        p.zadd(self._k(provider, "req"), {uuid.uuid4().hex: now})
        p.zremrangebyscore(self._k(provider, "req"), "-inf", now - self.cfg.window_s)
        p.zremrangebyscore(self._k(provider, "err"), "-inf", now - self.cfg.window_s)
        # A success after a trip closes the breaker.
        p.delete(self._k(provider, "half"), self._k(provider, "probe"))
        await p.execute()

    async def record_failure(self, provider: str, kind: str) -> None:
        now = self.clock()
        rid = uuid.uuid4().hex
        lo = now - self.cfg.window_s
        p = self.r.pipeline()
        p.zadd(self._k(provider, "req"), {rid: now})
        p.zadd(self._k(provider, "err"), {rid: now})
        p.zremrangebyscore(self._k(provider, "req"), "-inf", lo)
        p.zremrangebyscore(self._k(provider, "err"), "-inf", lo)
        p.zcard(self._k(provider, "req"))
        p.zcard(self._k(provider, "err"))
        p.get(self._k(provider, "half"))
        *_, reqs, errs, half = await p.execute()
        if half is not None:  # the probe failed
            await self.trip(provider, f"probe failed: {kind}")
        elif reqs >= self.cfg.min_requests and errs / reqs >= self.cfg.error_rate_threshold:
            await self.trip(provider, f"error rate {errs}/{reqs} ({kind})")

    async def record_ttft(self, provider: str, ttft_ms: float) -> None:
        now = self.clock()
        p = self.r.pipeline()
        p.zadd(self._k(provider, "ttft"), {f"{uuid.uuid4().hex}|{ttft_ms:.3f}": now})
        p.zremrangebyscore(self._k(provider, "ttft"), "-inf", now - self.cfg.window_s)
        await p.execute()
        # Evaluate latency drift at most once a second per provider per replica.
        if now - self._last_eval.get(provider, 0.0) >= 1.0:
            self._last_eval[provider] = now
            await self._evaluate_latency(provider, now)

    async def trip(self, provider: str, reason: str) -> None:
        p = self.r.pipeline()
        p.set(self._k(provider, "open"), reason, px=int(self.cfg.open_s * 1000))
        p.set(self._k(provider, "half"), reason)
        p.delete(self._k(provider, "probe"), self._k(provider, "deg"))
        # Start the next window clean so stale errors can't re-trip it at once.
        p.delete(self._k(provider, "req"), self._k(provider, "err"), self._k(provider, "ttft"))
        await p.execute()

    async def reset(self, provider: str) -> None:
        await self.r.delete(*[self._k(provider, n) for n in ("open", "half", "probe", "deg", "req", "err", "ttft")])

    # --------------------------------------------------------------- latency
    async def _ttft_samples(self, provider: str, lo: float) -> list[float]:
        members = await self.r.zrangebyscore(self._k(provider, "ttft"), lo, "+inf")
        out = []
        for m in members:
            m = m.decode() if isinstance(m, bytes) else m
            out.append(float(m.rsplit("|", 1)[1]))
        return out

    async def _baseline(self, provider: str, now: float) -> float | None:
        cached = self._baseline_cache.get(provider)
        if cached and now - cached[0] < 60:
            return cached[1]
        key = self._k(provider, "base")
        await self.r.zremrangebyscore(key, "-inf", now - self.cfg.baseline_window_s)
        members = await self.r.zrangebyscore(key, "-inf", "+inf")
        vals = [float((m.decode() if isinstance(m, bytes) else m).split("|")[1]) for m in members]
        value = statistics.median(vals) if len(vals) >= self.cfg.baseline_min_minutes else None
        self._baseline_cache[provider] = (now, value)
        return value

    async def _evaluate_latency(self, provider: str, now: float) -> None:
        cfg = self.cfg
        samples = await self._ttft_samples(provider, now - cfg.window_s)
        if len(samples) < cfg.ttft_min_samples:
            return
        current = p95(samples)
        baseline = await self._baseline(provider, now)

        limits = []
        if baseline is not None:
            limits.append(cfg.ttft_multiplier * baseline)
        if cfg.ttft_p95_ceiling_ms is not None:
            limits.append(cfg.ttft_p95_ceiling_ms)
        degraded = bool(limits) and current > min(limits)

        deg_key = self._k(provider, "deg")
        if not degraded:
            await self.r.delete(deg_key)
            # Only healthy minutes feed the baseline, so an incident can't
            # become the new normal.
            minute = int(now // 60)
            await self.r.zremrangebyscore(self._k(provider, "base"), minute * 60, minute * 60)
            await self.r.zadd(self._k(provider, "base"), {f"{minute}|{current:.3f}": minute * 60})
            return

        await self.r.set(deg_key, str(now), nx=True, ex=int(cfg.ttft_sustain_s + cfg.window_s * 2))
        since = await self.r.get(deg_key)
        since_f = float(since.decode() if isinstance(since, bytes) else since)
        if now - since_f >= cfg.ttft_sustain_s:
            base_txt = f"{baseline:.0f}ms" if baseline is not None else "n/a"
            await self.trip(provider, f"p95 TTFT {current:.0f}ms vs baseline {base_txt}")

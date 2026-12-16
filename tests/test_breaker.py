"""Rolling-window math, driven by a fake clock."""
from __future__ import annotations

import fakeredis
import pytest

from sluice.proxy.breaker import CircuitBreaker, p95
from sluice.proxy.config import BreakerConfig


class Clock:
    def __init__(self, t: float = 1_700_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def make(**cfg):
    clock = Clock()
    br = CircuitBreaker(fakeredis.FakeAsyncRedis(), BreakerConfig(**cfg), clock=clock)
    return br, clock


def test_p95_nearest_rank():
    assert p95(list(range(1, 101))) == 95
    assert p95([5.0]) == 5.0
    assert p95([]) == 0.0


async def test_error_rate_needs_min_requests():
    br, clock = make(min_requests=10, error_rate_threshold=0.5)
    for _ in range(5):
        await br.record_failure("p", "http_503")
    assert await br.allow("p")  # 5 errors but under min_requests
    for _ in range(5):
        await br.record_success("p")
    assert await br.allow("p")  # 5/10 = 50%... trips only on the next failure
    await br.record_failure("p", "http_503")
    assert not await br.allow("p")


async def test_old_errors_age_out_of_window():
    br, clock = make(min_requests=4, error_rate_threshold=0.5, window_s=60)
    for _ in range(3):
        await br.record_failure("p", "timeout")
    clock.t += 61
    for _ in range(3):
        await br.record_success("p")
    await br.record_failure("p", "timeout")  # 1/4 in the window now
    assert await br.allow("p")


async def test_half_open_allows_one_probe():
    br, clock = make(open_s=0.05)
    await br.trip("p", "manual")
    assert not await br.allow("p")
    import asyncio
    await asyncio.sleep(0.08)
    assert await br.allow("p")       # the probe
    assert not await br.allow("p")   # everyone else waits for it
    await br.record_failure("p", "http_500")
    assert not await br.allow("p")   # probe failed -> open again
    await asyncio.sleep(0.08)
    assert await br.allow("p")
    await br.record_success("p")
    assert (await br.health("p")).state == "closed"
    assert await br.allow("p") and await br.allow("p")


async def _feed_minutes(br, clock, minutes: int, ttft: float, per_minute: int = 25):
    for _ in range(minutes):
        for _ in range(per_minute):
            await br.record_ttft("p", ttft)
            clock.t += 60 / per_minute


async def test_ttft_drift_trips_only_when_sustained():
    br, clock = make(window_s=60, ttft_multiplier=2.5, ttft_sustain_s=120,
                     ttft_min_samples=20, baseline_min_minutes=30)
    br._baseline_cache.clear()
    await _feed_minutes(br, clock, 40, ttft=200)   # healthy history: baseline ~200ms
    br._baseline_cache.clear()
    h = await br.health("p")
    assert h.ttft_baseline_ms == pytest.approx(200)

    # A 1-minute spike to 1s: degraded, but not for long enough.
    await _feed_minutes(br, clock, 1, ttft=1000)
    assert await br.allow("p")
    await _feed_minutes(br, clock, 1, ttft=200)     # recovers, timer resets
    assert await br.allow("p")

    # A sustained spike trips after ttft_sustain_s.
    await _feed_minutes(br, clock, 4, ttft=1000)
    assert not await br.allow("p")
    assert "p95 TTFT" in (await br.health("p")).open_reason


async def test_no_baseline_no_latency_trip_unless_ceiling():
    br, clock = make(ttft_sustain_s=0, ttft_min_samples=5, baseline_min_minutes=30)
    for _ in range(10):
        await br.record_ttft("p", 5000)
        clock.t += 1.1
    assert await br.allow("p")  # no history yet, nothing to compare against

    br2, clock2 = make(ttft_sustain_s=0, ttft_min_samples=5, ttft_p95_ceiling_ms=1000)
    for _ in range(10):
        await br2.record_ttft("p", 5000)
        clock2.t += 1.1
    assert not await br2.allow("p")


async def test_degraded_minutes_do_not_poison_baseline():
    br, clock = make(ttft_sustain_s=10_000, ttft_min_samples=20, baseline_min_minutes=30)
    await _feed_minutes(br, clock, 40, ttft=200)
    await _feed_minutes(br, clock, 20, ttft=1000)  # long incident, never trips (huge sustain)
    br._baseline_cache.clear()
    assert (await br.health("p")).ttft_baseline_ms == pytest.approx(200)

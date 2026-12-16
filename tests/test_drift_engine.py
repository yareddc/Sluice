import json

import fakeredis

from sluice.drift.engine import DriftEngine, decode_stream_event, warm_up
from sluice.proxy.config import DriftConfig
from sluice.proxy.telemetry import _field

FAST = {"window": 20, "baseline": 200, "min_samples": 20, "min_baseline": 50, "confirm_events": 3,
        "clear_events": 5, "cooldown_s": 0}


def cfg(**kw):
    rates = {"json_invalid": dict(FAST), "refusal": dict(FAST)}
    return DriftConfig(rates=rates, verbosity={"window": 20, "baseline": 200, "min_samples": 20,
                                               "min_baseline": 50, "confirm_events": 3},
                       latency={"window_s": 10, "min_samples": 5, "min_baseline": 20, "confirm_s": 5,
                                "eval_interval_s": 1, "min_delta_ms": 100}, **kw)


def ev(i, provider="primary", model="gpt-big", bad_json=False, tokens=100, tag="extract", ttft=None, **kw):
    return {"ts": 1000.0 + i, "provider": provider, "model": model, "status": 200, "prompt_tag": tag,
            "usage": {"completion_tokens": tokens}, "ttft_ms": ttft,
            "drift": {"json_invalid": bad_json, "refusal": False}, **kw}


def test_json_drift_alert():
    eng = DriftEngine(cfg())
    alerts = [a for i in range(100) for a in eng.observe(ev(i))]
    alerts += [a for i in range(100, 140) for a in eng.observe(ev(i, bad_json=True))]
    assert [(a.kind, a.key, a.status, a.severity) for a in alerts] == [
        ("json_invalid", "primary/gpt-big", "firing", "critical")]
    assert "Invalid JSON on primary/gpt-big" in alerts[0].summary
    snap = {(d["kind"], d["key"]): d for d in eng.snapshot()}
    assert snap[("json_invalid", "primary/gpt-big")]["state"] == "firing"
    assert snap[("refusal", "primary/gpt-big")]["state"] == "ok"


def test_fallback_model_is_tracked_separately():
    eng = DriftEngine(cfg())
    for i in range(100):
        eng.observe(ev(i, tokens=100))
    # Failover to a chattier local model: a new key with no baseline, not drift.
    out = [a for i in range(100, 200) for a in eng.observe(ev(i, provider="local", model="llama", tokens=400))]
    assert out == []
    keys = {d["key"] for d in eng.snapshot() if d["kind"] == "verbosity"}
    assert keys == {"extract @ primary/gpt-big", "extract @ local/llama"}


def test_verbosity_and_latency_alerts():
    eng = DriftEngine(cfg())
    for i in range(100):
        eng.observe(ev(i, tokens=100, ttft=300))
    out = [a for i in range(100, 160) for a in eng.observe(ev(i, tokens=180, ttft=1500))]
    kinds = {a.kind: a for a in out}
    assert set(kinds) == {"verbosity", "latency"}
    assert "Output length for extract @ primary/gpt-big" in kinds["verbosity"].summary
    assert kinds["verbosity"].details["mean_change_pct"] > 30
    assert "% vs baseline mean 100" in kinds["verbosity"].summary
    assert "p95 TTFT on primary/gpt-big" in kinds["latency"].summary


def test_untagged_and_failed_requests():
    eng = DriftEngine(cfg())
    eng.observe(ev(0, tag=None))
    eng.observe(ev(1, provider=None))
    eng.observe(ev(2, status=502))
    eng.observe(ev(3, error="stream_cut: boom"))
    kinds = {d["kind"] for d in eng.snapshot()}
    assert "verbosity" not in kinds  # untagged is off by default
    assert eng.observed == 1
    eng2 = DriftEngine(cfg(verbosity_untagged=True))
    eng2.observe(ev(0, tag=None))
    assert any(d["key"] == "(untagged) @ primary/gpt-big" for d in eng2.snapshot())


def test_key_cap():
    eng = DriftEngine(cfg(max_keys=5))
    for i in range(50):
        eng.observe(ev(i, tag=f"tag-{i}"))
    assert len(eng.detectors) == 5 and eng.untracked > 0


async def test_warm_up_from_stream_round_trip():
    redis = fakeredis.FakeAsyncRedis()
    for i in range(100):
        e = ev(i, ttft=250.0, stream=True, attempts=[], fallback=False)
        await redis.xadd("sluice:telemetry", {k: _field(v) for k, v in e.items() if v is not None})
    entries = await redis.xrange("sluice:telemetry", count=1)
    decoded = decode_stream_event(entries[0][1])
    assert decoded["drift"] == {"json_invalid": False, "refusal": False}
    assert decoded["usage"] == {"completion_tokens": 100}
    assert decoded["ttft_ms"] == 250.0 and decoded["status"] == 200.0 and decoded["stream"] is True

    eng = DriftEngine(cfg())
    n, last = await warm_up(eng, redis, "sluice:telemetry", 80)
    assert n == 80 and last is not None
    stats = {(d["kind"]): d for d in eng.snapshot()}
    assert stats["json_invalid"]["baseline_samples"] == 60
    # Baselines are ready, so a fresh incident is caught right away.
    out = [a for i in range(200, 240) for a in eng.observe(ev(i, bad_json=True))]
    assert [a.kind for a in out] == ["json_invalid"]
    json.dumps(eng.snapshot())  # the admin endpoint can serialise it

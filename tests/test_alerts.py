import hashlib
import hmac
import json

import fakeredis
import httpx
import pytest

from sluice.alerts import Alert, AlertDispatcher, discord_payload, slack_payload
from sluice.proxy.config import AlertsConfig, SinkConfig


def alert(status="firing", severity="critical", key="openai/gpt-4o", kind="json_invalid"):
    return Alert(kind=kind, key=key, status=status, severity=severity,
                 summary="Invalid JSON on openai/gpt-4o: 23.0% of the last 100 requests (baseline 1.0%).",
                 value=0.23, baseline=0.01, ts=1_700_000_000.0, details={"value": 0.23, "samples": 100})


class Recorder:
    def __init__(self, statuses=None):
        self.calls = []
        self.statuses = list(statuses or [])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        status = self.statuses.pop(0) if self.statuses else 200
        return httpx.Response(status, headers={"retry-after": "0"} if status == 429 else {})


def dispatcher(sinks, recorder, redis=None, **cfg):
    cfg = AlertsConfig(sinks=sinks, retry_backoff_s=0, **cfg)
    return AlertDispatcher(cfg, redis, http=httpx.AsyncClient(transport=httpx.MockTransport(recorder)))


SINKS = [SinkConfig(type="slack", url="https://hooks.slack.test/x"),
         SinkConfig(type="discord", url="https://discord.test/api/webhooks/1/t"),
         SinkConfig(type="webhook", url="https://ops.test/hook", headers={"x-team": "ml"}, secret="s3cret")]


async def test_sends_each_format():
    rec = Recorder()
    d = dispatcher(SINKS, rec)
    assert await d.deliver(alert())
    assert [str(c.url) for c in rec.calls] == [s.url for s in SINKS]
    slack, discord, hook = (json.loads(c.content) for c in rec.calls)
    assert "json_invalid drift on openai/gpt-4o" in slack["text"]
    assert slack["blocks"][0]["type"] == "section"
    embed = discord["embeds"][0]
    assert embed["title"].startswith("[CRITICAL]") and embed["color"] == 0xD93025
    assert discord["allowed_mentions"] == {"parse": []}
    assert hook["kind"] == "json_invalid" and hook["status"] == "firing" and hook["fingerprint"]
    # Generic webhook: custom headers and an HMAC over the exact body.
    req = rec.calls[2]
    assert req.headers["x-team"] == "ml"
    expected = hmac.new(b"s3cret", req.content, hashlib.sha256).hexdigest()
    assert req.headers["x-sluice-signature"] == f"sha256={expected}"
    assert d.sent == 3


def test_payload_limits():
    a = alert()
    a.details = {f"k{i}": i for i in range(40)}
    assert len(discord_payload(a)["embeds"][0]["fields"]) == 25
    resolved = alert(status="resolved")
    assert discord_payload(resolved)["embeds"][0]["title"].startswith("Resolved")
    assert ":white_check_mark:" in slack_payload(resolved)["blocks"][0]["text"]["text"]


async def test_dedupe_across_replicas_via_redis():
    redis = fakeredis.FakeAsyncRedis()
    rec = Recorder()
    a, b = dispatcher(SINKS[:1], rec, redis), dispatcher(SINKS[:1], rec, redis)
    assert await a.deliver(alert())
    assert not await b.deliver(alert())  # another replica saw the same drift
    assert not await a.deliver(alert())
    assert await a.deliver(alert(status="resolved"))  # a different status is news
    assert await a.deliver(alert(key="openai/gpt-4o-mini"))
    assert len(rec.calls) == 3 and a.suppressed + b.suppressed == 2
    # Recorded for the dashboard.
    entries = await redis.xrange("sluice:alerts")
    assert len(entries) == 3
    assert json.loads(entries[0][1][b"alert"])["kind"] == "json_invalid"


class BrokenRedis:
    async def set(self, *a, **k):
        raise ConnectionError("down")

    async def xadd(self, *a, **k):
        raise ConnectionError("down")


async def test_dedupe_falls_back_to_memory_when_redis_is_down():
    rec = Recorder()
    t = [0.0]
    d = dispatcher(SINKS[:1], rec, BrokenRedis(), dedupe_s=60)
    d.clock = lambda: t[0]
    assert await d.deliver(alert())
    assert not await d.deliver(alert())
    t[0] = 61
    assert await d.deliver(alert())
    assert len(rec.calls) == 2


async def test_retries_then_succeeds():
    rec = Recorder([500, 429, 200])
    d = dispatcher(SINKS[:1], rec, retries=2)
    await d.deliver(alert())
    assert len(rec.calls) == 3 and d.sent == 1 and d.failed == 0


async def test_gives_up_on_client_errors():
    rec = Recorder([400, 200])
    d = dispatcher(SINKS[:1], rec, retries=3)
    await d.deliver(alert())
    assert len(rec.calls) == 1 and d.failed == 1


async def test_min_severity_filters_firing_but_not_resolved():
    rec = Recorder()
    pager = SinkConfig(type="webhook", url="https://pager.test/", min_severity="critical")
    d = dispatcher([pager], rec)
    await d.deliver(alert(severity="warning", kind="refusal"))
    assert rec.calls == []
    await d.deliver(alert(severity="critical"))
    await d.deliver(alert(severity="critical", status="resolved"))
    assert len(rec.calls) == 2


async def test_queue_and_worker():
    rec = Recorder()
    d = dispatcher(SINKS[:2], rec)
    d.start()
    d.submit(alert())
    d.submit(alert())  # duplicate
    await d.flush()
    assert len(rec.calls) == 2 and d.suppressed == 1
    await d.stop()


async def test_missing_url_is_reported_not_raised(monkeypatch):
    monkeypatch.delenv("NOPE_URL", raising=False)
    rec = Recorder()
    d = dispatcher([SinkConfig(type="slack", url_env="NOPE_URL")], rec)
    await d.deliver(alert())
    assert d.failed == 1 and rec.calls == []


def test_sink_config_validation():
    from sluice.proxy.config import parse_config
    base = {"providers": {"p": {"base_url": "http://x"}}}
    with pytest.raises(ValueError):
        parse_config({**base, "alerts": {"sinks": [{"type": "email", "url": "x"}]}})
    with pytest.raises(ValueError):
        parse_config({**base, "drift": {"rates": {"nope": {}}}})
    cfg = parse_config({**base, "drift": {"rates": {"refusal": False, "json_invalid": {"window": 50}}}})
    assert "refusal" not in cfg.drift.rates
    assert cfg.drift.rates["json_invalid"] == {"max_rate": 0.5, "window": 50}

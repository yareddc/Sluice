import asyncio
import json

import fakeredis

from conftest import base_config, gateway
from sluice.drift.__main__ import run as run_worker
from sluice.drift.engine import decode_stream_event
from sluice.proxy.config import parse_config

FAST = {"window": 20, "baseline": 200, "min_samples": 20, "min_baseline": 30, "confirm_events": 3,
        "clear_events": 5, "cooldown_s": 0}
JSON_RF = {"response_format": {"type": "json_object"}}


def drift_config(mocks, **drift):
    hook = mocks["secondary"].url[:-3] + "/mock/hook"
    return base_config(
        mocks,
        drift={"rates": {"json_invalid": FAST, "refusal": FAST}, "warmup_events": 0, **drift},
        alerts={"sinks": [{"type": "webhook", "url": hook}, {"type": "slack", "url": hook}],
                "retry_backoff_s": 0},
    )


async def test_json_drift_end_to_end(mocks):
    mocks["primary"].set(reply='{"answer": 42}')
    redis = fakeredis.FakeAsyncRedis()
    async with gateway(drift_config(mocks), redis=redis) as h:
        for _ in range(50):
            assert (await h.chat("gpt-small", **JSON_RF)).status_code == 200
        mocks["primary"].set(reply="Sure! Here is the JSON you wanted: {answer: 42}")
        for _ in range(30):
            await h.chat("gpt-small", **JSON_RF)
        await h.settle()
        await h.gw.alerts.flush()

        hooks = mocks["secondary"].app.state.hooks
        generic = [x["body"] for x in hooks if "kind" in x["body"]]
        slack = [x["body"] for x in hooks if "blocks" in x["body"]]
        assert [(a["kind"], a["key"], a["status"]) for a in generic] == [
            ("json_invalid", "primary/gpt-small", "firing")]
        assert len(slack) == 1

        status = (await h.client.get("/sluice/drift")).json()
        assert status["mode"] == "inline" and status["observed"] == 80
        firing = [d for d in status["detectors"] if d["state"] == "firing"]
        assert [(d["kind"], d["key"]) for d in firing] == [("json_invalid", "primary/gpt-small")]
        assert status["alerts"]["sent"] == 2

    # Only the features reach Redis, never the reply text.
    entries = await redis.xrange("sluice:telemetry")
    last = decode_stream_event(entries[-1][1])
    assert last["drift"] == {"json_invalid": True, "refusal": False}
    assert all(b"answer" not in v for _, f in entries for v in f.values())


async def test_streamed_replies_are_scored(mocks):
    mocks["primary"].set(reply='{"a": [1, 2, 3]}', token_ms=0)
    redis = fakeredis.FakeAsyncRedis()
    async with gateway(drift_config(mocks), redis=redis) as h:
        r = await h.chat("gpt-small", stream=True, **JSON_RF)
        assert r.status_code == 200 and "[DONE]" in r.text
        mocks["primary"].set(reply="I'm sorry, but I can't help with that.")
        await h.chat("gpt-small", stream=True)
        await h.settle()
    events = [decode_stream_event(f) for _, f in await redis.xrange("sluice:telemetry")]
    assert events[0]["drift"] == {"json_invalid": False, "refusal": False}
    assert events[1]["drift"] == {"refusal": True}


async def test_drift_can_be_disabled(mocks):
    cfg = base_config(mocks, drift={"enabled": False})
    redis = fakeredis.FakeAsyncRedis()
    async with gateway(cfg, redis=redis) as h:
        await h.chat("gpt-small", **JSON_RF)
        await h.settle()
        assert h.gw.drift is None and h.gw.alerts is None
        assert (await h.client.get("/sluice/drift")).json() == {"enabled": False, "mode": "inline"}
    (_, fields), = await redis.xrange("sluice:telemetry")
    assert b"drift" not in fields


async def test_external_worker_reads_the_stream(mocks):
    mocks["primary"].set(reply='{"ok": true}')
    redis = fakeredis.FakeAsyncRedis()
    cfg_dict = drift_config(mocks, mode="external")
    async with gateway(cfg_dict, redis=redis) as h:
        assert h.gw.drift is None  # replicas only compute features
        for _ in range(50):
            await h.chat("gpt-small", **JSON_RF)
        mocks["primary"].set(reply="not json")
        for _ in range(30):
            await h.chat("gpt-small", **JSON_RF)
        await h.settle()

    stop = asyncio.Event()
    cfg = parse_config(cfg_dict)
    cfg.drift.warmup_events = 1000
    task = asyncio.create_task(run_worker(cfg, redis, stop=stop, block_ms=50))
    await asyncio.sleep(0.3)
    stop.set()
    engine = await asyncio.wait_for(task, 5)
    assert engine.observed == 80
    alerts = [json.loads(f[b"alert"]) for _, f in await redis.xrange("sluice:alerts")]
    # Warm-up replays history silently; it rebuilds state but doesn't re-alert.
    assert alerts == []
    assert any(d["state"] == "firing" for d in engine.snapshot())


async def test_external_worker_alerts_on_live_traffic(mocks):
    mocks["primary"].set(reply='{"ok": true}')
    redis = fakeredis.FakeAsyncRedis()
    cfg_dict = drift_config(mocks, mode="external")
    stop = asyncio.Event()
    task = asyncio.create_task(run_worker(parse_config(cfg_dict), redis, stop=stop, block_ms=50))
    await asyncio.sleep(0.1)
    async with gateway(cfg_dict, redis=redis) as h:
        for _ in range(50):
            await h.chat("gpt-small", **JSON_RF)
        mocks["primary"].set(reply="not json")
        for _ in range(30):
            await h.chat("gpt-small", **JSON_RF)
        await h.settle()
    await asyncio.sleep(0.3)
    stop.set()
    engine = await asyncio.wait_for(task, 5)
    assert engine.observed == 80
    alerts = [json.loads(f[b"alert"]) for _, f in await redis.xrange("sluice:alerts")]
    assert [(a["kind"], a["status"]) for a in alerts] == [("json_invalid", "firing")]
    assert [x["body"]["kind"] for x in mocks["secondary"].app.state.hooks if "kind" in x["body"]] == ["json_invalid"]

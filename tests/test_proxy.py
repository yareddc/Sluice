from __future__ import annotations

import asyncio
import json

import pytest

from conftest import base_config, gateway


def sse_events(text: str) -> list:
    out = []
    for line in text.splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


async def test_unary_passthrough_swaps_key_and_records_cost(mocks):
    async with gateway(base_config(mocks)) as h:
        r = await h.chat(headers={"X-Tenant-ID": "acme", "X-Prompt-Tag": "greet",
                                  "Authorization": "Bearer client-key"})
        assert r.status_code == 200
        assert r.json()["x_mock"] == "primary"
        assert r.headers["x-sluice-provider"] == "primary"
        assert r.headers["x-sluice-attempts"] == "1"

        sent = mocks["primary"].requests[-1]
        assert sent["headers"]["authorization"] == "Bearer sk-primary"  # provider key, not the client's
        assert "x-tenant-id" not in sent["headers"]

        await h.settle()
        # 3 prompt words x $10/M + 5 completion words x $30/M
        spend = await h.gw.budgets.spend("acme")
        assert spend == pytest.approx((3 * 10 + 5 * 30) / 1e6)


async def test_client_key_forwarded_when_provider_has_none(mocks):
    cfg = base_config(mocks)
    del cfg["providers"]["primary"]["api_key"]
    async with gateway(cfg) as h:
        await h.chat(headers={"Authorization": "Bearer byok"})
        assert mocks["primary"].requests[-1]["headers"]["authorization"] == "Bearer byok"


async def test_stream_measures_ttft_and_hides_injected_usage(mocks):
    mocks["primary"].set(ttft_ms=150, token_ms=20)
    async with gateway(base_config(mocks)) as h:
        events = []
        h.gw.telemetry.emit = events.append  # capture instead of queueing
        r = await h.chat(stream=True, headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 200
        assert float(r.headers["x-sluice-ttft-ms"]) >= 140

        chunks = sse_events(r.text)
        assert chunks[-1] == "[DONE]"
        assert not any(isinstance(c, dict) and c.get("usage") for c in chunks)  # client didn't ask
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if isinstance(c, dict))
        assert text == "Hello from the mock upstream."

        # The gateway asked upstream for usage so it can price the stream.
        assert mocks["primary"].requests[-1]["body"]["stream_options"] == {"include_usage": True}
        await asyncio.sleep(0.05)
        ev = events[-1]
        assert ev["ttft_ms"] >= 140
        assert ev["tpot_ms"] == pytest.approx(20, abs=15)
        assert ev["usage"]["completion_tokens"] == 5
        assert ev["finish_reason"] == "stop"


async def test_stream_keeps_usage_when_client_asked(mocks):
    async with gateway(base_config(mocks)) as h:
        r = await h.chat(stream=True, stream_options={"include_usage": True})
        assert any(isinstance(c, dict) and c.get("usage") for c in sse_events(r.text))


@pytest.mark.parametrize("status", [429, 500, 503])
async def test_failover_on_upstream_error(mocks, status):
    mocks["primary"].set(status=status)
    async with gateway(base_config(mocks)) as h:
        r = await h.chat()
        assert r.status_code == 200
        assert r.headers["x-sluice-provider"] == "secondary"
        assert r.headers["x-sluice-model"] == "other-big"
        assert r.headers["x-sluice-attempts"] == "2"
        assert mocks["secondary"].requests[-1]["body"]["model"] == "other-big"


async def test_failover_on_connection_error_reaches_local(mocks):
    cfg = base_config(mocks)
    cfg["providers"]["primary"]["base_url"] = "http://127.0.0.1:9/v1"  # nothing listens here
    mocks["secondary"].set(status=502)
    async with gateway(cfg) as h:
        r = await h.chat(stream=True)
        assert r.status_code == 200
        assert r.headers["x-sluice-provider"] == "local"
        assert "Hello" in r.text


async def test_failover_when_first_token_is_too_slow(mocks):
    cfg = base_config(mocks)
    cfg["providers"]["primary"]["ttft_timeout_s"] = 0.2
    mocks["primary"].set(ttft_ms=2000)
    async with gateway(cfg) as h:
        r = await h.chat(stream=True)
        assert r.status_code == 200
        assert r.headers["x-sluice-provider"] == "secondary"
        assert "Hello" in r.text


async def test_client_errors_are_not_failed_over(mocks):
    mocks["primary"].set(status=400)
    async with gateway(base_config(mocks)) as h:
        r = await h.chat()
        assert r.status_code == 400
        assert mocks["secondary"].requests == []


async def test_all_providers_down_returns_502(mocks):
    for m in mocks.values():
        m.set(status=503)
    async with gateway(base_config(mocks)) as h:
        r = await h.chat()
        assert r.status_code == 502
        assert "primary: http_503" in r.json()["error"]["message"]


async def test_breaker_skips_failing_provider_then_recovers(mocks):
    mocks["primary"].set(status=503)
    async with gateway(base_config(mocks)) as h:
        for _ in range(3):  # min_requests=3, all errors -> trips
            assert (await h.chat()).status_code == 200
        await h.settle()
        health = (await h.client.get("/sluice/health")).json()["providers"]["primary"]
        assert health["state"] == "open"

        hits = len(mocks["primary"].requests)
        r = await h.chat()
        assert r.headers["x-sluice-provider"] == "secondary"
        assert r.headers["x-sluice-attempts"] == "1"  # primary skipped outright
        assert len(mocks["primary"].requests) == hits

        mocks["primary"].set(status=200)
        await asyncio.sleep(0.6)  # open_s=0.5 -> half-open, one probe allowed
        r = await h.chat()
        assert r.headers["x-sluice-provider"] == "primary"
        await h.settle()
        health = (await h.client.get("/sluice/health")).json()["providers"]["primary"]
        assert health["state"] == "closed"


async def test_mid_stream_cut_is_reported_to_breaker(mocks):
    mocks["primary"].set(cut_after=2)
    async with gateway(base_config(mocks)) as h:
        events = []
        h.gw.telemetry.emit = events.append
        try:
            await h.chat(stream=True)
        except Exception:
            pass  # the client sees a truncated stream; that's expected
        await h.settle()
        health = await h.gw.breaker.health("primary")
        assert health.errors == 1


async def test_gateway_key_required_when_configured(mocks):
    async with gateway(base_config(mocks, gateway_keys=["gw-secret"])) as h:
        assert (await h.chat()).status_code == 401
        assert (await h.client.get("/sluice/health")).status_code == 401
        assert (await h.chat(headers={"X-Sluice-Key": "gw-secret"})).status_code == 200


async def test_redis_outage_fails_open(mocks):
    class DeadRedis:
        def __getattr__(self, name):
            async def boom(*a, **k):
                raise ConnectionError("redis down")
            if name == "pipeline":
                raise ConnectionError("redis down")
            return boom

    async with gateway(base_config(mocks), redis=DeadRedis()) as h:
        r = await h.chat(headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 200
        r = await h.chat(stream=True, headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 200


async def test_open_breakers_get_a_last_resort_try(mocks):
    async with gateway(base_config(mocks)) as h:
        for p in ("primary", "secondary", "local"):
            await h.gw.breaker.trip(p, "test")
        r = await h.chat()
        assert r.status_code == 200
        assert r.headers["x-sluice-provider"] == "primary"


async def test_half_open_probe_not_taken_by_unused_providers(mocks):
    async with gateway(base_config(mocks)) as h:
        await h.gw.breaker.r.set("sluice:cb:secondary:half", "test")  # half-open, probe free
        r = await h.chat()
        assert r.headers["x-sluice-provider"] == "primary"
        assert await h.gw.breaker.allow("secondary")  # probe slot still available

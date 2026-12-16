import json
import threading
import time

import fakeredis
import httpx
import pytest
import uvicorn

from conftest import base_config, free_port, gateway
from sluice import demo
from sluice.dashboard.app import create_app as create_dashboard
from sluice.dashboard.summary import decode_alert, decode_event, summarize
from sluice.proxy.app import create_app as create_gateway
from sluice.proxy.config import parse_config

NOW = 1_000_000.0
PROVIDERS = ["primary", "secondary", "local"]


def ev(dt, **kw):
    base = {"ts": NOW - dt, "tenant_id": "acme", "requested_model": "gpt-big", "provider": "primary",
            "model": "gpt-big", "status": 200.0, "cost_usd": 0.01, "attempts": [], "fallback": False,
            "downgraded": False, "budget_action": "allow"}
    return {**base, **kw}


def run(events, **kw):
    return summarize(events, [], now=NOW, window_s=600, providers=PROVIDERS, local_providers={"local"},
                     first_choice={"gpt-big": "primary", "gpt-small": "primary"},
                     downgrades={"gpt-big": "gpt-small"}, buckets=10, **kw)


def test_totals_tenants_and_buckets():
    events = [
        ev(500, tenant_id="acme", cost_usd=0.02),
        ev(30, tenant_id="globex", cost_usd=0.05, ttft_ms=100.0),
        # failed over to local after the primary 503'd: free, and saves the full price
        ev(20, tenant_id="acme", provider="local", model="llama", cost_usd=0.0, saved_usd=0.03, fallback=True,
           attempts=[{"provider": "primary", "model": "gpt-big", "outcome": "http_503"}], ttft_ms=50.0),
        # every provider failed
        ev(10, provider=None, model="gpt-big", status=502.0, cost_usd=None,
           attempts=[{"provider": "primary", "outcome": "http_503"}, {"provider": "local", "outcome": "connect"}]),
        # soft cap downgrade
        ev(5, tenant_id="globex", model="gpt-small", downgraded=True, budget_action="downgrade",
           cost_usd=0.001, saved_usd=0.009),
        ev(700),  # outside the window
    ]
    d = run(events)
    t = d["totals"]
    assert t["requests"] == 5 and t["failed"] == 1
    assert t["spend_usd"] == pytest.approx(0.071)
    assert t["saved_usd"] == pytest.approx(0.039)
    assert t["saved_fallback_usd"] == pytest.approx(0.03) and t["saved_downgrade_usd"] == pytest.approx(0.009)
    assert t["rescued"] == 1 and t["local_served"] == 1 and t["downgraded"] == 1
    assert t["ttft_p95_ms"] == 100.0
    assert [x["tenant_id"] for x in d["tenants"]] == ["globex", "acme"]
    acme = d["tenants"][1]
    assert acme["requests"] == 3 and acme["failed"] == 1 and acme["saved_usd"] == pytest.approx(0.03)
    assert sum(b["primary"] for b in d["traffic"]) == 3
    assert sum(b["local"] for b in d["traffic"]) == 1
    assert sum(b["failed"] for b in d["traffic"]) == 1
    assert d["traffic"][1]["primary"] == 1  # 500 s ago = 100 s into a 600 s window of 60 s buckets
    newest = d["recent"][0]
    assert newest["downgraded"] and newest["path"] == [{"provider": "primary", "ok": True, "outcome": "ok"}]
    failed = d["recent"][1]
    assert failed["failed"] and [h["ok"] for h in failed["path"]] == [False, False]


def test_rescued_counts_breaker_skips_but_not_budget_routing():
    d = run([
        # breaker was open: went straight to secondary, no failed attempt recorded
        ev(5, provider="secondary"),
        # downgraded request that still landed on its route's first provider
        ev(4, model="gpt-small", downgraded=True, budget_action="downgrade"),
        # downgraded and then rescued by local
        ev(3, provider="local", model="llama", downgraded=True, budget_action="downgrade"),
        # over the hard cap: local on purpose
        ev(2, provider="local", model="llama", budget_action="local_only"),
    ])
    assert d["totals"]["rescued"] == 2


def test_decode_stream_fields():
    raw = {b"ts": b"12.5", b"tenant_id": b"123", b"usage": b'{"prompt_tokens": 3}', b"fallback": b"true",
           b"status": b"200", b"provider": b"primary"}
    e = decode_event(raw)
    assert e == {"ts": 12.5, "tenant_id": "123", "usage": {"prompt_tokens": 3}, "fallback": True,
                 "status": 200.0, "provider": "primary"}
    assert decode_alert({b"alert": json.dumps({"kind": "refusal"}).encode()}) == {"kind": "refusal"}
    assert decode_alert({b"alert": b"not json"}) is None


async def test_dashboard_reads_live_gateway(mocks):
    redis = fakeredis.FakeAsyncRedis()
    cfg_dict = base_config(mocks, budgets={"default": {"soft_usd_per_day": 100, "hard_usd_per_day": 200}})
    async with gateway(cfg_dict, redis=redis) as h:
        for tenant in ("acme", "acme", "globex"):
            assert (await h.chat(headers={"x-tenant-id": tenant})).status_code == 200
        mocks["primary"].set(status=503)
        assert (await h.chat(headers={"x-tenant-id": "acme"})).headers["x-sluice-provider"] == "secondary"
        await h.settle()
        await redis.xadd("sluice:alerts", {"alert": json.dumps({"kind": "refusal", "key": "primary/gpt-big",
                                                                 "status": "firing", "ts": time.time()})})

        dash = create_dashboard(parse_config(cfg_dict), redis=redis, http=h.client, gateway_url="http://gw")
        async with dash.router.lifespan_context(dash):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=dash), base_url="http://d") as c:
                page = await c.get("/")
                assert page.status_code == 200 and "Spend by customer" in page.text
                d = (await c.get("/api/summary", params={"window": 300})).json()

    assert d["gateway_ok"] and d["redis_ok"]
    assert d["totals"]["requests"] == 4 and d["totals"]["rescued"] == 1
    assert set(d["health"]) == {"primary", "secondary", "local"}
    assert d["drift"]["enabled"] is True
    assert [a["kind"] for a in d["alerts"]] == ["refusal"]
    acme = next(t for t in d["tenants"] if t["tenant_id"] == "acme")
    assert acme["requests"] == 3 and acme["today_usd"] == pytest.approx(acme["spend_usd"])
    assert acme["soft_usd_per_day"] == 100
    assert d["recent"][0]["path"][0] == {"provider": "primary", "ok": False, "outcome": "http_503"}


async def test_dashboard_survives_gateway_down(mocks):
    redis = fakeredis.FakeAsyncRedis()
    cfg = parse_config(base_config(mocks, gateway_keys=["k1"]))
    dash = create_dashboard(cfg, redis=redis, gateway_url=f"http://127.0.0.1:{free_port()}")
    async with dash.router.lifespan_context(dash):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=dash), base_url="http://d") as c:
            assert (await c.get("/api/summary")).status_code == 401
            d = (await c.get("/api/summary", params={"key": "k1"})).json()
    assert d["gateway_ok"] is False and d["health"] is None and d["totals"]["requests"] == 0


def test_demo_end_to_end(mocks, capsys):
    """The scripted outage: direct calls fail, every call through Sluice is answered."""
    cfg = parse_config(base_config(mocks, routes={"gpt-big": [
        {"provider": "primary", "model": "gpt-big"}, {"provider": "secondary", "model": "other-big"},
        {"provider": "local", "model": "llama"}]}, breaker={"min_requests": 3, "open_s": 0.3}))
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_gateway(cfg, redis=fakeredis.FakeAsyncRedis()),
                                           host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    try:
        admin = lambda n: mocks[n].url[:-3]  # noqa: E731
        code = demo.main(["--gateway", f"http://127.0.0.1:{port}", "--direct", mocks["primary"].url,
                          "--primary-admin", admin("primary"), "--secondary-admin", admin("secondary"),
                          "--local", "", "--dashboard", "", "--model", "gpt-big", "--rate", "20",
                          "--healthy", "0.5", "--outage", "1", "--recovery", "1", "--refusals", "0.3"])
    finally:
        server.should_exit = True
        thread.join(5)
    out = capsys.readouterr().out
    assert code == 0, out
    assert "HTTP 503" in out and "local · llama" in out
    direct = next(line for line in out.splitlines() if "Direct to primary:" in line)
    assert "(100%)" not in direct
    assert "Through Sluice:    " in out and "(100%)" in out.split("Through Sluice:")[1]
    # the mocks are left healthy, with their original reply
    assert mocks["primary"].app.state.cfg["status"] == 200
    assert mocks["primary"].app.state.cfg["reply"] == "Hello from the mock upstream."

from __future__ import annotations

import pytest

from conftest import base_config, gateway


def with_budget(mocks, **budget):
    return base_config(mocks, budgets={"default": {}, "tenants": {"acme": budget}})


async def test_under_budget_is_untouched(mocks):
    async with gateway(with_budget(mocks, soft_usd_per_day=5, hard_usd_per_day=20)) as h:
        await h.gw.budgets.add("acme", 1.0)
        r = await h.chat(headers={"X-Tenant-ID": "acme"})
        assert r.headers["x-sluice-model"] == "gpt-big"
        assert r.headers["x-sluice-budget"] == "allow"


async def test_soft_cap_downgrades_silently(mocks):
    async with gateway(with_budget(mocks, soft_usd_per_day=5, hard_usd_per_day=20)) as h:
        await h.gw.budgets.add("acme", 6.0)
        events = []
        h.gw.telemetry.emit = events.append
        r = await h.chat(headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 200
        assert r.headers["x-sluice-model"] == "gpt-small"
        assert r.headers["x-sluice-downgraded"] == "true"
        assert mocks["primary"].requests[-1]["body"]["model"] == "gpt-small"
        assert events[-1]["requested_model"] == "gpt-big"

        # Other tenants are unaffected.
        r = await h.chat(headers={"X-Tenant-ID": "other"})
        assert r.headers["x-sluice-model"] == "gpt-big"


async def test_hard_cap_routes_to_local_only(mocks):
    async with gateway(with_budget(mocks, soft_usd_per_day=5, hard_usd_per_day=20)) as h:
        await h.gw.budgets.add("acme", 25.0)
        r = await h.chat(headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 200
        assert r.headers["x-sluice-provider"] == "local"
        assert mocks["primary"].requests == []
        await h.settle()
        assert await h.gw.budgets.spend("acme") == pytest.approx(25.0)  # local is free


async def test_hard_cap_reject(mocks):
    async with gateway(with_budget(mocks, hard_usd_per_day=1, hard_action="reject")) as h:
        await h.gw.budgets.add("acme", 2.0)
        r = await h.chat(headers={"X-Tenant-ID": "acme"})
        assert r.status_code == 429
        assert r.json()["error"]["code"] == "budget_exceeded"


async def test_spend_endpoint_and_savings(mocks):
    async with gateway(with_budget(mocks, soft_usd_per_day=0.0000001)) as h:
        await h.gw.budgets.add("acme", 1.0)
        events = []
        real_emit = h.gw.telemetry.emit
        h.gw.telemetry.emit = lambda e: (events.append(e), real_emit(e))
        await h.chat(headers={"X-Tenant-ID": "acme"})
        await h.settle()
        assert events[-1]["saved_usd"] > 0  # downgrade saved money vs gpt-big
        body = (await h.client.get("/sluice/spend/acme")).json()
        assert body["spend_usd_today"] > 1.0


def test_stream_fields_are_redis_safe():
    from sluice.proxy.telemetry import _field
    assert _field(True) == "true" and _field(None) == "null"
    assert _field(3) == 3 and _field("x") == "x"
    assert _field({"a": 1}) == '{"a": 1}'

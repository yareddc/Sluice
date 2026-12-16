"""Turn raw telemetry and alert stream entries into the dashboard's numbers.

Pure functions, no I/O: :func:`summarize` takes decoded events (newest or
oldest first, it doesn't matter) and returns one JSON-ready dict.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any, Iterable

_NUM = {"ts", "latency_ms", "ttft_ms", "tpot_ms", "cost_usd", "saved_usd", "status", "output_chars"}
_JSON = {"attempts", "usage", "drift", "downgraded", "fallback", "stream"}


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, (bytes, bytearray)) else str(v)


def decode_event(fields: dict[Any, Any]) -> dict[str, Any]:
    """One ``sluice:telemetry`` stream entry -> a plain event dict."""
    out: dict[str, Any] = {}
    for k, v in fields.items():
        k, v = _s(k), _s(v)
        if k in _NUM:
            try:
                out[k] = float(v)
            except ValueError:
                continue
        elif k in _JSON:
            try:
                out[k] = json.loads(v)
            except ValueError:
                out[k] = v
        else:
            out[k] = v
    return out


def decode_alert(fields: dict[Any, Any]) -> dict[str, Any] | None:
    raw = {_s(k): _s(v) for k, v in fields.items()}.get("alert")
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return None


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(0.95 * len(v)) - 1))]


def _failed(e: dict[str, Any]) -> bool:
    return not e.get("provider") or (e.get("status") or 0) >= 400


def _path(e: dict[str, Any]) -> list[dict[str, Any]]:
    """Every provider tried for a request, in order, ending with who answered."""
    steps = [{"provider": a.get("provider"), "ok": False, "outcome": a.get("outcome")}
             for a in (e.get("attempts") or []) if isinstance(a, dict)]
    if not _failed(e):
        steps.append({"provider": e.get("provider"), "ok": True, "outcome": "ok"})
    return steps


def _rescued(e: dict[str, Any], first_choice: dict[str, str], downgrades: dict[str, str]) -> bool:
    if e.get("fallback") is True:
        return True
    if e.get("budget_action") not in (None, "allow", "downgrade"):
        return False  # sent to local models on purpose, by a hard cap
    planned = e.get("requested_model") or ""
    if e.get("downgraded") is True:
        planned = downgrades.get(planned, planned)
    first = first_choice.get(planned)
    return first is not None and e.get("provider") != first


def summarize(events: Iterable[dict[str, Any]], alerts: Iterable[dict[str, Any]], *, now: float,
              window_s: float, providers: list[str], local_providers: set[str] | None = None,
              first_choice: dict[str, str] | None = None, downgrades: dict[str, str] | None = None, buckets: int = 60,
              recent: int = 15) -> dict[str, Any]:
    """``first_choice`` maps a requested model to the first provider in its
    route. A request answered elsewhere while its budget allowed the full
    route (or its downgrade route) counts as rescued, including ones sent straight past a provider
    whose breaker was already open (those record no failed attempt)."""
    local_providers = local_providers or set()
    first_choice = first_choice or {}
    downgrades = downgrades or {}
    start = now - window_s
    width = window_s / buckets
    evs = sorted((e for e in events if e.get("ts") is not None and e["ts"] >= start), key=lambda e: e["ts"])

    order = list(providers)
    for e in evs:  # providers seen in traffic but missing from the config
        p = e.get("provider")
        if p and p not in order:
            order.append(p)

    traffic = [{"t": start + i * width, **{p: 0 for p in order}, "failed": 0} for i in range(buckets)]
    ttft_b: list[dict[str, list[float]]] = [defaultdict(list) for _ in range(buckets)]
    tenants: dict[str, dict[str, Any]] = {}
    ttfts: list[float] = []
    tot = {"requests": 0, "failed": 0, "spend_usd": 0.0, "saved_usd": 0.0, "saved_downgrade_usd": 0.0,
           "saved_fallback_usd": 0.0, "rescued": 0, "downgraded": 0, "local_served": 0, "unpriced": 0}

    for e in evs:
        i = min(buckets - 1, int((e["ts"] - start) / width))
        failed = _failed(e)
        tot["requests"] += 1
        p = e.get("provider")
        if failed:
            tot["failed"] += 1
            traffic[i]["failed"] += 1
        else:
            traffic[i][p] += 1
            if p in local_providers:
                tot["local_served"] += 1
        if not failed and _rescued(e, first_choice, downgrades):
            tot["rescued"] += 1
        if e.get("downgraded") is True:
            tot["downgraded"] += 1
        cost = e.get("cost_usd")
        if cost is None and not failed and e.get("usage"):
            tot["unpriced"] += 1
        cost = cost or 0.0
        saved = e.get("saved_usd") or 0.0
        tot["spend_usd"] += cost
        tot["saved_usd"] += saved
        if saved:
            tot["saved_downgrade_usd" if e.get("downgraded") is True else "saved_fallback_usd"] += saved
        if e.get("ttft_ms") is not None and p:
            ttfts.append(e["ttft_ms"])
            ttft_b[i][p].append(e["ttft_ms"])

        tid = e.get("tenant_id") or "(no tenant)"
        t = tenants.setdefault(tid, {"tenant_id": tid, "requests": 0, "failed": 0, "spend_usd": 0.0,
                                     "saved_usd": 0.0, "downgraded": 0, "local_only": 0})
        t["requests"] += 1
        t["failed"] += failed
        t["spend_usd"] += cost
        t["saved_usd"] += saved
        t["downgraded"] += e.get("downgraded") is True
        t["local_only"] += e.get("budget_action") == "local_only"

    tot["ttft_p95_ms"] = p95(ttfts)
    ttft_series = [{"t": traffic[i]["t"], **{p: p95(ttft_b[i].get(p, [])) for p in order}} for i in range(buckets)]
    last = [{
        "request_id": e.get("request_id"), "ts": e["ts"], "tenant_id": e.get("tenant_id"),
        "prompt_tag": e.get("prompt_tag"), "requested_model": e.get("requested_model"),
        "provider": e.get("provider"), "model": e.get("model"), "status": e.get("status"),
        "ttft_ms": e.get("ttft_ms"), "latency_ms": e.get("latency_ms"), "cost_usd": e.get("cost_usd"),
        "saved_usd": e.get("saved_usd"), "downgraded": e.get("downgraded") is True,
        "path": _path(e), "failed": _failed(e),
    } for e in reversed(evs[-recent:])]

    al = sorted((a for a in alerts if a), key=lambda a: a.get("ts") or 0, reverse=True)
    return {
        "now": now, "window_s": window_s, "bucket_s": width, "providers": order,
        "local_providers": sorted(local_providers & set(order)),
        "totals": tot,
        "tenants": sorted(tenants.values(), key=lambda t: (-t["spend_usd"], -t["requests"], t["tenant_id"])),
        "traffic": traffic, "ttft_p95": ttft_series, "recent": last, "alerts": al[:30],
    }

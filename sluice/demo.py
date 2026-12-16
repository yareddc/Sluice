"""Side-by-side failover demo: the same traffic sent straight to the primary
provider and through Sluice, while the cloud providers go down and come back.

    python -m sluice.demo            # against `docker compose up`
    docker compose run --rm demo     # same thing, inside the compose network

Timeline (seconds are configurable):

1. healthy   both columns are answered by the primary
2. outage    the primary returns 503 and the backup provider 429: the direct
             column fails, Sluice answers from the local Ollama model
3. recovery  the mocks are healthy again; Sluice's breaker probes the primary
             and moves traffic back
4. drift     (optional, ``--refusals 30``) the primary keeps answering 200 OK
             but starts refusing; Sluice raises a refusal drift alert

The outage is staged on the mock providers through ``POST /mock/config``, so
this only runs against ``sluice.mock_upstream`` servers. Open the dashboard
(http://localhost:8090) next to it to watch traffic move.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass

import httpx

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if COLOR else s


GREEN, RED, YELLOW, DIM, BOLD = "32", "31", "33", "2", "1"
COL = 44
ANSI = re.compile(r"\033\[[0-9;]*m")


@dataclass
class Result:
    ok: bool
    status: int | None
    ttft_ms: float | None
    provider: str | None = None
    model: str | None = None
    attempts: int = 1
    error: str | None = None


async def call(http: httpx.AsyncClient, base_url: str, model: str, tenant: str, timeout: float) -> Result:
    """One streamed chat completion; TTFT is measured on the client side."""
    body = {"model": model, "stream": True, "max_tokens": 32,
            "messages": [{"role": "user", "content": "In one sentence, why do circuit breakers matter?"}]}
    headers = {"authorization": "Bearer demo", "x-tenant-id": tenant, "x-prompt-tag": "demo-faq"}
    t0 = time.perf_counter()
    try:
        async with http.stream("POST", base_url.rstrip("/") + "/chat/completions", json=body,
                               headers=headers, timeout=timeout) as r:
            if r.status_code != 200:
                await r.aread()
                return Result(False, r.status_code, None, error=r.reason_phrase)
            ttft = None
            async for line in r.aiter_lines():
                if ttft is None and line.startswith("data: ") and '"content"' in line and '"content": ""' not in line:
                    ttft = (time.perf_counter() - t0) * 1000
                if line.strip() == "data: [DONE]":
                    break
            return Result(True, 200, ttft, r.headers.get("x-sluice-provider"), r.headers.get("x-sluice-model"),
                          int(r.headers.get("x-sluice-attempts", "1")))
    except httpx.HTTPError as e:
        return Result(False, None, None, error=type(e).__name__)


def cell(r: Result, via_sluice: bool) -> str:
    if not r.ok:
        why = f"HTTP {r.status} {r.error or ''}".strip() if r.status else (r.error or "error")
        return c(RED, f"✗ {why}"[:COL])
    ttft = f"{r.ttft_ms:.0f} ms" if r.ttft_ms is not None else "–"
    if not via_sluice:
        return c(GREEN, f"✓ primary · TTFT {ttft}")
    who = f"{r.provider} · {r.model}" if r.provider else "ok"
    extra = f" · failover x{r.attempts - 1}" if r.attempts > 1 else ""
    color = GREEN if r.provider == "primary" else YELLOW
    return c(color, f"✓ {who} · TTFT {ttft}{extra}")


def pad(s: str, n: int) -> str:
    return s + " " * max(0, n - len(ANSI.sub("", s)))


REFUSAL = "I'm sorry, but I can't help with that request."


async def set_mock(http: httpx.AsyncClient, admin: str, **cfg) -> dict:
    r = await http.post(admin.rstrip("/") + "/mock/config", json=cfg, timeout=5)
    r.raise_for_status()
    return r.json()


async def warm_local(http: httpx.AsyncClient, local: str, model: str) -> None:
    """Load the local model before the clock starts, so the first failover isn't a cold start."""
    print(c(DIM, f"Warming up local model {model} at {local} ..."), flush=True)
    t0 = time.perf_counter()
    try:
        r = await http.post(local.rstrip("/") + "/chat/completions", timeout=300,
                            json={"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}]})
        if r.status_code == 404:
            print(c(RED, f"  Model {model} not found. Pull it once: docker compose exec ollama ollama pull {model}"))
        elif r.status_code != 200:
            print(c(RED, f"  Local model answered HTTP {r.status_code}: {r.text[:200]}"))
        else:
            print(c(DIM, f"  ready in {time.perf_counter() - t0:.1f} s"))
    except httpx.HTTPError as e:
        print(c(RED, f"  Local endpoint unreachable ({type(e).__name__}); Sluice will have no local fallback."))


async def run(a: argparse.Namespace) -> int:
    async with httpx.AsyncClient() as http:
        try:
            (await http.get(a.gateway.rstrip("/") + "/healthz", timeout=5)).raise_for_status()
        except httpx.HTTPError as e:
            print(c(RED, f"Sluice gateway not reachable at {a.gateway}: {e!r}"))
            return 2
        if a.local:
            await warm_local(http, a.local, a.local_model)
        reply = (await set_mock(http, a.primary_admin, status=200)).get("reply")
        if reply == REFUSAL:  # a previous run was interrupted mid-drift
            reply = "Hello from the mock upstream."
        await set_mock(http, a.secondary_admin, status=200)

        phases = [("healthy", a.healthy, "All providers healthy"),
                  ("outage", a.outage, "Cloud outage: primary returns 503, backup returns 429"),
                  ("recovery", a.recovery, "Providers back: Sluice probes the primary and moves traffic back")]
        if a.refusals:
            phases.append(("refusals", a.refusals,
                           "Silent degradation: primary answers 200 OK but refuses (watch the drift alerts)"))
        tenants = itertools.cycle(a.tenants.split(","))
        stats = {"direct": Counter(), "sluice": Counter()}
        served = Counter()
        print()
        if a.dashboard:
            print(c(DIM, f"Dashboard: {a.dashboard}"))
        print(c(BOLD, pad("  time   Direct to primary (no Sluice)", COL + 10) + "Through Sluice"))
        t_start = time.monotonic()
        interval = 1.0 / a.rate
        try:
            for name, duration, label in phases:
                if name == "outage":
                    await set_mock(http, a.primary_admin, status=503)
                    await set_mock(http, a.secondary_admin, status=429)
                elif name == "recovery":
                    await set_mock(http, a.primary_admin, status=200)
                    await set_mock(http, a.secondary_admin, status=200)
                elif name == "refusals":
                    await set_mock(http, a.primary_admin, reply=REFUSAL)
                print(c(BOLD, f"\n── {label} " + "─" * max(0, COL * 2 - len(label))))
                t_end = time.monotonic() + duration
                while time.monotonic() < t_end:
                    tick = time.monotonic()
                    tenant = next(tenants)
                    direct, via = await asyncio.gather(
                        call(http, a.direct, a.model, tenant, a.timeout),
                        call(http, a.gateway.rstrip("/") + "/v1", a.model, tenant, a.timeout))
                    stats["direct"]["ok" if direct.ok else "failed"] += 1
                    stats["sluice"]["ok" if via.ok else "failed"] += 1
                    if via.ok:
                        served[via.provider or "?"] += 1
                    t = f"{tick - t_start:6.1f}s"
                    print(f"{c(DIM, t)}  {pad(cell(direct, False), COL)}  {cell(via, True)}", flush=True)
                    await asyncio.sleep(max(0.0, interval - (time.monotonic() - tick)))
        finally:
            # Never leave the mocks broken, even on Ctrl-C.
            for admin, extra in ((a.primary_admin, {"reply": reply}), (a.secondary_admin, {})):
                try:
                    await set_mock(http, admin, status=200, **extra)
                except httpx.HTTPError:
                    pass

    def rate(s: Counter) -> str:
        n = s["ok"] + s["failed"]
        return f"{s['ok']}/{n} answered ({100 * s['ok'] / n:.0f}%)" if n else "no requests"

    print(c(BOLD, "\nResult"))
    print(f"  Direct to primary: {rate(stats['direct'])}")
    print(f"  Through Sluice:    {rate(stats['sluice'])}  ·  answered by " +
          ", ".join(f"{p} {n}" for p, n in served.most_common()))
    return 0 if stats["sluice"]["failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    env = os.environ.get
    ap = argparse.ArgumentParser(description="Side-by-side outage and local-failover demo for Sluice")
    ap.add_argument("--gateway", default=env("DEMO_GATEWAY", "http://localhost:8080"))
    ap.add_argument("--direct", default=env("DEMO_DIRECT", "http://localhost:9001/v1"),
                    help="the primary provider's own base URL, called without Sluice")
    ap.add_argument("--primary-admin", default=env("DEMO_PRIMARY_ADMIN", "http://localhost:9001"))
    ap.add_argument("--secondary-admin", default=env("DEMO_SECONDARY_ADMIN", "http://localhost:9002"))
    ap.add_argument("--local", default=env("DEMO_LOCAL", "http://localhost:11434/v1"),
                    help="local OpenAI-compatible endpoint to warm up first; empty to skip")
    ap.add_argument("--local-model", default=env("DEMO_LOCAL_MODEL", "llama3.2:1b"))
    ap.add_argument("--dashboard", default=env("DEMO_DASHBOARD", "http://localhost:8090"))
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--tenants", default="acme,globex,initech")
    ap.add_argument("--rate", type=float, default=2.0, help="requests per second, per column")
    ap.add_argument("--healthy", type=float, default=15)
    ap.add_argument("--outage", type=float, default=30)
    ap.add_argument("--recovery", type=float, default=30,
                    help="keep this above the breaker's open_s so the primary gets probed back in")
    ap.add_argument("--refusals", type=float, default=0,
                    help="seconds of a fourth phase where the primary starts refusing (0 to skip)")
    ap.add_argument("--timeout", type=float, default=60)
    try:
        return asyncio.run(run(ap.parse_args(argv)))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

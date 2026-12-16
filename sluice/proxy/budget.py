"""Per-tenant daily spend, plus the routing decision it drives.

Spend is a Redis float per tenant per UTC day. It is read on the hot path
(one GET) and incremented by the telemetry worker once a response's cost is
known, so a tenant can overshoot a cap by at most the requests in flight.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .config import Budget, Config

DAY_S = 86_400


def _day(now: float) -> str:
    return time.strftime("%Y%m%d", time.gmtime(now))


def cost_usd(cfg: Config, model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    price = cfg.price(model)
    if price is None:
        return None
    return (prompt_tokens * price.get("input", 0.0) + completion_tokens * price.get("output", 0.0)) / 1_000_000


@dataclass
class BudgetDecision:
    action: str  # "allow" | "downgrade" | "local_only" | "reject"
    spend_usd: float
    budget: Budget


class Budgets:
    def __init__(self, redis: Any, cfg: Config, clock=time.time):
        self.r = redis
        self.cfg = cfg
        self.clock = clock

    def _key(self, tenant: str) -> str:
        return f"sluice:spend:{tenant}:{_day(self.clock())}"

    async def spend(self, tenant: str) -> float:
        v = await self.r.get(self._key(tenant))
        return float(v) if v is not None else 0.0

    async def add(self, tenant: str, usd: float) -> None:
        if usd <= 0:
            return
        key = self._key(tenant)
        p = self.r.pipeline()
        p.incrbyfloat(key, usd)
        p.expire(key, 2 * DAY_S)
        await p.execute()

    async def decide(self, tenant: str | None) -> BudgetDecision:
        budget = self.cfg.budget_for(tenant)
        if not tenant or (budget.soft_usd_per_day is None and budget.hard_usd_per_day is None):
            return BudgetDecision("allow", 0.0, budget)
        spent = await self.spend(tenant)
        if budget.hard_usd_per_day is not None and spent >= budget.hard_usd_per_day:
            return BudgetDecision("local_only" if budget.hard_action == "local" else "reject", spent, budget)
        if budget.soft_usd_per_day is not None and spent >= budget.soft_usd_per_day:
            return BudgetDecision("downgrade", spent, budget)
        return BudgetDecision("allow", spent, budget)

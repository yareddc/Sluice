"""Rolling-window drift detectors with false-positive guards.

Every detector compares a *recent* window against a *baseline* made of the
samples that came just before it: when a sample falls out of the recent
window it moves into the baseline. So the baseline always describes the
system as it was before the current window, and it never needs a separate
warm-up job.

Guards against noise, shared by all detectors:

* **Minimum samples**: nothing is judged until the recent window and the
  baseline each hold enough samples.
* **Effect size and significance**: a breach needs a ratio over the baseline,
  an absolute difference, and (for rates and means) a z-score, so neither a
  tiny baseline nor a tiny sample can trip it.
* **Confirmation**: the breach must hold for ``confirm_events`` evaluations
  in a row (and ``confirm_s`` seconds for latency) before an alert fires.
* **Hysteresis**: once firing, an alert only resolves when the metric falls
  under a lower *clear* threshold for ``clear_events`` evaluations in a row,
  so a metric sitting on the line doesn't flap.
* **Frozen baseline**: while a detector is breaching or firing, samples are
  not added to the baseline, so an incident (or a short spike) cannot become
  the new normal and clear itself.
* **Cooldown**: after an alert resolves, the same detector cannot fire again
  for ``cooldown_s``.

All times are the events' own timestamps, so replaying history (on start-up,
or in the standalone worker) behaves exactly like live traffic.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any



def p95(values: list[float]) -> float:
    """Nearest-rank 95th percentile (same definition as the circuit breaker)."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


@dataclass
class Transition:
    status: str  # "firing" | "resolved"
    value: float
    baseline: float
    samples: int
    details: dict[str, Any] = field(default_factory=dict)


class Hysteresis:
    def __init__(self, confirm_events: int, clear_events: int, cooldown_s: float, confirm_s: float = 0.0):
        self.confirm_events = max(1, confirm_events)
        self.clear_events = max(1, clear_events)
        self.cooldown_s = cooldown_s
        self.confirm_s = confirm_s
        self.firing = False
        self.since: float | None = None  # firing since, or breaching since
        self._breach_n = 0
        self._clear_n = 0
        self._resolved_at: float | None = None

    @property
    def holding(self) -> bool:
        """Firing, or breaching and waiting for confirmation: keep the baseline as it is."""
        return self.firing or self.since is not None

    def update(self, breach: bool, clear: bool, now: float) -> str | None:
        if not self.firing:
            if not breach:
                self._breach_n = 0
                self.since = None
                return None
            self._breach_n += 1
            if self.since is None:
                self.since = now
            if (self._breach_n >= self.confirm_events and now - self.since >= self.confirm_s
                    and (self._resolved_at is None or now - self._resolved_at >= self.cooldown_s)):
                self.firing = True
                self.since = now
                self._breach_n = 0
                self._clear_n = 0
                return "firing"
            return None
        if clear:
            self._clear_n += 1
            if self._clear_n >= self.clear_events:
                self.firing = False
                self.since = None
                self._resolved_at = now
                self._clear_n = 0
                return "resolved"
        else:
            self._clear_n = 0
        return None


def wilson_upper(p: float, n: int, z: float) -> float:
    """Upper Wilson score bound of a proportion ``p`` seen over ``n`` trials."""
    if n <= 0:
        return 1.0
    z2 = z * z
    centre = p + z2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z2 / n))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p), exact."""
    if k <= 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
    return min(1.0, total)


class _Lagged:
    """A recent window that spills into a bounded baseline window."""

    def __init__(self, window: int, baseline: int):
        self.recent: deque[float] = deque()
        self.base: deque[float] = deque()
        self.window = window
        self.baseline = baseline
        self.r_sum = self.r_sq = 0.0
        self.b_sum = self.b_sq = 0.0

    def add(self, x: float, frozen: bool) -> None:
        self.recent.append(x)
        self.r_sum += x
        self.r_sq += x * x
        if len(self.recent) > self.window:
            old = self.recent.popleft()
            self.r_sum -= old
            self.r_sq -= old * old
            if not frozen:
                self.base.append(old)
                self.b_sum += old
                self.b_sq += old * old
                if len(self.base) > self.baseline:
                    gone = self.base.popleft()
                    self.b_sum -= gone
                    self.b_sq -= gone * gone


class RateDetector:
    """Share of "bad" events (invalid JSON, refusals, ...) in the last N events.

    Breach when the recent rate ``r`` (``k`` bad of ``n``) is at least
    ``max_rate`` (an absolute limit that needs no baseline), or when, against
    the baseline rate ``p``, all of these hold:

    * ``r - p >= min_delta`` and ``r >= ratio * p`` (the change matters), and
    * seeing ``k`` or more bad events in ``n`` would happen with probability
      under ``max_p_value`` if the true rate were ``p_hi``, the upper
      ``baseline_z`` Wilson bound of the baseline rate. Using the exact
      binomial tail (not a normal approximation) and the upper bound (not the
      point estimate) keeps small windows and small baselines from looking
      significant.

    Clear when ``r - p <= clear_fraction * min_delta`` (and under
    ``clear_fraction * max_rate``).
    """

    def __init__(self, window: int = 100, baseline: int = 1000, min_samples: int = 50,
                 min_baseline: int = 200, ratio: float = 2.0, min_delta: float = 0.05,
                 max_p_value: float = 1e-3, baseline_z: float = 2.0, max_rate: float | None = None,
                 clear_fraction: float = 0.5, confirm_events: int = 10, clear_events: int = 20,
                 cooldown_s: float = 900.0):
        self.w = _Lagged(window, baseline)
        self.min_samples = min_samples
        self.min_baseline = min_baseline
        self.ratio = ratio
        self.min_delta = min_delta
        self.max_p_value = max_p_value
        self.baseline_z = baseline_z
        self.max_rate = max_rate
        self.clear_fraction = clear_fraction
        self.h = Hysteresis(confirm_events, clear_events, cooldown_s)

    def stats(self) -> dict[str, Any]:
        n, m = len(self.w.recent), len(self.w.base)
        return {"rate": self.w.r_sum / n if n else None, "samples": n,
                "baseline_rate": self.w.b_sum / m if m else None, "baseline_samples": m,
                "state": "firing" if self.h.firing else "ok"}

    def add(self, bad: bool, now: float) -> Transition | None:
        self.w.add(1.0 if bad else 0.0, frozen=self.h.holding)
        n, m = len(self.w.recent), len(self.w.base)
        if n < self.min_samples:
            return None
        r = self.w.r_sum / n
        have_base = m >= self.min_baseline
        p = self.w.b_sum / m if have_base else None

        breach = clear = False
        if self.max_rate is not None:
            breach = r >= self.max_rate
            clear = r <= self.max_rate * self.clear_fraction
        else:
            clear = True
        if p is not None:
            k = int(round(self.w.r_sum))
            breach = breach or (r - p >= self.min_delta and r >= self.ratio * p
                                and binom_sf(k, n, wilson_upper(p, m, self.baseline_z)) <= self.max_p_value)
            clear = clear and (r - p <= self.min_delta * self.clear_fraction)
        elif self.max_rate is None:
            return None  # nothing to compare against yet

        status = self.h.update(breach, clear, now)
        if status is None:
            return None
        return Transition(status, r, (self.w.b_sum / m) if m else 0.0, n,
                          {"baseline_samples": m, "bad": int(round(self.w.r_sum))})


class MeanDetector:
    """Typical output length (tokens) in the last N events vs the baseline.

    Token counts are heavy-tailed (one runaway generation can double a window
    mean), so the test runs on log tokens, i.e. on the geometric mean: breach
    when ``exp(mean_log_recent - mean_log_base) >= 1 + increase_pct`` and
    ``(mean_log_recent - mean_log_base) / (sd_log_base / sqrt(n)) >= z``.
    Clear when the ratio is under ``1 + clear_pct``. Alerts report both the
    ratio and the plain averages.
    """

    def __init__(self, window: int = 50, baseline: int = 500, min_samples: int = 30,
                 min_baseline: int = 100, increase_pct: float = 0.30, clear_pct: float = 0.15,
                 z: float = 3.5, confirm_events: int = 10, clear_events: int = 20, cooldown_s: float = 1800.0):
        self.w = _Lagged(window, baseline)
        self.min_samples = min_samples
        self.min_baseline = min_baseline
        self.increase_pct = increase_pct
        self.clear_pct = clear_pct
        self.z = z
        self.h = Hysteresis(confirm_events, clear_events, cooldown_s)

    @staticmethod
    def _amean(values: deque[float]) -> float | None:
        return sum(math.exp(v) for v in values) / len(values) if values else None

    def stats(self) -> dict[str, Any]:
        n, m = len(self.w.recent), len(self.w.base)
        return {"mean": self._amean(self.w.recent), "samples": n, "baseline_mean": self._amean(self.w.base),
                "baseline_samples": m, "state": "firing" if self.h.firing else "ok"}

    def add(self, x: float, now: float) -> Transition | None:
        self.w.add(math.log(max(float(x), 1.0)), frozen=self.h.holding)
        n, m = len(self.w.recent), len(self.w.base)
        if n < self.min_samples or m < self.min_baseline:
            return None
        diff = self.w.r_sum / n - self.w.b_sum / m
        base = self.w.b_sum / m
        sd = max(math.sqrt(max(0.0, self.w.b_sq / m - base * base)), 0.05)  # identical outputs: sd 0
        ratio = math.exp(diff)
        z = diff / (sd / math.sqrt(n))
        breach = ratio >= 1 + self.increase_pct and z >= self.z
        clear = ratio <= 1 + self.clear_pct
        status = self.h.update(breach, clear, now)
        if status is None:
            return None
        mean, base_mean = self._amean(self.w.recent) or 0.0, self._amean(self.w.base) or 0.0
        return Transition(status, mean, base_mean, n,
                          {"baseline_samples": m, "typical_change_pct": (ratio - 1) * 100,
                           "mean_change_pct": (mean / base_mean - 1) * 100 if base_mean else None})


class LatencyDetector:
    """p95 TTFT over the last ``window_s`` seconds vs the p95 of earlier samples.

    Breach when the recent p95 is at least ``multiplier`` times the baseline
    p95 and at least ``min_delta_ms`` above it (20 ms -> 60 ms is not news),
    sustained for ``confirm_s``. Clear under ``clear_multiplier`` times the
    baseline. Evaluated at most every ``eval_interval_s``.
    """

    def __init__(self, window_s: float = 60.0, baseline: int = 2000, min_samples: int = 20,
                 min_baseline: int = 200, multiplier: float = 2.5, clear_multiplier: float = 1.5,
                 min_delta_ms: float = 250.0, confirm_s: float = 120.0, clear_events: int = 3,
                 cooldown_s: float = 900.0, eval_interval_s: float = 5.0):
        self.window_s = window_s
        self.recent: deque[tuple[float, float]] = deque()
        self.base: deque[float] = deque(maxlen=baseline)
        self.min_samples = min_samples
        self.min_baseline = min_baseline
        self.multiplier = multiplier
        self.clear_multiplier = clear_multiplier
        self.min_delta_ms = min_delta_ms
        self.eval_interval_s = eval_interval_s
        self._last_eval = -math.inf
        # Each evaluation counts once; time is what confirms a latency breach.
        self.h = Hysteresis(1, clear_events, cooldown_s, confirm_s=confirm_s)
        self._last: tuple[float | None, float | None] = (None, None)

    def stats(self) -> dict[str, Any]:
        return {"p95_ms": self._last[0], "samples": len(self.recent), "baseline_p95_ms": self._last[1],
                "baseline_samples": len(self.base), "state": "firing" if self.h.firing else "ok"}

    def add(self, ms: float, now: float) -> Transition | None:
        self.recent.append((now, float(ms)))
        while self.recent and self.recent[0][0] < now - self.window_s:
            _, old = self.recent.popleft()
            if not self.h.holding:
                self.base.append(old)
        if now - self._last_eval < self.eval_interval_s:
            return None
        self._last_eval = now
        if len(self.recent) < self.min_samples or len(self.base) < self.min_baseline:
            return None
        cur = p95([v for _, v in self.recent])
        base = p95(list(self.base))
        self._last = (cur, base)
        breach = cur >= self.multiplier * base and cur - base >= self.min_delta_ms
        clear = cur <= self.clear_multiplier * base
        status = self.h.update(breach, clear, now)
        if status is None:
            return None
        return Transition(status, cur, base, len(self.recent), {"baseline_samples": len(self.base)})

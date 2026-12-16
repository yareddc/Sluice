"""Turns telemetry events into drift alerts.

:meth:`DriftEngine.observe` takes one telemetry event (with the ``drift``
feature dict the telemetry worker added) and feeds:

* one :class:`RateDetector` per feature and served ``provider/model``
  (JSON, schema, tool-argument validity, refusals, empty tool calls);
* one :class:`MeanDetector` of completion tokens per ``X-Prompt-Tag`` and
  served ``provider/model``. Keying on the model that actually answered means
  a failover to a chattier local model is not mistaken for drift;
* one :class:`LatencyDetector` of streamed TTFT per ``provider/model``. The
  circuit breaker already acts on latency; this reports it.

It is pure, synchronous and in-memory, so it costs microseconds per event and
is easy to test. Events that are replayed (see :func:`decode_stream_event`)
use their own timestamps.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Callable

from ..alerts import Alert
from .detectors import LatencyDetector, MeanDetector, RateDetector, Transition

if TYPE_CHECKING:
    from ..proxy.config import DriftConfig
log = logging.getLogger("sluice.drift")

_LABELS = {
    "json_invalid": "Invalid JSON",
    "schema_invalid": "JSON schema violations",
    "tool_args_invalid": "Invalid tool-call arguments",
    "refusal": "Refusals",
    "empty_tool_call": "Empty or missing tool calls",
}
_SEVERITY = {"json_invalid": "critical", "schema_invalid": "critical", "tool_args_invalid": "critical",
             "empty_tool_call": "critical", "refusal": "warning"}


class DriftEngine:
    def __init__(self, cfg: DriftConfig):
        self.cfg = cfg
        self.detectors: dict[tuple[str, str], Any] = {}
        self.observed = 0
        self.untracked = 0  # events past max_keys

    # ------------------------------------------------------------------ api
    def observe(self, event: dict[str, Any]) -> list[Alert]:
        if not event.get("provider") or int(event.get("status") or 0) >= 400 or event.get("error"):
            return []
        now = float(event.get("ts") or 0.0)
        target = f"{event['provider']}/{event.get('model')}"
        feats = event.get("drift") or {}
        alerts: list[Alert] = []
        self.observed += 1

        for name, bad in feats.items():
            if name in self.cfg.rates and bad is not None:
                det = self._get(name, target, lambda: RateDetector(**self.cfg.rates[name]))
                if det is not None:
                    self._emit(alerts, name, target, det.add(bool(bad), now), now)

        tokens = (event.get("usage") or {}).get("completion_tokens")
        tag = event.get("prompt_tag")
        if self.cfg.verbosity is not False and tokens is not None and (tag or self.cfg.verbosity_untagged):
            key = f"{tag or '(untagged)'} @ {target}"
            det = self._get("verbosity", key, lambda: MeanDetector(**(self.cfg.verbosity or {})))
            if det is not None:
                self._emit(alerts, "verbosity", key, det.add(float(tokens), now), now)

        ttft = event.get("ttft_ms")
        if self.cfg.latency is not False and ttft is not None:
            det = self._get("latency", target, lambda: LatencyDetector(**(self.cfg.latency or {})))
            if det is not None:
                self._emit(alerts, "latency", target, det.add(float(ttft), now), now)
        return alerts

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"kind": kind, "key": key, **det.stats()} for (kind, key), det in sorted(self.detectors.items())]

    # -------------------------------------------------------------- helpers
    def _get(self, kind: str, key: str, make: Callable[[], Any]) -> Any:
        det = self.detectors.get((kind, key))
        if det is None:
            if len(self.detectors) >= self.cfg.max_keys:
                if self.untracked == 0:
                    log.warning("drift engine tracks %d keys already; ignoring new ones", self.cfg.max_keys)
                self.untracked += 1
                return None
            det = self.detectors[(kind, key)] = make()
        return det

    def _emit(self, alerts: list[Alert], kind: str, key: str, t: Transition | None, now: float) -> None:
        if t is None:
            return
        alerts.append(make_alert(kind, key, t, now))


def make_alert(kind: str, key: str, t: Transition, now: float) -> Alert:
    firing = t.status == "firing"
    details = {"value": t.value, "baseline": t.baseline, "samples": t.samples, **t.details}
    if kind in _LABELS:
        label = _LABELS[kind]
        if firing:
            summary = (f"{label} on {key}: {t.value:.1%} of the last {t.samples} requests "
                       f"(baseline {t.baseline:.1%}).")
        else:
            summary = f"{label} on {key} back to {t.value:.1%} (baseline {t.baseline:.1%})."
        severity = _SEVERITY.get(kind, "warning")
    elif kind == "verbosity":
        change = (t.value / t.baseline - 1) if t.baseline else 0.0
        summary = (f"Output length for {key}: mean {t.value:.0f} tokens over the last {t.samples} requests, "
                   f"{change:+.0%} vs baseline mean {t.baseline:.0f}.")
        severity = "warning"
    else:  # latency
        ratio = t.value / t.baseline if t.baseline else 0.0
        summary = (f"p95 TTFT on {key}: {t.value:,.0f} ms over the last {t.samples} streams vs baseline "
                   f"{t.baseline:,.0f} ms ({ratio:.1f}x).")
        severity = "warning"
    return Alert(kind=kind, key=key, status=t.status, severity=severity, summary=summary,
                 value=t.value, baseline=t.baseline, ts=now, details=details)


# --------------------------------------------------------- stream replaying
_JSON_FIELDS = {"usage", "drift", "attempts", "stream", "downgraded", "fallback"}
_NUM_FIELDS = {"ts", "status", "ttft_ms", "tpot_ms", "latency_ms", "cost_usd", "saved_usd",
               "output_chars", "gateway_overhead_ms"}


def decode_stream_event(fields: dict[Any, Any]) -> dict[str, Any]:
    """A ``sluice:telemetry`` stream entry back into the event dict it came from."""
    out: dict[str, Any] = {}
    for k, v in fields.items():
        k = k.decode() if isinstance(k, bytes) else k
        v = v.decode() if isinstance(v, bytes) else v
        if k in _JSON_FIELDS:
            try:
                v = json.loads(v)
            except (TypeError, ValueError):
                pass
        elif k in _NUM_FIELDS:
            try:
                v = float(v)
            except (TypeError, ValueError):
                pass
        out[k] = v
    return out


async def warm_up(engine: DriftEngine, redis: Any, stream: str, count: int) -> tuple[int, str | None]:
    """Replay the newest ``count`` events, oldest first, discarding any alerts.

    Returns how many were replayed and the last stream id seen.
    """
    if count <= 0:
        return 0, None
    entries = await redis.xrevrange(stream, count=count)
    last_id = None
    n = 0
    for entry_id, fields in reversed(entries):
        engine.observe(decode_stream_event(fields))
        last_id = entry_id.decode() if isinstance(entry_id, bytes) else entry_id
        n += 1
    return n, last_id

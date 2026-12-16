"""Gateway configuration.

Loaded from a YAML file (``SLUICE_CONFIG``, default ``sluice.yaml``). Every
section is optional; a config with a single provider is enough to run a
pass-through proxy.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Provider:
    name: str
    base_url: str
    # Key used for upstream calls. If neither is set, the client's own
    # Authorization header is forwarded (useful for "bring your own key").
    api_key: str | None = None
    api_key_env: str | None = None
    timeout_s: float = 60.0
    # Time allowed for the first streamed token before we give up on this
    # provider and fail over (only while nothing has been sent to the client).
    ttft_timeout_s: float = 20.0
    # Local providers (Ollama, vLLM, llama.cpp) are free and exempt from hard caps.
    local: bool = False
    # Ask for a final usage chunk on streams (stream_options.include_usage).
    # Turn off for servers that reject the option; tokens are then estimated.
    stream_usage: bool = True

    def resolved_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env) or None
        return None


@dataclass
class Target:
    provider: str
    model: str


@dataclass
class Budget:
    # Over the soft cap, requests are silently downgraded (see ``downgrades``).
    soft_usd_per_day: float | None = None
    # Over the hard cap, ``hard_action`` applies: "local" routes only to local
    # providers, "reject" returns 429.
    hard_usd_per_day: float | None = None
    hard_action: str = "local"


@dataclass
class BreakerConfig:
    window_s: float = 60.0  # rolling window for error rate and p95 TTFT
    min_requests: int = 10  # don't judge a provider on fewer samples
    error_rate_threshold: float = 0.5  # 429/5xx/timeouts share that trips
    # Latency drift: trip when window p95 TTFT exceeds multiplier x baseline
    # p95, sustained for ``ttft_sustain_s``.
    ttft_multiplier: float = 2.5
    ttft_sustain_s: float = 120.0
    ttft_min_samples: int = 20
    baseline_window_s: float = 7 * 24 * 3600.0
    baseline_min_minutes: int = 30  # need this many minute-buckets of history
    # Optional absolute ceiling (ms) that trips regardless of the baseline.
    ttft_p95_ceiling_ms: float | None = None
    open_s: float = 30.0  # how long a tripped provider is skipped


# Rate detectors: share of bad events in the last ``window`` vs a lagged
# baseline. See sluice/drift/detectors.py for the exact rules.
_RATE_DEFAULTS: dict[str, dict[str, Any]] = {
    # Invalid JSON when JSON was asked for. 50%+ is broken with or without history.
    "json_invalid": {"max_rate": 0.5},
    "schema_invalid": {"max_rate": 0.5},
    "tool_args_invalid": {"max_rate": 0.5},
    "refusal": {},
    "empty_tool_call": {},
}


@dataclass
class SinkConfig:
    type: str  # slack | discord | webhook
    url: str | None = None
    url_env: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    # webhook only: HMAC-SHA256 of the body in X-Sluice-Signature.
    secret: str | None = None
    secret_env: str | None = None
    min_severity: str = "info"  # info | warning | critical
    name: str | None = None

    def resolved_url(self) -> str | None:
        return self.url or (os.environ.get(self.url_env) if self.url_env else None) or None

    def resolved_secret(self) -> str | None:
        return self.secret or (os.environ.get(self.secret_env) if self.secret_env else None) or None


@dataclass
class AlertsConfig:
    sinks: list[SinkConfig] = field(default_factory=list)
    # The same alert (kind, key, status) is sent at most once per dedupe_s,
    # across replicas (Redis SET NX).
    dedupe_s: float = 900.0
    redis_stream: str | None = "sluice:alerts"  # history for the dashboard
    redis_stream_maxlen: int = 10_000
    queue_size: int = 1000
    timeout_s: float = 5.0
    retries: int = 2
    retry_backoff_s: float = 0.5


@dataclass
class DriftConfig:
    enabled: bool = True
    # inline: each gateway replica runs the detectors in its telemetry worker.
    # external: the gateway only computes features; run ``python -m
    # sluice.drift`` once to read the Redis stream and alert for everyone.
    mode: str = "inline"
    # Prompt tags whose replies must be JSON even without response_format.
    json_tags: list[str] = field(default_factory=list)
    refusal_patterns: list[str] = field(default_factory=list)
    rates: dict[str, dict[str, Any]] = field(default_factory=lambda: {k: dict(v) for k, v in _RATE_DEFAULTS.items()})
    verbosity: dict[str, Any] = field(default_factory=dict)
    latency: dict[str, Any] = field(default_factory=dict)
    # Track output length for requests without X-Prompt-Tag too (one bucket per model).
    verbosity_untagged: bool = False
    # Cap on tracked (detector, key) pairs; prompt tags come from clients.
    max_keys: int = 5000
    # On start-up, replay this many recent events from the telemetry stream.
    warmup_events: int = 5000
    max_capture_chars: int = 262_144  # response text kept in memory for scoring


@dataclass
class Config:
    providers: dict[str, Provider]
    routes: dict[str, list[Target]] = field(default_factory=dict)
    default_route: list[Target] = field(default_factory=list)
    downgrades: dict[str, str] = field(default_factory=dict)
    budgets: dict[str, Budget] = field(default_factory=dict)
    default_budget: Budget = field(default_factory=Budget)
    breaker: BreakerConfig = field(default_factory=BreakerConfig)
    # USD per 1M tokens: {model: {"input": x, "output": y}}
    pricing: dict[str, dict[str, float]] = field(default_factory=dict)
    redis_url: str = "redis://localhost:6379/0"
    # If set, clients must send one of these in X-Sluice-Key.
    gateway_keys: list[str] = field(default_factory=list)
    telemetry_queue_size: int = 10_000
    telemetry_stream: str | None = "sluice:telemetry"  # Redis stream, None to disable
    telemetry_stream_maxlen: int = 100_000
    telemetry_log: bool = True  # one JSON line per request on stdout
    drift: DriftConfig = field(default_factory=DriftConfig)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)

    # ------------------------------------------------------------------ routing
    def chain_for(self, model: str) -> list[Target]:
        if model in self.routes:
            return list(self.routes[model])
        if self.default_route:
            # "*" in a default route means "the model the client asked for".
            return [Target(t.provider, model if t.model == "*" else t.model) for t in self.default_route]
        first = next(iter(self.providers))
        return [Target(first, model)]

    def budget_for(self, tenant: str | None) -> Budget:
        if tenant and tenant in self.budgets:
            return self.budgets[tenant]
        return self.default_budget

    def price(self, model: str) -> dict[str, float] | None:
        if model in self.pricing:
            return self.pricing[model]
        # Allow dated/variant names ("gpt-4o-2024-08-06") to match a prefix.
        best = None
        for name, p in self.pricing.items():
            if model.startswith(name) and (best is None or len(name) > len(best[0])):
                best = (name, p)
        return best[1] if best else None


def _targets(raw: list[Any]) -> list[Target]:
    out = []
    for item in raw:
        if isinstance(item, str):  # "provider:model" shorthand
            provider, _, model = item.partition(":")
            out.append(Target(provider, model or "*"))
        else:
            out.append(Target(item["provider"], item.get("model", "*")))
    return out


def parse_config(data: dict[str, Any]) -> Config:
    providers = {
        name: Provider(name=name, **(spec or {})) for name, spec in (data.get("providers") or {}).items()
    }
    if not providers:
        raise ValueError("config needs at least one provider")
    budgets_raw = data.get("budgets") or {}
    default_budget = Budget(**(budgets_raw.get("default") or {}))
    tenants = {t: Budget(**spec) for t, spec in (budgets_raw.get("tenants") or {}).items()}
    cfg = Config(
        providers=providers,
        routes={m: _targets(chain) for m, chain in (data.get("routes") or {}).items()},
        default_route=_targets(data.get("default_route") or []),
        downgrades=dict(data.get("downgrades") or {}),
        budgets=tenants,
        default_budget=default_budget,
        breaker=BreakerConfig(**(data.get("breaker") or {})),
        pricing={k: dict(v) for k, v in (data.get("pricing") or {}).items()},
        redis_url=os.environ.get("SLUICE_REDIS_URL") or data.get("redis_url", "redis://localhost:6379/0"),
        gateway_keys=list(data.get("gateway_keys") or []),
    )
    tel = data.get("telemetry") or {}
    cfg.telemetry_queue_size = tel.get("queue_size", cfg.telemetry_queue_size)
    cfg.telemetry_stream = tel.get("redis_stream", cfg.telemetry_stream)
    cfg.telemetry_stream_maxlen = tel.get("redis_stream_maxlen", cfg.telemetry_stream_maxlen)
    cfg.telemetry_log = tel.get("log", cfg.telemetry_log)

    drift_raw = dict(data.get("drift") or {})
    rates = {k: dict(v) for k, v in _RATE_DEFAULTS.items()}
    for name, spec in (drift_raw.pop("rates", None) or {}).items():
        if name not in rates:
            raise ValueError(f"unknown drift rate detector {name!r}; one of {sorted(rates)}")
        rates[name] = None if spec is False else {**rates[name], **(spec or {})}
    cfg.drift = DriftConfig(rates={k: v for k, v in rates.items() if v is not None}, **drift_raw)
    if cfg.drift.mode not in ("inline", "external"):
        raise ValueError("drift.mode must be 'inline' or 'external'")
    alerts_raw = dict(data.get("alerts") or {})
    sinks = [SinkConfig(**s) for s in (alerts_raw.pop("sinks", None) or [])]
    cfg.alerts = AlertsConfig(sinks=sinks, **alerts_raw)
    for sink in sinks:
        if sink.type not in ("slack", "discord", "webhook"):
            raise ValueError(f"alert sink type must be slack, discord or webhook, not {sink.type!r}")
        if sink.min_severity not in ("info", "warning", "critical"):
            raise ValueError("min_severity must be info, warning or critical")

    for chain in [*cfg.routes.values(), cfg.default_route]:
        for t in chain:
            if t.provider not in providers:
                raise ValueError(f"route references unknown provider {t.provider!r}")
    for b in [default_budget, *tenants.values()]:
        if b.hard_action not in ("local", "reject"):
            raise ValueError("hard_action must be 'local' or 'reject'")
    return cfg


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    path = Path(path or os.environ.get("SLUICE_CONFIG", "sluice.yaml"))
    return parse_config(yaml.safe_load(path.read_text()) or {})

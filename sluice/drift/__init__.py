"""Behavioural drift detection.

``features`` turns one response into a few booleans (valid JSON? refusal?
empty tool call?) in the telemetry worker, never on the request path.
``engine`` keeps rolling windows and lagged baselines per model, prompt tag
and provider, and turns sustained deviations into alerts for
:mod:`sluice.alerts`.
"""
from .engine import DriftEngine
from .features import extract_features

__all__ = ["DriftEngine", "extract_features"]

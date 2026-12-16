"""Sluice: lightweight LLM cost, latency and drift monitor.

``sluice.wrap`` and ``sluice.context`` (the SDK) have no dependencies.
The gateway lives in ``sluice.proxy`` and needs the ``gateway`` extra.
"""
from .sdk import context, wrap

__all__ = ["wrap", "context"]
__version__ = "0.1.0"

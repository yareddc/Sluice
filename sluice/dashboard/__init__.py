"""Sluice dashboard: spend by customer, savings, provider health and drift.

A small FastAPI app that reads the gateway's Redis streams
(``sluice:telemetry``, ``sluice:alerts``) and its admin endpoints, and serves
one static page. Run with ``python -m sluice.dashboard``.
"""
from .app import create_app

__all__ = ["create_app"]

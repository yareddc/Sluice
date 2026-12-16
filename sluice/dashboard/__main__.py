"""Run the dashboard: ``python -m sluice.dashboard`` (or ``sluice-dashboard``)."""
from __future__ import annotations

import argparse
import os


def main() -> None:
    import uvicorn

    from ..proxy.config import load_config
    from .app import create_app

    ap = argparse.ArgumentParser(description="Sluice dashboard")
    ap.add_argument("--config", default=os.environ.get("SLUICE_CONFIG", "sluice.yaml"))
    ap.add_argument("--gateway", default=os.environ.get("SLUICE_GATEWAY_URL", "http://localhost:8080"),
                    help="gateway base URL, for live provider health and drift state")
    ap.add_argument("--host", default=os.environ.get("SLUICE_DASHBOARD_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SLUICE_DASHBOARD_PORT", "8090")))
    args = ap.parse_args()
    uvicorn.run(create_app(load_config(args.config), gateway_url=args.gateway),
                host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

"""Run the gateway: ``python -m sluice.proxy`` (or ``sluice-gateway``)."""
from __future__ import annotations

import argparse
import logging
import os


def main() -> None:
    import uvicorn

    from .app import create_app
    from .config import load_config

    ap = argparse.ArgumentParser(description="Sluice LLM gateway")
    ap.add_argument("--config", default=os.environ.get("SLUICE_CONFIG", "sluice.yaml"))
    ap.add_argument("--host", default=os.environ.get("SLUICE_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SLUICE_PORT", "8080")))
    args = ap.parse_args()
    logging.basicConfig(level=os.environ.get("SLUICE_LOG_LEVEL", "INFO"))
    uvicorn.run(create_app(load_config(args.config)), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

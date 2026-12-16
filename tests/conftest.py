from __future__ import annotations

import contextlib
import socket
import threading
import time
from typing import Any

import fakeredis
import httpx
import pytest
import uvicorn

from sluice.mock_upstream import create_mock
from sluice.proxy.app import create_app
from sluice.proxy.config import parse_config


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class MockServer:
    """A mock upstream running in a real uvicorn server, so timing is real."""

    def __init__(self, name: str, **cfg: Any):
        self.port = free_port()
        self.app = create_mock(name=name, **cfg)
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port,
                                                    log_level="error", lifespan="off"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def requests(self) -> list[dict]:
        return self.app.state.requests

    def set(self, **cfg: Any) -> None:
        self.app.state.cfg.update(cfg)

    def start(self) -> "MockServer":
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(5)


@pytest.fixture
def mocks():
    servers = {n: MockServer(n).start() for n in ("primary", "secondary", "local")}
    yield servers
    for s in servers.values():
        s.stop()


def base_config(mocks: dict[str, MockServer], **overrides: Any) -> dict[str, Any]:
    cfg = {
        "providers": {
            "primary": {"base_url": mocks["primary"].url, "api_key": "sk-primary", "ttft_timeout_s": 2},
            "secondary": {"base_url": mocks["secondary"].url, "api_key": "sk-secondary"},
            "local": {"base_url": mocks["local"].url, "api_key": "ollama", "local": True},
        },
        "routes": {
            "gpt-big": [
                {"provider": "primary", "model": "gpt-big"},
                {"provider": "secondary", "model": "other-big"},
                {"provider": "local", "model": "llama3.1:8b"},
            ],
            "gpt-small": [
                {"provider": "primary", "model": "gpt-small"},
                {"provider": "local", "model": "llama3.1:8b"},
            ],
        },
        "downgrades": {"gpt-big": "gpt-small"},
        "pricing": {
            "gpt-big": {"input": 10.0, "output": 30.0},
            "gpt-small": {"input": 0.5, "output": 1.5},
            "other-big": {"input": 5.0, "output": 15.0},
        },
        "breaker": {"min_requests": 3, "error_rate_threshold": 0.5, "open_s": 0.5},
        "telemetry": {"log": False},
    }
    for k, v in overrides.items():
        cfg[k] = v
    return cfg


class GatewayHarness:
    def __init__(self, app, client: httpx.AsyncClient):
        self.app = app
        self.client = client

    @property
    def gw(self):
        return self.app.state.gateway

    async def chat(self, model: str = "gpt-big", stream: bool = False, headers: dict | None = None,
                   **body: Any) -> httpx.Response:
        payload = {"model": model, "messages": [{"role": "user", "content": "say hi please"}],
                   "stream": stream, **body}
        return await self.client.post("/v1/chat/completions", json=payload, headers=headers or {})

    async def settle(self) -> None:
        await self.gw.telemetry.flush()


@contextlib.asynccontextmanager
async def gateway(cfg_dict: dict[str, Any], redis: Any = None):
    cfg = parse_config(cfg_dict)
    redis = redis if redis is not None else fakeredis.FakeAsyncRedis()
    app = create_app(cfg, redis=redis)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            yield GatewayHarness(app, client)

"""A fake OpenAI-compatible server for tests and failover demos.

Behaviour is set with environment variables at start-up and can be changed
at runtime with ``POST /mock/config`` (JSON with the same keys, lower case):

* ``MOCK_NAME``        label echoed in replies (default "mock")
* ``MOCK_STATUS``      HTTP status to return, e.g. 503 or 429 (default 200)
* ``MOCK_TTFT_MS``     delay before the first token
* ``MOCK_TOKEN_MS``    delay between streamed tokens
* ``MOCK_REPLY``       text to answer with
* ``MOCK_CUT_AFTER``   close a stream after this many tokens (simulates a drop)

``POST /mock/hook`` records any JSON body in ``app.state.hooks``: point an
alert sink at it to see drift alerts in tests and demos.

Run: ``uvicorn sluice.mock_upstream:app --port 9001``
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _env() -> dict[str, Any]:
    return {
        "name": os.environ.get("MOCK_NAME", "mock"),
        "status": int(os.environ.get("MOCK_STATUS", "200")),
        "ttft_ms": float(os.environ.get("MOCK_TTFT_MS", "0")),
        "token_ms": float(os.environ.get("MOCK_TOKEN_MS", "0")),
        "reply": os.environ.get("MOCK_REPLY", "Hello from the mock upstream."),
        "cut_after": int(os.environ["MOCK_CUT_AFTER"]) if os.environ.get("MOCK_CUT_AFTER") else None,
    }


def create_mock(**overrides: Any) -> FastAPI:
    app = FastAPI(title="Sluice mock upstream")
    app.state.cfg = {**_env(), **overrides}
    app.state.requests = []  # bodies received, for assertions
    app.state.hooks = []  # alert webhook bodies received

    @app.post("/mock/hook")
    async def hook(request: Request) -> dict[str, Any]:
        app.state.hooks.append({"body": await request.json(), "headers": dict(request.headers)})
        return {"ok": True}

    @app.get("/mock/hook")
    async def hooks() -> list[dict[str, Any]]:
        return app.state.hooks

    @app.post("/mock/config")
    async def set_config(request: Request) -> dict[str, Any]:
        app.state.cfg.update(await request.json())
        return app.state.cfg

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        cfg = app.state.cfg
        body = await request.json()
        app.state.requests.append({"body": body, "headers": dict(request.headers)})
        if cfg["status"] != 200:
            return JSONResponse({"error": {"message": f"{cfg['name']} says {cfg['status']}"}},
                                status_code=cfg["status"])
        model = body.get("model", "mock-model")
        words = cfg["reply"].split(" ")
        tokens = [w if i == 0 else " " + w for i, w in enumerate(words)]
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(tokens),
                 "total_tokens": prompt_tokens + len(tokens)}
        cid = f"chatcmpl-{int(time.time() * 1000)}"

        if not body.get("stream"):
            await asyncio.sleep(cfg["ttft_ms"] / 1000)
            return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": cfg["reply"]}}],
                    "usage": usage, "x_mock": cfg["name"]}

        include_usage = (body.get("stream_options") or {}).get("include_usage")

        def chunk(delta: dict, finish: str | None = None) -> str:
            return "data: " + json.dumps({
                "id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"

        async def gen():
            yield chunk({"role": "assistant", "content": ""})
            await asyncio.sleep(cfg["ttft_ms"] / 1000)
            for i, tok in enumerate(tokens):
                if cfg["cut_after"] is not None and i >= cfg["cut_after"]:
                    raise RuntimeError("mock stream cut")
                if i:
                    await asyncio.sleep(cfg["token_ms"] / 1000)
                yield chunk({"content": tok})
            yield chunk({}, "stop")
            if include_usage:
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "model": model,
                                             "choices": [], "usage": usage}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


app = create_mock()

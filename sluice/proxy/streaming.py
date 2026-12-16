"""SSE bookkeeping for streamed chat completions.

TTFT is measured from the moment the upstream request is sent to the first
chunk that carries output (content, a tool call, or reasoning). TPOT is the
time between the first and last output chunk divided by the remaining output
tokens, which is what matters for long generations where total latency says
little.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any


def _has_output(delta: dict[str, Any]) -> bool:
    return bool(delta.get("content") or delta.get("tool_calls") or delta.get("reasoning_content")
                or delta.get("function_call") or delta.get("refusal"))


@dataclass
class StreamStats:
    t_sent: float  # perf_counter() when the upstream request went out
    strip_usage_chunk: bool = False  # we injected include_usage; hide it from the client
    t_first: float | None = None
    t_last: float | None = None
    output_chunks: int = 0
    output_chars: int = 0
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    done: bool = False
    error: str | None = None
    # Reply text and tool calls, kept for drift scoring (never logged).
    # ``capture_chars`` 0 turns capture off.
    capture_chars: int = 0
    content_parts: list[str] = field(default_factory=list)
    captured_chars: int = 0
    truncated: bool = False
    refusal: str = ""
    tool_calls: dict[int, dict[str, str]] = field(default_factory=dict)

    def feed(self, line: str, now: float | None = None) -> tuple[bool, bool]:
        """Inspect one SSE line. Returns (forward_to_client, carried_output)."""
        if not line.startswith("data:"):
            return True, False
        payload = line[5:].strip()
        if payload == "[DONE]":
            self.done = True
            return True, False
        try:
            obj = json.loads(payload)
        except ValueError:
            return True, False
        if not isinstance(obj, dict):
            return True, False
        if obj.get("usage"):
            self.usage = obj["usage"]
        choices = obj.get("choices") or []
        if not choices:
            return not (self.strip_usage_chunk and obj.get("usage")), False
        output = False
        for ch in choices:
            delta = ch.get("delta") or {}
            if _has_output(delta):
                output = True
                content = delta.get("content")
                if isinstance(content, str):
                    self.output_chars += len(content)
                    if self.capture_chars:
                        self._capture(content)
                if self.capture_chars:
                    if isinstance(delta.get("refusal"), str):
                        self.refusal += delta["refusal"][:1000]
                    for tc in delta.get("tool_calls") or []:
                        self._capture_tool(tc)
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]
        if output:
            now = time.perf_counter() if now is None else now
            if self.t_first is None:
                self.t_first = now
            self.t_last = now
            self.output_chunks += 1
        return True, output

    def _capture(self, text: str) -> None:
        room = self.capture_chars - self.captured_chars
        if room <= 0:
            self.truncated = self.truncated or bool(text)
            return
        if len(text) > room:
            text = text[:room]
            self.truncated = True
        self.content_parts.append(text)
        self.captured_chars += len(text)

    def _capture_tool(self, tc: dict[str, Any]) -> None:
        if not isinstance(tc, dict):
            return
        idx = tc.get("index", len(self.tool_calls))
        slot = self.tool_calls.setdefault(idx, {"name": "", "arguments": ""})
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["name"] += fn["name"]
        if isinstance(fn.get("arguments"), str) and len(slot["arguments"]) < self.capture_chars:
            slot["arguments"] += fn["arguments"]

    @property
    def content(self) -> str:
        return "".join(self.content_parts)

    @property
    def ttft_ms(self) -> float | None:
        return None if self.t_first is None else (self.t_first - self.t_sent) * 1000

    @property
    def completion_tokens(self) -> int:
        if self.usage and self.usage.get("completion_tokens") is not None:
            return int(self.usage["completion_tokens"])
        return self.output_chunks  # roughly one token per chunk for most servers

    @property
    def tpot_ms(self) -> float | None:
        n = self.completion_tokens
        if self.t_first is None or self.t_last is None or n < 2:
            return None
        return (self.t_last - self.t_first) * 1000 / (n - 1)

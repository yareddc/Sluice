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
from dataclasses import dataclass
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
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]
        if output:
            now = time.perf_counter() if now is None else now
            if self.t_first is None:
                self.t_first = now
            self.t_last = now
            self.output_chunks += 1
        return True, output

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

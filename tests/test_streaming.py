import json

from sluice.proxy.streaming import StreamStats


def line(delta=None, usage=None, choices=True, finish=None):
    obj = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []}
    if usage:
        obj["usage"] = usage
    return "data: " + json.dumps(obj)


def test_role_only_chunk_is_not_first_token():
    s = StreamStats(t_sent=0.0)
    assert s.feed(line({"role": "assistant", "content": ""}), now=0.05) == (True, False)
    assert s.ttft_ms is None
    assert s.feed(line({"content": "Hi"}), now=0.2) == (True, True)
    assert s.ttft_ms == 200


def test_tool_calls_count_as_output_and_tpot_uses_usage():
    s = StreamStats(t_sent=0.0, strip_usage_chunk=True)
    s.feed(line({"tool_calls": [{"index": 0, "function": {"name": "f"}}]}), now=0.1)
    s.feed(line({"content": "x"}), now=0.5)
    forward, _ = s.feed(line(choices=False, usage={"completion_tokens": 5}), now=0.6)
    assert forward is False  # injected usage chunk is hidden
    assert s.completion_tokens == 5
    assert s.tpot_ms == 100  # 400ms over 4 inter-token gaps


def test_done_and_garbage_lines_pass_through():
    s = StreamStats(t_sent=0.0)
    assert s.feed("") == (True, False)
    assert s.feed(": keep-alive") == (True, False)
    assert s.feed("data: not json") == (True, False)
    assert s.feed("data: [DONE]") == (True, False) and s.done

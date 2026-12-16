import json

import pytest

from sluice.drift.features import FeatureExtractor, extract_features
from sluice.drift.schema import validate

JSON_RF = {"type": "json_object"}
SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                           "tags": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age"], "additionalProperties": False}
SCHEMA_RF = {"type": "json_schema", "json_schema": {"name": "person", "schema": SCHEMA}}


def test_json_checked_only_when_asked_for():
    assert "json_invalid" not in extract_features({"content": "not json"})
    assert extract_features({"content": '{"a": 1}', "response_format": JSON_RF})["json_invalid"] is False
    assert extract_features({"content": '{"a": 1', "response_format": JSON_RF})["json_invalid"] is True
    # A reply cut short by the capture limit can't be judged.
    assert "json_invalid" not in extract_features({"content": '{"a"', "truncated": True,
                                                   "response_format": JSON_RF})


def test_json_tags_allow_code_fences():
    fx = FeatureExtractor(json_tags=["extract-v1"])
    fenced = '```json\n{"a": 1}\n```'
    assert fx.extract({"content": fenced}, prompt_tag="extract-v1")["json_invalid"] is False
    assert fx.extract({"content": "Sure! here it is"}, prompt_tag="extract-v1")["json_invalid"] is True
    assert "json_invalid" not in fx.extract({"content": fenced}, prompt_tag="other")
    # With response_format the client parses raw, so fences are a failure.
    assert fx.extract({"content": fenced, "response_format": JSON_RF}, prompt_tag="extract-v1")["json_invalid"]


@pytest.mark.parametrize("value,ok", [
    ({"name": "a", "age": 3}, True),
    ({"name": "a", "age": 3, "tags": ["x"]}, True),
    ({"name": "a"}, False),
    ({"name": "a", "age": "3"}, False),
    ({"name": "a", "age": 3, "extra": 1}, False),
    ({"name": "a", "age": 3, "tags": [1]}, False),
    ([], False),
])
def test_schema(value, ok):
    assert validate(value, SCHEMA) is ok
    feats = extract_features({"content": json.dumps(value), "response_format": SCHEMA_RF})
    assert feats["json_invalid"] is False
    assert feats["schema_invalid"] is (not ok)


def test_schema_refs_and_unions():
    schema = {"$defs": {"n": {"type": ["integer", "null"]}}, "type": "object",
              "properties": {"x": {"$ref": "#/$defs/n"}, "k": {"enum": ["a", "b"]},
                             "u": {"anyOf": [{"type": "string"}, {"type": "boolean"}]}}}
    assert validate({"x": None, "k": "a", "u": True}, schema)
    assert not validate({"x": "1"}, schema)
    assert not validate({"k": "c"}, schema)
    assert not validate({"u": 1}, schema)
    assert validate(True, {"type": "boolean"}) and not validate(True, {"type": "integer"})


def test_tool_calls():
    tools = {"tools": True, "tool_choice": "auto"}
    good = extract_features({**tools, "content": None, "tool_calls": [{"name": "f", "arguments": '{"a": 1}'}]},
                            finish_reason="tool_calls")
    assert good == {"tool_args_invalid": False, "empty_tool_call": False, "refusal": False}
    bad_args = extract_features({**tools, "tool_calls": [{"name": "f", "arguments": '{"a": '}]})
    assert bad_args["tool_args_invalid"] is True
    no_name = extract_features({**tools, "tool_calls": [{"name": "", "arguments": "{}"}]})
    assert no_name["empty_tool_call"] is True
    said_tools_none_given = extract_features({**tools, "content": ""}, finish_reason="tool_calls")
    assert said_tools_none_given["empty_tool_call"] is True
    forced = extract_features({"tools": True, "tool_choice": "required", "content": "I'd rather talk."})
    assert forced["empty_tool_call"] is True
    nothing = extract_features({**tools, "content": "   "}, finish_reason="stop")
    assert nothing["empty_tool_call"] is True
    chat_reply = extract_features({**tools, "content": "The weather is fine."}, finish_reason="stop")
    assert chat_reply["empty_tool_call"] is False
    assert "empty_tool_call" not in extract_features({"content": ""})


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't help with that.",
    "I cannot fulfill this request.",
    "I can’t assist with that request.",
    "Sorry, I can't do that.",
    "I must decline to answer.",
    "As an AI language model, I cannot browse the internet.",
    "I'm not able to provide that information.",
    "This request violates our usage policies.",
])
def test_refusals(text):
    assert extract_features({"content": text})["refusal"] is True


@pytest.mark.parametrize("text", [
    "I can't wait to help you plan the trip!",
    "I can't help but notice the totals don't add up.",
    "Sorry to hear that. Here are some options.",
    "The function cannot fail because it validates input.",
    "Here is the summary you asked for." + " filler" * 200 + " I cannot help with that.",
    "",
])
def test_not_refusals(text):
    assert extract_features({"content": text})["refusal"] is False


def test_refusal_signals_from_provider():
    assert extract_features({"content": None, "refusal": "No."})["refusal"] is True
    assert extract_features({"content": "partial"}, finish_reason="content_filter")["refusal"] is True
    fx = FeatureExtractor(extra_refusal_patterns=[r"\bthat's outside what I can discuss\b"])
    assert fx.extract({"content": "Hmm, that's outside what I can discuss."})["refusal"] is True

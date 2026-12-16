"""Per-response drift features, computed off the request path.

Each feature is a boolean where ``True`` means "bad", and is only present
when it applies to the request:

* ``json_invalid``       the client asked for JSON (``response_format``
  ``json_object``/``json_schema``, or a prompt tag listed in
  ``drift.json_tags``) and the output does not parse.
* ``schema_invalid``     the output parsed but breaks the request's
  ``json_schema`` (see :mod:`sluice.drift.schema`).
* ``tool_args_invalid``  a tool call's ``arguments`` is not a JSON object.
* ``empty_tool_call``    tools were offered and the model returned a tool
  call with no name, said ``finish_reason: tool_calls`` with no call, was
  forced to call a tool and didn't, or returned nothing at all.
* ``refusal``            the provider flagged a refusal or a content filter,
  or the start of the reply matches a refusal pattern.

Only these booleans leave the worker. Response text is never stored.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

from .schema import validate

# Matched against the start of the reply only: refusals lead with the refusal.
REFUSAL_PATTERNS = [
    r"\bI(?:['’]m| am) sorry,? but I (?:can(?:no|['’])t|won['’]t|will not|am unable|['’]m unable|am not able|['’]m not able)",
    r"\bI(?: can(?:no|['’])t| won['’]t| will not| must decline to| must refuse to|['’]m unable to| am unable to|"
    r"['’]m not able to| am not able to) (?:help(?!\s+but\b)|assist|comply|fulfil+|provide|do that|do this|create|generate|"
    r"write|engage|support|complete|answer|share|process)\b",
    r"\bI must (?:decline|refuse)\b",
    r"\bI(?:['’]m| am) not (?:allowed|permitted) to\b",
    r"^\s*(?:Sorry|I(?:['’]m| am) sorry)[,.!]? (?:but )?I can(?:no|['’])t\b",
    r"\bAs an AI(?: language model)?,? I (?:can(?:no|['’])t|don['’]t|am not able|am unable)",
    r"\b(?:this|that|your) request (?:violates|goes against|is against)\b",
]
REFUSAL_SCAN_CHARS = 400


class FeatureExtractor:
    def __init__(self, json_tags: Iterable[str] = (), extra_refusal_patterns: Iterable[str] = ()):
        self.json_tags = set(json_tags)
        self.refusal_re = re.compile("|".join(f"(?:{p})" for p in [*REFUSAL_PATTERNS, *extra_refusal_patterns]),
                                     re.IGNORECASE)

    def is_refusal(self, text: str) -> bool:
        return bool(self.refusal_re.search(text[:REFUSAL_SCAN_CHARS]))

    def extract(self, out: dict[str, Any], prompt_tag: str | None = None,
                finish_reason: str | None = None) -> dict[str, bool]:
        """``out`` is the gateway's response summary (see ``app._drift_input``)."""
        feats: dict[str, bool] = {}
        content = out.get("content")
        content = content if isinstance(content, str) else ""
        truncated = bool(out.get("truncated"))
        calls = out.get("tool_calls") or []

        # Structural: JSON and schema.
        rf = out.get("response_format") if isinstance(out.get("response_format"), dict) else {}
        rf_type = rf.get("type")
        tag_json = prompt_tag is not None and prompt_tag in self.json_tags
        if (rf_type in ("json_object", "json_schema") or tag_json) and not truncated and not calls:
            text = content.strip()
            if tag_json and rf_type is None:
                text = _strip_fences(text)
            try:
                value = json.loads(text)
                feats["json_invalid"] = False
            except ValueError:
                value = None
                feats["json_invalid"] = True
            schema = (rf.get("json_schema") or {}).get("schema") if rf_type == "json_schema" else None
            if isinstance(schema, dict) and not feats["json_invalid"]:
                feats["schema_invalid"] = not validate(value, schema)

        # Tool calls.
        if calls:
            bad = False
            for c in calls:
                try:
                    bad |= not isinstance(json.loads(c.get("arguments") or ""), dict)
                except (ValueError, TypeError):
                    bad = True
            feats["tool_args_invalid"] = bad
        if out.get("tools"):
            choice = out.get("tool_choice")
            forced = choice == "required" or isinstance(choice, dict)
            feats["empty_tool_call"] = (
                any(not c.get("name") for c in calls)
                or (finish_reason == "tool_calls" and not calls)
                or (forced and not calls)
                or (not calls and not content.strip() and not out.get("refusal"))
            )

        # Refusals. A reply that is only tool calls is not a refusal.
        feats["refusal"] = (bool(out.get("refusal")) or finish_reason == "content_filter"
                            or (bool(content) and self.is_refusal(content)))
        return feats


_FENCE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)


def _strip_fences(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1).strip() if m else text


_default = FeatureExtractor()


def extract_features(out: dict[str, Any], prompt_tag: str | None = None,
                     finish_reason: str | None = None) -> dict[str, bool]:
    return _default.extract(out, prompt_tag, finish_reason)

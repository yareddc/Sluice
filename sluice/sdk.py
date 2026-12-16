"""Two-line drop-in for OpenAI-style clients.

    import sluice
    client = sluice.wrap(OpenAI(), base_url="http://localhost:8080/v1", tenant_id="acme")

Every ``create``/``parse``/``stream`` call made through the wrapped client
carries ``X-Tenant-ID`` and ``X-Prompt-Tag`` headers, taken from (in order)
the call's own ``extra_headers``, the innermost ``sluice.context(...)`` block,
and the defaults given to ``wrap``. Works with sync and async clients alike,
adds a dict merge per call, and imports nothing.

    with sluice.context(tenant_id=user.org_id, prompt_tag="summarize-v3"):
        client.chat.completions.create(model="gpt-4o", messages=...)
"""
from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Iterator

_ctx: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("sluice_ctx", default={})

_CALLS = {"create", "parse", "stream"}


def _headers(tenant_id: str | None, prompt_tag: str | None) -> dict[str, str]:
    h = {}
    if tenant_id is not None:
        h["X-Tenant-ID"] = str(tenant_id)
    if prompt_tag is not None:
        h["X-Prompt-Tag"] = str(prompt_tag)
    return h


@contextlib.contextmanager
def context(*, tenant_id: str | None = None, prompt_tag: str | None = None) -> Iterator[None]:
    """Tag every wrapped call made inside the block (thread- and task-local)."""
    token = _ctx.set({**_ctx.get(), **_headers(tenant_id, prompt_tag)})
    try:
        yield
    finally:
        _ctx.reset(token)


class _Wrapped:
    __slots__ = ("_obj", "_defaults")

    def __init__(self, obj: Any, defaults: dict[str, str]):
        object.__setattr__(self, "_obj", obj)
        object.__setattr__(self, "_defaults", defaults)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._obj, name)
        if name in _CALLS and callable(attr):
            defaults = self._defaults

            def call(*args: Any, **kwargs: Any) -> Any:
                kwargs["extra_headers"] = {**defaults, **_ctx.get(), **(kwargs.get("extra_headers") or {})}
                return attr(*args, **kwargs)

            return call
        if name.startswith("_") or isinstance(attr, (str, int, float, bool, bytes, type(None))):
            return attr
        if callable(attr) and not hasattr(attr, "create"):
            return attr  # plain methods (with_options, close, ...) pass through
        return _Wrapped(attr, self._defaults)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._obj, name, value)

    def __repr__(self) -> str:
        return f"sluice.wrap({self._obj!r})"

    # Let ``with wrap(OpenAI()) as c:`` and ``async with`` keep working.
    def __enter__(self) -> "_Wrapped":
        self._obj.__enter__()
        return self

    def __exit__(self, *exc: Any) -> Any:
        return self._obj.__exit__(*exc)

    async def __aenter__(self) -> "_Wrapped":
        await self._obj.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> Any:
        return await self._obj.__aexit__(*exc)


def wrap(client: Any, *, base_url: str | None = None, tenant_id: str | None = None,
         prompt_tag: str | None = None) -> Any:
    """Point ``client`` at a Sluice gateway and tag its calls.

    ``base_url`` uses the client's ``with_options`` (OpenAI and compatible
    SDKs); leave it out if the client already points at the gateway.
    """
    if base_url is not None:
        client = client.with_options(base_url=base_url)
    return _Wrapped(client, _headers(tenant_id, prompt_tag))

from __future__ import annotations

import asyncio

import openai

import sluice


def test_wrap_injects_default_and_context_headers(mocks):
    m = mocks["primary"]
    client = sluice.wrap(openai.OpenAI(api_key="k", base_url="http://unused"), base_url=m.url,
                         tenant_id="acme", prompt_tag="default-tag")
    r = client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
    assert r.choices[0].message.content.startswith("Hello")
    h = m.requests[-1]["headers"]
    assert h["x-tenant-id"] == "acme" and h["x-prompt-tag"] == "default-tag"

    with sluice.context(tenant_id="globex"):
        with sluice.context(prompt_tag="summarize-v3"):
            client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
    h = m.requests[-1]["headers"]
    assert h["x-tenant-id"] == "globex" and h["x-prompt-tag"] == "summarize-v3"

    # Explicit per-call headers win.
    client.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}],
                                   extra_headers={"X-Tenant-ID": "explicit"})
    assert m.requests[-1]["headers"]["x-tenant-id"] == "explicit"


def test_wrap_streaming_and_async(mocks):
    m = mocks["primary"]
    client = sluice.wrap(openai.OpenAI(api_key="k", base_url=m.url), tenant_id="acme")
    text = "".join((c.choices[0].delta.content or "") for c in
                   client.chat.completions.create(model="x", stream=True,
                                                  messages=[{"role": "user", "content": "hi"}])
                   if c.choices)
    assert text == "Hello from the mock upstream."

    async def go():
        aclient = sluice.wrap(openai.AsyncOpenAI(api_key="k", base_url=m.url))
        with sluice.context(tenant_id="async-tenant"):
            await aclient.chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])

    asyncio.run(go())
    assert m.requests[-1]["headers"]["x-tenant-id"] == "async-tenant"

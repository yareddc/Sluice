# Sluice

Lightweight OpenAI-compatible LLM gateway: per-tenant cost tracking, TTFT/TPOT latency monitoring, circuit breaking and local-model fallback.

Point your OpenAI client at Sluice and every request gets:

- **Failover** along a chain such as `primary -> secondary -> local` (Ollama, vLLM, llama.cpp) on connection errors, timeouts, 429s, 5xx, or a stream whose first token is too slow. The client never sees the failed attempt.
- **Circuit breaking** shared across replicas through Redis: a provider is skipped when its 429/5xx rate or its p95 time-to-first-token drifts past its 7-day baseline, then probed back in.
- **Per-tenant budgets**: over the soft cap, requests are silently downgraded to a cheaper model; over the hard cap, they go to local models only (or get a 429).
- **Streaming metrics**: TTFT and TPOT for `stream=True`, measured at the gateway.
- **Async telemetry**: cost, latency and routing for every request, sent to a Redis stream and stdout without touching the request path.

Measured gateway overhead before the upstream call, with Redis on localhost: about 1.2 ms median, 1.6 ms p95.

## Two-line drop-in

Proxy mode, any language:

```python
client = OpenAI(base_url="http://localhost:8080/v1")
```

With the Python SDK (no dependencies), which also tags calls by tenant and prompt:

```python
import sluice
client = sluice.wrap(OpenAI(), base_url="http://localhost:8080/v1", tenant_id="acme")

with sluice.context(tenant_id=org.id, prompt_tag="summarize-v3"):
    client.chat.completions.create(model="gpt-4o", messages=[...])
```

`wrap` sends `X-Tenant-ID` and `X-Prompt-Tag` with every `create`/`parse`/`stream` call, sync or async.

## Run it

```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.2:1b   # once, for the local fallback

curl localhost:8080/v1/chat/completions -H 'X-Tenant-ID: acme' -H 'content-type: application/json' \
  -d '{"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": "hi"}]}' -i

# Simulate an outage on the primary and watch traffic move:
curl -XPOST localhost:9001/mock/config -d '{"status": 503}'
curl localhost:8080/sluice/health
```

The compose stack runs the gateway, Redis, two mock providers (`sluice/mock_upstream.py`) and Ollama, with `deploy/sluice.demo.yaml`. For real providers, start from `sluice.example.yaml`:

```bash
pip install ".[gateway]"
SLUICE_CONFIG=sluice.yaml OPENAI_API_KEY=... python -m sluice.proxy --port 8080
```

## What the client sees

Responses are passed through unchanged, plus these headers:

| Header | Meaning |
| --- | --- |
| `x-sluice-provider`, `x-sluice-model` | Who actually answered |
| `x-sluice-attempts` | 1 unless failover happened |
| `x-sluice-downgraded` | `true` if a soft cap swapped the model |
| `x-sluice-budget` | `allow`, `downgrade` or `local_only` |
| `x-sluice-ttft-ms` | Time to first token (streams) |

If the client didn't ask for `stream_options.include_usage`, Sluice asks the provider for it (to price the stream) and strips the extra usage chunk before it reaches the client.

Admin endpoints: `GET /sluice/health` (breaker state, error rate, p95 TTFT vs baseline per provider), `GET /sluice/spend/{tenant}`. Set `gateway_keys` to require `X-Sluice-Key` on all endpoints.

## How the breaker decides

Per provider, over a rolling `window_s` (60 s):

- **Errors**: trips when at least `min_requests` were seen and the share of 429/5xx/timeouts/connection errors reaches `error_rate_threshold`.
- **Latency drift**: once a minute, a healthy window's p95 TTFT is saved as a baseline point. The baseline is the median of those points over `baseline_window_s` (7 days), so incidents don't become the new normal. The breaker trips when the window p95 stays above `ttft_multiplier` (2.5x) the baseline for `ttft_sustain_s` (2 min). `ttft_p95_ceiling_ms` adds an absolute limit for new deployments with no history.
- **Recovery**: a tripped provider is skipped for `open_s`, then one probe request at a time is let through; the first success closes the breaker.

If every provider in a chain is open, Sluice still tries them in order rather than failing outright. If Redis is unreachable, the gateway keeps routing without budgets or breakers.

## Layout

```
sluice/sdk.py              wrap(client) and context(); no dependencies
sluice/proxy/app.py        FastAPI gateway, routing and failover
sluice/proxy/streaming.py  SSE parsing, TTFT/TPOT
sluice/proxy/breaker.py    Redis sliding-window circuit breaker
sluice/proxy/budget.py     per-tenant daily spend and caps
sluice/proxy/telemetry.py  bounded queue + background worker
sluice/mock_upstream.py    fake OpenAI server for tests and demos
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests run against real mock upstream servers (so timing is real) and fakeredis.

## Not yet

Drift scorers on response content (JSON validity, refusal rate, output-length drift) and alerting are the next step; they will read the `sluice:telemetry` stream. Pricing in the example configs is illustrative: set it from your providers' current price sheets.

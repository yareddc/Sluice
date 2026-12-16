# Sluice

Lightweight OpenAI-compatible LLM gateway: per-tenant cost tracking, TTFT/TPOT latency monitoring, circuit breaking and local-model fallback.

Point your OpenAI client at Sluice and every request gets:

- **Failover** along a chain such as `primary -> secondary -> local` (Ollama, vLLM, llama.cpp) on connection errors, timeouts, 429s, 5xx, or a stream whose first token is too slow. The client never sees the failed attempt.
- **Circuit breaking** shared across replicas through Redis: a provider is skipped when its 429/5xx rate or its p95 time-to-first-token drifts past its 7-day baseline, then probed back in.
- **Per-tenant budgets**: over the soft cap, requests are silently downgraded to a cheaper model; over the hard cap, they go to local models only (or get a 429).
- **Streaming metrics**: TTFT and TPOT for `stream=True`, measured at the gateway.
- **Async telemetry**: cost, latency and routing for every request, sent to a Redis stream and stdout without touching the request path.
- **A dashboard** with spend by customer, money saved by downgrades and failover, provider health, and drift.
- **Behavioural drift alerts**: invalid JSON, schema violations, refusals, empty tool calls, output-length jumps per prompt and TTFT degradation, even when every response is `200 OK`. Alerts go to Slack, Discord or any webhook, deduplicated across replicas.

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
docker compose up --build              # gateway on :8080, dashboard on http://localhost:8090
docker compose run --rm demo           # the scripted outage demo, below

curl localhost:8080/v1/chat/completions -H 'X-Tenant-ID: acme' -H 'content-type: application/json' \
  -d '{"model": "gpt-4o", "stream": true, "messages": [{"role": "user", "content": "hi"}]}' -i

# Simulate an outage on the primary and watch traffic move:
curl -XPOST localhost:9001/mock/config -d '{"status": 503}'
curl localhost:8080/sluice/health
```

The compose stack runs the gateway, the dashboard, Redis, two mock providers (`sluice/mock_upstream.py`) and Ollama, with `deploy/sluice.demo.yaml`. The first `up` pulls `llama3.2:1b` (about 1.3 GB) for the local fallback. For real providers, start from `sluice.example.yaml`:

```bash
pip install ".[gateway]"
SLUICE_CONFIG=sluice.yaml OPENAI_API_KEY=... python -m sluice.proxy --port 8080
SLUICE_CONFIG=sluice.yaml python -m sluice.dashboard --gateway http://localhost:8080   # :8090
```

## Failover demo

`docker compose run --rm demo` sends the same streamed requests two ways, twice a second: straight to the primary provider, and through Sluice. Partway through, both cloud providers go down (the primary returns 503, the backup 429), then come back:

```
  time   Direct to primary (no Sluice)                Through Sluice

── All providers healthy ──────────────────────────────────────────────
   1.5s  ✓ primary · TTFT 125 ms                       ✓ primary · gpt-4o · TTFT 126 ms

── Cloud outage: primary returns 503, backup returns 429 ──────────────
   2.0s  ✗ HTTP 503 Service Unavailable                ✓ local · llama3.2:1b · TTFT 77 ms · failover x2
   5.5s  ✗ HTTP 503 Service Unavailable                ✓ local · llama3.2:1b · TTFT 71 ms · failover x1

── Providers back: Sluice probes the primary and moves traffic back ───
  26.6s  ✓ primary · TTFT 125 ms                       ✓ primary · gpt-4o · TTFT 127 ms

Result
  Direct to primary: 56/84 answered (67%)
  Through Sluice:    84/84 answered (100%)  ·  answered by primary 43, local 34, secondary 7
```

Once the breakers trip, Sluice stops trying the dead providers and goes straight to the local model (`failover x1`, then none). After the outage it probes them back in. Keep the dashboard open next to it to watch traffic shift, the breakers trip and recover, and `globex`, which has a tiny daily cap in the demo config, get downgraded to `gpt-4o-mini`. Add `--refusals 30` for a fourth phase where the primary keeps answering `200 OK` but starts refusing, and a refusal drift alert fires. Phase lengths and request rate are flags (`python -m sluice.demo --help`); the outage is staged through the mocks' `/mock/config`, so the demo only runs against the mock providers.

## Dashboard

![Sluice dashboard](docs/dashboard.png)

`python -m sluice.dashboard` (or the `dashboard` compose service) serves one page that refreshes every 2 seconds, for the last 5 minutes to 24 hours:

- **Spend, savings, requests, rescues, p95 TTFT** across the window. Savings split into budget downgrades and failover to cheaper models, each priced against the model the client asked for. A request counts as rescued when a provider other than the first in its route answered, including when the first was skipped because its breaker was already open.
- **Spend by customer**, with today's spend against each tenant's soft and hard caps, and whether they're being downgraded.
- **Traffic by provider** over time, so a failover shows as a colour change, and **p95 time to first token** per provider.
- **Provider health**: live breaker state, error rate and p95 TTFT against baseline, from the gateway's `/sluice/health`.
- **Drift detectors** with current value against baseline (`/sluice/drift`), and the **alert history** from the `sluice:alerts` stream.
- **Recent requests** with the route each one took, failed hops included.

It reads the `sluice:telemetry` stream directly (up to 50,000 events per refresh), so it needs the same config file and Redis as the gateway, plus the gateway's URL for live state. If the gateway is down, the Redis panels keep working. If `gateway_keys` is set, open it as `http://localhost:8090/?key=<key>`.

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

Admin endpoints: `GET /sluice/health` (breaker state, error rate, p95 TTFT vs baseline per provider), `GET /sluice/spend/{tenant}`, `GET /sluice/drift` (every drift detector's current value, baseline and state, plus alert counters). Set `gateway_keys` to require `X-Sluice-Key` on all endpoints.

## How the breaker decides

Per provider, over a rolling `window_s` (60 s):

- **Errors**: trips when at least `min_requests` were seen and the share of 429/5xx/timeouts/connection errors reaches `error_rate_threshold`.
- **Latency drift**: once a minute, a healthy window's p95 TTFT is saved as a baseline point. The baseline is the median of those points over `baseline_window_s` (7 days), so incidents don't become the new normal. The breaker trips when the window p95 stays above `ttft_multiplier` (2.5x) the baseline for `ttft_sustain_s` (2 min). `ttft_p95_ceiling_ms` adds an absolute limit for new deployments with no history.
- **Recovery**: a tripped provider is skipped for `open_s`, then one probe request at a time is let through; the first success closes the breaker.

If every provider in a chain is open, Sluice still tries them in order rather than failing outright. If Redis is unreachable, the gateway keeps routing without budgets or breakers.

## Drift detection

Drift scoring runs in the telemetry worker, after the response has gone to the client. Each response is reduced to a few booleans; the text itself is never stored or logged.

| Detector | Signal | Keyed by | Default rule |
| --- | --- | --- | --- |
| `json_invalid` | `json.loads` fails when the request had `response_format` JSON, or its `X-Prompt-Tag` is in `drift.json_tags` (code fences allowed there) | provider/model | rate in last 100 vs baseline, or 50%+ outright |
| `schema_invalid` | parsed JSON breaks the request's `json_schema` | provider/model | same |
| `tool_args_invalid` | a tool call's `arguments` isn't a JSON object | provider/model | same |
| `empty_tool_call` | tools offered and: a call with no name, `finish_reason: tool_calls` with no call, a forced call that didn't happen, or an empty reply | provider/model | rate vs baseline |
| `refusal` | provider `refusal` field, `content_filter`, or a refusal phrase in the first 400 characters (add your own with `drift.refusal_patterns`) | provider/model | rate vs baseline |
| `verbosity` | completion tokens | prompt tag + provider/model | typical length up 30%+ |
| `latency` | streamed TTFT | provider/model | p95 over 60 s at 2.5x+ baseline for 2 min |

Keying on the model that actually answered means a failover to a chattier local model starts its own baseline instead of looking like drift.

**How false positives are kept down.** Every detector compares a recent window with a baseline made of the samples just before it (samples leave the window into the baseline), and:

- judges nothing until both hold enough samples (`min_samples`, `min_baseline`);
- needs a real effect and real evidence: for rates, at least `min_delta` (5 points) and `ratio` (2x) above baseline, *and* an exact binomial tail probability under `max_p_value` (0.001) against the upper confidence bound of the baseline, so neither a 100-request window nor a short baseline looks significant by chance. Output length is tested on log tokens (geometric mean, `z` 3.5) because token counts are heavy-tailed. Latency needs at least `min_delta_ms` (250 ms) as well as the multiplier;
- fires only after the breach holds for `confirm_events` evaluations in a row (`confirm_s` for latency);
- resolves only when the metric falls under a lower clear threshold for `clear_events` evaluations (hysteresis, no flapping);
- freezes the baseline while breaching or firing, so an incident can't become the new normal and clear itself;
- waits `cooldown_s` after a resolve before the same detector can fire again.

In simulation (`tests/test_drift_detectors.py`), the rate rule fires about once per 250k requests on steady traffic at 2–10% bad, and catches 2% -> 30% within about 40 requests. Every threshold is configurable per detector; see `sluice.example.yaml`.

**Alerts** go to every sink in `alerts.sinks` (`slack`, `discord`, or `webhook` with optional custom headers and an HMAC-SHA256 `X-Sluice-Signature`). Each sink can set `min_severity`; structural failures are `critical`, refusals, verbosity and latency are `warning`. The same alert (kind, key, firing/resolved) is sent once per `dedupe_s` across all replicas (Redis `SET NX`), delivery retries 429/5xx with backoff, and every alert is also written to the `sluice:alerts` stream.

**Running it.** By default (`drift.mode: inline`) each replica runs the detectors itself and rebuilds its baselines from the last `warmup_events` of the telemetry stream on start-up. With several replicas, set `mode: external` and run one worker that sees all the traffic:

```bash
SLUICE_CONFIG=sluice.yaml sluice-drift     # or: python -m sluice.drift
```

## Layout

```
sluice/sdk.py              wrap(client) and context(); no dependencies
sluice/proxy/app.py        FastAPI gateway, routing and failover
sluice/proxy/streaming.py  SSE parsing, TTFT/TPOT
sluice/proxy/breaker.py    Redis sliding-window circuit breaker
sluice/proxy/budget.py     per-tenant daily spend and caps
sluice/proxy/telemetry.py  bounded queue + background worker (scores drift features)
sluice/drift/features.py   per-response JSON / schema / tool-call / refusal checks
sluice/drift/detectors.py  rolling windows, baselines, hysteresis, cooldowns
sluice/drift/engine.py     detectors per model / prompt tag, stream replay
sluice/drift/__main__.py   standalone drift worker for multi-replica setups
sluice/alerts.py           Slack / Discord / webhook dispatcher with dedupe
sluice/dashboard/          dashboard server (summary.py aggregates the streams) and its one static page
sluice/demo.py             side-by-side outage and local-failover demo
sluice/mock_upstream.py    fake OpenAI server for tests and demos
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests run against real mock upstream servers (so timing is real) and fakeredis.

## Not yet

Sampled semantic (embedding) drift is next. The dashboard aggregates raw events on each refresh, which is fine up to tens of thousands of requests per window; past that it wants rollups (or ClickHouse). Pricing in the example configs is illustrative: set it from your providers' current price sheets.

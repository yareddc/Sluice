import math
import random

from sluice.drift.detectors import Hysteresis, LatencyDetector, MeanDetector, RateDetector


def rate(**kw):
    defaults = dict(window=100, baseline=1000, min_samples=50, min_baseline=200, cooldown_s=600)
    return RateDetector(**{**defaults, **kw})


def feed(det, values, t0=0.0, dt=1.0):
    out = []
    for i, v in enumerate(values):
        tr = det.add(v, t0 + i * dt)
        if tr:
            out.append((i, tr))
    return out


def bernoulli(p, n, rng):
    return [rng.random() < p for _ in range(n)]


def test_rate_needs_baseline_and_samples():
    det = rate()
    # 100% bad from the start: no baseline, no max_rate -> nothing to compare against.
    assert feed(det, [True] * 150) == []


def test_rate_fires_on_shift_and_resolves_with_hysteresis():
    rng = random.Random(1)
    det = rate()
    assert feed(det, bernoulli(0.02, 1100, rng)) == []  # baseline ~2%
    fired = feed(det, bernoulli(0.30, 100, rng), t0=1100)
    assert len(fired) == 1 and fired[0][1].status == "firing"
    i, tr = fired[0]
    assert i < 70  # caught well before the whole window turned over
    assert tr.baseline < 0.05 and tr.value > 0.1
    # Baseline is frozen while firing: the incident doesn't become normal.
    feed(det, bernoulli(0.30, 1500, rng), t0=1200)
    assert det.h.firing and det.stats()["baseline_rate"] < 0.05
    # Back to normal: resolves once, after the window has drained.
    back = feed(det, bernoulli(0.02, 300, rng), t0=2700)
    assert [t.status for _, t in back] == ["resolved"]


def test_rate_ignores_noise_at_baseline_level():
    rng = random.Random(7)
    for p in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        det = rate()
        assert feed(det, bernoulli(p, 30_000, rng)) == [], p


def test_rate_small_bump_is_not_drift():
    rng = random.Random(3)
    det = rate()
    feed(det, bernoulli(0.10, 1100, rng))
    # 10% -> 14%: under the 2x ratio and the 5-point delta.
    assert feed(det, bernoulli(0.14, 3000, rng), t0=1100) == []


def test_rate_short_burst_does_not_fire():
    det = rate()
    feed(det, [False] * 1100)
    # 4 bad in a row on a clean baseline is under the 5-point delta.
    assert feed(det, [True] * 4 + [False] * 300, t0=1100) == []
    # 8 in a row is not: that is an incident even from a 0% baseline.
    assert [t.status for _, t in feed(det, [True] * 8 + [False] * 20, t0=1400)] == ["firing"]


def test_rate_cooldown_blocks_refire():
    det = rate(cooldown_s=1000, clear_events=5)
    feed(det, [False] * 1100)
    assert [t.status for _, t in feed(det, [True] * 30, t0=1100)] == ["firing"]
    assert [t.status for _, t in feed(det, [False] * 200, t0=1130)] == ["resolved"]
    # A second incident inside the cooldown stays quiet...
    assert feed(det, [True] * 40, t0=1330) == []
    # ...and fires once the cooldown has passed (still breaching).
    assert [t.status for _, t in feed(det, [True] * 5, t0=2500)] == ["firing"]


def test_rate_absolute_limit_needs_no_baseline():
    det = rate(max_rate=0.5)
    out = feed(det, [True, False, True, True] * 30)
    assert out and out[0][1].status == "firing" and out[0][1].value >= 0.5


def tokens(rng, median, n, sigma=0.6):
    """Heavy-tailed (log-normal) output lengths, like real traffic."""
    return [max(1, int(rng.lognormvariate(math.log(median), sigma))) for _ in range(n)]


def test_mean_detects_verbosity_jump():
    rng = random.Random(5)
    normal = tokens(rng, 200, 600)
    det = MeanDetector()
    assert feed(det, normal) == []
    assert feed(det, tokens(rng, 230, 1000), t0=600) == []  # +15%: not drift
    det2 = MeanDetector()
    feed(det2, normal)
    jump = feed(det2, tokens(rng, 300, 200), t0=600)  # +50%
    assert [t.status for _, t in jump] == ["firing"]
    assert jump[0][1].details["typical_change_pct"] > 30


def test_mean_ignores_heavy_tail_noise():
    rng = random.Random(11)
    for sigma in (0.3, 1.0, 1.5):
        det = MeanDetector()
        # Occasional 10x runaway generations are normal for some prompts.
        assert feed(det, tokens(rng, 200, 30_000, sigma)) == [], sigma


def test_mean_handles_constant_outputs():
    det = MeanDetector(window=20, baseline=100, min_samples=10, min_baseline=50)
    feed(det, [100] * 200)
    # +5 tokens on a zero-variance baseline must not look infinitely significant.
    assert feed(det, [105] * 100, t0=200) == []
    assert [t.status for _, t in feed(det, [200] * 40, t0=300)] == ["firing"]


def test_latency_needs_sustained_breach():
    det = LatencyDetector(window_s=10, min_samples=5, min_baseline=50, confirm_s=30, eval_interval_s=1,
                          min_delta_ms=100)
    rng = random.Random(2)
    t = 0.0
    for _ in range(300):  # 300 s of ~400 ms TTFT, 2 per second
        det.add(rng.gauss(400, 30), t)
        t += 0.5
    # A 15 s spike is shorter than confirm_s: no alert.
    spike = [det.add(2000, t + i * 0.5) for i in range(30)]
    assert not any(spike)
    t += 15
    for _ in range(60):
        det.add(rng.gauss(400, 30), t)
        t += 0.5
    # A sustained one fires once, roughly confirm_s in.
    events = []
    for i in range(160):
        tr = det.add(2000, t)
        if tr:
            events.append((t, tr))
        t += 0.5
    assert [e[1].status for e in events] == ["firing"]
    assert events[0][1].value >= 2.5 * events[0][1].baseline


def test_latency_ignores_small_absolute_changes():
    det = LatencyDetector(window_s=10, min_samples=5, min_baseline=50, confirm_s=5, eval_interval_s=1,
                          min_delta_ms=250)
    t = 0.0
    for _ in range(200):
        det.add(20, t)
        t += 0.5
    # 20 ms -> 80 ms is 4x but only 60 ms: not worth a page.
    assert not any(det.add(80, t + i * 0.5) for i in range(200))


def test_hysteresis_band_holds_state():
    h = Hysteresis(confirm_events=2, clear_events=2, cooldown_s=0)
    assert h.update(True, False, 0) is None
    assert h.update(True, False, 1) == "firing"
    # Between thresholds: neither breach nor clear -> stays firing.
    for t in range(2, 20):
        assert h.update(False, False, t) is None
    assert h.update(False, True, 20) is None
    assert h.update(False, False, 21) is None  # clear streak broken
    assert h.update(False, True, 22) is None
    assert h.update(False, True, 23) == "resolved"

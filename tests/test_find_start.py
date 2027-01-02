"""find's strokes start 5 ms before the attack, also where the detector's onset lies well before it (a noise floor)"""
import numpy as np
import pytest

from earshot import search

SR = 48000


def _hits(seed, noise, dur=20.0):
    """(samples, attack times): short noise bursts with a hard attack over a noise floor"""
    rng = np.random.RandomState(seed)
    x = noise * rng.randn(int(dur * SR))
    at = np.cumsum(0.7 + 0.5 * rng.rand(18))
    at = at[at < dur - 1.0]
    t = np.arange(int(0.2 * SR)) / SR
    for a in at:
        i = int(round(a * SR))
        x[i:i + len(t)] += 0.4 * rng.randn(len(t)) * np.exp(-t / 0.0125)
    return x.astype(np.float32), at


@pytest.mark.parametrize('noise', [1e-4, 1e-3])
def test_every_stroke_starts_just_before_its_attack(noise):
    x, at = _hits(4, noise)
    starts = np.array([s for s, _, kind, _ in search.event_candidates(x, n=None) if kind == 'stroke'])
    early = [1000 * (a - starts[np.argmin(np.abs(starts - a))]) for a in at]       # ms
    assert min(early) >= 4.0 and max(early) <= 8.0, np.round(early, 1)


def test_an_onset_without_an_attack_stays_where_it_is():
    env = np.full(1000, -80.0)
    assert search._refine_start(env, 0.5, -80.0, 1.0) == 0.5
    env[600:] = -10.0                                            # the attack is 100 ms after the onset
    assert search._refine_start(env, 0.5, -80.0, 1.0) == pytest.approx(0.6)
    assert search._refine_start(env, 0.5, -80.0, 0.55) == 0.5    # it belongs to the next onset
    env[490:] = -10.0
    assert search._refine_start(env, 0.5, -80.0, 1.0) == pytest.approx(0.49)

"""Tests for the OHLC permutation kernel (bar_permute.get_permutation).

Ports the module's __main__ self-test into the suite and adds the property
the MCPT relies on: B&H invariance (the permutation must preserve first open
and last close exactly, so alpha is the only thing the test randomises).
"""

import numpy as np
import pytest

from bar_permute import get_permutation


def synthetic_candles(n: int = 300, seed: int = 7) -> list:
    """Deterministic geometric random walk with valid OHLC bars."""
    rng = np.random.default_rng(seed)
    drift = rng.normal(0.0, 0.01, size=n)
    gap = rng.normal(0.0, 0.002, size=n)
    wick = np.abs(rng.normal(0.0, 0.003, size=(n, 2)))

    candles = []
    prev_close = 100.0
    for i in range(n):
        o = prev_close * float(np.exp(gap[i])) if i > 0 else prev_close
        c = o * float(np.exp(drift[i]))
        h = max(o, c) * float(np.exp(wick[i, 0]))
        l = min(o, c) * float(np.exp(-wick[i, 1]))
        candles.append({"ts": i * 3_600_000, "open": o, "high": h, "low": l, "close": c})
        prev_close = c
    return candles


def test_preserves_length_and_timestamps():
    candles = synthetic_candles()
    perm = get_permutation(candles, seed=42)
    assert len(perm) == len(candles)
    assert all(p["ts"] == c["ts"] for p, c in zip(perm, candles))


def test_first_bar_preserved():
    candles = synthetic_candles()
    perm = get_permutation(candles, seed=42)
    assert perm[0] == pytest.approx(candles[0])


def test_ohlc_invariants_hold():
    candles = synthetic_candles()
    perm = get_permutation(candles, seed=42)
    for p in perm:
        assert p["high"] >= max(p["open"], p["close"]) - 1e-9
        assert p["low"] <= min(p["open"], p["close"]) + 1e-9
        assert p["high"] >= p["low"]


def test_bnh_invariance_first_open_and_last_close():
    # Σ(r_o + r_c) is permutation-invariant → last close must be preserved.
    # This is what makes alpha (not raw return) the valid MCPT statistic.
    candles = synthetic_candles()
    for seed in range(5):
        perm = get_permutation(candles, seed=seed)
        assert perm[0]["open"] == pytest.approx(candles[0]["open"], rel=1e-12)
        assert perm[-1]["close"] == pytest.approx(candles[-1]["close"], rel=1e-9)


def test_marginal_distributions_preserved():
    # The multiset of intrabar components must be identical — only their
    # order may change.
    candles = synthetic_candles()
    perm = get_permutation(candles, seed=42)

    def components(cs):
        o = np.array([c["open"] for c in cs])
        h = np.array([c["high"] for c in cs])
        l = np.array([c["low"] for c in cs])
        c_ = np.array([c["close"] for c in cs])
        return (np.log(h / o)[1:], np.log(l / o)[1:], np.log(c_ / o)[1:])

    for real, permuted in zip(components(candles), components(perm)):
        # atol covers the exp(log(...)) round-trip error on values near zero
        np.testing.assert_allclose(np.sort(real), np.sort(permuted), rtol=1e-9, atol=1e-12)


def test_same_seed_is_deterministic_different_seed_differs():
    candles = synthetic_candles()
    a = get_permutation(candles, seed=123)
    b = get_permutation(candles, seed=123)
    assert a == b
    c = get_permutation(candles, seed=124)
    assert any(x["close"] != y["close"] for x, y in zip(a, c))

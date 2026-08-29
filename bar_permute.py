"""Bar-level OHLC permutation for Monte Carlo permutation testing (MCPT).

Adapted from neurotrader888/mcpt (MIT) to operate on this project's candle
format (list[dict] with ts/open/high/low/close).

Algorithm
─────────
For each bar i, decompose log-prices into four components:

    r_o[i] = log(open[i])  − log(close[i-1])   # overnight gap
    r_h[i] = log(high[i])  − log(open[i])      # intrabar high range
    r_l[i] = log(low[i])   − log(open[i])      # intrabar low range
    r_c[i] = log(close[i]) − log(open[i])      # intrabar drift

Shuffle:
  • (r_h, r_l, r_c) shuffled together with one permutation index perm1
    → preserves intrabar OHLC structure (h≥o,c; l≤o,c) per bar.
  • r_o shuffled separately with perm2 → gap dynamics independent.

Reconstruct synthetic OHLC from a fixed start bar at start_index. Timestamps
are preserved (only price levels change).

The shuffle preserves marginal distribution of log-returns (mean, std, skew,
kurtosis) while destroying temporal structure (momentum, trends, support/
resistance, autocorrelation).
"""

from __future__ import annotations

import numpy as np


def get_permutation(
    candles: list[dict],
    start_index: int = 0,
    seed: int | None = None,
) -> list[dict]:
    """Return a permuted copy of `candles` with the same timestamps.

    Bars [0, start_index] are kept as-is; bars (start_index, n) are
    reconstructed from shuffled intrabar + gap components.
    """
    if start_index < 0:
        raise ValueError(f"start_index must be >= 0, got {start_index}")
    n = len(candles)
    if n <= start_index + 1:
        raise ValueError(f"need at least 2 bars after start_index "
                         f"(got {n} candles, start_index={start_index})")

    rng = np.random.default_rng(seed)

    # Stack into (n, 4) log-price array: columns = [open, high, low, close]
    log_ohlc = np.empty((n, 4), dtype=np.float64)
    for i, c in enumerate(candles):
        log_ohlc[i, 0] = np.log(c["open"])
        log_ohlc[i, 1] = np.log(c["high"])
        log_ohlc[i, 2] = np.log(c["low"])
        log_ohlc[i, 3] = np.log(c["close"])

    # Decompose into relative components
    #   r_o[i] = open[i] - close[i-1]   (NaN at i=0, unused — perm starts at i>=1)
    #   r_h[i] = high[i]  - open[i]
    #   r_l[i] = low[i]   - open[i]
    #   r_c[i] = close[i] - open[i]
    r_o = np.empty(n)
    r_o[0] = np.nan
    r_o[1:] = log_ohlc[1:, 0] - log_ohlc[:-1, 3]
    r_h = log_ohlc[:, 1] - log_ohlc[:, 0]
    r_l = log_ohlc[:, 2] - log_ohlc[:, 0]
    r_c = log_ohlc[:, 3] - log_ohlc[:, 0]

    # Window to permute: indices (start_index+1 ... n-1)
    perm_index = start_index + 1
    perm_n = n - perm_index

    r_o_win = r_o[perm_index:]
    r_h_win = r_h[perm_index:]
    r_l_win = r_l[perm_index:]
    r_c_win = r_c[perm_index:]

    perm1 = rng.permutation(perm_n)   # intrabar (h, l, c shuffled together)
    perm2 = rng.permutation(perm_n)   # gap (o shuffled separately)

    r_o_win = r_o_win[perm2]
    r_h_win = r_h_win[perm1]
    r_l_win = r_l_win[perm1]
    r_c_win = r_c_win[perm1]

    # Reconstruct log-OHLC
    perm_log = np.empty_like(log_ohlc)
    perm_log[: start_index + 1] = log_ohlc[: start_index + 1]   # copy preserved bars

    for i in range(perm_index, n):
        k = i - perm_index
        perm_log[i, 0] = perm_log[i - 1, 3] + r_o_win[k]       # open  = prev_close + gap
        perm_log[i, 1] = perm_log[i, 0]     + r_h_win[k]       # high  = open + r_h
        perm_log[i, 2] = perm_log[i, 0]     + r_l_win[k]       # low   = open + r_l
        perm_log[i, 3] = perm_log[i, 0]     + r_c_win[k]       # close = open + r_c

    perm_price = np.exp(perm_log)

    out = []
    for i, c in enumerate(candles):
        out.append({
            "ts":    c["ts"],
            "open":  float(perm_price[i, 0]),
            "high":  float(perm_price[i, 1]),
            "low":   float(perm_price[i, 2]),
            "close": float(perm_price[i, 3]),
        })
    return out


# ─── Self-test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from backtest import load_candles

    candles = load_candles(str(pathlib.Path(__file__).parent / "data" / "BTC_1h.csv"))
    print(f"Loaded {len(candles)} 1h candles")

    perm = get_permutation(candles, seed=42)
    assert len(perm) == len(candles)
    assert all(p["ts"] == c["ts"] for p, c in zip(perm, candles))

    # OHLC invariant check on permuted output
    for p in perm:
        assert p["high"] >= max(p["open"], p["close"]) - 1e-9, f"high<max(o,c): {p}"
        assert p["low"]  <= min(p["open"], p["close"]) + 1e-9, f"low>min(o,c): {p}"
        assert p["high"] >= p["low"]
    print("OHLC invariants OK on all permuted bars")

    # Statistical fingerprint comparison
    def log_returns(cs):
        closes = np.array([c["close"] for c in cs])
        return np.diff(np.log(closes))

    r_real = log_returns(candles)
    r_perm = log_returns(perm)

    def stats(x):
        m = x.mean()
        s = x.std()
        z = (x - m) / s
        skew = (z ** 3).mean()
        kurt = (z ** 4).mean() - 3
        return m, s, skew, kurt

    mr, sr, kr, ktr = stats(r_real)
    mp, sp, kp, ktp = stats(r_perm)
    print(f"Mean  REAL={mr:+.6f}  PERM={mp:+.6f}")
    print(f"Std   REAL={sr:.6f}  PERM={sp:.6f}")
    print(f"Skew  REAL={kr:+.4f}  PERM={kp:+.4f}")
    print(f"Kurt  REAL={ktr:+.4f}  PERM={ktp:+.4f}")

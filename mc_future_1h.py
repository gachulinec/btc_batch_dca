"""Block-bootstrap Monte Carlo future projection — BTC 1h winner, +1 month.

Generates N synthetic 1-month (720 × 1h candles) future paths by sampling
historical (r_o, r_h, r_l, r_c) tuples in blocks of 24 consecutive hours
(= one real day of intraday dynamics per block, 30 blocks per path). The
block sampling preserves intraday volatility clustering, which plain
bar-by-bar bootstrap would destroy.

Each synthetic path starts from the last real close ($77 430.4 from our
dataset, 2026-05-18 00:00 UTC) and inherits its timestamps by extending the
real series by +1h per bar.

The full 1h winner strategy config is run on each synthetic future. The
output is a distribution of forecast metrics (return, max DD, MAR, trade
count, P&L vs B&H of the synthetic month).

Distinction from MCPT (mcpt_btc_1h.py):
  • MCPT: shuffle existing history → tests significance of observed alpha
          (same start, same end, randomized path)
  • Future: bootstrap with replacement → forecasts strategy P&L over a
          new month (random start-to-end drift)

Usage:
    uv run mc_future_1h.py                # N=2000, horizon=720, block=24
    uv run mc_future_1h.py --n 100        # quick smoke run
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import load_candles, run_backtest
from autoresearch import load_winners, WINNERS_PATH


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

_MS_PER_HOUR = 3_600_000
_DD_EPS = 1e-6


def precompute_relative_components(candles: list[dict]) -> dict:
    """From 8 736 real candles compute 8 735 historical (r_o, r_h, r_l, r_c)
    tuples (bar 0 has no previous close → no gap defined for it)."""
    n = len(candles)
    log_o = np.array([np.log(c["open"])  for c in candles])
    log_h = np.array([np.log(c["high"])  for c in candles])
    log_l = np.array([np.log(c["low"])   for c in candles])
    log_c = np.array([np.log(c["close"]) for c in candles])

    r_o = log_o[1:] - log_c[:-1]   # length n-1
    r_h = (log_h - log_o)[1:]      # align to bars [1, n)
    r_l = (log_l - log_o)[1:]
    r_c = (log_c - log_o)[1:]

    return {"r_o": r_o, "r_h": r_h, "r_l": r_l, "r_c": r_c, "n": n - 1}


def sample_block_indices(rng: np.random.Generator, n_pool: int, horizon: int, block: int) -> np.ndarray:
    """Sample `horizon` indices from [0, n_pool) by concatenating
    ceil(horizon/block) random blocks of `block` consecutive indices."""
    n_blocks = (horizon + block - 1) // block       # ceil
    max_start = n_pool - block                       # ensure block fits
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block) for s in starts])
    return idx[:horizon]


def synthesize_future(
    rel: dict,
    last_close: float,
    last_ts_ms: int,
    horizon: int,
    block: int,
    seed: int,
) -> list[dict]:
    """Generate one synthetic future path of `horizon` 1h candles."""
    rng = np.random.default_rng(seed)
    idx = sample_block_indices(rng, rel["n"], horizon, block)

    r_o_s = rel["r_o"][idx]
    r_h_s = rel["r_h"][idx]
    r_l_s = rel["r_l"][idx]
    r_c_s = rel["r_c"][idx]

    log_close_prev = np.log(last_close)
    future = []
    for k in range(horizon):
        log_o = log_close_prev + r_o_s[k]
        log_h = log_o + r_h_s[k]
        log_l = log_o + r_l_s[k]
        log_c = log_o + r_c_s[k]
        future.append({
            "ts":    last_ts_ms + (k + 1) * _MS_PER_HOUR,
            "open":  float(np.exp(log_o)),
            "high":  float(np.exp(log_h)),
            "low":   float(np.exp(log_l)),
            "close": float(np.exp(log_c)),
        })
        log_close_prev = log_c
    return future


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n",       type=int, default=2000, help="number of simulated paths")
    p.add_argument("--horizon", type=int, default=720,  help="path length in 1h bars (default 720 = 1 month)")
    p.add_argument("--block",   type=int, default=24,   help="bootstrap block size (default 24 = 1 day)")
    p.add_argument("--ruin-pct", type=float, default=50.0, help="ruin threshold as %% of initial")
    p.add_argument("--seed-base", type=int, default=42)
    args = p.parse_args()

    if not WINNERS_PATH.exists():
        sys.exit("No results/winners.json. Run the sweep first: uv run autoresearch.py --tf 1h")
    winners = load_winners()
    if "1h" not in winners:
        sys.exit("No 1h winner in results/winners.json. Run: uv run autoresearch.py --tf 1h")
    cfg = winners["1h"]["cfg"]
    candles = load_candles(str(DATA / "BTC_1h.csv"))

    last_close = candles[-1]["close"]
    last_ts    = candles[-1]["ts"]
    initial    = cfg["initial_usd"]
    ruin_threshold = initial * (1.0 - args.ruin_pct / 100.0)

    print(f"Future projection: BTC 1h winner")
    print(f"  History pool: {len(candles)} candles  (last close = ${last_close:,.2f})")
    print(f"  N paths     : {args.n}")
    print(f"  Horizon     : {args.horizon} 1h bars  (= {args.horizon/24:.1f} days)")
    print(f"  Block size  : {args.block} bars  (= {args.block/24:.1f} day)")
    print(f"  Initial USD : ${initial:,.0f}")
    print(f"  Ruin level  : ${ruin_threshold:,.0f}  ({args.ruin_pct}% loss)")

    rel = precompute_relative_components(candles)

    returns   = np.empty(args.n)
    bnh       = np.empty(args.n)
    alphas    = np.empty(args.n)
    dds       = np.empty(args.n)
    mars      = np.empty(args.n)
    closed    = np.empty(args.n, dtype=int)
    finals    = np.empty(args.n)
    ruined    = np.zeros(args.n, dtype=bool)

    print(f"\nRunning {args.n} bootstrap paths sequentially …")
    t0 = time.time()
    for i in tqdm(range(args.n)):
        path = synthesize_future(rel, last_close, last_ts,
                                 args.horizon, args.block,
                                 seed=args.seed_base + i)
        bt = run_backtest(path, cfg)
        returns[i] = bt["total_return_pct"]
        bnh[i]     = bt["bnh_return_pct"]
        alphas[i]  = returns[i] - bnh[i]
        dds[i]     = bt["max_drawdown"]
        mars[i]    = returns[i] / max(dds[i], _DD_EPS)
        closed[i]  = bt["closed_batches"]
        finals[i]  = bt["final_value"]
        ruined[i]  = finals[i] <= ruin_threshold

    elapsed = time.time() - t0

    # ─── Report ────────────────────────────────────────────────────────────
    def pct(a, q): return float(np.percentile(a, q))

    stats = {
        "median_return":   pct(returns, 50),
        "p5_return":       pct(returns, 5),
        "p95_return":      pct(returns, 95),
        "median_bnh":      pct(bnh, 50),
        "p5_bnh":          pct(bnh, 5),
        "p95_bnh":         pct(bnh, 95),
        "median_alpha":    pct(alphas, 50),
        "p5_alpha":        pct(alphas, 5),
        "p95_alpha":       pct(alphas, 95),
        "median_max_dd":   pct(dds, 50),
        "p95_max_dd":      pct(dds, 95),
        "median_mar":      pct(mars, 50),
        "median_closed":   float(np.median(closed)),
        "prob_positive":   float((returns > 0).mean() * 100),
        "prob_beats_bnh":  float((alphas > 0).mean() * 100),
        "prob_ruin":       float(ruined.mean() * 100),
        "elapsed_seconds": elapsed,
    }

    print(f"\n{'═'*78}")
    print(f"  FUTURE PROJECTION — BTC 1h winner")
    print(f"  Forecast horizon: {args.horizon/24:.0f} days,  N={args.n} paths,  block={args.block}h")
    print(f"  ({elapsed:.0f}s elapsed)")
    print(f"{'═'*78}")
    print(f"  {'metric':28s}  {'p5':>10s}  {'median':>10s}  {'p95':>10s}")
    print(f"  {'-'*28}  {'-'*10}  {'-'*10}  {'-'*10}")
    print(f"  {'strategy return %':28s}  {stats['p5_return']:>+10.2f}  {stats['median_return']:>+10.2f}  {stats['p95_return']:>+10.2f}")
    print(f"  {'buy & hold %':28s}  {stats['p5_bnh']:>+10.2f}  {stats['median_bnh']:>+10.2f}  {stats['p95_bnh']:>+10.2f}")
    print(f"  {'alpha (strat − B&H) pp':28s}  {stats['p5_alpha']:>+10.2f}  {stats['median_alpha']:>+10.2f}  {stats['p95_alpha']:>+10.2f}")
    print(f"  {'max drawdown %':28s}  {'':>10s}  {stats['median_max_dd']:>10.2f}  {stats['p95_max_dd']:>10.2f}")
    print(f"  {'MAR (return/DD)':28s}  {'':>10s}  {stats['median_mar']:>10.3f}  {'':>10s}")
    print(f"  {'closed batches':28s}  {'':>10s}  {stats['median_closed']:>10.0f}  {'':>10s}")
    print(f"{'-'*78}")
    print(f"  Probability of POSITIVE return : {stats['prob_positive']:5.1f}%")
    print(f"  Probability of BEATING B&H      : {stats['prob_beats_bnh']:5.1f}%")
    print(f"  Probability of RUIN (−{args.ruin_pct:.0f}%)        : {stats['prob_ruin']:5.2f}%")
    print(f"{'═'*78}")

    out = {
        "config": {
            "preset":       "btc_1h_winner",
            "n_paths":      args.n,
            "horizon":      args.horizon,
            "block":        args.block,
            "ruin_pct":     args.ruin_pct,
            "seed_base":    args.seed_base,
            "history_n":    len(candles),
            "last_close":   last_close,
            "last_ts_ms":   last_ts,
            "cfg":          cfg,
        },
        "paths": {
            "return_pct": returns.tolist(),
            "bnh_pct":    bnh.tolist(),
            "alpha_pp":   alphas.tolist(),
            "max_dd":     dds.tolist(),
            "mar":        mars.tolist(),
            "closed":     closed.tolist(),
            "final_value": finals.tolist(),
            "ruined":     ruined.tolist(),
        },
        "statistics": stats,
    }

    label = f"{args.horizon // 720}m" if args.horizon % 720 == 0 else f"{args.horizon}bars"
    out_path = RESULTS / f"mc_future_1h_{label}.json"
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

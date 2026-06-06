"""Monte Carlo Permutation Test (MCPT) — in-sample, BTC 1h winner.

Tests the statistical significance of the observed +40.47 pp alpha by running
the same fixed strategy config on N permuted versions of the historical 1h
candle stream. The permutation preserves marginal log-return statistics
(mean, std, skew, kurtosis) while destroying temporal structure (momentum,
trends, support/resistance, autocorrelation).

Test statistics
───────────────
PRIMARY  : alpha = total_return_pct − bnh_return_pct
           (B&H is invariant under our permutation since first_open and
            Σ r_o + Σ r_c are preserved → alpha = strategy_return + const,
            so alpha p-value is the strict measure of path-dependent skill)

SECONDARY: MAR  = total_return_pct / max(max_drawdown, ε)
           (risk-adjusted return; tests whether equity-curve "smoothness"
            relative to return is structural or coincidental)

P-value (one-sided, right-tail):
    p = (# permutations with statistic >= real statistic) / N

H₀: strategy has no path-dependent edge → real statistic is one realization
    from the permutation distribution.
Reject H₀ if p < 0.05 (alpha better than 95 % of random permutations).

Usage:
    uv run mcpt_btc_1h.py            # N=2000 (default)
    uv run mcpt_btc_1h.py --n 100    # quick smoke run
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
from bar_permute import get_permutation
from autoresearch import load_winners, WINNERS_PATH


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

_DD_EPS = 1e-6   # floor for max_drawdown when computing MAR to avoid div/0


def compute_statistics(bt_result: dict) -> dict:
    """Extract alpha and MAR from a run_backtest result dict."""
    ret = bt_result["total_return_pct"]
    bnh = bt_result["bnh_return_pct"]
    dd  = bt_result["max_drawdown"]
    return {
        "return_pct": ret,
        "bnh_pct":    bnh,
        "alpha_pp":   ret - bnh,
        "max_dd":     dd,
        "mar":        ret / max(dd, _DD_EPS),
        "closed":     bt_result["closed_batches"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000, help="MCPT iterations (default 2000)")
    p.add_argument("--seed-base", type=int, default=42, help="base RNG seed")
    args = p.parse_args()

    # ─── Real backtest ──────────────────────────────────────────────────────
    if not WINNERS_PATH.exists():
        sys.exit("No results/winners.json. Run the sweep first: uv run autoresearch.py --tf 1h")
    winners = load_winners()
    if "1h" not in winners:
        sys.exit("No 1h winner in results/winners.json. Run: uv run autoresearch.py --tf 1h")
    cfg = winners["1h"]["cfg"]
    candles = load_candles(str(DATA / "BTC_1h.csv"))

    print(f"MCPT in-sample: BTC 1h winner, {len(candles)} candles, N={args.n}")
    print(f"Config: BQ={cfg['batch_quantity']}, AD={cfg['avg_down_pct']}%, "
          f"TP={cfg['take_profit_pct']}%, maxR={int(cfg['max_batch_quantity']/cfg['batch_quantity'])}, "
          f"maxO={cfg['max_open_batches']}")

    t0 = time.time()
    real_bt = run_backtest(candles, cfg)
    real = compute_statistics(real_bt)
    print(f"\nREAL: return={real['return_pct']:+.2f}%, B&H={real['bnh_pct']:+.2f}%, "
          f"alpha={real['alpha_pp']:+.2f}pp, DD={real['max_dd']:.2f}%, "
          f"MAR={real['mar']:.3f}, closed={real['closed']} "
          f"({time.time()-t0:.2f}s)")

    # ─── Permutation loop ──────────────────────────────────────────────────
    perm_alphas    = np.empty(args.n)
    perm_mars      = np.empty(args.n)
    perm_returns   = np.empty(args.n)
    perm_dds       = np.empty(args.n)
    perm_closed    = np.empty(args.n, dtype=int)
    bnh_observed   = np.empty(args.n)   # sanity check — should be ~constant

    alpha_better = 1   # start at 1 (the real observation itself counts)
    mar_better   = 1

    print(f"\nRunning {args.n} permutations sequentially …")
    t0 = time.time()
    for i in tqdm(range(args.n)):
        perm_candles = get_permutation(candles, seed=args.seed_base + i)
        bt = run_backtest(perm_candles, cfg)
        s = compute_statistics(bt)

        perm_alphas[i]  = s["alpha_pp"]
        perm_mars[i]    = s["mar"]
        perm_returns[i] = s["return_pct"]
        perm_dds[i]     = s["max_dd"]
        perm_closed[i]  = s["closed"]
        bnh_observed[i] = s["bnh_pct"]

        if s["alpha_pp"] >= real["alpha_pp"]:
            alpha_better += 1
        if s["mar"] >= real["mar"]:
            mar_better += 1

    elapsed = time.time() - t0

    # ─── P-values ──────────────────────────────────────────────────────────
    p_alpha = alpha_better / (args.n + 1)   # +1 for real observation in numerator-denominator
    p_mar   = mar_better   / (args.n + 1)

    bnh_max_diff = float(np.max(np.abs(bnh_observed - real["bnh_pct"])))

    # ─── Report ────────────────────────────────────────────────────────────
    print(f"\n{'═'*78}")
    print(f"  MCPT RESULTS — BTC 1h winner ({args.n} permutations, {elapsed:.0f}s)")
    print(f"{'═'*78}")
    print(f"  B&H invariance check: max |perm B&H − real B&H| = {bnh_max_diff:.6f} pp")
    print(f"  (should be ≈0 — confirms drift is preserved by permutation)\n")

    def pct(x): return float(np.percentile(perm_alphas if x == 'a' else perm_mars, [5, 50, 95]))

    print(f"  {'metric':18s}  {'REAL':>12s}  {'PERM p5':>12s}  {'PERM median':>12s}  {'PERM p95':>12s}  {'p-value':>10s}")
    print(f"  {'-'*18}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*10}")
    a5, a50, a95 = np.percentile(perm_alphas, [5, 50, 95])
    m5, m50, m95 = np.percentile(perm_mars,   [5, 50, 95])
    print(f"  {'alpha (pp)':18s}  {real['alpha_pp']:+12.2f}  {a5:+12.2f}  {a50:+12.2f}  {a95:+12.2f}  {p_alpha:>10.4f}")
    print(f"  {'MAR (ret/DD)':18s}  {real['mar']:>12.3f}  {m5:>12.3f}  {m50:>12.3f}  {m95:>12.3f}  {p_mar:>10.4f}")
    print()

    def verdict(p):
        if p < 0.01:  return "STRONG edge (p<0.01)"
        if p < 0.05:  return "edge present (p<0.05)"
        if p < 0.20:  return "weak/unclear edge"
        return "NO edge — alpha explainable by chance"

    print(f"  Primary  (alpha) verdict: {verdict(p_alpha)}")
    print(f"  Secondary (MAR)  verdict: {verdict(p_mar)}")
    print(f"{'═'*78}")

    # ─── Persist ───────────────────────────────────────────────────────────
    out = {
        "config": {
            "preset": "btc_1h_winner",
            "n_permutations": args.n,
            "seed_base": args.seed_base,
            "n_candles": len(candles),
            "cfg": cfg,
        },
        "real": real,
        "permutations": {
            "alpha_pp":  perm_alphas.tolist(),
            "mar":       perm_mars.tolist(),
            "return_pct": perm_returns.tolist(),
            "max_dd":     perm_dds.tolist(),
            "closed":     perm_closed.tolist(),
        },
        "statistics": {
            "p_alpha":     p_alpha,
            "p_mar":       p_mar,
            "alpha_p5":    float(a5),
            "alpha_p50":   float(a50),
            "alpha_p95":   float(a95),
            "mar_p5":      float(m5),
            "mar_p50":     float(m50),
            "mar_p95":     float(m95),
            "bnh_invariance_max_pp": bnh_max_diff,
            "alpha_better_count":    alpha_better,
            "mar_better_count":      mar_better,
            "elapsed_seconds":       elapsed,
        },
    }

    out_path = RESULTS / "mcpt_btc_1h.json"
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

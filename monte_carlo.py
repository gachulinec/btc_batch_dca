"""Monte Carlo simulation for cro_bot Batch DCA strategy.

Two complementary MC techniques on the closed-trade P&L list:

  1. SHUFFLE (no replacement) — reorder the same trades randomly, recompute
     equity curve. Total profit is invariant; tests robustness of the equity
     path (max DD, risk of ruin given trade ORDER).

  2. BOOTSTRAP (with replacement) — sample N trades from the closed-trade pool
     with replacement, recompute. Tests robustness of the RETURN DISTRIBUTION
     (what if some trades happened twice, others not at all).

Inspired by gaugau3000/mc_sim_fin methodology. Reports:
  - risk_of_ruin %  (iterations where equity drops below ruin threshold)
  - median final equity / median return %
  - median max drawdown
  - probability of positive return
  - 5th / 95th percentile of final equity (confidence interval)

Usage:
    uv run cro_bot/monte_carlo.py
"""

import argparse
import datetime
import json
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import load_candles, run_backtest


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


# ─── BTC winners from synchronised May 2025 → May 2026 autoresearch ──────────
# 52-week Monday-aligned window (2025-05-19 → 2026-05-18 UTC) on Binance BTCUSDT
# klines (Bitcoin price proxy), with 1D and 1W aggregated from the same 1h source.
BTC_WINNERS = {
    "btc_1h_winner": {
        "csv": "BTC_1h.csv",
        "cfg": {
            "initial_usd":            10000,
            "batch_quantity":         0.0005,
            "max_batch_quantity":     0.02,    # ratio 40
            "avg_down_pct":           3.0,
            "take_profit_pct":        0.5,
            "base_buy_cooldown_min":  60,
            "fee_pct":                0.0,
            "lot_size":               0.00001,
            "max_open_batches":       20,
        },
    },
    "btc_1d_winner": {
        "csv": "BTC_1d.csv",
        "cfg": {
            "initial_usd":            3000,
            "batch_quantity":         0.0002,
            "max_batch_quantity":     0.006,   # ratio 30
            "avg_down_pct":           10.0,
            "take_profit_pct":        3.0,
            "base_buy_cooldown_min":  1440,
            "fee_pct":                0.0,
            "lot_size":               0.00001,
            "max_open_batches":       20,
        },
    },
    "btc_1w_winner": {
        "csv": "BTC_1w.csv",
        "cfg": {
            "initial_usd":            1000,
            "batch_quantity":         0.002,
            "max_batch_quantity":     0.014,   # ratio 7
            "avg_down_pct":           15.0,
            "take_profit_pct":        1.0,
            "base_buy_cooldown_min":  10080,
            "fee_pct":                0.0,
            "lot_size":               0.00001,
            "max_open_batches":       1,
        },
    },
}


def filter_period(candles):
    # Monday-aligned 52-week window matching autoresearch_may2025.py
    s = int(datetime.datetime(2025, 5, 19, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    e = int(datetime.datetime(2026, 5, 18, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    return [c for c in candles if s <= c["ts"] <= e]


def extract_trades(name: str) -> dict:
    spec = BTC_WINNERS[name]
    candles = filter_period(load_candles(str(DATA / spec["csv"])))
    r = run_backtest(candles, spec["cfg"])
    pnls = np.array([t["profit_usd"] for t in r["closed_trades"]], dtype=float)
    return {
        "name": name,
        "cfg": spec["cfg"],
        "n_trades": len(pnls),
        "pnls": pnls,
        "actual_return_pct": r["total_return_pct"],
        "actual_max_dd": r["max_drawdown"],
        "actual_final": r["final_value"],
        "bnh_return_pct": r["bnh_return_pct"],
    }


# ─── Monte Carlo cores ───────────────────────────────────────────────────────

def _simulate_equity_path(pnls: np.ndarray, start: float, ruin: float):
    """Walk an equity curve through the given pnls; return (final_equity,
    max_dd_pct, ruined_bool)."""
    eq = start
    peak = start
    max_dd = 0.0
    ruined = False
    for p in pnls:
        eq += p
        if eq <= ruin:
            ruined = True
            return eq, max_dd, ruined
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0
        if dd > max_dd:
            max_dd = dd
    return eq, max_dd, ruined


def mc_shuffle(pnls: np.ndarray, start: float, ruin: float, n_iter: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    finals = np.empty(n_iter)
    dds = np.empty(n_iter)
    ruined = np.zeros(n_iter, dtype=bool)
    idx = np.arange(len(pnls))
    for i in range(n_iter):
        rng.shuffle(idx)
        f, d, r = _simulate_equity_path(pnls[idx], start, ruin)
        finals[i] = f
        dds[i] = d
        ruined[i] = r
    return finals, dds, ruined


def mc_bootstrap(pnls: np.ndarray, start: float, ruin: float, n_iter: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    finals = np.empty(n_iter)
    dds = np.empty(n_iter)
    ruined = np.zeros(n_iter, dtype=bool)
    n = len(pnls)
    for i in range(n_iter):
        sample = pnls[rng.integers(0, n, size=n)]
        f, d, r = _simulate_equity_path(sample, start, ruin)
        finals[i] = f
        dds[i] = d
        ruined[i] = r
    return finals, dds, ruined


# ─── Reporting ───────────────────────────────────────────────────────────────

def summarize(label: str, finals, dds, ruined, start: float, actual_final: float, actual_dd: float):
    finals = np.asarray(finals)
    dds = np.asarray(dds)
    rets = (finals - start) / start * 100.0
    return {
        "label": label,
        "n": len(finals),
        "median_final": float(np.median(finals)),
        "median_return_pct": float(np.median(rets)),
        "p5_return_pct": float(np.percentile(rets, 5)),
        "p95_return_pct": float(np.percentile(rets, 95)),
        "median_max_dd": float(np.median(dds)),
        "p95_max_dd": float(np.percentile(dds, 95)),
        "prob_positive": float((finals > start).mean() * 100),
        "risk_of_ruin": float(ruined.mean() * 100),
        "actual_return_pct": (actual_final - start) / start * 100,
        "actual_max_dd": actual_dd,
        "actual_percentile": float((finals < actual_final).mean() * 100),
    }


def print_summary(name: str, info: dict, shuffle_stats: dict, bootstrap_stats: dict):
    print(f"\n{'═'*78}")
    print(f"  {name}  ({info['n_trades']} closed trades, start ${info['cfg']['initial_usd']})")
    print(f"  cfg: BQ={info['cfg']['batch_quantity']}, AD={info['cfg']['avg_down_pct']}%, "
          f"TP={info['cfg']['take_profit_pct']}%, maxO={info['cfg']['max_open_batches']}")
    print(f"  Actual: return={info['actual_return_pct']:+.2f}%, "
          f"DD={info['actual_max_dd']:.2f}%, B&H={info['bnh_return_pct']:+.2f}%")
    print(f"{'─'*78}")
    print(f"  {'metric':28s}  {'SHUFFLE':>20s}    {'BOOTSTRAP':>20s}")
    print(f"  {'-'*28}  {'-'*20}    {'-'*20}")

    def row(metric, s_val, b_val, fmt):
        sv = fmt.format(s_val) if not isinstance(s_val, str) else s_val
        bv = fmt.format(b_val) if not isinstance(b_val, str) else b_val
        print(f"  {metric:28s}  {sv:>20s}    {bv:>20s}")

    row("median return %",   shuffle_stats["median_return_pct"], bootstrap_stats["median_return_pct"], "{:+.2f}%")
    row("median max DD",     shuffle_stats["median_max_dd"],     bootstrap_stats["median_max_dd"],     "{:.2f}%")
    row("5th percentile ret%", shuffle_stats["p5_return_pct"],   bootstrap_stats["p5_return_pct"],     "{:+.2f}%")
    row("95th percentile ret%", shuffle_stats["p95_return_pct"], bootstrap_stats["p95_return_pct"],    "{:+.2f}%")
    row("prob positive %",   shuffle_stats["prob_positive"],     bootstrap_stats["prob_positive"],     "{:.1f}%")
    row("risk of ruin %",    shuffle_stats["risk_of_ruin"],      bootstrap_stats["risk_of_ruin"],      "{:.2f}%")
    row("actual at percentile", shuffle_stats["actual_percentile"], bootstrap_stats["actual_percentile"], "{:.1f}%")
    print(f"{'═'*78}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000, help="MC iterations")
    p.add_argument("--ruin-pct", type=float, default=50.0,
                   help="ruin threshold as %% of initial (default 50%% = blown half)")
    args = p.parse_args()

    print(f"Monte Carlo on BTC May 2025 → May 2026 winners")
    print(f"Iterations: {args.n:,}   Ruin threshold: {args.ruin_pct}% of initial")

    full_results = {}
    for name in BTC_WINNERS:
        info = extract_trades(name)
        start = info["cfg"]["initial_usd"]
        ruin = start * (1.0 - args.ruin_pct / 100.0)
        actual_final = info["actual_final"]

        t0 = time.time()
        sf_finals, sf_dds, sf_ruin = mc_shuffle(info["pnls"], start, ruin, args.n)
        bs_finals, bs_dds, bs_ruin = mc_bootstrap(info["pnls"], start, ruin, args.n)
        t1 = time.time()

        sf_stats = summarize("shuffle", sf_finals, sf_dds, sf_ruin, start, actual_final, info["actual_max_dd"])
        bs_stats = summarize("bootstrap", bs_finals, bs_dds, bs_ruin, start, actual_final, info["actual_max_dd"])
        print_summary(name, info, sf_stats, bs_stats)
        print(f"  (computed in {t1-t0:.1f}s)\n")

        full_results[name] = {
            "info": {k: v for k, v in info.items() if k != "pnls"},
            "shuffle": sf_stats,
            "bootstrap": bs_stats,
        }

    out = RESULTS / "monte_carlo_btc.json"
    with out.open("w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()

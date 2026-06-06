"""Monte Carlo simulation for the Batch DCA strategy.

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

The winning configurations are read from results/winners.json (produced by the
autoresearch sweep) and run on the whole downloaded CSV — no hardcoded configs
or date window, so the analysis follows whatever data download_btc.py fetched.

Usage:
    uv run monte_carlo.py            # needs results/winners.json (run autoresearch first)
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import load_candles, run_backtest
from autoresearch import load_winners, WINNERS_PATH


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TF_CSV = {"1h": "BTC_1h.csv", "1d": "BTC_1d.csv", "1w": "BTC_1w.csv"}


def extract_trades(tf: str, cfg: dict) -> dict:
    """Run the winner cfg on the whole CSV for `tf` and return its closed-trade
    P&L list plus actuals."""
    candles = load_candles(str(DATA / TF_CSV[tf]))
    r = run_backtest(candles, cfg)
    pnls = np.array([t["profit_usd"] for t in r["closed_trades"]], dtype=float)
    return {
        "name": f"btc_{tf}_winner",
        "tf": tf,
        "cfg": cfg,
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


# ─── Runner ──────────────────────────────────────────────────────────────────

def run_all(n: int = 10000, ruin_pct: float = 50.0) -> dict:
    """Run shuffle + bootstrap MC on every winner in results/winners.json and
    write results/monte_carlo_btc.json. Returns the full results dict."""
    if not WINNERS_PATH.exists():
        sys.exit(f"No winners file at {WINNERS_PATH}. Run the sweep first:\n"
                 f"    uv run autoresearch.py --tf all\n"
                 f"or run the whole pipeline:  uv run pipeline.py")
    winners = load_winners()

    print(f"Monte Carlo on autoresearch winners ({', '.join(winners)})")
    print(f"Iterations: {n:,}   Ruin threshold: {ruin_pct}% of initial")

    full_results = {}
    for tf, entry in winners.items():
        cfg = entry["cfg"]
        info = extract_trades(tf, cfg)
        if info["n_trades"] == 0:
            print(f"\n  {info['name']}: 0 closed trades on this window — skipping MC.")
            continue
        start = cfg["initial_usd"]
        ruin = start * (1.0 - ruin_pct / 100.0)
        actual_final = info["actual_final"]

        t0 = time.time()
        sf_finals, sf_dds, sf_ruin = mc_shuffle(info["pnls"], start, ruin, n)
        bs_finals, bs_dds, bs_ruin = mc_bootstrap(info["pnls"], start, ruin, n)
        t1 = time.time()

        sf_stats = summarize("shuffle", sf_finals, sf_dds, sf_ruin, start, actual_final, info["actual_max_dd"])
        bs_stats = summarize("bootstrap", bs_finals, bs_dds, bs_ruin, start, actual_final, info["actual_max_dd"])
        print_summary(info["name"], info, sf_stats, bs_stats)
        print(f"  (computed in {t1-t0:.1f}s)\n")

        full_results[info["name"]] = {
            "info": {k: v for k, v in info.items() if k != "pnls"},
            "shuffle": sf_stats,
            "bootstrap": bs_stats,
        }

    out = RESULTS / "monte_carlo_btc.json"
    with out.open("w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"Saved -> {out}")
    return full_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10000, help="MC iterations")
    p.add_argument("--ruin-pct", type=float, default=50.0,
                   help="ruin threshold as %% of initial (default 50%% = blown half)")
    args = p.parse_args()
    run_all(n=args.n, ruin_pct=args.ruin_pct)


if __name__ == "__main__":
    main()

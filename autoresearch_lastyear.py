"""Autoresearch focused on the bear-leg year May 2025 → May 2026.

Goal: find the config that delivers the highest absolute return on this
specific period (BTC went -17.95 %). The previous full-period winner is
underwater on this slice — we want to know what would have worked.
"""

import datetime
import itertools
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import load_candles, run_backtest


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


GRID = {
    "initial_usd":          [1000, 2000, 3000, 5000, 10000],
    "batch_quantity":       [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002],
    "avg_down_pct":         [1, 2, 3, 5, 7, 10, 15],
    "take_profit_pct":      [0.5, 1, 2, 3, 5, 7, 10],
    "max_batch_ratio":      [5, 10, 20, 40],
    "max_open_batches":     [1, 3, 5, 10, 20],
}


def filter_dates(candles, start, end):
    s = int(datetime.datetime(*start, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    e = int(datetime.datetime(*end, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    return [c for c in candles if s <= c["ts"] <= e]


def iter_combos():
    keys = list(GRID.keys())
    for vals in itertools.product(*[GRID[k] for k in keys]):
        yield dict(zip(keys, vals))


def build_cfg(combo: dict, timeframe: str, fee: float) -> dict:
    cooldown = {"1h": 60, "1d": 1440, "1w": 10080}[timeframe]
    return {
        "initial_usd":           combo["initial_usd"],
        "batch_quantity":        combo["batch_quantity"],
        "max_batch_quantity":    combo["batch_quantity"] * combo["max_batch_ratio"],
        "avg_down_pct":          combo["avg_down_pct"],
        "take_profit_pct":       combo["take_profit_pct"],
        "base_buy_cooldown_min": cooldown,
        "fee_pct":               fee,
        "lot_size":              0.00001,
        "max_open_batches":      combo["max_open_batches"],
    }


def run_sweep(tf: str, fee: float):
    csv = DATA / f"BTC_{tf}.csv"
    all_candles = load_candles(str(csv))
    candles = filter_dates(all_candles, (2025, 5, 1), (2026, 5, 16))
    btc_pct = (candles[-1]["close"] / candles[0]["close"] - 1) * 100

    print(f"\n=== {tf.upper()} | May 2025 → May 2026 | {len(candles)} candles | BTC {btc_pct:+.2f}% ===")
    combos = list(iter_combos())
    print(f"Combos: {len(combos)}  fee_pct={fee}")

    results = []
    t0 = time.time()
    last_print = t0
    for i, combo in enumerate(combos):
        cfg = build_cfg(combo, tf, fee)
        try:
            r = run_backtest(candles, cfg)
        except Exception:
            continue
        alpha = r["total_return_pct"] - r["bnh_return_pct"]
        results.append({
            "combo": combo, "return_pct": r["total_return_pct"],
            "alpha": alpha, "max_dd": r["max_drawdown"],
            "open_at_end": r["open_batches"], "tp_sells": r["tp_sells"],
            "max_cap_pct": r["max_capital_pct"], "bnh": r["bnh_return_pct"],
        })
        now = time.time()
        if now - last_print > 5:
            pct = (i + 1) / len(combos) * 100
            eta = (now - t0) / (i + 1) * (len(combos) - i - 1)
            print(f"  {i+1}/{len(combos)} ({pct:.1f}%)  elapsed={now-t0:.0f}s eta={eta:.0f}s")
            last_print = now
    print(f"Done in {time.time()-t0:.0f}s")
    return results, btc_pct


def print_top(results, by="return_pct", n=30, fee=None):
    bnh = results[0]["bnh"] if results else 0
    print(f"\nB&H reference: {bnh:+.2f}%   |   Sorted by {by}")
    print(f"{'#':>3}  {'ret%':>8s}  {'alpha':>7s}  {'DD%':>5s}  {'cap%':>5s}  "
          f"{'open':>4s}  {'TPs':>4s}  {'iUSD':>5s}  {'BQ':>8s}  {'maxR':>4s}  "
          f"{'AD':>3s}  {'TP':>4s}  {'maxO':>4s}")
    print("-" * 110)
    sorted_r = sorted(results, key=lambda r: r[by], reverse=True)
    for i, r in enumerate(sorted_r[:n]):
        c = r["combo"]
        print(f"{i+1:>3}  {r['return_pct']:>+8.2f}  {r['alpha']:>+7.2f}  "
              f"{r['max_dd']:>5.1f}  {r['max_cap_pct']:>5.1f}  "
              f"{r['open_at_end']:>4d}  {r['tp_sells']:>4d}  "
              f"{c['initial_usd']:>5d}  {c['batch_quantity']:>8.5f}  "
              f"{c['max_batch_ratio']:>4d}  {c['avg_down_pct']:>3g}  "
              f"{c['take_profit_pct']:>4g}  {c['max_open_batches']:>4d}")
    return sorted_r


def main():
    # Pure strategy mode (fee=0, no dust) — matches colleague's methodology
    results_1d, _ = run_sweep("1d", 0.0)
    out = RESULTS / "autoresearch_lastyear_1d.json"
    with out.open("w") as f:
        json.dump(results_1d, f, indent=2)
    print(f"Saved -> {out}")

    sorted_r = print_top(results_1d, by="return_pct", n=30)

    # also show top alpha (= configs that beat B&H the most)
    print("\n\n=== Sorted by alpha (beat B&H most) ===")
    print_top(results_1d, by="alpha", n=15)


if __name__ == "__main__":
    main()

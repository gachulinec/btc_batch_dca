"""Autoresearch for May 2025 → May 2026 on 1h, 1D, 1W (synchronised 52-week window).

Pure strategy mode (fee=0, no dust) — matches colleague's methodology.
Uses the full grid (164640 combos) across all three timeframes with an
identical Monday-aligned entry/exit window (2025-05-19 → 2026-05-18 UTC)
so the weekly buckets snap to the same calendar moments as the hourly and
daily series and the B&H benchmark is identical across all three.
"""

import argparse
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


# Full grid (same as autoresearch.py)
GRID = {
    "initial_usd":          [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
    "batch_quantity":       [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002],
    "avg_down_pct":         [1, 2, 3, 5, 7, 10, 15],
    "take_profit_pct":      [0.5, 1, 2, 3, 5, 7, 10],
    "max_batch_ratio":      [5, 7, 10, 15, 20, 30, 40],
    "max_open_batches":     [1, 2, 3, 5, 7, 10, 15, 20],
}

COOLDOWN_PER_TF_MIN = {"1h": 60, "1d": 1440, "1w": 10080}
TIMEFRAME_CSV = {
    "1h": DATA / "BTC_1h.csv",
    "1d": DATA / "BTC_1d.csv",
    "1w": DATA / "BTC_1w.csv",
}

# Synchronised 52-week window — entry/exit aligned to Monday 00:00 UTC so
# the weekly buckets snap exactly to the same calendar moments as 1h/1D.
PERIOD_START = (2025, 5, 19)   # Monday
PERIOD_END   = (2026, 5, 18)   # Monday (start of week 53 = end of week 52)


def filter_dates(candles, start, end):
    s = int(datetime.datetime(*start, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    e = int(datetime.datetime(*end, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    return [c for c in candles if s <= c["ts"] <= e]


def iter_combos():
    keys = list(GRID.keys())
    for vals in itertools.product(*[GRID[k] for k in keys]):
        yield dict(zip(keys, vals))


def build_cfg(combo, timeframe):
    return {
        "initial_usd":           combo["initial_usd"],
        "batch_quantity":        combo["batch_quantity"],
        "max_batch_quantity":    combo["batch_quantity"] * combo["max_batch_ratio"],
        "avg_down_pct":          combo["avg_down_pct"],
        "take_profit_pct":       combo["take_profit_pct"],
        "base_buy_cooldown_min": COOLDOWN_PER_TF_MIN[timeframe],
        "fee_pct":               0.0,
        "lot_size":              0.00001,
        "max_open_batches":      combo["max_open_batches"],
    }


def run_sweep(tf):
    all_candles = load_candles(str(TIMEFRAME_CSV[tf]))
    candles = filter_dates(all_candles, PERIOD_START, PERIOD_END)
    first = datetime.datetime.fromtimestamp(candles[0]["ts"]/1000, tz=datetime.timezone.utc)
    last  = datetime.datetime.fromtimestamp(candles[-1]["ts"]/1000, tz=datetime.timezone.utc)
    btc_pct = (candles[-1]["close"] / candles[0]["close"] - 1) * 100
    print(f"\n=== TF={tf} | {first.date()} → {last.date()} | "
          f"{len(candles)} candles | BTC {btc_pct:+.2f}% ===")

    combos = list(iter_combos())
    print(f"Combos: {len(combos):,}")

    results = []
    t0 = time.time()
    last_print = t0
    for i, combo in enumerate(combos):
        cfg = build_cfg(combo, tf)
        try:
            r = run_backtest(candles, cfg)
        except Exception:
            continue
        results.append({
            "combo": combo,
            "return_pct": r["total_return_pct"],
            "alpha": r["total_return_pct"] - r["bnh_return_pct"],
            "max_dd": r["max_drawdown"],
            "open_at_end": r["open_batches"],
            "tp_sells": r["tp_sells"],
            "max_cap_pct": r["max_capital_pct"],
            "bnh": r["bnh_return_pct"],
        })
        now = time.time()
        if now - last_print > 10:
            pct = (i + 1) / len(combos) * 100
            eta = (now - t0) / (i + 1) * (len(combos) - i - 1)
            print(f"  {i+1:,}/{len(combos):,} ({pct:.1f}%)  "
                  f"elapsed={now-t0:.0f}s  eta={eta:.0f}s")
            last_print = now
    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s ({elapsed/len(combos)*1000:.2f} ms/combo)")

    out = RESULTS / f"autoresearch_may2025_{tf}.json"
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out}")

    return results


def print_top(results, tf, by="return_pct", n=30):
    bnh = results[0]["bnh"] if results else 0
    print(f"\n┌─── TF = {tf.upper()}  |  B&H = {bnh:+.2f}%  |  sorted by {by} ───┐")
    print(f"{'#':>3}  {'ret%':>8}  {'alpha':>7}  {'DD%':>5}  {'cap%':>5}  "
          f"{'open':>4}  {'TPs':>5}  {'iUSD':>6}  {'BQ':>8}  {'maxR':>4}  "
          f"{'AD':>3}  {'TP':>4}  {'maxO':>4}")
    print("-" * 110)
    sorted_r = sorted(results, key=lambda r: r[by], reverse=True)
    for i, r in enumerate(sorted_r[:n]):
        c = r["combo"]
        print(f"{i+1:>3}  {r['return_pct']:>+8.2f}  {r['alpha']:>+7.2f}  "
              f"{r['max_dd']:>5.1f}  {r['max_cap_pct']:>5.1f}  "
              f"{r['open_at_end']:>4d}  {r['tp_sells']:>5d}  "
              f"{c['initial_usd']:>6d}  {c['batch_quantity']:>8.5f}  "
              f"{c['max_batch_ratio']:>4d}  {c['avg_down_pct']:>3g}  "
              f"{c['take_profit_pct']:>4g}  {c['max_open_batches']:>4d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tf", choices=["1h", "1d", "1w", "all"], default="all")
    p.add_argument("--top-n", type=int, default=30)
    args = p.parse_args()

    tfs = ["1h", "1d", "1w"] if args.tf == "all" else [args.tf]
    all_results = {}
    for tf in tfs:
        all_results[tf] = run_sweep(tf)
        print_top(all_results[tf], tf, by="return_pct", n=args.top_n)


if __name__ == "__main__":
    main()

"""Run all 9 BTC backtests (3 presets × 3 timeframes) and write JSON + table."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import BTC_PRESETS, build_cfg, load_candles, run_backtest


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

TIMEFRAMES = {
    "1h": DATA / "BTC_1h.csv",
    "1d": DATA / "BTC_1d.csv",
    "1w": DATA / "BTC_1w.csv",
}


def main():
    all_results = []
    for tf, csv_path in TIMEFRAMES.items():
        candles = load_candles(str(csv_path))
        print(f"\n=== {tf}: {len(candles)} candles from {csv_path.name} ===")
        for preset in BTC_PRESETS:
            cfg = build_cfg(preset, tf)
            r = run_backtest(candles, cfg)
            r["preset"] = preset
            r["timeframe"] = tf
            all_results.append(r)
            print(
                f"  {preset:20s}  return={r['total_return_pct']:+7.2f}%  "
                f"DD={r['max_drawdown']:5.1f}%  "
                f"trades={r['tp_sells']:4d}/{r['base_buys']:4d}+{r['avg_down_buys']:5d}AD  "
                f"open={r['open_batches']:2d}  "
                f"B&H={r['bnh_return_pct']:+6.1f}%"
            )

    # Save full results as JSON (without cfg duplication noise).
    out_path = RESULTS / "btc_grid.json"
    serializable = []
    for r in all_results:
        rr = {k: v for k, v in r.items() if k != "cfg"}
        rr["cfg"] = {k: v for k, v in r["cfg"].items()}
        serializable.append(rr)
    with out_path.open("w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved -> {out_path}")

    # Compact comparison table.
    print(f"\n{'='*100}")
    print(f"{'preset':22s}  {'tf':3s}  {'return%':>8s}  {'B&H%':>7s}  "
          f"{'alpha%':>7s}  {'DD%':>6s}  {'fees':>7s}  {'TPs':>5s}  {'open':>4s}")
    print("-" * 100)
    for r in all_results:
        alpha = r["total_return_pct"] - r["bnh_return_pct"]
        print(f"{r['preset']:22s}  {r['timeframe']:3s}  "
              f"{r['total_return_pct']:>+8.2f}  {r['bnh_return_pct']:>+7.2f}  "
              f"{alpha:>+7.2f}  {r['max_drawdown']:>6.1f}  "
              f"{r['total_fees_usd']:>7.2f}  {r['tp_sells']:>5d}  {r['open_batches']:>4d}")
    print("=" * 100)


if __name__ == "__main__":
    main()

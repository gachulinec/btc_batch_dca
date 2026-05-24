"""Re-run top 50 configs from each TF sweep with fee_pct=0 (no dust artifact).
Compare with original results to quantify dust inflation."""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from backtest import load_candles, run_backtest

HERE = pathlib.Path(__file__).parent
RESULTS = HERE / "results"
DATA = HERE / "data"

TFS = {
    "1h": {"csv": DATA / "BTC_1h.csv", "cooldown_min": 60},
    "1d": {"csv": DATA / "BTC_1d.csv", "cooldown_min": 1440},
    "1w": {"csv": DATA / "BTC_1w.csv", "cooldown_min": 10080},
}


def rerun_with_no_fees(combo: dict, tf: str, candles: list) -> dict:
    cfg = {
        "initial_usd": combo["initial_usd"],
        "batch_quantity": combo["batch_quantity"],
        "max_batch_quantity": combo["batch_quantity"] * combo["max_batch_ratio"],
        "avg_down_pct": combo["avg_down_pct"],
        "take_profit_pct": combo["take_profit_pct"],
        "base_buy_cooldown_min": TFS[tf]["cooldown_min"],
        "fee_pct": 0.0,
        "lot_size": 0.00001,
        "max_open_batches": combo["max_open_batches"],
    }
    return run_backtest(candles, cfg)


def process_tf(tf: str):
    full_path = RESULTS / f"autoresearch_{tf}_full.json"
    data = json.load(full_path.open())
    valid = [r for r in data if "error" not in r and r.get("score") is not None]
    # sort by composite score (descending)
    valid.sort(key=lambda r: r["score"], reverse=True)
    top50 = valid[:50]

    candles = load_candles(str(TFS[tf]["csv"]))

    comparison = []
    for orig_rank, orig in enumerate(top50, 1):
        combo = {k: v for k, v in orig["combo"].items() if not k.startswith("__")}
        new = rerun_with_no_fees(combo, tf, candles)
        comparison.append({
            "orig_rank": orig_rank,
            "combo": combo,
            "orig_return": orig["return_pct"],
            "orig_alpha": orig["alpha_pct"],
            "orig_open_at_end": orig["open_at_end"],
            "new_return": new["total_return_pct"],
            "new_alpha": new["total_return_pct"] - new["bnh_return_pct"],
            "new_dd": new["max_drawdown"],
            "new_open_at_end": new["open_batches"],
            "new_tp_sells": new["tp_sells"],
            "diff": new["total_return_pct"] - orig["return_pct"],
            "bnh": new["bnh_return_pct"],
        })

    return comparison


def main():
    results = {}
    for tf in TFS:
        print(f"\nRe-running top 50 of {tf} with fee_pct=0 ...")
        results[tf] = process_tf(tf)
        # save snapshot
        snap = RESULTS / f"verify_top50_{tf}_no_fees.json"
        with snap.open("w") as f:
            json.dump(results[tf], f, indent=2)
        print(f"  -> {snap}")

    # Print comparison table
    for tf, rows in results.items():
        print(f"\n{'='*120}")
        print(f"TF = {tf.upper()}  — re-run top 50 with fee_pct=0")
        print(f"{'='*120}")
        # re-rank by new return
        new_ranked = sorted(enumerate(rows, 1), key=lambda kv: kv[1]["new_return"], reverse=True)
        bnh = rows[0]["bnh"]
        print(f"B&H return on {tf}: {bnh:+.2f} %")
        print()
        print(f"{'orig_rank':>9}  {'new_rank':>8}  {'orig_ret':>9}  {'new_ret':>9}  "
              f"{'diff':>7}  {'new_alpha':>9}  {'iUSD':>5}  {'BQ':>8}  "
              f"{'maxR':>4}  {'AD':>3}  {'TP':>4}  {'maxO':>4}")
        print('-' * 110)
        for new_rank_idx, (orig_idx, row) in enumerate(new_ranked[:30], 1):
            c = row["combo"]
            print(f"{row['orig_rank']:>9}  {new_rank_idx:>8}  {row['orig_return']:>+9.2f}  "
                  f"{row['new_return']:>+9.2f}  {row['diff']:>+7.2f}  {row['new_alpha']:>+9.2f}  "
                  f"{c['initial_usd']:>5}  {c['batch_quantity']:>8.5f}  "
                  f"{c['max_batch_ratio']:>4}  {c['avg_down_pct']:>3g}  "
                  f"{c['take_profit_pct']:>4g}  {c['max_open_batches']:>4d}")

    # Summary stats
    print(f"\n{'='*60}")
    print("SUMMARY — dust artifact size by TF (top 50 stats)")
    print(f"{'='*60}")
    for tf, rows in results.items():
        diffs = [r["diff"] for r in rows]
        new_returns = [r["new_return"] for r in rows]
        beats_bnh = sum(1 for r in rows if r["new_alpha"] > 0)
        print(f"{tf}: avg diff = {sum(diffs)/len(diffs):+.2f} pp, "
              f"min diff = {min(diffs):+.2f}, max diff = {max(diffs):+.2f}, "
              f"best new return = {max(new_returns):+.2f}, "
              f"configs beating B&H = {beats_bnh}/50")


if __name__ == "__main__":
    main()

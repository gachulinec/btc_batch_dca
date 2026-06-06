"""
Autoresearch parameter sweep for cro_bot BTC strategy.

Sweeps the 6-D parameter space, scores each combination, ranks results, and
writes the top-N table to disk. Optionally validates the top 5 on other
timeframes.

In-sample optimization on full dataset — acknowledged curve-fit risk
(per user request, no walk-forward).

Usage:
    uv run cro_bot/autoresearch.py                       # 1D grid only
    uv run cro_bot/autoresearch.py --validate-cross-tf   # + 1h/1w validation of top 5
"""

import argparse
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
WINNERS_PATH = RESULTS / "winners.json"

TIMEFRAME_CSV = {
    "1h": DATA / "BTC_1h.csv",
    "1d": DATA / "BTC_1d.csv",
    "1w": DATA / "BTC_1w.csv",
}

# Cooldown fixed per TF (= 1 candle worth) to keep the sweep dimensionality manageable.
COOLDOWN_PER_TF_MIN = {"1h": 60, "1d": 1440, "1w": 10080}

# ─── parameter grid ──────────────────────────────────────────────────────────

GRID = {
    "initial_usd":          [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
    "batch_quantity":       [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002],
    "avg_down_pct":         [1, 2, 3, 5, 7, 10, 15],
    "take_profit_pct":      [0.5, 1, 2, 3, 5, 7, 10],
    "max_batch_ratio":      [5, 7, 10, 15, 20, 30, 40],   # max_batch = batch_quantity × this
    "max_open_batches":     [1, 2, 3, 5, 7, 10, 15, 20],
}


def iter_combos():
    keys = list(GRID.keys())
    for vals in itertools.product(*[GRID[k] for k in keys]):
        yield dict(zip(keys, vals))


def build_cfg(combo: dict, timeframe: str) -> dict:
    return {
        "initial_usd":            combo["initial_usd"],
        "batch_quantity":         combo["batch_quantity"],
        "max_batch_quantity":     combo["batch_quantity"] * combo["max_batch_ratio"],
        "avg_down_pct":           combo["avg_down_pct"],
        "take_profit_pct":        combo["take_profit_pct"],
        "base_buy_cooldown_min":  COOLDOWN_PER_TF_MIN[timeframe],
        "fee_pct":                0.0,             # pure strategy mode (no fees, no dust)
        "lot_size":               0.00001,
        "max_open_batches":       combo["max_open_batches"],
    }


def winner_entry(results: list, timeframe: str) -> dict:
    """Best config by total return (matches the per-TF 'best return' winner
    selection) as a JSON-serialisable entry: full run_backtest cfg + metrics."""
    w = max(results, key=lambda r: r["return_pct"])
    return {
        "cfg": build_cfg(w["combo"], timeframe),
        "in_sample": {
            "return_pct": w["return_pct"],
            "alpha": w["alpha_pct"],
            "max_dd": w["max_dd"],
            "bnh": w["bnh_pct"],
            "tp_sells": w["tp_sells"],
        },
    }


def load_winners(path: pathlib.Path = WINNERS_PATH) -> dict:
    """Load results/winners.json (tf -> {cfg, in_sample}) produced by the sweep."""
    with open(path) as f:
        return json.load(f)


# ─── scoring ─────────────────────────────────────────────────────────────────

def score(result: dict) -> float:
    """Composite score: return - 0.3*DD - zombie_penalty + alpha_bonus.
    Higher is better."""
    ret = result["total_return_pct"]
    dd = result["max_drawdown"]
    open_n = result["open_batches"]
    max_open = result["cfg"]["max_open_batches"]
    alpha = ret - result["bnh_return_pct"]

    zombie_pct = open_n / max_open
    zombie_penalty = 50.0 * zombie_pct
    alpha_bonus = 0.5 * alpha

    return ret - 0.3 * dd - zombie_penalty + alpha_bonus


# ─── phase 1: coarse grid ────────────────────────────────────────────────────

def phase1(timeframe: str = "1d"):
    candles = load_candles(str(TIMEFRAME_CSV[timeframe]))
    combos = list(iter_combos())
    print(f"Phase 1: {len(combos)} combos on {timeframe} ({len(candles)} candles)")

    results = []
    t0 = time.time()
    last_print = t0
    for i, combo in enumerate(combos):
        cfg = build_cfg(combo, timeframe)
        try:
            r = run_backtest(candles, cfg)
        except Exception as e:
            results.append({"combo": combo, "error": str(e), "score": float("-inf")})
            continue
        s = score(r)
        results.append({
            "combo": combo,
            "score": s,
            "return_pct": r["total_return_pct"],
            "bnh_pct": r["bnh_return_pct"],
            "alpha_pct": r["total_return_pct"] - r["bnh_return_pct"],
            "max_dd": r["max_drawdown"],
            "max_cap_pct": r["max_capital_pct"],
            "base_buys": r["base_buys"],
            "ad_buys": r["avg_down_buys"],
            "tp_sells": r["tp_sells"],
            "open_at_end": r["open_batches"],
            "fees_usd": r["total_fees_usd"],
        })
        now = time.time()
        if now - last_print > 5:
            pct = (i + 1) / len(combos) * 100
            eta = (now - t0) / (i + 1) * (len(combos) - i - 1)
            print(f"  {i+1:5d}/{len(combos)} ({pct:5.1f}%)  elapsed={now-t0:.0f}s  eta={eta:.0f}s")
            last_print = now

    elapsed = time.time() - t0
    print(f"Phase 1 done in {elapsed:.0f}s ({elapsed/len(combos)*1000:.1f} ms/combo)")

    # Rank
    valid = [r for r in results if r["score"] != float("-inf")]
    valid.sort(key=lambda r: r["score"], reverse=True)

    # Save full results
    out = RESULTS / f"autoresearch_{timeframe}_full.json"
    with out.open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full results -> {out}")

    return valid


def print_top(results: list, n: int = 20):
    print(f"\n{'═'*120}")
    print(f"TOP {n}  (sorted by composite score)")
    print(f"{'─'*120}")
    print(f"{'#':>3}  {'score':>7}  {'ret%':>7}  {'B&H%':>6}  {'alpha':>7}  "
          f"{'DD%':>5}  {'cap%':>5}  {'open':>4}  "
          f"{'iUSD':>5}  {'BQ':>8}  {'maxR':>4}  {'AD%':>4}  {'TP%':>5}  {'maxO':>4}")
    print(f"{'─'*120}")
    for i, r in enumerate(results[:n]):
        c = r["combo"]
        print(
            f"{i+1:>3}  {r['score']:>+7.2f}  {r['return_pct']:>+7.2f}  "
            f"{r['bnh_pct']:>+6.1f}  {r['alpha_pct']:>+7.2f}  "
            f"{r['max_dd']:>5.1f}  {r['max_cap_pct']:>5.1f}  {r['open_at_end']:>4d}  "
            f"{c['initial_usd']:>5d}  {c['batch_quantity']:>8.5f}  "
            f"{c['max_batch_ratio']:>4d}  {c['avg_down_pct']:>4g}  "
            f"{c['take_profit_pct']:>5g}  {c['max_open_batches']:>4d}"
        )
    print(f"{'═'*120}")


def validate_cross_tf(top: list, n: int = 5):
    """Take top N combos from phase 1 and run on 1h + 1w to check robustness."""
    print(f"\nCross-TF validation: top {n} combos × 1h + 1w")
    rows = []
    for tf in ["1h", "1w"]:
        candles = load_candles(str(TIMEFRAME_CSV[tf]))
        for rank, r in enumerate(top[:n]):
            cfg = build_cfg(r["combo"], tf)
            res = run_backtest(candles, cfg)
            rows.append({
                "phase1_rank": rank + 1,
                "tf": tf,
                "combo": r["combo"],
                "return_pct": res["total_return_pct"],
                "bnh_pct": res["bnh_return_pct"],
                "alpha_pct": res["total_return_pct"] - res["bnh_return_pct"],
                "max_dd": res["max_drawdown"],
                "tp_sells": res["tp_sells"],
                "open_at_end": res["open_batches"],
            })
            print(f"  rank #{rank+1}  tf={tf}  return={res['total_return_pct']:+7.2f}%  "
                  f"alpha={res['total_return_pct']-res['bnh_return_pct']:+7.2f}%  "
                  f"DD={res['max_drawdown']:5.1f}%  TPs={res['tp_sells']}")

    # filename includes source TF so 1h/1d/1w sweeps don't overwrite each other
    source_tf = top[0]["combo"].get("__source_tf__", "unknown")
    out = RESULTS / f"autoresearch_cross_tf_from_{source_tf}.json"
    with out.open("w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved cross-TF -> {out}")
    return rows


def _write_top_markdown(top: list, tf: str, top_n: int) -> None:
    md_path = RESULTS / f"autoresearch_top{top_n}_{tf}.md"
    with md_path.open("w") as f:
        f.write(f"# Autoresearch top {top_n} — {tf} BTC\n\n")
        f.write(f"Sweep: {len(list(iter_combos()))} combos, sorted by composite score "
                f"(return − 0.3×DD − zombie_penalty + 0.5×alpha)\n\n")
        f.write("| # | score | ret % | B&H % | alpha % | DD % | cap % | open | "
                "iUSD | BQ | maxR | AD % | TP % | maxO |\n")
        f.write("|---|-------|-------|-------|---------|------|-------|------|"
                "------|------|------|------|------|------|\n")
        for i, r in enumerate(top[:top_n]):
            c = r["combo"]
            f.write(
                f"| {i+1} | {r['score']:+.2f} | {r['return_pct']:+.2f} | "
                f"{r['bnh_pct']:+.1f} | {r['alpha_pct']:+.2f} | {r['max_dd']:.1f} | "
                f"{r['max_cap_pct']:.1f} | {r['open_at_end']} | "
                f"{c['initial_usd']} | {c['batch_quantity']:.5f} | "
                f"{c['max_batch_ratio']} | {c['avg_down_pct']:g} | "
                f"{c['take_profit_pct']:g} | {c['max_open_batches']} |\n"
            )
    print(f"Saved markdown -> {md_path}")


def sweep_to_winners(tfs: list, top_n: int = 20, validate: bool = False) -> dict:
    """Sweep each timeframe on the whole (downloaded) CSV, pick the best config
    by total return, write results/winners.json, and return the winners dict
    {tf: {cfg, in_sample}}. TFs not swept this run keep their previous winner."""
    winners = {}
    if WINNERS_PATH.exists():
        try:
            winners = load_winners()
        except Exception:
            winners = {}

    for tf in tfs:
        top = phase1(tf)
        for r in top:
            r["combo"]["__source_tf__"] = tf
        print_top(top, top_n)
        winners[tf] = winner_entry(top, tf)
        ins = winners[tf]["in_sample"]
        print(f"\n  >>> {tf.upper()} winner (max return): return={ins['return_pct']:+.2f}%  "
              f"alpha={ins['alpha']:+.2f}  DD={ins['max_dd']:.1f}%")
        _write_top_markdown(top, tf, top_n)
        if validate:
            validate_cross_tf(top, n=5)

    with WINNERS_PATH.open("w") as f:
        json.dump(winners, f, indent=2)
    print(f"\nSaved winners -> {WINNERS_PATH}  (TFs: {', '.join(winners)})")
    return winners


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tf", default="1d", choices=["1h", "1d", "1w", "all"])
    p.add_argument("--validate-cross-tf", action="store_true")
    p.add_argument("--top-n", type=int, default=20)
    args = p.parse_args()

    tfs = ["1h", "1d", "1w"] if args.tf == "all" else [args.tf]
    sweep_to_winners(tfs, top_n=args.top_n, validate=args.validate_cross_tf)


if __name__ == "__main__":
    main()

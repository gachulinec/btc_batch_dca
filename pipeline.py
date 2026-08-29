"""End-to-end Batch DCA pipeline: download -> autoresearch -> Monte Carlo.

Runs the full research workflow on a freshly downloaded 52-week BTCUSDT window
(relative to today). Each stage feeds the next:

    download_btc.py   ->  data/BTC_{1h,1d,1w}.csv        (fresh OHLCV)
    autoresearch      ->  results/winners.json           (best cfg per TF)
    monte_carlo       ->  results/monte_carlo_btc.json   (MC on those winners)

Nothing is hardcoded to a specific window or winning config — the analysis
follows whatever data download_btc.py just fetched, so anyone reproduces the
same workflow on their own current 52-week window.

Usage:
    uv run pipeline.py                      # all 3 TFs, full grid (the 1h sweep is slow)
    uv run pipeline.py --tf 1d              # single timeframe (much faster)
    uv run pipeline.py --skip-download      # reuse the existing data/ CSVs
    uv run pipeline.py --tf 1h --mcpt --forward   # also run the 1h MCPT + forward projection
"""

import argparse
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import download_btc
import autoresearch
import monte_carlo


HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"


def _stage(title: str) -> None:
    print(f"\n{'#'*70}\n#  {title}\n{'#'*70}")


def main():
    p = argparse.ArgumentParser(description="download -> autoresearch -> Monte Carlo")
    p.add_argument("--tf", default="all", choices=["1h", "1d", "1w", "all"],
                   help="timeframe(s) to sweep (default all; the 1h full sweep is ~hours)")
    p.add_argument("--skip-download", action="store_true",
                   help="reuse the existing data/ CSVs instead of fetching fresh")
    p.add_argument("--end", default=None, metavar="YYYY-MM-DD",
                   help="pin the 52-week window to the Monday of this date "
                        "(e.g. --end 2026-05-18 reproduces the published window); "
                        "default = most recent Monday")
    p.add_argument("--top-n", type=int, default=20, help="top-N table size for the sweep")
    p.add_argument("--mc-n", type=int, default=10000, help="Monte Carlo iterations")
    p.add_argument("--ruin-pct", type=float, default=50.0, help="MC ruin threshold (%% of initial)")
    p.add_argument("--mcpt", action="store_true", help="also run the in-sample MCPT on the 1h winner")
    p.add_argument("--forward", action="store_true", help="also run the 1h block-bootstrap forward projection")
    args = p.parse_args()

    tfs = ["1h", "1d", "1w"] if args.tf == "all" else [args.tf]
    t_start = time.time()

    # ── 1. Download fresh OHLCV ──────────────────────────────────────────────
    if args.skip_download:
        missing = [tf for tf in tfs if not (DATA / f"BTC_{tf}.csv").exists()]
        if missing:
            sys.exit(f"--skip-download but data/ is missing CSVs for: {', '.join(missing)}. "
                     f"Run without --skip-download to fetch them.")
        _stage("1/3  DOWNLOAD  (skipped — reusing data/)")
    else:
        _stage("1/3  DOWNLOAD  — fresh 52-week BTCUSDT window")
        download_btc.main(end=args.end)

    # ── 2. Autoresearch sweep -> winners.json ────────────────────────────────
    _stage(f"2/3  AUTORESEARCH  — grid sweep on {', '.join(tfs)} -> winners.json")
    if "1h" in tfs:
        print("  note: the 1h full-grid sweep takes hours; use --tf 1d/1w for a quick run.")
    autoresearch.sweep_to_winners(tfs, top_n=args.top_n)

    # ── 3. Monte Carlo on the winners ────────────────────────────────────────
    _stage("3/3  MONTE CARLO  — shuffle + bootstrap on the winners")
    monte_carlo.run_all(n=args.mc_n, ruin_pct=args.ruin_pct)

    # ── optional heavy 1h validations ────────────────────────────────────────
    if args.mcpt or args.forward:
        if "1h" not in tfs:
            print("\n  (--mcpt/--forward need the 1h winner; skipping — re-run with --tf 1h or all)")
        else:
            if args.mcpt:
                _stage("EXTRA  MCPT  — in-sample permutation test on the 1h winner")
                subprocess.run([sys.executable, str(HERE / "mcpt_btc_1h.py"), "--n", "2000"], check=True)
            if args.forward:
                _stage("EXTRA  FORWARD  — block-bootstrap projection (1 / 3 / 6 months)")
                for horizon in (720, 2160, 4320):
                    subprocess.run([sys.executable, str(HERE / "mc_future_1h.py"),
                                    "--n", "2000", "--horizon", str(horizon)], check=True)

    print(f"\n{'='*70}\nPipeline done in {time.time() - t_start:.0f}s.  "
          f"Outputs in results/ (winners.json, monte_carlo_btc.json).\n{'='*70}")


if __name__ == "__main__":
    main()

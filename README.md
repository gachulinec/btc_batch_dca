# Batch DCA Strategy on BTC

Backtest engine, autoresearch grid sweep and Monte Carlo validation for an asymmetric
batch dollar-cost-averaging strategy on the Binance Futures BTCUSDT perpetual.

For the full methodology, parameter ranges, results and discussion see
[`RESEARCH_SUMMARY.md`](RESEARCH_SUMMARY.md).

## Quickstart

```bash
# 1. Install
uv sync

# 2. Download 1h BTCUSDT candles from Binance Futures (1D and 1W are derived by
#    aggregating the same hourly data so cross-TF B&H is identical)
uv run download_btc.py

# 3. Run a single backtest with the canonical preset
uv run backtest.py data/BTC_1d.csv --preset btc_global_optimum --timeframe 1d

# 4. Reproduce the synchronised 52-week sweep on 1D (~6 minutes)
uv run autoresearch_may2025.py --tf 1d --top-n 30

# 5. Monte Carlo on the three winners
uv run monte_carlo.py
```

## Synchronised window

The project uses a **52-week Monday-aligned window (2025-05-19 → 2026-05-18 UTC)**.
Monday alignment is required so the weekly buckets snap to the same calendar
moments as the hourly and daily series.

Together with two engine/data fixes:

- 1D and 1W CSVs are now **aggregated from the same 1h source** (no independent fetch),
- the engine computes B&H as `last_close / first_open` (entry price = price at the
  exact start of the window, identical across TFs by construction),

the buy-and-hold benchmark is **identical to 4 decimal places (−27.2322 %) across
all three timeframes**, so the cross-TF alpha comparison is structurally apples-to-apples.

## Files

| File | Purpose |
|------|---------|
| `backtest.py` | Core engine: `load_candles`, `run_backtest`, presets, CLI |
| `autoresearch.py` | 164 640-combination grid sweep (full period) |
| `autoresearch_may2025.py` | Synchronised 52-week sweep, all three timeframes (identical entry/exit) |
| `autoresearch_lastyear.py` | Last-12-month focused sweep (smaller grid) |
| `monte_carlo.py` | Trade-shuffle and bootstrap Monte Carlo on the 3 winners |
| `verify_top50_no_fees.py` | Cross-check top-50 configs with `fee_pct = 0` |
| `run_btc_grid.py` | Quick runner for the named presets |
| `download_btc.py` | Binance Futures `klines` fetcher (paged 1h, aggregated 1D/1W) |
| `data/BTC_{1h,1d,1w}.csv` | OHLCV data |
| `results/btc_grid.json` | Summary of current presets × 3 TFs |
| `results/monte_carlo_btc.json` | MC outputs for the 3 winners |

The full per-TF sweep result JSONs (60+ MB each) are listed in `.gitignore`; they
regenerate deterministically by re-running the corresponding sweep script.

## Headline results — synchronised 52-week (2025-05-19 → 2026-05-18)

Pure-strategy mode (`fee_pct = 0`):

| TF | B&H | Strategy | Alpha | Max DD |
|----|-----|----------|-------|--------|
| 1h | −27.23 % | **+13.24 %** | **+40.47** | 23.4 % |
| 1D | −27.23 % | +11.26 % | +38.49 | 12.7 % |
| 1W | −27.23 % |  +4.27 % | +31.50 | 10.7 % |

See `RESEARCH_SUMMARY.md` for full per-TF winning configurations, parameter ranges and validation details.

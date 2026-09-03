# Batch DCA Strategy on BTC

End-to-end pipeline — backtest engine, autoresearch grid sweep and Monte Carlo
validation — for an asymmetric batch dollar-cost-averaging strategy on Binance
BTCUSDT klines (Bitcoin price proxy). It runs `download → autoresearch → Monte
Carlo` on a fresh 52-week window, so anyone reproduces the full workflow on their
own current data.

## Quickstart

```bash
# 1. Install
uv sync

# 2. Run the whole pipeline (download → autoresearch → Monte Carlo) on a fresh
#    52-week BTCUSDT window. Start with one timeframe — the 1h full grid is slow.
uv run pipeline.py --tf 1d                     # download + sweep 1D + Monte Carlo (~6 min)
uv run pipeline.py                             # all three timeframes (the 1h sweep is ~hours)
uv run pipeline.py --tf 1h --mcpt --forward    # + 1h MCPT and forward projection
```

The pipeline writes `results/winners.json` (best config per timeframe) and
`results/monte_carlo_btc.json`. Each stage can also be run on its own:

```bash
uv run download_btc.py                          # fresh data -> data/BTC_{1h,1d,1w}.csv
uv run autoresearch.py --tf all --top-n 30      # grid sweep -> results/winners.json
uv run monte_carlo.py                           # shuffle + bootstrap on the winners
uv run mcpt_btc_1h.py --n 2000                  # in-sample MCPT on the 1h winner (~37 min)
uv run mc_future_1h.py --n 2000 --horizon 2160  # block-bootstrap forward projection (3 months)
uv run backtest.py data/BTC_1d.csv --preset btc_1d_winner --timeframe 1d        # single backtest (paper 1D winner)
```

## How it fits together

`download_btc.py` fetches the most recent 52 whole weeks (Monday-aligned) of 1h
BTCUSDT klines and derives the 1D and 1W series by aggregating the **same** 1h
source. `autoresearch.py` sweeps the 164 640-combination grid on each timeframe,
picks the best config by total return, and writes it to `results/winners.json`.
`monte_carlo.py`, `mcpt_btc_1h.py` and `mc_future_1h.py` then read those winners
and validate them. Nothing is pinned to a specific calendar window — the analysis
always follows whatever data was just downloaded.

Two engine/data properties make the cross-timeframe comparison apples-to-apples:

- 1D and 1W are **aggregated from the same 1h source** (no independent fetch),
- the engine computes B&H as `last_close / first_open` (entry = price at the
  exact start of the window, identical across timeframes by construction),

so the buy-and-hold benchmark is identical to four decimal places across 1h / 1D /
1W for any window.

## Files

| File | Purpose |
|------|---------|
| `pipeline.py` | End-to-end runner: download → autoresearch → Monte Carlo |
| `backtest.py` | Core engine: `load_candles`, `run_backtest`, presets, CLI |
| `download_btc.py` | Binance BTCUSDT `klines` fetcher — Bitcoin price proxy (fresh 52 weeks, paged 1h, aggregated 1D/1W) |
| `autoresearch.py` | 164 640-combination grid sweep per timeframe → `results/winners.json` |
| `monte_carlo.py` | Trade-shuffle and bootstrap Monte Carlo on the winners |
| `bar_permute.py` | Aronson-style OHLC permutation kernel (used by the MCPT) |
| `mcpt_btc_1h.py` | Monte Carlo permutation test (in-sample significance) on the 1h winner |
| `mc_future_1h.py` | Block-bootstrap forward projection (1 / 3 / 6-month horizons) |
| `run_btc_grid.py` | Quick runner for the three paper-winner presets (`btc_1h_winner`, `btc_1d_winner`, `btc_1w_winner`) across all timeframes |

This repository ships the **pipeline only** — no data or precomputed results are
committed. `data/` (downloaded OHLCV) and `results/` (winners, sweeps, Monte Carlo,
MCPT and forward-projection JSONs) are git-ignored and regenerate by running the
pipeline.

## Example results — paper window (2025-05-19 → 2026-05-18)

The paper reports a fixed 52-week bear-market window (B&H −27.23 % across all three
timeframes, entry $106 407.5 → exit $77 430.4). A fresh `pipeline.py` run uses the
current window instead and will produce different numbers; to reproduce the paper
window exactly, pin it with `uv run pipeline.py --end 2026-05-18`. The paper's per-timeframe
winners, pure-strategy mode (`fee_pct = 0`):

| TF | B&H | Strategy | Alpha | Max DD |
|----|-----|----------|-------|--------|
| 1h | −27.23 % | **+13.24 %** | **+40.47** | 23.4 % |
| 1D | −27.23 % | +11.26 % | +38.49 | 12.7 % |
| 1W | −27.23 % |  +4.27 % | +31.50 | 10.7 % |

## License

Released under the [MIT License](LICENSE), © 2026 Juraj Fabuš and Daniel Gachulinec.
Third-party code adapted from [`neurotrader888/mcpt`](https://github.com/neurotrader888/mcpt)
(MIT) — see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

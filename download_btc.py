"""
Download 1h BTCUSDT perpetual candles from Binance Futures and derive
synchronised 1D and 1W series by aggregation.

A single 1h fetch is the source of truth — the 1D and 1W CSVs are computed
by bucketing the same hourly prices, so the first/last close prices align
across all three timeframes for any common entry/exit calendar dates and
the buy-and-hold benchmark is identical across timeframes.

Usage:
    uv run download_btc.py
"""

import csv
import datetime as dt
import json
import pathlib
import time
import urllib.request


BASE_URL = "https://fapi.binance.com/fapi/v1/klines"
SYMBOL = "BTCUSDT"
DATA_DIR = pathlib.Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

PAGE_LIMIT = 1500

# Exactly 52 weeks (364 days) of complete hourly candles, ending on the
# Sunday immediately before the most recent Monday 00:00 UTC. Monday
# alignment is required so the weekly buckets snap to the same entry/exit
# timestamps as the hourly and daily series — without that the 1W backtest
# would be ±1 week off from 1h/1D.
_now = dt.datetime.now(tz=dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
_last_monday = _now - dt.timedelta(days=_now.weekday())
END_MS = int(_last_monday.timestamp() * 1000) - 1   # excludes the partial Monday hour
START_MS = int(_last_monday.timestamp() * 1000) - 52 * 7 * 24 * 60 * 60 * 1000


def fetch_page(start_ms: int, end_ms: int) -> list:
    qs = (f"?symbol={SYMBOL}&interval=1h"
          f"&startTime={start_ms}&endTime={end_ms}&limit={PAGE_LIMIT}")
    req = urllib.request.Request(BASE_URL + qs, headers={"User-Agent": "cro_bot/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def fetch_1h(start_ms: int, end_ms: int) -> list:
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        page = fetch_page(cursor, end_ms)
        if not page:
            break
        for k in page:
            rows.append({
                "timestamp": int(k[0]),
                "open":   float(k[1]),
                "high":   float(k[2]),
                "low":    float(k[3]),
                "close":  float(k[4]),
                "volume": float(k[5]),
            })
        cursor = int(page[-1][0]) + 1
        if len(page) < PAGE_LIMIT:
            break
        time.sleep(0.1)
    seen, deduped = set(), []
    for r in rows:
        if r["timestamp"] in seen:
            continue
        seen.add(r["timestamp"])
        deduped.append(r)
    return deduped


def bucket_key(ts_ms: int, interval: str) -> int:
    """Return the bucket-start timestamp (ms, UTC) for the given hourly ts.

    1d  → midnight of the same UTC date.
    1w  → 00:00 UTC of the Monday of the ISO week (Binance convention).
    """
    d = dt.datetime.fromtimestamp(ts_ms / 1000, tz=dt.timezone.utc)
    if interval == "1d":
        bucket = d.replace(hour=0, minute=0, second=0, microsecond=0)
    elif interval == "1w":
        monday = d - dt.timedelta(days=d.weekday())
        bucket = monday.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        raise ValueError(interval)
    return int(bucket.timestamp() * 1000)


def aggregate(hourly: list, interval: str) -> list:
    """Aggregate hourly OHLCV into 1d or 1w buckets."""
    buckets: dict[int, dict] = {}
    order: list[int] = []
    for r in hourly:
        key = bucket_key(r["timestamp"], interval)
        b = buckets.get(key)
        if b is None:
            b = {
                "timestamp": key,
                "open":   r["open"],
                "high":   r["high"],
                "low":    r["low"],
                "close":  r["close"],
                "volume": r["volume"],
            }
            buckets[key] = b
            order.append(key)
        else:
            b["high"]   = max(b["high"], r["high"])
            b["low"]    = min(b["low"],  r["low"])
            b["close"]  = r["close"]
            b["volume"] += r["volume"]
    return [buckets[k] for k in order]


def write_csv(rows: list, path: pathlib.Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "open", "high", "low", "close", "volume"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    start_iso = dt.datetime.fromtimestamp(START_MS / 1000, tz=dt.timezone.utc).isoformat()
    end_iso = dt.datetime.fromtimestamp(END_MS / 1000, tz=dt.timezone.utc).isoformat()
    print(f"Downloading {SYMBOL} 1h candles from Binance Futures")
    print(f"  window: {start_iso} → {end_iso}")

    hourly = fetch_1h(START_MS, END_MS)
    write_csv(hourly, DATA_DIR / "BTC_1h.csv")
    print(f"  1h: {len(hourly):,} rows -> data/BTC_1h.csv")

    daily = aggregate(hourly, "1d")
    write_csv(daily, DATA_DIR / "BTC_1d.csv")
    print(f"  1d: {len(daily):,} rows -> data/BTC_1d.csv (aggregated from 1h)")

    weekly = aggregate(hourly, "1w")
    write_csv(weekly, DATA_DIR / "BTC_1w.csv")
    print(f"  1w: {len(weekly):,} rows -> data/BTC_1w.csv (aggregated from 1h)")

    print("Done.")


if __name__ == "__main__":
    main()

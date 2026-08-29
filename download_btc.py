"""
Download 1h BTCUSDT klines (Bitcoin price proxy) and derive
synchronised 1D and 1W series by aggregation.

A single 1h fetch is the source of truth — the 1D and 1W CSVs are computed
by bucketing the same hourly prices, so the first/last close prices align
across all three timeframes for any common entry/exit calendar dates and
the buy-and-hold benchmark is identical across timeframes.

Usage:
    uv run download_btc.py                     # freshest complete 52-week window
    uv run download_btc.py --end 2026-05-18    # the published analysis window
"""

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request


BASE_URL = "https://fapi.binance.com/fapi/v1/klines"
SYMBOL = "BTCUSDT"
DATA_DIR = pathlib.Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

PAGE_LIMIT = 1500
MAX_RETRIES = 5
EXPECTED_HOURS = 52 * 7 * 24   # complete 52-week window = 8 736 hourly candles
_MS_PER_HOUR = 3_600_000

# Exactly 52 weeks (364 days) of complete hourly candles, ending on the
# Sunday immediately before a Monday 00:00 UTC anchor. Monday alignment is
# required so the weekly buckets snap to the same entry/exit timestamps as
# the hourly and daily series — without that the 1W backtest would be
# ±1 week off from 1h/1D.
def compute_window(end: str | None = None) -> tuple[int, int]:
    """Return (start_ms, end_ms) of the 52-week Monday-aligned window.

    end='YYYY-MM-DD' pins the window to the 52 weeks ending on the Monday
    of that date (00:00 UTC, exclusive) — e.g. --end 2026-05-18 reproduces
    the published analysis window. Default (None) anchors to the most
    recent Monday, i.e. the freshest complete window.
    """
    if end is None:
        anchor = dt.datetime.now(tz=dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        anchor = dt.datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    monday = anchor - dt.timedelta(days=anchor.weekday())
    end_ms = int(monday.timestamp() * 1000) - 1   # excludes the partial Monday hour
    start_ms = int(monday.timestamp() * 1000) - 52 * 7 * 24 * 60 * 60 * 1000
    return start_ms, end_ms


START_MS, END_MS = compute_window()


def fetch_page(start_ms: int, end_ms: int) -> list:
    """Fetch one klines page, retrying transient failures (429/418/5xx,
    network errors) with exponential backoff. Permanent client errors
    (4xx other than the rate-limit codes) are raised immediately."""
    qs = (f"?symbol={SYMBOL}&interval=1h"
          f"&startTime={start_ms}&endTime={end_ms}&limit={PAGE_LIMIT}")
    req = urllib.request.Request(BASE_URL + qs, headers={"User-Agent": "cro_bot/1.0"})
    last_error = None
    wait = 1.0
    for attempt in range(MAX_RETRIES):
        if attempt:
            print(f"  fetch failed ({last_error}) — retry {attempt}/{MAX_RETRIES - 1} in {wait:.0f}s")
            time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (418, 429) and e.code < 500:
                raise   # permanent client error — retrying won't help
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = float(retry_after) if retry_after else float(2 ** attempt)
            last_error = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError) as e:
            wait = float(2 ** attempt)
            last_error = str(e)
    sys.exit(f"Binance fetch failed after {MAX_RETRIES} attempts (last error: {last_error})")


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


def validate_hourly(rows: list, start_ms: int) -> list:
    """Check the downloaded hourly series is complete: exactly EXPECTED_HOURS
    candles on a contiguous 1-hour grid starting at start_ms. Returns a list
    of human-readable problems; empty list = data is complete."""
    problems = []
    if len(rows) != EXPECTED_HOURS:
        problems.append(f"expected {EXPECTED_HOURS} hourly candles, got {len(rows)}")
    if rows and rows[0]["timestamp"] != start_ms:
        first_iso = dt.datetime.fromtimestamp(rows[0]["timestamp"] / 1000, tz=dt.timezone.utc)
        problems.append(f"first candle at {first_iso:%Y-%m-%d %H:%M} UTC, not the window start")
    prev = None
    for r in rows:
        ts = r["timestamp"]
        if prev is not None and ts != prev + _MS_PER_HOUR:
            gap_from = dt.datetime.fromtimestamp(prev / 1000, tz=dt.timezone.utc)
            gap_to = dt.datetime.fromtimestamp(ts / 1000, tz=dt.timezone.utc)
            problems.append(f"gap: {gap_from:%Y-%m-%d %H:%M} -> {gap_to:%Y-%m-%d %H:%M} UTC")
        prev = ts
    return problems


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


def main(end: str | None = None) -> None:
    start_ms, end_ms = compute_window(end)
    start_iso = dt.datetime.fromtimestamp(start_ms / 1000, tz=dt.timezone.utc).isoformat()
    end_iso = dt.datetime.fromtimestamp(end_ms / 1000, tz=dt.timezone.utc).isoformat()
    print(f"Downloading {SYMBOL} 1h klines (Bitcoin price proxy)")
    print(f"  window: {start_iso} → {end_iso}")

    hourly = fetch_1h(start_ms, end_ms)
    problems = validate_hourly(hourly, start_ms)
    if problems:
        for p in problems:
            print(f"  DATA ERROR: {p}")
        sys.exit("Downloaded window is incomplete — no CSVs written. "
                 "Re-run download_btc.py; if gaps persist, Binance is missing those candles.")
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
    p = argparse.ArgumentParser()
    p.add_argument("--end", default=None, metavar="YYYY-MM-DD",
                   help="pin the 52-week window to the Monday of this date "
                        "(00:00 UTC, exclusive); default = most recent Monday")
    args = p.parse_args()
    main(end=args.end)

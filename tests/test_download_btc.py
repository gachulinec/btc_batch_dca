"""Tests for the download-completeness validation and window computation
(no network involved)."""

import datetime as dt

from download_btc import EXPECTED_HOURS, _MS_PER_HOUR, compute_window, validate_hourly

START = 1_700_000_000_000  # arbitrary grid origin (ms)


def grid(n: int = EXPECTED_HOURS, start: int = START) -> list:
    return [{"timestamp": start + i * _MS_PER_HOUR} for i in range(n)]


def test_complete_window_passes():
    assert validate_hourly(grid(), START) == []


def test_missing_candle_reports_gap_and_count():
    rows = grid()
    del rows[100]
    problems = validate_hourly(rows, START)
    assert any("expected" in p for p in problems)
    assert any(p.startswith("gap:") for p in problems)


def test_wrong_start_reported():
    rows = grid(start=START + _MS_PER_HOUR)
    problems = validate_hourly(rows, START)
    assert any("window start" in p for p in problems)


def test_truncated_download_reports_count():
    problems = validate_hourly(grid(n=EXPECTED_HOURS - 24), START)
    assert problems == [f"expected {EXPECTED_HOURS} hourly candles, got {EXPECTED_HOURS - 24}"]


def _utc_ms(y, m, d):
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


def test_compute_window_paper_end_date():
    # --end 2026-05-18 (a Monday) must reproduce the published window:
    # 2025-05-19 00:00 UTC -> 2026-05-18 00:00 UTC (exclusive).
    start_ms, end_ms = compute_window("2026-05-18")
    assert start_ms == _utc_ms(2025, 5, 19)
    assert end_ms == _utc_ms(2026, 5, 18) - 1
    assert (end_ms + 1 - start_ms) == EXPECTED_HOURS * _MS_PER_HOUR


def test_compute_window_snaps_to_monday():
    # A mid-week anchor snaps back to its Monday -> same window as the Monday.
    assert compute_window("2026-05-21") == compute_window("2026-05-18")


def test_compute_window_default_is_monday_aligned():
    start_ms, end_ms = compute_window()
    start = dt.datetime.fromtimestamp(start_ms / 1000, tz=dt.timezone.utc)
    assert start.weekday() == 0 and start.hour == 0
    assert (end_ms + 1 - start_ms) == EXPECTED_HOURS * _MS_PER_HOUR

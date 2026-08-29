"""Regression tests for the run_backtest engine semantics.

Every test uses hand-built synthetic candles where the expected fills can be
computed on paper. These pin down the fill rules the paper's numbers rely on:
open-fill base buys (no lookahead), limit-price TP/AD fills, the no
same-candle round-trip rule, cooldown/cap interaction, the three fee paths
and the first-open B&H benchmark.
"""

import math

import pytest

from backtest import run_backtest

HOUR_MS = 3_600_000


def candle(i: int, o: float, h: float, l: float, c: float) -> dict:
    return {"ts": i * HOUR_MS, "open": o, "high": h, "low": l, "close": c}


def flat(i: int, price: float) -> dict:
    return candle(i, price, price, price, price)


def base_cfg(**overrides) -> dict:
    cfg = {
        "initial_usd": 1000.0,
        "batch_quantity": 1.0,
        "max_batch_quantity": 2.0,
        "avg_down_pct": 10.0,
        "take_profit_pct": 5.0,
        "base_buy_cooldown_min": 60,
        "fee_pct": 0.0,
        "max_open_batches": 1,
    }
    cfg.update(overrides)
    return cfg


# ─── base buy ────────────────────────────────────────────────────────────────

def test_base_buy_fills_at_open_no_fee():
    r = run_backtest([flat(0, 100.0)], base_cfg())
    assert r["base_buys"] == 1
    assert r["open_batches"] == 1
    assert r["usd_balance"] == pytest.approx(900.0)
    assert r["final_value"] == pytest.approx(1000.0)
    assert r["total_return_pct"] == pytest.approx(0.0)
    assert r["total_fees_usd"] == 0.0


def test_base_buy_taker_fee_in_cost_basis():
    # fee 1%: gross 100, fee 1 → cost 101, avg_price = 101 (fee-inclusive)
    r = run_backtest([flat(0, 100.0)], base_cfg(fee_pct=1.0))
    assert r["base_buys"] == 1
    assert r["usd_balance"] == pytest.approx(899.0)
    assert r["total_fees_usd"] == pytest.approx(1.0)
    assert r["final_value"] == pytest.approx(999.0)  # 899 USD + 1 BTC × 100


def test_base_buy_skipped_when_unaffordable():
    candles = [flat(0, 100.0), flat(1, 100.0)]
    r = run_backtest(candles, base_cfg(initial_usd=150.0, max_open_batches=10))
    assert r["base_buys"] == 1  # 150 → 50 left, second buy (100) unaffordable
    assert r["usd_balance"] == pytest.approx(50.0)


# ─── take-profit ─────────────────────────────────────────────────────────────

def test_tp_fills_at_limit_price():
    # buy 1 @ 100, TP limit 105; high 106 crosses → sell exactly at 105
    candles = [flat(0, 100.0), candle(1, 100.0, 106.0, 99.0, 104.0)]
    r = run_backtest(candles, base_cfg())
    assert r["tp_sells"] == 1
    assert r["closed_batches"] == 1
    assert r["open_batches"] == 0
    assert r["final_value"] == pytest.approx(1005.0)
    trade = r["closed_trades"][0]
    assert trade["sell_price"] == pytest.approx(105.0)
    assert trade["profit_usd"] == pytest.approx(5.0)


def test_tp_maker_fee():
    # fee 1%: buy cost 101 (avg 101), TP limit 101×1.05 = 106.05
    # revenue 106.05, maker fee 1.0605 → profit = 106.05 − 1.0605 − 101
    candles = [flat(0, 100.0), candle(1, 100.0, 107.0, 99.0, 104.0)]
    r = run_backtest(candles, base_cfg(fee_pct=1.0))
    assert r["tp_sells"] == 1
    expected_profit = 106.05 * 0.99 - 101.0
    assert r["closed_trades"][0]["profit_usd"] == pytest.approx(expected_profit)
    assert r["total_fees_usd"] == pytest.approx(1.0 + 106.05 * 0.01)


def test_no_tp_or_ad_in_opening_candle():
    # single candle crosses both TP (105) and AD (90) — neither may fire
    r = run_backtest([candle(0, 100.0, 110.0, 85.0, 100.0)], base_cfg())
    assert r["tp_sells"] == 0
    assert r["avg_down_buys"] == 0
    assert r["open_batches"] == 1


# ─── average-down ────────────────────────────────────────────────────────────

def test_ad_fills_at_limit_and_recomputes_avg():
    # buy 1 @ 100; AD limit 90, low 89 crosses → buy 1 @ 90, avg = 95
    candles = [flat(0, 100.0), candle(1, 95.0, 95.0, 89.0, 92.0)]
    r = run_backtest(candles, base_cfg())
    assert r["avg_down_buys"] == 1
    assert r["max_buys_in_batch"] == 2
    assert r["usd_balance"] == pytest.approx(810.0)  # 1000 − 100 − 90
    assert r["final_value"] == pytest.approx(810.0 + 2 * 92.0)


def test_ad_capped_at_max_batch_quantity():
    # max_batch_quantity = 2 → after one AD the batch is full, deeper dip ignored
    candles = [
        flat(0, 100.0),
        candle(1, 95.0, 95.0, 89.0, 92.0),   # AD fills → qty 2 (cap)
        candle(2, 92.0, 93.0, 60.0, 85.0),   # qty at cap → no AD
    ]
    r = run_backtest(candles, base_cfg())
    assert r["avg_down_buys"] == 1
    assert r["usd_balance"] == pytest.approx(810.0)


def test_tp_has_priority_over_ad_in_same_candle():
    # candle crosses TP (105) and AD (90): TP processed first, batch closes
    candles = [flat(0, 100.0), candle(1, 100.0, 106.0, 85.0, 100.0)]
    r = run_backtest(candles, base_cfg())
    assert r["tp_sells"] == 1
    assert r["avg_down_buys"] == 0
    assert r["closed_batches"] == 1


# ─── cooldown / caps ─────────────────────────────────────────────────────────

def test_cooldown_blocks_next_base_buy():
    candles = [flat(0, 100.0), flat(1, 100.0), flat(2, 100.0)]
    r = run_backtest(candles, base_cfg(base_buy_cooldown_min=120, max_open_batches=10))
    assert r["base_buys"] == 2  # candles 0 and 2; candle 1 is 60 min < 120 min


def test_slot_frees_immediately_after_tp_close():
    # cap 1: candle 1 can't buy (cap), TP closes the batch, candle 2 buys again
    candles = [
        flat(0, 100.0),
        candle(1, 100.0, 106.0, 99.0, 104.0),
        flat(2, 104.0),
    ]
    r = run_backtest(candles, base_cfg())
    assert r["base_buys"] == 2
    assert r["tp_sells"] == 1


def test_daily_base_buy_limit_resets_on_utc_day():
    # limit 2/day, flat price: buys at h0, h1, then blocked until next UTC day
    candles = [flat(i, 100.0) for i in range(26)]  # h24, h25 are day 2
    r = run_backtest(candles, base_cfg(max_open_batches=10, daily_base_buy_limit=2))
    assert r["base_buys"] == 4
    assert r["usd_balance"] == pytest.approx(600.0)


# ─── benchmark and risk metrics ──────────────────────────────────────────────

def test_bnh_uses_first_open_with_fees_both_sides():
    # batch unaffordable → pure B&H comparison; fee 0.1% taker on entry + exit
    candles = [flat(0, 100.0), candle(1, 100.0, 110.0, 95.0, 110.0)]
    r = run_backtest(candles, base_cfg(fee_pct=0.1, batch_quantity=100.0))
    assert r["base_buys"] == 0
    expected_final = 1000.0 / (100.0 * 1.001) * 110.0 * 0.999
    assert r["bnh_final"] == pytest.approx(expected_final)
    assert r["bnh_return_pct"] == pytest.approx((expected_final - 1000.0) / 10.0)
    assert r["first_price"] == 100.0
    assert r["last_price"] == 110.0


def test_max_drawdown_on_close_marks():
    # PV per close: 1000 → 980 (dd 2%) → 1020 (new peak) → 990 (dd 2.941%)
    candles = [
        flat(0, 100.0),
        candle(1, 100.0, 100.0, 80.0, 80.0),
        candle(2, 80.0, 120.0, 80.0, 120.0),
        candle(3, 120.0, 120.0, 90.0, 90.0),
    ]
    cfg = base_cfg(take_profit_pct=50.0, avg_down_pct=50.0)
    r = run_backtest(candles, cfg)
    assert r["base_buys"] == 1
    assert r["tp_sells"] == 0 and r["avg_down_buys"] == 0
    assert r["max_drawdown"] == pytest.approx((1020.0 - 990.0) / 1020.0 * 100)
    assert r["max_capital_utilized"] == pytest.approx(100.0)


# ─── golden master ───────────────────────────────────────────────────────────

def golden_candles(n: int = 72) -> list:
    """Deterministic sine-wave price path exercising buys, ADs and TPs."""
    candles = []
    prev_close = 100.0
    for i in range(n):
        o = prev_close
        c = 100.0 * (1.0 + 0.3 * math.sin(i / 5.0))
        h = max(o, c) * 1.02
        l = min(o, c) * 0.98
        candles.append({"ts": i * HOUR_MS, "open": o, "high": h, "low": l, "close": c})
        prev_close = c
    return candles


GOLDEN_CFG = {
    "initial_usd": 1000.0,
    "batch_quantity": 1.0,
    "max_batch_quantity": 3.0,
    "avg_down_pct": 5.0,
    "take_profit_pct": 3.0,
    "base_buy_cooldown_min": 60,
    "fee_pct": 0.1,
    "max_open_batches": 3,
}


def test_golden_master_snapshot():
    """Pin the engine's overall behaviour. If this fails, the engine no longer
    reproduces the published methodology — investigate before touching the
    expected values."""
    r = run_backtest(golden_candles(), GOLDEN_CFG)
    assert r["base_buys"] == GOLDEN_EXPECTED["base_buys"]
    assert r["avg_down_buys"] == GOLDEN_EXPECTED["avg_down_buys"]
    assert r["tp_sells"] == GOLDEN_EXPECTED["tp_sells"]
    assert r["open_batches"] == GOLDEN_EXPECTED["open_batches"]
    for key in ("final_value", "total_return_pct", "max_drawdown",
                "total_fees_usd", "bnh_return_pct", "max_capital_utilized"):
        assert r[key] == pytest.approx(GOLDEN_EXPECTED[key], rel=1e-9), key


# Captured from the engine at the time the test suite was introduced
# (pre-refactor reference behaviour).
GOLDEN_EXPECTED = {
    "base_buys": 17,
    "avg_down_buys": 10,
    "tp_sells": 16,
    "open_batches": 1,
    "final_value": 1091.814895718359,
    "total_return_pct": 9.181489571835892,
    "max_drawdown": 42.818586997711996,
    "total_fees_usd": 6.553746550080508,
    "bnh_return_pct": 29.68117760430507,
    "max_capital_utilized": 973.8600008514638,
}
